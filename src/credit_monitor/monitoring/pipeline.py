"""Pipeline de monitoramento contínuo.

Para cada lote de produção, em ordem cronológica:

    ingest → privacy → validate (contrato, modo block) → score → drift → performance → alerts

Cada etapa é cronometrada (``TaskTracker``) e registrada no log JSONL central; o
lote vira uma execução filha no MLflow e as séries mensais ficam na execução mãe.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from credit_monitor.config import FEATURES, SCORE_COLUMN, TARGET, Settings
from credit_monitor.contracts import (
    Mode,
    build_schema,
    enforce,
    validate_batch,
    write_quarantine,
    write_report,
)
from credit_monitor.contracts.validate import ContractViolation
from credit_monitor.logging_conf import get_logger
from credit_monitor.model.metrics import classification_metrics
from credit_monitor.model.predict import LoadedModel, load_model
from credit_monitor.model.train import scored_reference_path
from credit_monitor.monitoring import alerts as alerting
from credit_monitor.monitoring.evidently_reports import build_report
from credit_monitor.monitoring.infra import host_snapshot
from credit_monitor.monitoring.stats import drift_table
from credit_monitor.monitoring.tasks import TaskTracker
from credit_monitor.monitoring.tracking import MONITORING_EXPERIMENT, configure, safe_metric_name
from credit_monitor.privacy import minimize

log = get_logger("pipeline")

CORRUPTED_SAMPLE = "lote_corrompido.csv"


@dataclass
class BatchOutcome:
    """Tudo o que o monitor apurou sobre um lote."""

    batch: str
    step: int
    status: str
    rows_received: int
    rows_valid: int = 0
    rows_quarantined: int = 0
    contract_failures: int = 0
    drift_share: float = 0.0
    drifted_features: list[str] = field(default_factory=list)
    psi: dict[str, float] = field(default_factory=dict)
    ks: dict[str, float] = field(default_factory=dict)
    score_psi: float = 0.0
    evidently_drift_share: float = 0.0
    evidently_report: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    alerts: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)
    infra: dict[str, float] = field(default_factory=dict)


def batch_sequence(settings: Settings, include_corrupted: bool = True) -> list[Path]:
    """Lotes mensais em ordem; o lote corrompido entra no meio (falha de integração)."""
    months = sorted(settings.production_dir.glob("month_*.csv"))
    corrupted = settings.samples_dir / CORRUPTED_SAMPLE
    if include_corrupted and corrupted.exists():
        months.insert(min(3, len(months)), corrupted)
    return months


class MonitoringPipeline:
    """Executa o monitoramento de ponta a ponta sobre os lotes de produção."""

    def __init__(self, settings: Settings, model: LoadedModel | None = None) -> None:
        self.settings = settings
        self.model = model or load_model(settings)
        self.reference = pd.read_parquet(scored_reference_path(settings))
        self.reference_metrics: dict[str, float] = self.model.metadata["reference_metrics"]
        self.run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.tracker = TaskTracker(self.run_id)
        self.outcomes: list[BatchOutcome] = []
        self.scored_batches: dict[str, pd.DataFrame] = {}
        self.alerts_path = settings.reports_dir / "alerts.jsonl"
        self.schema = build_schema(labeled=True)
        self.host: dict[str, float] = {}

    def run(self, batches: list[Path]) -> list[BatchOutcome]:
        self.alerts_path.unlink(missing_ok=True)
        configure(self.settings, MONITORING_EXPERIMENT)
        with mlflow.start_run(
            run_name=f"monitoring-{self.run_id}", log_system_metrics=True
        ) as parent:
            mlflow.set_tags({"stage": "monitoring", "batches": len(batches)})
            self.host = host_snapshot(self.settings.data_dir)
            mlflow.log_params({f"host_{k}": v for k, v in self.host.items()})
            for step, path in enumerate(batches, start=1):
                outcome = self.process(path, step)
                self.outcomes.append(outcome)
                self._log_mlflow(outcome)
            self._write_outputs()
            mlflow.log_metrics(
                {
                    "batches_processed": sum(o.status == "processed" for o in self.outcomes),
                    "batches_blocked": sum(o.status == "blocked" for o in self.outcomes),
                    "alerts_total": sum(len(o.alerts) for o in self.outcomes),
                }
            )
            log.info(
                "monitoramento concluido",
                extra={"mlflow_run_id": parent.info.run_id, "batches": len(batches)},
            )
        return self.outcomes

    def process(self, path: Path, step: int) -> BatchOutcome:
        name = path.stem
        t = self.tracker
        with t.task(name, "ingest") as rec:
            raw = pd.read_csv(path)
            rec.rows_out = len(raw)
        outcome = BatchOutcome(name, step, "processed", rows_received=len(raw))
        with t.task(name, "privacy", rows_in=len(raw)) as rec:
            minimized, _ = minimize(raw, self.settings.pseudonym_salt)
            rec.rows_out = len(minimized)
        try:
            with t.task(name, "validate", rows_in=len(minimized)) as rec:
                result = validate_batch(minimized, self.schema, name, Mode.BLOCK)
                write_report(result, self.settings.reports_dir / "data_quality")
                outcome.contract_failures = result.n_failures
                valid = enforce(result)
                rec.rows_out = len(valid)
        except ContractViolation as exc:
            write_quarantine(exc.result, self.settings.quarantine_dir)
            outcome.status = "blocked"
            outcome.rows_quarantined = exc.result.n_rows
            alert = alerting.contract_alert(name, exc.result.n_invalid_rows, exc.result.n_failures)
            alerting.publish([alert], self.alerts_path)
            outcome.alerts = [_alert_dict(alert)]
            outcome.latency_ms = t.latency_by_task(name)
            outcome.infra = t.infra_by_batch(name)
            return outcome
        outcome.rows_valid = len(valid)

        with t.task(name, "score", rows_in=len(valid)) as rec:
            scored = self.model.score(valid)
            rec.rows_out = len(scored)
        self.scored_batches[name] = scored

        thresholds = self.settings.thresholds
        with t.task(name, "drift", rows_in=len(scored)) as rec:
            table = drift_table(self.reference, scored, [*FEATURES, SCORE_COLUMN], thresholds)
            features = table[table["feature"] != SCORE_COLUMN]
            outcome.psi = dict(zip(table["feature"], table["psi"], strict=True))
            outcome.ks = dict(zip(table["feature"], table["ks_statistic"], strict=True))
            outcome.score_psi = outcome.psi[SCORE_COLUMN]
            outcome.drifted_features = features.loc[features["drift"], "feature"].tolist()
            outcome.drift_share = len(outcome.drifted_features) / len(FEATURES)
            html = self.settings.reports_dir / "evidently" / f"{name}.html"
            ev = build_report(self.reference, scored, html, thresholds, labeled=True)
            outcome.evidently_drift_share = ev.drift_share
            outcome.evidently_report = str(html.relative_to(self.settings.reports_dir))
            rec.rows_out = len(scored)

        with t.task(name, "performance", rows_in=len(scored)) as rec:
            outcome.metrics = classification_metrics(
                scored[TARGET], scored[SCORE_COLUMN].to_numpy(), self.model.threshold
            )
            rec.rows_out = len(scored)

        with t.task(name, "alerts") as rec:
            raised = (
                alerting.drift_alerts(
                    name, features, outcome.score_psi, outcome.drift_share, thresholds
                )
                + alerting.performance_alerts(
                    name, self.reference_metrics, outcome.metrics, thresholds
                )
                + alerting.infra_alerts(name, t.infra_by_batch(name), thresholds)
            )
            alerting.publish(raised, self.alerts_path)
            outcome.alerts = [_alert_dict(a) for a in raised]
            rec.rows_out = len(raised)
        outcome.latency_ms = t.latency_by_task(name)
        outcome.infra = t.infra_by_batch(name)
        log.info(
            "lote monitorado",
            extra={
                "batch": name,
                "drift_share": outcome.drift_share,
                "drifted_features": outcome.drifted_features,
                "score_psi": outcome.score_psi,
                "roc_auc": round(outcome.metrics["roc_auc"], 4),
                "alerts": len(raised),
            },
        )
        return outcome

    def _log_mlflow(self, o: BatchOutcome) -> None:
        metrics: dict[str, float] = {
            "rows_received": o.rows_received,
            "rows_valid": o.rows_valid,
            "rows_quarantined": o.rows_quarantined,
            "contract_failures": o.contract_failures,
            "contract_passed": float(o.status == "processed"),
            "alerts": len(o.alerts),
            "total_latency_ms": sum(o.latency_ms.values()),
        }
        metrics |= {f"latency_{k}_ms": v for k, v in o.latency_ms.items()}
        metrics |= {f"infra_{k}": v for k, v in o.infra.items()}
        if o.status == "processed":
            metrics |= {
                "drift_share": o.drift_share,
                "evidently_drift_share": o.evidently_drift_share,
                "score_psi": o.score_psi,
                **{f"psi_{k}": v for k, v in o.psi.items()},
                **{f"ks_{k}": v for k, v in o.ks.items()},
                **o.metrics,
            }
        metrics = {safe_metric_name(k): float(v) for k, v in metrics.items()}
        mlflow.log_metrics(metrics, step=o.step)  # série temporal na execução mãe
        with mlflow.start_run(run_name=o.batch, nested=True):
            mlflow.set_tags({"batch": o.batch, "status": o.status})
            mlflow.log_metrics(metrics)
            report = self.settings.reports_dir / "data_quality" / f"contract_{o.batch}.html"
            if report.exists():
                mlflow.log_artifact(str(report), artifact_path="data_quality")
            if o.evidently_report:
                mlflow.log_artifact(
                    str(self.settings.reports_dir / o.evidently_report), artifact_path="evidently"
                )

    def _write_outputs(self) -> None:
        reports = self.settings.reports_dir
        reports.mkdir(parents=True, exist_ok=True)
        self.tracker.write(reports / "pipeline_runs.jsonl")
        summary = [o.__dict__ for o in self.outcomes]
        (reports / "monitoring_summary.json").write_text(
            json.dumps(
                {
                    "run_id": self.run_id,
                    "reference_metrics": self.reference_metrics,
                    "threshold": self.model.threshold,
                    "host": self.host,
                    "batches": summary,
                },
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        rows = [
            {"batch": o.batch, "feature": f, "psi": v, "ks": o.ks.get(f)}
            for o in self.outcomes
            for f, v in o.psi.items()
        ]
        pd.DataFrame(rows).to_csv(reports / "drift_statistics.csv", index=False)
        for artifact in ("pipeline_runs.jsonl", "monitoring_summary.json", "alerts.jsonl"):
            if (reports / artifact).exists():
                mlflow.log_artifact(str(reports / artifact))


def _alert_dict(alert: alerting.Alert) -> dict[str, Any]:
    return {
        "type": str(alert.type),
        "severity": str(alert.severity),
        "message": alert.message,
        "value": alert.value,
        "threshold": alert.threshold,
    }
