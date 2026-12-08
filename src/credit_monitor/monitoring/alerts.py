"""Regras de alerta: qualidade de dados, data drift, drift de predição e desempenho."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

import pandas as pd

from credit_monitor.config import Thresholds
from credit_monitor.logging_conf import get_logger

log = get_logger("alerts")


class AlertType(StrEnum):
    DATA_QUALITY = "DATA_QUALITY"
    FEATURE_DRIFT = "FEATURE_DRIFT"
    DATASET_DRIFT = "DATASET_DRIFT"
    PREDICTION_DRIFT = "PREDICTION_DRIFT"
    PERFORMANCE_DEGRADATION = "PERFORMANCE_DEGRADATION"
    INFRASTRUCTURE = "INFRASTRUCTURE"


class Severity(StrEnum):
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class Alert:
    """Alerta emitido pelo monitor."""

    batch: str
    type: AlertType
    severity: Severity
    message: str
    value: float
    threshold: float
    raised_at: str = ""

    def __post_init__(self) -> None:
        if not self.raised_at:
            self.raised_at = datetime.now(UTC).isoformat()


def contract_alert(batch: str, invalid_rows: int, failures: int) -> Alert:
    """Lote barrado pelo contrato de dados."""
    return Alert(
        batch,
        AlertType.DATA_QUALITY,
        Severity.CRITICAL,
        f"lote bloqueado: {failures} violações do contrato em {invalid_rows} linhas",
        float(failures),
        0.0,
    )


def drift_alerts(
    batch: str, table: pd.DataFrame, score_psi: float, drift_share: float, t: Thresholds
) -> list[Alert]:
    """Alertas por feature (PSI), por conjunto (share) e de predição (PSI do score)."""
    alerts: list[Alert] = []
    for row in table.to_dict(orient="records"):
        if row["level"] == "stable":
            continue
        severity = Severity.CRITICAL if row["level"] == "critical" else Severity.WARNING
        limit = t.psi_critical if severity is Severity.CRITICAL else t.psi_warning
        alerts.append(
            Alert(
                batch,
                AlertType.FEATURE_DRIFT,
                severity,
                f"drift em {row['feature']}: PSI {row['psi']:.3f} (KS {row['ks_statistic']:.3f})",
                float(row["psi"]),
                limit,
            )
        )
    if drift_share >= t.drift_share_alert:
        alerts.append(
            Alert(
                batch,
                AlertType.DATASET_DRIFT,
                Severity.CRITICAL,
                f"{drift_share:.0%} das features com drift",
                drift_share,
                t.drift_share_alert,
            )
        )
    if score_psi >= t.score_psi_alert:
        alerts.append(
            Alert(
                batch,
                AlertType.PREDICTION_DRIFT,
                Severity.CRITICAL if score_psi >= t.psi_critical else Severity.WARNING,
                f"distribuição do score mudou: PSI {score_psi:.3f}",
                score_psi,
                t.score_psi_alert,
            )
        )
    return alerts


def performance_alerts(
    batch: str, reference: dict[str, float], current: dict[str, float], t: Thresholds
) -> list[Alert]:
    """Queda de ROC-AUC ou de recall frente à referência (sinal de concept drift)."""
    alerts: list[Alert] = []
    auc_drop = reference["roc_auc"] - current["roc_auc"]
    if auc_drop >= t.auc_drop_alert:
        alerts.append(
            Alert(
                batch,
                AlertType.PERFORMANCE_DEGRADATION,
                Severity.CRITICAL if auc_drop >= 2 * t.auc_drop_alert else Severity.WARNING,
                f"ROC-AUC caiu {auc_drop:.3f} "
                f"({reference['roc_auc']:.3f} → {current['roc_auc']:.3f})",
                current["roc_auc"],
                reference["roc_auc"] - t.auc_drop_alert,
            )
        )
    recall_drop = reference["recall"] - current["recall"]
    if recall_drop >= t.recall_drop_alert:
        alerts.append(
            Alert(
                batch,
                AlertType.PERFORMANCE_DEGRADATION,
                Severity.CRITICAL,
                f"recall de inadimplentes caiu {recall_drop:.3f} "
                f"({reference['recall']:.3f} → {current['recall']:.3f})",
                current["recall"],
                reference["recall"] - t.recall_drop_alert,
            )
        )
    return alerts


def infra_alerts(batch: str, infra: dict[str, float], t: Thresholds) -> list[Alert]:
    """Pressão de memória do processo ou da máquina durante o lote."""
    alerts: list[Alert] = []
    peak = infra.get("peak_rss_mb", 0.0)
    if peak >= t.peak_memory_mb_alert:
        alerts.append(
            Alert(
                batch,
                AlertType.INFRASTRUCTURE,
                Severity.WARNING,
                f"pico de memória do pipeline em {peak:.0f} MB",
                peak,
                t.peak_memory_mb_alert,
            )
        )
    system = infra.get("system_memory_percent", 0.0)
    if system >= t.system_memory_pct_alert:
        alerts.append(
            Alert(
                batch,
                AlertType.INFRASTRUCTURE,
                Severity.CRITICAL,
                f"memória da máquina em {system:.0f}%",
                system,
                t.system_memory_pct_alert,
            )
        )
    return alerts


def publish(alerts: list[Alert], path: Path) -> None:
    """Registra cada alerta no log central e no arquivo de alertas (JSONL)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for alert in alerts:
            record = asdict(alert)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            level = log.error if alert.severity is Severity.CRITICAL else log.warning
            level("alerta", extra={"alert": record})
