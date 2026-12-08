"""Linha de comando: ``python -m credit_monitor <comando>``.

Etapas, na ordem do enunciado:
    download → prepare → train          (Etapa 1: dados, contrato e modelo baseline)
    validate <arquivo>                   (Etapa 1: demonstra o contrato bloqueando)
    simulate                             (Etapa 2: lotes de produção com drift)
    monitor                              (Etapas 2 e 3: drift, logs, MLflow, painel, causa)
    all                                  (tudo acima, em sequência)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from credit_monitor.config import Settings
from credit_monitor.contracts import (
    Mode,
    build_schema,
    validate_batch,
    write_quarantine,
    write_report,
)
from credit_monitor.data.ingest import download_raw
from credit_monitor.data.prepare import prepare
from credit_monitor.logging_conf import setup_logging
from credit_monitor.model import train as training
from credit_monitor.model.predict import load_model
from credit_monitor.monitoring import causal, fairness
from credit_monitor.monitoring.dashboard import build_dashboard
from credit_monitor.monitoring.figures import build_figures
from credit_monitor.monitoring.pipeline import CORRUPTED_SAMPLE, MonitoringPipeline, batch_sequence
from credit_monitor.monitoring.tracking import log_training
from credit_monitor.privacy import minimize
from credit_monitor.simulation.drift import generate_batches, make_corrupted_batch


def cmd_download(s: Settings) -> int:
    download_raw(s.raw_dir)
    return 0


def cmd_prepare(s: Settings) -> int:
    raw = pd.read_parquet(download_raw(s.raw_dir))
    prepared = prepare(raw, s)
    print(
        f"referência: {len(prepared.reference):,} linhas · pool de produção: "
        f"{len(prepared.production_pool):,} · quarentena: {prepared.quarantined_rows:,}"
    )
    return 0


def cmd_train(s: Settings) -> int:
    result = training.train(pd.read_parquet(s.reference_path), s)
    training.save(result, s)
    info = log_training(result, s)
    if result.metrics["roc_auc"] < s.thresholds.min_reference_auc:
        print(f"ROC-AUC {result.metrics['roc_auc']:.3f} abaixo do mínimo", file=sys.stderr)
        return 1
    print(
        f"campeão: {result.model_name} · ROC-AUC {result.metrics['roc_auc']:.4f} · "
        f"recall {result.metrics['recall']:.3f} · MLflow run {info['run_id']} "
        f"(versão {info['model_version']})"
    )
    return 0


def cmd_simulate(s: Settings) -> int:
    pool = pd.read_parquet(s.pool_path)
    s.production_dir.mkdir(parents=True, exist_ok=True)
    for month, batch in enumerate(generate_batches(pool, s), start=1):
        batch.to_csv(s.production_dir / f"month_{month:02d}.csv", index=False)
    s.samples_dir.mkdir(parents=True, exist_ok=True)
    make_corrupted_batch(pool, s.seed).to_csv(s.samples_dir / CORRUPTED_SAMPLE, index=False)
    print(f"{s.n_months} lotes em {s.production_dir} · lote corrompido em {s.samples_dir}")
    return 0


def cmd_validate(s: Settings, path: Path) -> int:
    """Valida um arquivo isolado no modo de produção (block). Sai com 1 se reprovar."""
    df, _ = minimize(pd.read_csv(path), s.pseudonym_salt)
    result = validate_batch(df, build_schema(labeled=True), path.stem, Mode.BLOCK)
    _, html_path = write_report(result, s.reports_dir / "data_quality")
    if result.passed:
        print(f"APROVADO: {result.n_rows} linhas · relatório {html_path}")
        return 0
    write_quarantine(result, s.quarantine_dir)
    print(f"REPROVADO — ingestão bloqueada ({result.n_failures} violações). Relatório {html_path}")
    print(result.summary_by_rule().to_string(index=False))
    return 1


def cmd_monitor(s: Settings) -> int:
    model = load_model(s)
    pipeline = MonitoringPipeline(s, model)
    outcomes = pipeline.run(batch_sequence(s))
    processed = [o for o in outcomes if o.status == "processed"]
    if processed:
        last = processed[-1]
        current = pipeline.scored_batches[last.batch]
        report = causal.analyze(model, pipeline.reference, current, last.batch)
        causal.write(report, pipeline.reference_metrics, s.reports_dir)
        fairness.fairness_report(pipeline.reference, current).to_csv(
            s.reports_dir / "fairness_age.csv", index=False
        )
    dashboard = build_dashboard(s.reports_dir, s.thresholds)
    build_figures(s.reports_dir, s.thresholds)
    for o in outcomes:
        auc = f"AUC {o.metrics['roc_auc']:.3f}" if o.metrics else "—"
        print(
            f"{o.batch:<16} {o.status:<9} drift {o.drift_share:>4.0%}  "
            f"score PSI {o.score_psi:.3f}  {auc}  alertas {len(o.alerts)}"
        )
    print(f"painel: {dashboard}")
    return 0


def cmd_all(s: Settings) -> int:
    for step in (cmd_download, cmd_prepare, cmd_train, cmd_simulate, cmd_monitor):
        code = step(s)
        if code:
            return code
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="credit-monitor", description=__doc__.splitlines()[0])
    parser.add_argument("--home", type=Path, default=None, help="diretório base do projeto")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "prepare", "train", "simulate", "monitor", "dashboard", "all"):
        sub.add_parser(name)
    validate = sub.add_parser("validate", help="valida um CSV contra o contrato")
    validate.add_argument("path", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings(base_dir=args.home) if args.home else Settings()
    setup_logging(settings.logs_path)
    commands = {
        "download": cmd_download,
        "prepare": cmd_prepare,
        "train": cmd_train,
        "simulate": cmd_simulate,
        "monitor": cmd_monitor,
        "all": cmd_all,
    }
    if args.command == "validate":
        return cmd_validate(settings, args.path)
    if args.command == "dashboard":
        print(build_dashboard(settings.reports_dir, settings.thresholds))
        return 0
    return commands[args.command](settings)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
