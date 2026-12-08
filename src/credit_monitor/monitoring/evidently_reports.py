"""Relatórios Evidently AI: data drift (PSI) e desempenho de classificação."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset, DataDriftPreset

from credit_monitor.config import FEATURES, PREDICTION_COLUMN, SCORE_COLUMN, TARGET, Thresholds


@dataclass
class EvidentlyResult:
    """Resumo extraído do snapshot do Evidently."""

    html_path: Path
    drift_share: float
    drifted_columns: int
    column_scores: dict[str, float] = field(default_factory=dict)
    failed_tests: list[str] = field(default_factory=list)
    classification: dict[str, float] = field(default_factory=dict)


def _definition(labeled: bool) -> DataDefinition:
    classification = (
        [
            BinaryClassification(
                target=TARGET, prediction_probas=SCORE_COLUMN, prediction_labels=PREDICTION_COLUMN
            )
        ]
        if labeled
        else None
    )
    return DataDefinition(
        numerical_columns=[*FEATURES, SCORE_COLUMN],
        categorical_columns=[TARGET, PREDICTION_COLUMN] if labeled else [PREDICTION_COLUMN],
        classification=classification,
    )


def build_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    html_path: Path,
    thresholds: Thresholds,
    labeled: bool = True,
) -> EvidentlyResult:
    """Gera o HTML (drift de features + drift do score + classificação) e extrai os números."""
    columns = [
        *FEATURES,
        SCORE_COLUMN,
        *([TARGET, PREDICTION_COLUMN] if labeled else [PREDICTION_COLUMN]),
    ]
    definition = _definition(labeled)
    metrics: list[Any] = [
        DataDriftPreset(
            columns=[*FEATURES, SCORE_COLUMN],
            method="psi",
            threshold=thresholds.psi_warning,
            drift_share=thresholds.drift_share_alert,
        )
    ]
    if labeled:
        metrics.append(ClassificationPreset())
    report = Report(metrics, include_tests=True)
    snapshot = report.run(
        Dataset.from_pandas(current[columns], data_definition=definition),
        Dataset.from_pandas(reference[columns], data_definition=definition),
    )
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))
    return parse_snapshot(snapshot.dict(), html_path)


def parse_snapshot(payload: dict[str, Any], html_path: Path) -> EvidentlyResult:
    """Extrai share de drift, PSI por coluna, testes reprovados e métricas de classificação."""
    result = EvidentlyResult(html_path=html_path, drift_share=0.0, drifted_columns=0)
    for metric in payload.get("metrics", []):
        name: str = metric.get("metric_name", "")
        config: dict[str, Any] = metric.get("config", {})
        value = metric.get("value")
        if name.startswith("DriftedColumnsCount") and isinstance(value, dict):
            result.drift_share = float(value.get("share", 0.0))
            result.drifted_columns = int(value.get("count", 0))
        elif name.startswith("ValueDrift") and isinstance(value, int | float):
            result.column_scores[str(config.get("column"))] = float(value)
        elif isinstance(value, int | float) and "classification_name" in name:
            result.classification[name.split("(")[0]] = float(value)
    result.failed_tests = [
        str(t.get("name")) for t in payload.get("tests", []) if t.get("status") == "FAIL"
    ]
    return result
