"""Análise causal da degradação por intervenção contrafactual.

Pergunta: *quanto da mudança nas decisões do modelo é causada por cada variável
que derivou, e quanto sobra que nenhuma variável observada explica?*

Método (intervenção ``do(X_f = distribuição de referência)``):
1. Para cada feature ``f``, troca-se a coluna do lote atual pela distribuição da
   referência via *quantile mapping* (cada cliente mantém sua posição relativa).
2. O modelo repontua o lote contrafactual. A redução no PSI do score e na taxa de
   negação mede o efeito causal do drift daquela feature **sobre o modelo**.
3. Revertendo todas as features juntas, o que ainda resta de queda de AUC e de
   descalibração não vem de P(X): é mudança em P(Y | X) — concept drift, causada
   por fator não observado (ex.: desemprego).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_monitor.config import FEATURES, SCORE_COLUMN, TARGET
from credit_monitor.model.metrics import classification_metrics
from credit_monitor.model.predict import LoadedModel
from credit_monitor.monitoring.stats import psi


def quantile_map(current: pd.Series, reference: pd.Series) -> pd.Series:
    """Leva ``current`` para a distribuição de ``reference`` preservando a ordem."""
    ranks = current.rank(pct=True, method="average").clip(0, 1).to_numpy()
    mapped = np.quantile(reference.to_numpy(dtype=float), ranks)
    return pd.Series(mapped, index=current.index).astype(reference.dtype, errors="ignore")


@dataclass
class CausalReport:
    """Atribuição por feature, efeito conjunto e evidência de concept drift."""

    batch: str
    observed: dict[str, float]
    attribution: pd.DataFrame
    all_reverted: dict[str, float]
    calibration: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch": self.batch,
            "observed": self.observed,
            "attribution": self.attribution.to_dict(orient="records"),
            "all_covariates_reverted": self.all_reverted,
            "calibration_by_score_band": self.calibration.to_dict(orient="records"),
        }


def _evaluate(model: LoadedModel, df: pd.DataFrame, reference: pd.DataFrame) -> dict[str, float]:
    scores = model.pipeline.predict_proba(df[FEATURES])[:, 1]
    metrics = classification_metrics(df[TARGET], scores, model.threshold)
    return {
        "score_psi": psi(reference[SCORE_COLUMN], scores),
        "mean_score": metrics["mean_score"],
        "denial_rate": 1.0 - metrics["approval_rate"],
        "roc_auc": metrics["roc_auc"],
        "recall": metrics["recall"],
    }


def calibration_table(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """Inadimplência observada por faixa de score: referência × atual (mesmo X, outro Y?)."""
    edges = np.unique(np.quantile(reference[SCORE_COLUMN], np.linspace(0, 1, 6)))
    edges[0], edges[-1] = -np.inf, np.inf
    labels = [f"Q{i}" for i in range(1, len(edges))]
    rows = []
    for name, df in (("reference", reference), ("current", current)):
        idx = np.digitize(df[SCORE_COLUMN].to_numpy(), edges[1:-1])
        band = pd.Series([labels[i] for i in idx], index=df.index, name="score_band")
        grouped = df.groupby(band).agg(
            clients=(TARGET, "size"),
            predicted=(SCORE_COLUMN, "mean"),
            observed=(TARGET, "mean"),
        )
        grouped["dataset"] = name
        rows.append(grouped.reset_index(names="score_band"))
    return pd.concat(rows, ignore_index=True)


def analyze(
    model: LoadedModel, reference: pd.DataFrame, current: pd.DataFrame, batch: str
) -> CausalReport:
    """Roda as intervenções contrafactuais sobre um lote pontuado."""
    observed = _evaluate(model, current, reference)
    rows = []
    for feature in FEATURES:
        cf = current.copy()
        cf[feature] = quantile_map(current[feature], reference[feature])
        res = _evaluate(model, cf, reference)
        rows.append(
            {
                "feature": feature,
                "feature_psi": psi(reference[feature], current[feature]),
                "score_psi_if_reverted": res["score_psi"],
                "score_psi_explained": observed["score_psi"] - res["score_psi"],
                "denial_rate_if_reverted": res["denial_rate"],
                "denial_rate_effect": observed["denial_rate"] - res["denial_rate"],
                "mean_score_effect": observed["mean_score"] - res["mean_score"],
            }
        )
    attribution = (
        pd.DataFrame(rows)
        .sort_values("score_psi_explained", ascending=False)
        .reset_index(drop=True)
    )
    all_cf = current.copy()
    for feature in FEATURES:
        all_cf[feature] = quantile_map(current[feature], reference[feature])
    return CausalReport(
        batch=batch,
        observed=observed,
        attribution=attribution,
        all_reverted=_evaluate(model, all_cf, reference),
        calibration=calibration_table(reference, current),
    )


def write(report: CausalReport, reference_metrics: dict[str, float], out_dir: Path) -> Path:
    """Salva JSON e um resumo em Markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict() | {"reference_metrics": reference_metrics}
    (out_dir / "causal_analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    top = report.attribution.head(5)
    lines = [
        f"# Análise causal — lote `{report.batch}`",
        "",
        "| Feature | PSI da feature | PSI do score explicado | Efeito na taxa de negação (p.p.) |",
        "|---|---:|---:|---:|",
        *(
            f"| {r['feature']} | {r['feature_psi']:.3f} | {r['score_psi_explained']:+.3f} | "
            f"{100 * r['denial_rate_effect']:+.2f} |"
            for r in top.to_dict(orient="records")
        ),
        "",
        "| Cenário | ROC-AUC | Recall | Taxa de negação | PSI do score |",
        "|---|---:|---:|---:|---:|",
        f"| Referência (teste) | {reference_metrics['roc_auc']:.3f} | "
        f"{reference_metrics['recall']:.3f} | "
        f"{1 - reference_metrics['approval_rate']:.3f} | 0.000 |",
        f"| Lote observado | {report.observed['roc_auc']:.3f} | {report.observed['recall']:.3f} | "
        f"{report.observed['denial_rate']:.3f} | {report.observed['score_psi']:.3f} |",
        f"| Lote com todas as features revertidas | {report.all_reverted['roc_auc']:.3f} | "
        f"{report.all_reverted['recall']:.3f} | {report.all_reverted['denial_rate']:.3f} | "
        f"{report.all_reverted['score_psi']:.3f} |",
        "",
    ]
    path = out_dir / "causal_analysis.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
