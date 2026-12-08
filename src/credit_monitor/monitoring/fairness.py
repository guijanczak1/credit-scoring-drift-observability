"""Auditoria de viés por faixa etária (idade é atributo protegido contra discriminação)."""

from __future__ import annotations

import pandas as pd

from credit_monitor.config import PREDICTION_COLUMN, TARGET

AGE_BANDS = [17, 29, 44, 59, 120]
AGE_LABELS = ["18-29", "30-44", "45-59", "60+"]


def by_age(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Aprovação, inadimplência, TPR e FPR por faixa; razão de impacto desigual."""
    band = pd.cut(df["age"], AGE_BANDS, labels=AGE_LABELS)
    rows = []
    for label in AGE_LABELS:
        g = df[band == label]
        if g.empty:
            continue
        bad, good = g[g[TARGET] == 1], g[g[TARGET] == 0]
        rows.append(
            {
                "dataset": dataset,
                "age_band": label,
                "clients": len(g),
                "approval_rate": float(1 - g[PREDICTION_COLUMN].mean()),
                "default_rate": float(g[TARGET].mean()),
                "tpr_denied_defaulters": float(bad[PREDICTION_COLUMN].mean()) if len(bad) else 0.0,
                "fpr_denied_good_payers": (
                    float(good[PREDICTION_COLUMN].mean()) if len(good) else 0.0
                ),
            }
        )
    out = pd.DataFrame(rows)
    out["disparate_impact"] = out["approval_rate"] / out["approval_rate"].max()
    return out


def fairness_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """Compara a referência com o lote atual."""
    return pd.concat(
        [by_age(reference, "reference"), by_age(current, "current")], ignore_index=True
    )
