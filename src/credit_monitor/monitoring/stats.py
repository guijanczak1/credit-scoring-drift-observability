"""Testes estatísticos de mudança de distribuição: PSI e Kolmogorov-Smirnov.

PSI (Population Stability Index), padrão do mercado de crédito:
    PSI = Σ (atual_i − ref_i) · ln(atual_i / ref_i), em faixas definidas pelos
    quantis da referência.
    < 0,10 estável · 0,10–0,25 atenção · ≥ 0,25 mudança relevante.

KS (duas amostras) mede a maior distância entre as distribuições acumuladas. Com
milhares de linhas o p-valor acusa diferenças mínimas, então o KS entra como
evidência complementar e a decisão de drift usa o PSI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from credit_monitor.config import Thresholds

EPS = 1e-4
N_BINS = 10
DISCRETE_MAX_UNIQUE = 15


def _edges(reference: np.ndarray, n_bins: int) -> np.ndarray:
    uniques = np.unique(reference)
    if len(uniques) <= DISCRETE_MAX_UNIQUE:
        mids = (uniques[:-1] + uniques[1:]) / 2
        return np.concatenate([[-np.inf], mids, [np.inf]])
    qs = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.concatenate([[-np.inf], qs, [np.inf]])


def psi(
    reference: pd.Series | np.ndarray, current: pd.Series | np.ndarray, n_bins: int = N_BINS
) -> float:
    """PSI com faixas pelos quantis da referência (variáveis discretas: um valor por faixa)."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = _edges(ref, n_bins)
    ref_pct = np.histogram(ref, edges)[0] / len(ref)
    cur_pct = np.histogram(cur, edges)[0] / len(cur)
    ref_pct = np.clip(ref_pct, EPS, None)
    cur_pct = np.clip(cur_pct, EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_level(value: float, thresholds: Thresholds) -> str:
    """Classifica o PSI em estável, atenção ou crítico."""
    if value >= thresholds.psi_critical:
        return "critical"
    if value >= thresholds.psi_warning:
        return "warning"
    return "stable"


def drift_table(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], thresholds: Thresholds
) -> pd.DataFrame:
    """PSI + KS por coluna, com a classificação de drift."""
    rows = []
    for col in columns:
        value = psi(reference[col], current[col])
        ks = ks_2samp(reference[col].astype(float), current[col].astype(float))
        level = psi_level(value, thresholds)
        rows.append(
            {
                "feature": col,
                "psi": round(value, 4),
                "ks_statistic": round(float(ks.statistic), 4),
                "ks_pvalue": float(ks.pvalue),
                "level": level,
                "drift": level != "stable",
                "ref_mean": float(reference[col].mean()),
                "cur_mean": float(current[col].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
