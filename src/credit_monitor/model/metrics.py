"""Métricas de classificação usadas no treino e no monitoramento."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Limiar que maximiza o F1 da classe inadimplente (decisão de negar crédito)."""
    candidates = np.quantile(scores, np.linspace(0.50, 0.99, 99))
    f1s = [f1_score(y_true, (scores >= t).astype(int), zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(f1s))])


def classification_metrics(
    y_true: pd.Series, scores: np.ndarray, threshold: float
) -> dict[str, float]:
    """AUC, PR-AUC, KS, precisão, recall, F1, taxa de aprovação e de inadimplência."""
    y = np.asarray(y_true).astype(int)
    pred = (scores >= threshold).astype(int)
    has_both = len(np.unique(y)) == 2
    ks = ks_2samp(scores[y == 1], scores[y == 0]).statistic if has_both else float("nan")
    return {
        "roc_auc": float(roc_auc_score(y, scores)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y, scores)) if has_both else float("nan"),
        "ks": float(ks),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "approval_rate": float(1.0 - pred.mean()),
        "default_rate": float(y.mean()),
        "mean_score": float(np.mean(scores)),
    }
