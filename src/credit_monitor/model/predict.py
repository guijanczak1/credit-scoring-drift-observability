"""Carregamento do artefato e pontuação de lotes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from credit_monitor.config import FEATURES, PREDICTION_COLUMN, SCORE_COLUMN, Settings


@dataclass
class LoadedModel:
    """Pipeline treinado + limiar de decisão + métricas de referência."""

    pipeline: Pipeline
    threshold: float
    metadata: dict[str, Any]

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Acrescenta probabilidade de inadimplência e decisão (1 = negar crédito)."""
        out = df.copy()
        out[SCORE_COLUMN] = self.pipeline.predict_proba(out[FEATURES])[:, 1]
        out[PREDICTION_COLUMN] = (out[SCORE_COLUMN] >= self.threshold).astype(int)
        return out


def load_model(settings: Settings) -> LoadedModel:
    """Carrega o modelo salvo pelo treino."""
    meta = json.loads(settings.model_meta_path.read_text(encoding="utf-8"))
    pipeline = joblib.load(settings.model_path)
    return LoadedModel(pipeline=pipeline, threshold=float(meta["threshold"]), metadata=meta)
