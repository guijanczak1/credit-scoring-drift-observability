"""Treino do modelo baseline no Dataset de Referência.

Compara uma regressão logística (interpretável) com um gradient boosting do
scikit-learn e promove o de maior ROC-AUC no teste. O artefato salvo é um
``Pipeline`` completo, com o limiar de decisão nos metadados.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from credit_monitor.config import FEATURES, PREDICTION_COLUMN, SCORE_COLUMN, TARGET, Settings
from credit_monitor.logging_conf import get_logger
from credit_monitor.model.metrics import best_threshold, classification_metrics

log = get_logger("train")

TEST_SIZE = 0.2


@dataclass
class TrainResult:
    """Modelo campeão, métricas e o holdout pontuado (referência do monitoramento)."""

    model: Pipeline
    model_name: str
    threshold: float
    metrics: dict[str, float]
    candidates: dict[str, dict[str, float]]
    params: dict[str, Any]
    reference_scored: pd.DataFrame
    data_hash: str


def candidate_models(seed: int) -> dict[str, Pipeline]:
    """Modelos candidatos. O log1p estabiliza renda e razões de cauda longa na logística."""
    return {
        "logistic_regression": Pipeline(
            [
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_iter=300,
                        max_leaf_nodes=31,
                        l2_regularization=1.0,
                        early_stopping=True,
                        random_state=seed,
                    ),
                )
            ]
        ),
    }


def dataset_hash(df: pd.DataFrame) -> str:
    """Hash do conteúdo do dataset de referência (rastreabilidade do treino)."""
    digest = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return digest.hexdigest()[:16]


def train(reference: pd.DataFrame, settings: Settings) -> TrainResult:
    """Treina os candidatos, escolhe o campeão e devolve o holdout pontuado."""
    train_df, test_df = train_test_split(
        reference, test_size=TEST_SIZE, stratify=reference[TARGET], random_state=settings.seed
    )
    x_train, y_train = train_df[FEATURES], train_df[TARGET]
    x_test, y_test = test_df[FEATURES], test_df[TARGET]

    candidates: dict[str, dict[str, float]] = {}
    fitted: dict[str, tuple[Pipeline, float]] = {}
    for name, pipe in candidate_models(settings.seed).items():
        pipe.fit(x_train, y_train)
        train_scores = pipe.predict_proba(x_train)[:, 1]
        threshold = best_threshold(y_train.to_numpy(), train_scores)
        test_scores = pipe.predict_proba(x_test)[:, 1]
        candidates[name] = classification_metrics(y_test, test_scores, threshold)
        fitted[name] = (pipe, threshold)
        log.info("candidato avaliado", extra={"model": name, **candidates[name]})

    champion = max(candidates, key=lambda n: candidates[n]["roc_auc"])
    model, threshold = fitted[champion]
    scored = test_df.copy()
    scored[SCORE_COLUMN] = model.predict_proba(x_test)[:, 1]
    scored[PREDICTION_COLUMN] = (scored[SCORE_COLUMN] >= threshold).astype(int)
    params = {
        "champion": champion,
        "threshold": round(threshold, 6),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "features": ",".join(FEATURES),
        "seed": settings.seed,
        "sklearn_version": sklearn.__version__,
        **{
            f"clf__{k}": v
            for k, v in model.named_steps["clf"].get_params().items()
            if isinstance(v, int | float | str | bool) and v is not None
        },
    }
    return TrainResult(
        model=model,
        model_name=champion,
        threshold=threshold,
        metrics=candidates[champion],
        candidates=candidates,
        params=params,
        reference_scored=scored,
        data_hash=dataset_hash(reference),
    )


def save(result: TrainResult, settings: Settings) -> None:
    """Grava o pipeline, os metadados e o holdout pontuado."""
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.model, settings.model_path)
    meta = {
        "model_name": result.model_name,
        "threshold": result.threshold,
        "features": FEATURES,
        "target": TARGET,
        "reference_metrics": result.metrics,
        "candidates": result.candidates,
        "reference_data_hash": result.data_hash,
        "sklearn_version": sklearn.__version__,
    }
    settings.model_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    path = scored_reference_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.reference_scored.to_parquet(path, index=False)


def scored_reference_path(settings: Settings) -> Path:
    """Holdout da referência com score e predição (base de comparação do drift)."""
    return settings.reference_path.parent / "reference_scored.parquet"
