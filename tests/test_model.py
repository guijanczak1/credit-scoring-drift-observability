import numpy as np
import pandas as pd
import pytest

from credit_monitor.config import PREDICTION_COLUMN, SCORE_COLUMN, Settings
from credit_monitor.model import train as training
from credit_monitor.model.metrics import best_threshold, classification_metrics
from credit_monitor.model.predict import load_model


def test_train_save_and_load(clean: pd.DataFrame, settings: Settings) -> None:
    result = training.train(clean, settings)
    assert result.model_name in {"logistic_regression", "hist_gradient_boosting"}
    assert result.metrics["roc_auc"] > 0.65
    assert 0 < result.threshold < 1
    training.save(result, settings)
    model = load_model(settings)
    scored = model.score(clean.head(50))
    assert {SCORE_COLUMN, PREDICTION_COLUMN} <= set(scored.columns)
    assert scored[SCORE_COLUMN].between(0, 1).all()
    assert training.scored_reference_path(settings).exists()
    assert len(training.dataset_hash(clean)) == 16


def test_metrics_with_single_class() -> None:
    y = pd.Series([0, 0, 0])
    m = classification_metrics(y, np.array([0.1, 0.2, 0.9]), 0.5)
    assert np.isnan(m["roc_auc"]) and m["approval_rate"] == pytest.approx(2 / 3)


def test_best_threshold_separates() -> None:
    y = np.array([0] * 90 + [1] * 10)
    scores = np.concatenate([np.linspace(0, 0.4, 90), np.linspace(0.6, 1, 10)])
    t = best_threshold(y, scores)
    assert 0.4 <= t <= 0.6
