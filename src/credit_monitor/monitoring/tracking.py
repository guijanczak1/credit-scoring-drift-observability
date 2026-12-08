"""Integração com o MLflow: experimento de treino, registry e execuções do monitor."""

from __future__ import annotations

import os
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from credit_monitor.config import FEATURES, Settings
from credit_monitor.model.train import TrainResult

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

TRAINING_EXPERIMENT = "credit-scoring-training"
MONITORING_EXPERIMENT = "credit-scoring-monitoring"
REGISTERED_MODEL = "credit-scoring"
# Tipos que o skops (formato seguro do MLflow) exige declarar; o artefato é gerado
# por este próprio projeto, então a origem é confiável.
SKOPS_TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]
CHAMPION_ALIAS = "champion"


def configure(settings: Settings, experiment: str) -> str:
    """Aponta para o backend (SQLite local por padrão) e garante o experimento."""
    mlflow.set_tracking_uri(settings.mlflow_uri)
    # Métricas de sistema (CPU, memória, disco, rede) a cada 1 s nas execuções que pedem.
    mlflow.set_system_metrics_sampling_interval(1)
    mlflow.set_system_metrics_samples_before_logging(1)
    existing = mlflow.get_experiment_by_name(experiment)
    if existing is None:
        exp_id = mlflow.create_experiment(experiment, artifact_location=settings.mlflow_artifacts)
    else:
        exp_id = existing.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return str(exp_id)


def log_training(result: TrainResult, settings: Settings) -> dict[str, Any]:
    """Registra parâmetros, métricas, artefatos e a versão do modelo (alias ``champion``)."""
    configure(settings, TRAINING_EXPERIMENT)
    with mlflow.start_run(run_name=f"train-{result.model_name}") as run:
        mlflow.set_tags({"stage": "training", "reference_data_hash": result.data_hash})
        mlflow.log_params(result.params)
        mlflow.log_metrics({f"test_{k}": v for k, v in result.metrics.items()})
        for name, metrics in result.candidates.items():
            mlflow.log_metrics({f"candidate_{name}_roc_auc": metrics["roc_auc"]})
        mlflow.log_artifact(str(settings.model_meta_path))
        info = mlflow.sklearn.log_model(
            result.model,
            name="model",
            registered_model_name=REGISTERED_MODEL,
            input_example=result.reference_scored[FEATURES].head(5),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        version = info.registered_model_version
        if version is not None:
            MlflowClient().set_registered_model_alias(
                REGISTERED_MODEL, CHAMPION_ALIAS, str(version)
            )
        return {"run_id": run.info.run_id, "model_version": version}


def safe_metric_name(name: str) -> str:
    """MLflow aceita só alguns caracteres em nomes de métrica."""
    return "".join(ch if ch.isalnum() or ch in "_-./ " else "_" for ch in name)
