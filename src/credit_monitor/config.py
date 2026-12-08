"""Configuração central: caminhos, colunas, sementes e limiares de alerta.

Todos os caminhos derivam de ``Settings.base_dir``; os testes passam um diretório
temporário e o projeto inteiro roda isolado.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

SEED = 42

OPENML_DATASET_ID = 46929  # "GiveMeSomeCredit" (Kaggle 2011), 150.000 linhas

TARGET = "default_2y"
ID_COLUMN = "client_id"

RAW_TO_CANONICAL: dict[str, str] = {
    "FinancialDistressNextTwoYears": TARGET,
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfDependents": "dependents",
}

FEATURES: list[str] = [
    "revolving_utilization",
    "age",
    "late_30_59",
    "debt_ratio",
    "monthly_income",
    "open_credit_lines",
    "late_90",
    "real_estate_loans",
    "late_60_89",
    "dependents",
]

SCORE_COLUMN = "score"
PREDICTION_COLUMN = "prediction"

# Identificadores diretos que nunca podem passar da camada de ingestão (LGPD art. 6º, III).
DIRECT_IDENTIFIERS: tuple[str, ...] = ("cpf", "nome", "email", "telefone", "endereco")


@dataclass(frozen=True)
class Thresholds:
    """Limiares de detecção e de alerta (documentados no README, seção Etapa 3)."""

    psi_warning: float = 0.10
    psi_critical: float = 0.25
    ks_pvalue: float = 0.05
    drift_share_alert: float = 0.30
    score_psi_alert: float = 0.10
    auc_drop_alert: float = 0.03
    recall_drop_alert: float = 0.10
    min_reference_auc: float = 0.80
    peak_memory_mb_alert: float = 2048.0
    system_memory_pct_alert: float = 90.0


@dataclass(frozen=True)
class Settings:
    """Caminhos do projeto e parâmetros de execução."""

    base_dir: Path = field(default_factory=lambda: Path(os.getenv("CREDIT_MONITOR_HOME", ".")))
    seed: int = SEED
    n_months: int = 6
    batch_size: int = 8000
    thresholds: Thresholds = field(default_factory=Thresholds)

    @property
    def data_dir(self) -> Path:
        return self.base_dir / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def reference_path(self) -> Path:
        return self.data_dir / "reference" / "reference.parquet"

    @property
    def pool_path(self) -> Path:
        return self.data_dir / "reference" / "production_pool.parquet"

    @property
    def production_dir(self) -> Path:
        return self.data_dir / "production"

    @property
    def quarantine_dir(self) -> Path:
        return self.data_dir / "quarantine"

    @property
    def samples_dir(self) -> Path:
        return self.data_dir / "samples"

    @property
    def models_dir(self) -> Path:
        return self.base_dir / "models"

    @property
    def model_path(self) -> Path:
        return self.models_dir / "credit_model.joblib"

    @property
    def model_meta_path(self) -> Path:
        return self.models_dir / "model_metadata.json"

    @property
    def reports_dir(self) -> Path:
        return self.base_dir / "reports"

    @property
    def logs_path(self) -> Path:
        return self.reports_dir / "logs" / "pipeline.jsonl"

    @property
    def mlflow_uri(self) -> str:
        default = f"sqlite:///{(self.base_dir / 'mlflow.db').resolve().as_posix()}"
        return os.getenv("MLFLOW_TRACKING_URI", default)

    @property
    def mlflow_artifacts(self) -> str:
        return (self.base_dir / "mlartifacts").resolve().as_uri()

    @property
    def pseudonym_salt(self) -> str:
        """Segredo da pseudonimização. Em produção vem de um cofre; aqui, do ambiente."""
        return os.getenv("PSEUDONYM_SALT", "dev-only-salt-troque-em-producao")
