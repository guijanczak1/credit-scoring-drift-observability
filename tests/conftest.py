"""Fixtures com dados sintéticos — nenhum teste acessa a rede."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_monitor.config import FEATURES, RAW_TO_CANONICAL, TARGET, Settings
from credit_monitor.privacy import minimize, synthetic_cpfs

SALT = "test-salt"


def make_clean(n: int, seed: int = 0) -> pd.DataFrame:
    """Dataset canônico, dentro do contrato, com alvo ligado às features."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "revolving_utilization": rng.beta(1.2, 3.0, n),
            "age": rng.integers(21, 85, n),
            "late_30_59": rng.poisson(0.3, n).clip(0, 20),
            "debt_ratio": rng.gamma(2.0, 0.2, n).clip(0, 50),
            "monthly_income": rng.lognormal(8.5, 0.5, n).clip(500, 200_000).round(0),
            "open_credit_lines": rng.integers(0, 25, n),
            "late_90": rng.poisson(0.1, n).clip(0, 20),
            "real_estate_loans": rng.integers(0, 4, n),
            "late_60_89": rng.poisson(0.1, n).clip(0, 20),
            "dependents": rng.integers(0, 4, n),
        }
    )
    logit = (
        -3.2
        + 3.0 * df["revolving_utilization"]
        + 0.9 * df["late_90"]
        + 0.6 * df["late_30_59"]
        - 0.02 * (df["age"] - 50)
    )
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df[[*FEATURES, TARGET]]


def make_raw(n: int, seed: int = 0) -> pd.DataFrame:
    """Formato do OpenML: nomes originais, alvo Yes/No e algumas linhas sujas."""
    df = make_clean(n, seed)
    inverse = {v: k for k, v in RAW_TO_CANONICAL.items()}
    raw = df.rename(columns=inverse)
    raw["FinancialDistressNextTwoYears"] = np.where(df[TARGET] == 1, "Yes", "No")
    raw["MonthlyIncome"] = raw["MonthlyIncome"].astype(float)
    raw.loc[:9, "MonthlyIncome"] = np.nan
    raw.loc[10:14, "age"] = 0
    raw.loc[15:19, "NumberOfTimes90DaysLate"] = 98
    return raw


@pytest.fixture
def clean() -> pd.DataFrame:
    return make_clean(3000)


@pytest.fixture
def labeled_batch(clean: pd.DataFrame) -> pd.DataFrame:
    """Lote já minimizado (com client_id), pronto para o contrato."""
    df = clean.head(500).copy()
    df.insert(0, "cpf", synthetic_cpfs(len(df), 1))
    out, _ = minimize(df, SALT)
    return out


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("PSEUDONYM_SALT", SALT)
    return Settings(base_dir=tmp_path, n_months=3, batch_size=400)
