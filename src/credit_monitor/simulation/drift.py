"""Gera lotes mensais de produção com degradação progressiva.

Cenário econômico (intensidade ``t`` cresce de 0 no mês 1 até 1 no último mês):

Data drift (mudança em P(X)):
- ``monthly_income``: inflação acumulada eleva a renda **nominal** em até +40%.
- ``debt_ratio``: crédito mais caro aumenta o comprometimento de renda em até +60%.
- ``revolving_utilization``: uso do rotativo sobe até +50%.
- ``age``: novo perfil de cliente (aquisição digital) — a carteira fica mais jovem
  (as idades se aproximam de 18 anos em até 25%; média cai de ~52 para ~44).

Concept drift (mudança em P(Y | X)):
- Choque de desemprego, variável **não observada** pelo modelo: até 4% dos bons
  pagadores passam a inadimplir sem sinal nas features.
- Estresse financeiro: clientes com alto rotativo + endividamento inadimplem mais
  do que o histórico ensinou (até +4 p.p. no topo do estresse).

O mês 1 não tem drift — serve de controle (o monitor não pode alertar à toa).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from credit_monitor.config import FEATURES, ID_COLUMN, TARGET, Settings
from credit_monitor.contracts.schema import (
    AGE_MIN,
    DEBT_RATIO_MAX,
    INCOME_MAX,
    UTILIZATION_MAX,
)
from credit_monitor.logging_conf import get_logger
from credit_monitor.privacy import synthetic_cpfs

log = get_logger("simulation")


@dataclass(frozen=True)
class DriftScenario:
    """Intensidades máximas (atingidas no último mês)."""

    income_inflation: float = 0.40
    debt_ratio_increase: float = 0.60
    utilization_increase: float = 0.50
    age_compression: float = 0.25
    unemployment_shock: float = 0.04
    stress_shock: float = 0.04


def intensity(month: int, n_months: int) -> float:
    """0 no primeiro mês, 1 no último, linear entre eles."""
    if n_months <= 1:
        return 1.0
    return (month - 1) / (n_months - 1)


def apply_drift(
    batch: pd.DataFrame, t: float, scenario: DriftScenario, rng: np.random.Generator
) -> pd.DataFrame:
    """Aplica data drift e concept drift com intensidade ``t`` ∈ [0, 1]."""
    out = batch.copy()
    if t <= 0:
        return out
    out["monthly_income"] = (
        (out["monthly_income"] * (1 + scenario.income_inflation * t))
        .clip(upper=INCOME_MAX)
        .round(0)
    )
    out["debt_ratio"] = (out["debt_ratio"] * (1 + scenario.debt_ratio_increase * t)).clip(
        upper=DEBT_RATIO_MAX
    )
    out["revolving_utilization"] = (
        out["revolving_utilization"] * (1 + scenario.utilization_increase * t)
    ).clip(upper=UTILIZATION_MAX)
    young = AGE_MIN + (out["age"] - AGE_MIN) * (1 - scenario.age_compression * t)
    out["age"] = young.round().astype(int)

    stress = (out["revolving_utilization"].rank(pct=True) + out["debt_ratio"].rank(pct=True)) / 2
    p_flip = t * (scenario.unemployment_shock + scenario.stress_shock * stress.to_numpy())
    good = out[TARGET].to_numpy() == 0
    flips = good & (rng.random(len(out)) < p_flip)
    out.loc[flips, TARGET] = 1
    return out


def generate_batches(
    pool: pd.DataFrame, settings: Settings, scenario: DriftScenario | None = None
) -> list[pd.DataFrame]:
    """Sorteia lotes disjuntos do pool e aplica o cenário mês a mês.

    Cada lote sai como o sistema de origem enviaria: com CPF (sintético) e sem o
    token, que só é criado na camada de privacidade da ingestão.
    """
    scenario = scenario or DriftScenario()
    rng = np.random.default_rng(settings.seed)
    available = pool.drop(columns=[ID_COLUMN], errors="ignore").reset_index(drop=True)
    size = min(settings.batch_size, len(available) // settings.n_months)
    batches: list[pd.DataFrame] = []
    for month in range(1, settings.n_months + 1):
        t = intensity(month, settings.n_months)
        idx = rng.choice(len(available), size=size, replace=False)
        batch = available.iloc[idx].reset_index(drop=True)
        available = available.drop(available.index[idx]).reset_index(drop=True)
        batch = apply_drift(batch, t, scenario, rng)
        batch.insert(0, "cpf", synthetic_cpfs(len(batch), settings.seed + month))
        batches.append(batch[["cpf", *FEATURES, TARGET]])
        log.info(
            "lote de producao gerado",
            extra={
                "month": month,
                "intensity": round(t, 2),
                "rows": len(batch),
                "default_rate": round(float(batch[TARGET].mean()), 4),
                "mean_income": round(float(batch["monthly_income"].mean()), 1),
                "mean_age": round(float(batch["age"].mean()), 1),
            },
        )
    return batches


def make_corrupted_batch(clean: pd.DataFrame, seed: int, n_rows: int = 300) -> pd.DataFrame:
    """Lote com erros típicos de integração, para demonstrar o contrato bloqueando.

    Defeitos injetados: renda nula, renda negativa, idade de menor e absurda, texto
    em campo numérico, código de erro 98 em atrasos e linhas duplicadas.
    """
    rng = np.random.default_rng(seed)
    base = clean.drop(columns=[ID_COLUMN], errors="ignore").sample(n_rows, random_state=seed)
    df = base[[*FEATURES, TARGET]].reset_index(drop=True).astype(object)
    picks = iter(rng.permutation(n_rows))

    def take(k: int) -> list[int]:
        return [next(picks) for _ in range(k)]

    df.loc[take(12), "monthly_income"] = np.nan
    df.loc[take(4), "monthly_income"] = -2500.0
    df.loc[take(5), "age"] = 16
    df.loc[take(2), "age"] = 150
    df.loc[take(3), "age"] = "nao_informado"
    df.loc[take(4), "late_90"] = 98
    df.loc[take(3), "dependents"] = np.nan
    dupes = df.iloc[take(6)]
    df = pd.concat([df, dupes], ignore_index=True)
    df.insert(0, "cpf", synthetic_cpfs(len(df), seed))
    return df
