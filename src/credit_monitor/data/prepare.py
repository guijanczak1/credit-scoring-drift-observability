"""Curadoria do histórico: contrato em modo ``filter`` e separação Referência × Produção.

Fluxo:
1. Dados brutos recebem CPF sintético (simula o sistema de origem) e passam pela
   camada de privacidade (pseudonimização + minimização).
2. O contrato roda em modo ``filter``: linhas sujas do próprio dataset público
   (renda nula, idade 0, códigos 96/98, duplicatas) vão para a quarentena.
3. As linhas limpas são embaralhadas e divididas em duas partes que nunca se
   misturam: **Referência** (treino + teste do modelo) e **pool de Produção**
   (de onde saem os lotes mensais com drift).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from credit_monitor.config import Settings
from credit_monitor.contracts import Mode, build_schema, validate_batch, write_quarantine
from credit_monitor.contracts import write_report as write_contract_report
from credit_monitor.data.ingest import standardize
from credit_monitor.logging_conf import get_logger
from credit_monitor.privacy import minimize, synthetic_cpfs

log = get_logger("prepare")

REFERENCE_FRACTION = 0.5


@dataclass
class PreparedData:
    """Saída da curadoria."""

    reference: pd.DataFrame
    production_pool: pd.DataFrame
    quarantined_rows: int


def attach_source_ids(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Simula o sistema de origem, que envia o CPF junto com os atributos."""
    out = df.copy()
    out.insert(0, "cpf", synthetic_cpfs(len(out), seed))
    return out


def prepare(raw: pd.DataFrame, settings: Settings) -> PreparedData:
    """Executa a curadoria completa e grava referência e pool de produção."""
    df = attach_source_ids(standardize(raw), settings.seed)
    df, _ = minimize(df, settings.pseudonym_salt)
    result = validate_batch(df, build_schema(labeled=True), "historico_bruto", Mode.FILTER)
    write_quarantine(result, settings.quarantine_dir)
    write_contract_report(result, settings.reports_dir / "data_quality")

    clean = result.valid.sample(frac=1.0, random_state=settings.seed).reset_index(drop=True)
    cut = int(len(clean) * REFERENCE_FRACTION)
    reference, pool = clean.iloc[:cut].copy(), clean.iloc[cut:].copy()

    settings.reference_path.parent.mkdir(parents=True, exist_ok=True)
    reference.to_parquet(settings.reference_path, index=False)
    pool.to_parquet(settings.pool_path, index=False)
    log.info(
        "referencia e pool de producao gravados",
        extra={
            "raw_rows": len(raw),
            "quarantined": result.n_invalid_rows,
            "reference_rows": len(reference),
            "pool_rows": len(pool),
            "reference_default_rate": round(float(reference["default_2y"].mean()), 4),
        },
    )
    return PreparedData(reference, pool, result.n_invalid_rows)
