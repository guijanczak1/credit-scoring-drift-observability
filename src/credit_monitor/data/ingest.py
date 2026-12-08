"""Download reprodutível do dataset público e padronização das colunas."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

from credit_monitor.config import OPENML_DATASET_ID, RAW_TO_CANONICAL, TARGET
from credit_monitor.logging_conf import get_logger

log = get_logger("ingest")

RAW_FILE = "give_me_some_credit.parquet"


def download_raw(raw_dir: Path, dataset_id: int = OPENML_DATASET_ID) -> Path:
    """Baixa o Give Me Some Credit do OpenML (sem credencial) e salva em parquet."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / RAW_FILE
    if path.exists():
        log.info("dataset bruto ja presente", extra={"path": str(path)})
        return path
    bunch = fetch_openml(
        data_id=dataset_id, as_frame=True, parser="auto", data_home=str(raw_dir / "openml_cache")
    )
    frame: pd.DataFrame = bunch.frame
    frame.to_parquet(path, index=False)
    log.info("dataset bruto baixado", extra={"rows": len(frame), "path": str(path)})
    return path


def standardize(raw: pd.DataFrame) -> pd.DataFrame:
    """Renomeia para snake_case e converte o alvo Yes/No em 1/0."""
    missing = set(RAW_TO_CANONICAL) - set(raw.columns)
    if missing:
        raise ValueError(f"colunas esperadas ausentes no dataset bruto: {sorted(missing)}")
    df = raw.rename(columns=RAW_TO_CANONICAL)[list(RAW_TO_CANONICAL.values())].copy()
    target = df[TARGET].astype(str).str.strip().str.lower()
    df[TARGET] = target.map({"yes": 1, "no": 0, "1": 1, "0": 0})
    return df
