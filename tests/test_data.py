from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from credit_monitor.config import TARGET, Settings
from credit_monitor.data import ingest
from credit_monitor.data.prepare import prepare
from tests.conftest import make_raw


def test_standardize_maps_columns_and_target() -> None:
    df = ingest.standardize(make_raw(50))
    assert TARGET in df.columns and "monthly_income" in df.columns
    assert set(df[TARGET].unique()) <= {0, 1}


def test_standardize_rejects_missing_columns() -> None:
    with pytest.raises(ValueError, match="ausentes"):
        ingest.standardize(pd.DataFrame({"age": [1]}))


def test_download_raw_uses_openml_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def fake_fetch(**kwargs: object) -> SimpleNamespace:
        calls.append(1)
        return SimpleNamespace(frame=make_raw(20))

    monkeypatch.setattr(ingest, "fetch_openml", fake_fetch)
    path = ingest.download_raw(tmp_path)
    assert path.exists()
    ingest.download_raw(tmp_path)
    assert len(calls) == 1


def test_prepare_splits_reference_and_pool(settings: Settings) -> None:
    prepared = prepare(make_raw(2000), settings)
    assert prepared.quarantined_rows >= 15  # renda nula, idade 0, código 98
    ids_ref = set(prepared.reference["client_id"])
    ids_pool = set(prepared.production_pool["client_id"])
    assert not ids_ref & ids_pool
    assert settings.reference_path.exists() and settings.pool_path.exists()
    assert "cpf" not in prepared.reference.columns
    assert (settings.reports_dir / "data_quality" / "contract_historico_bruto.html").exists()
