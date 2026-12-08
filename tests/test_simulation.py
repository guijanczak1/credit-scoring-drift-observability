import numpy as np
import pandas as pd

from credit_monitor.config import TARGET, Settings
from credit_monitor.contracts import Mode, build_schema, validate_batch
from credit_monitor.privacy import minimize
from credit_monitor.simulation.drift import (
    DriftScenario,
    apply_drift,
    generate_batches,
    intensity,
    make_corrupted_batch,
)


def test_intensity_schedule() -> None:
    assert intensity(1, 6) == 0.0
    assert intensity(6, 6) == 1.0
    assert intensity(1, 1) == 1.0


def test_no_drift_in_first_month(clean: pd.DataFrame) -> None:
    out = apply_drift(clean, 0.0, DriftScenario(), np.random.default_rng(0))
    pd.testing.assert_frame_equal(out, clean)


def test_full_drift_moves_distributions(clean: pd.DataFrame) -> None:
    out = apply_drift(clean, 1.0, DriftScenario(), np.random.default_rng(0))
    assert out["monthly_income"].mean() > clean["monthly_income"].mean() * 1.3
    assert out["debt_ratio"].mean() > clean["debt_ratio"].mean() * 1.4
    assert out["age"].mean() < clean["age"].mean() - 5
    assert out[TARGET].mean() > clean[TARGET].mean()
    assert (out[TARGET] >= clean[TARGET]).all()  # só bons pagadores viram maus


def test_generate_batches_are_disjoint(clean: pd.DataFrame, settings: Settings) -> None:
    batches = generate_batches(clean, settings)
    assert len(batches) == settings.n_months
    assert all(len(b) == settings.batch_size for b in batches)
    assert all(b.columns[0] == "cpf" for b in batches)
    assert batches[-1]["monthly_income"].mean() > batches[0]["monthly_income"].mean()


def test_corrupted_batch_is_blocked(clean: pd.DataFrame) -> None:
    corrupted = make_corrupted_batch(clean, seed=1, n_rows=200)
    assert len(corrupted) == 206
    df, _ = minimize(corrupted, "s")
    result = validate_batch(df, build_schema(), "corrompido", Mode.BLOCK)
    assert not result.passed
    checks = " ".join(result.failure_cases["check"].astype(str))
    for expected in ("not_nullable", "in_range(18, 100)", "in_range(0, 20)", "uniqueness"):
        assert expected in checks
