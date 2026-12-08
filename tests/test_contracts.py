from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_monitor.contracts import (
    ContractViolation,
    Mode,
    build_schema,
    enforce,
    validate_batch,
    write_quarantine,
    write_report,
)


def _failed_checks(df: pd.DataFrame) -> set[str]:
    result = validate_batch(df, build_schema(), "t", Mode.BLOCK)
    assert not result.passed
    return set(result.failure_cases["check"].astype(str))


def test_clean_batch_passes(labeled_batch: pd.DataFrame) -> None:
    result = validate_batch(labeled_batch, build_schema(), "ok", Mode.BLOCK)
    assert result.passed
    assert enforce(result).shape[0] == len(labeled_batch)


@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [
        ("monthly_income", np.nan, "not_nullable"),
        ("monthly_income", -10.0, "in_range(100.0, 250000.0)"),
        ("age", 15, "in_range(18, 100)"),
        ("age", 140, "in_range(18, 100)"),
        ("late_90", 98, "in_range(0, 20)"),
        ("client_id", "529.982.247-25", "str_matches"),
    ],
)
def test_rule_violations(
    labeled_batch: pd.DataFrame, column: str, value: float | str, expected: str
) -> None:
    df = labeled_batch.astype({column: object})
    df.loc[0, column] = value
    assert any(expected in c for c in _failed_checks(df))


def test_duplicates_and_extra_column(labeled_batch: pd.DataFrame) -> None:
    dup = labeled_batch.iloc[[0]].copy()
    dup["client_id"] = "f" * 16
    df = pd.concat([labeled_batch, dup], ignore_index=True)
    assert any("uniqueness" in c for c in _failed_checks(df))
    extra = labeled_batch.assign(cpf="1")
    assert any("column_in_schema" in c for c in _failed_checks(extra))


def test_unlabeled_schema_has_no_target(labeled_batch: pd.DataFrame) -> None:
    schema = build_schema(labeled=False)
    assert "default_2y" not in schema.columns
    assert validate_batch(labeled_batch.drop(columns="default_2y"), schema, "u").passed


def test_filter_mode_separates_bad_rows(labeled_batch: pd.DataFrame) -> None:
    df = labeled_batch.copy()
    df.loc[:4, "age"] = 10
    result = validate_batch(df, build_schema(), "f", Mode.FILTER)
    assert not result.passed
    assert result.n_invalid_rows == 5
    assert result.n_valid_rows == len(df) - 5
    assert len(enforce(result)) == len(df) - 5


def test_block_mode_raises_and_reports(labeled_batch: pd.DataFrame, tmp_path: Path) -> None:
    df = labeled_batch.copy()
    df.loc[0, "monthly_income"] = np.nan
    result = validate_batch(df, build_schema(), "ruim", Mode.BLOCK)
    with pytest.raises(ContractViolation) as err:
        enforce(result)
    assert err.value.result is result
    assert result.n_invalid_rows == len(df)
    json_path, html_path = write_report(result, tmp_path)
    assert "REPROVADO" in html_path.read_text(encoding="utf-8")
    assert json_path.exists()
    quarantine = write_quarantine(result, tmp_path / "q")
    assert quarantine is not None and quarantine.exists()
    summary = result.summary_by_rule()
    assert {"column", "check", "failures"} <= set(summary.columns)


def test_report_for_passing_batch(labeled_batch: pd.DataFrame, tmp_path: Path) -> None:
    result = validate_batch(labeled_batch, build_schema(), "bom", Mode.BLOCK)
    _, html_path = write_report(result, tmp_path)
    assert "APROVADO" in html_path.read_text(encoding="utf-8")
    assert write_quarantine(result, tmp_path) is None
    assert result.summary_by_rule().empty
