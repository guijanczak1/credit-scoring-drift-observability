import pandas as pd

from credit_monitor.config import ID_COLUMN
from credit_monitor.privacy import (
    is_valid_cpf,
    minimize,
    pseudonymize_value,
    synthetic_cpfs,
)


def test_pseudonymize_is_deterministic_and_salted() -> None:
    a = pseudonymize_value("123.456.789-09", "s1")
    assert a == pseudonymize_value("12345678909", "s1")
    assert a != pseudonymize_value("12345678909", "s2")
    assert len(a) == 16 and int(a, 16) >= 0


def test_synthetic_cpfs_never_valid() -> None:
    cpfs = synthetic_cpfs(200, seed=3)
    assert len(cpfs) == 200
    assert all(len(c) == 14 for c in cpfs)
    assert not any(is_valid_cpf(c) for c in cpfs)


def test_is_valid_cpf_known_values() -> None:
    assert is_valid_cpf("529.982.247-25")
    assert not is_valid_cpf("111.111.111-11")
    assert not is_valid_cpf("123")
    assert not is_valid_cpf("529.982.247-24")


def test_minimize_drops_identifiers_and_extra_columns() -> None:
    df = pd.DataFrame(
        {
            "cpf": ["529.982.247-25"],
            "nome": ["Fulano"],
            "email": ["x@y.z"],
            "age": [30],
            "campo_novo": [1],
        }
    )
    out, dropped = minimize(df, "salt")
    assert list(out.columns) == [ID_COLUMN, "age"]
    assert {"cpf", "nome", "email", "campo_novo"} <= set(dropped)
    assert out[ID_COLUMN].iloc[0] == pseudonymize_value("52998224725", "salt")
