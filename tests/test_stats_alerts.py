import json
from pathlib import Path

import numpy as np
import pandas as pd

from credit_monitor.config import Thresholds
from credit_monitor.monitoring import alerts
from credit_monitor.monitoring.stats import drift_table, psi, psi_level

T = Thresholds()


def test_psi_identical_is_zero_and_shift_is_large() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.02
    assert psi(ref, rng.normal(1.0, 1, 5000)) > 0.25


def test_psi_discrete_variable() -> None:
    ref = np.array([0] * 900 + [1] * 100)
    cur = np.array([0] * 500 + [1] * 500)
    assert psi(ref, cur) > 0.25
    assert psi(ref, ref) == 0.0


def test_psi_level() -> None:
    assert psi_level(0.05, T) == "stable"
    assert psi_level(0.15, T) == "warning"
    assert psi_level(0.30, T) == "critical"


def test_drift_table_flags_shifted_column() -> None:
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 3000), "b": rng.normal(0, 1, 3000)})
    cur = pd.DataFrame({"a": rng.normal(1.5, 1, 3000), "b": rng.normal(0, 1, 3000)})
    table = drift_table(ref, cur, ["a", "b"], T)
    assert table.iloc[0]["feature"] == "a" and bool(table.iloc[0]["drift"])
    assert not bool(table.set_index("feature").loc["b", "drift"])


def test_alert_rules(tmp_path: Path) -> None:
    table = pd.DataFrame(
        {
            "feature": ["x", "y", "z"],
            "psi": [0.4, 0.15, 0.01],
            "ks_statistic": [0.3, 0.1, 0.01],
            "level": ["critical", "warning", "stable"],
        }
    )
    raised = alerts.drift_alerts("m", table, score_psi=0.3, drift_share=0.5, t=T)
    types = [str(a.type) for a in raised]
    assert types.count("FEATURE_DRIFT") == 2
    assert "DATASET_DRIFT" in types and "PREDICTION_DRIFT" in types
    assert alerts.drift_alerts("m", table.tail(1), 0.0, 0.0, T) == []

    ref = {"roc_auc": 0.85, "recall": 0.40}
    perf = alerts.performance_alerts("m", ref, {"roc_auc": 0.70, "recall": 0.20}, T)
    assert len(perf) == 2 and perf[0].severity == alerts.Severity.CRITICAL
    assert alerts.performance_alerts("m", ref, {"roc_auc": 0.84, "recall": 0.39}, T) == []

    path = tmp_path / "alerts.jsonl"
    alerts.publish([*raised, alerts.contract_alert("m", 3, 5)], path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(raised) + 1
    assert json.loads(lines[-1])["type"] == "DATA_QUALITY"
