"""Fluxo completo com dados sintéticos: prepare → train → simulate → validate → monitor."""

import json

import pandas as pd
import pytest

from credit_monitor import cli
from credit_monitor.config import Settings
from credit_monitor.data import ingest
from tests.conftest import make_raw


@pytest.fixture
def home(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Settings:
    settings.raw_dir.mkdir(parents=True)
    make_raw(6000, seed=7).to_parquet(settings.raw_dir / ingest.RAW_FILE, index=False)
    monkeypatch.setattr(cli, "Settings", lambda base_dir: settings)
    return settings


def test_full_pipeline(home: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    base = ["--home", str(home.base_dir)]
    assert cli.main([*base, "prepare"]) == 0
    assert cli.main([*base, "train"]) in (0, 1)
    assert cli.main([*base, "simulate"]) == 0
    assert cli.main([*base, "validate", str(home.samples_dir / "lote_corrompido.csv")]) == 1
    assert cli.main([*base, "validate", str(home.production_dir / "month_01.csv")]) == 0
    assert cli.main([*base, "monitor"]) == 0
    assert cli.main([*base, "dashboard"]) == 0

    reports = home.reports_dir
    summary = json.loads((reports / "monitoring_summary.json").read_text(encoding="utf-8"))
    statuses = {b["batch"]: b["status"] for b in summary["batches"]}
    assert statuses["lote_corrompido"] == "blocked"
    assert statuses["month_01"] == "processed"
    last = next(b for b in summary["batches"] if b["batch"] == "month_03")
    assert last["psi"]["monthly_income"] > 0.1  # inflação detectada
    for name in ("dashboard.html", "causal_analysis.md", "fairness_age.csv", "alerts.jsonl"):
        assert (reports / name).exists()
    assert (reports / "evidently" / "month_03.html").exists()
    assert (reports / "figures" / "psi_heatmap.png").exists()
    assert (reports / "figures" / "causal_attribution.png").exists()
    assert (reports / "figures" / "infrastructure.png").exists()
    assert summary["host"]["cpu_count"] >= 1
    assert last["infra"]["peak_rss_mb"] > 0
    runs = pd.read_json(reports / "pipeline_runs.jsonl", lines=True)
    assert {"ingest", "privacy", "validate", "score", "drift", "performance", "alerts"} <= set(
        runs["task"]
    )
    assert {"cpu_time_ms", "peak_rss_mb", "system_memory_percent"} <= set(runs.columns)
    out = capsys.readouterr().out
    assert "blocked" in out and "painel" in out
