from pathlib import Path

from credit_monitor.config import Thresholds
from credit_monitor.monitoring import alerts
from credit_monitor.monitoring.infra import ResourceSampler, host_snapshot


def test_sampler_measures_cpu_and_memory() -> None:
    with ResourceSampler(interval=0.01) as sampler:
        block = [i * i for i in range(300_000)]
    assert len(block) == 300_000
    usage = sampler.usage
    assert usage.peak_rss_mb >= usage.rss_mb * 0.5 > 0
    assert usage.cpu_time_ms >= 0
    assert 0 <= usage.system_memory_percent <= 100


def test_host_snapshot(tmp_path: Path) -> None:
    host = host_snapshot(tmp_path)
    assert host["cpu_count"] >= 1 and host["memory_total_mb"] > 0
    assert 0 <= host["disk_free_percent"] <= 100
    assert host_snapshot(tmp_path / "nao_existe")["cpu_count"] >= 1


def test_infra_alerts() -> None:
    t = Thresholds()
    assert alerts.infra_alerts("b", {"peak_rss_mb": 300, "system_memory_percent": 50}, t) == []
    raised = alerts.infra_alerts("b", {"peak_rss_mb": 4096, "system_memory_percent": 95}, t)
    assert [a.severity for a in raised] == [alerts.Severity.WARNING, alerts.Severity.CRITICAL]
    assert all(a.type is alerts.AlertType.INFRASTRUCTURE for a in raised)
