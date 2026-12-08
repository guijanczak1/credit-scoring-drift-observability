import json
from pathlib import Path

from credit_monitor.logging_conf import get_logger, setup_logging
from credit_monitor.monitoring.tasks import TaskTracker


def test_json_logs_and_task_tracker(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "p.jsonl"
    setup_logging(log_path)
    get_logger("t").info("evento", extra={"rows": 3})
    tracker = TaskTracker("run1")
    with tracker.task("b1", "ingest", rows_in=2) as rec:
        rec.rows_out = 2
    try:
        with tracker.task("b1", "score"):
            raise ValueError("boom")
    except ValueError:
        pass
    assert [r.status for r in tracker.runs] == ["success", "failed"]
    assert tracker.runs[1].error == "ValueError: boom"
    assert set(tracker.latency_by_task("b1")) == {"ingest", "score"}
    tracker.write(tmp_path / "runs.jsonl")
    assert len((tmp_path / "runs.jsonl").read_text().splitlines()) == 2
    records = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()]
    assert records[0]["event"] == "evento" and records[0]["rows"] == 3
    assert any(r.get("task_run", {}).get("status") == "failed" for r in records)
    setup_logging(None)
