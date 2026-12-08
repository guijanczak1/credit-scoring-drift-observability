"""Rastreamento de tarefas do pipeline: status, latência e volume de cada etapa."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from credit_monitor.logging_conf import get_logger

log = get_logger("tasks")


@dataclass
class TaskRun:
    """Uma execução de etapa do pipeline para um lote."""

    run_id: str
    batch: str
    task: str
    status: str = "running"
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    duration_ms: float = 0.0
    rows_in: int = 0
    rows_out: int = 0
    error: str | None = None


class TaskTracker:
    """Cronometra etapas e registra sucesso ou falha no log central."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.runs: list[TaskRun] = []

    @contextmanager
    def task(self, batch: str, name: str, rows_in: int = 0) -> Iterator[TaskRun]:
        record = TaskRun(self.run_id, batch, name, rows_in=rows_in)
        start = time.perf_counter()
        try:
            yield record
            record.status = "success"
        except Exception as exc:
            record.status = "failed"
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.duration_ms = round((time.perf_counter() - start) * 1000, 2)
            self.runs.append(record)
            level = log.info if record.status == "success" else log.error
            level("tarefa finalizada", extra={"task_run": asdict(record)})

    def latency_by_task(self, batch: str) -> dict[str, float]:
        return {r.task: r.duration_ms for r in self.runs if r.batch == batch}

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for record in self.runs:
                fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
