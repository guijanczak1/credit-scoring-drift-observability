"""Rastreamento de tarefas do pipeline: status, latência, volume, CPU e memória."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from credit_monitor.logging_conf import get_logger
from credit_monitor.monitoring.infra import ResourceSampler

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
    cpu_time_ms: float = 0.0
    rss_mb: float = 0.0
    peak_rss_mb: float = 0.0
    system_memory_percent: float = 0.0


class TaskTracker:
    """Cronometra etapas e registra sucesso ou falha no log central."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.runs: list[TaskRun] = []

    @contextmanager
    def task(self, batch: str, name: str, rows_in: int = 0) -> Iterator[TaskRun]:
        record = TaskRun(self.run_id, batch, name, rows_in=rows_in)
        sampler = ResourceSampler()
        start = time.perf_counter()
        try:
            with sampler:
                yield record
            record.status = "success"
        except Exception as exc:
            record.status = "failed"
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.duration_ms = round((time.perf_counter() - start) * 1000, 2)
            usage = sampler.usage
            record.cpu_time_ms = usage.cpu_time_ms
            record.rss_mb = usage.rss_mb
            record.peak_rss_mb = usage.peak_rss_mb
            record.system_memory_percent = usage.system_memory_percent
            self.runs.append(record)
            level = log.info if record.status == "success" else log.error
            level("tarefa finalizada", extra={"task_run": asdict(record)})

    def latency_by_task(self, batch: str) -> dict[str, float]:
        return {r.task: r.duration_ms for r in self.runs if r.batch == batch}

    def infra_by_batch(self, batch: str) -> dict[str, float]:
        """Pico de memória, CPU máxima e uso da máquina durante o lote."""
        runs = [r for r in self.runs if r.batch == batch]
        if not runs:
            return {}
        return {
            "peak_rss_mb": max(r.peak_rss_mb for r in runs),
            "cpu_time_ms": round(sum(r.cpu_time_ms for r in runs), 1),
            "cpu_percent": round(
                100
                * sum(r.cpu_time_ms for r in runs)
                / max(sum(r.duration_ms for r in runs), 1e-6),
                1,
            ),
            "system_memory_percent": max(r.system_memory_percent for r in runs),
        }

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for record in self.runs:
                fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
