"""Métricas de infraestrutura: CPU e memória do processo e da máquina.

Cada tarefa do pipeline é medida por um ``ResourceSampler``: um thread leve lê a
memória residente (RSS) a cada 50 ms para capturar o pico, e a CPU é registrada
como **tempo de CPU consumido** (ms). Percentual por tarefa seria ruído: as etapas
duram milissegundos e o relógio de CPU do sistema tem resolução de ~15 ms. O
percentual é calculado por lote (tempo de CPU somado ÷ duração somada).

A CPU da máquina inteira não é medida por tarefa (as tarefas duram milissegundos e a
leitura seria ruído): ela vem do monitor de sistema do MLflow, que amostra a cada
segundo durante a execução do monitor.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import psutil

MB = 1024 * 1024
SAMPLE_INTERVAL_S = 0.05


@dataclass
class ResourceUsage:
    """Consumo de recursos de uma tarefa."""

    cpu_time_ms: float = 0.0
    rss_mb: float = 0.0
    peak_rss_mb: float = 0.0
    system_memory_percent: float = 0.0


class ResourceSampler:
    """Context manager que mede CPU e memória durante um bloco de código."""

    def __init__(self, interval: float = SAMPLE_INTERVAL_S) -> None:
        self.interval = interval
        self.process = psutil.Process()
        self.usage = ResourceUsage()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak = 0
        self._cpu_start = 0.0

    def _rss(self) -> int:
        return int(self.process.memory_info().rss)

    def _sample(self) -> None:
        while not self._stop.wait(self.interval):
            self._peak = max(self._peak, self._rss())

    def __enter__(self) -> ResourceSampler:
        times = self.process.cpu_times()
        self._cpu_start = times.user + times.system
        self._peak = self._rss()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        times = self.process.cpu_times()
        rss = self._rss()
        self.usage = ResourceUsage(
            cpu_time_ms=round(1000 * (times.user + times.system - self._cpu_start), 1),
            rss_mb=round(rss / MB, 1),
            peak_rss_mb=round(max(self._peak, rss) / MB, 1),
            system_memory_percent=float(psutil.virtual_memory().percent),
        )


def host_snapshot(path: Path) -> dict[str, float]:
    """Retrato da máquina: núcleos, memória total e disco livre onde ficam os dados."""
    target = path if path.exists() else Path.cwd()
    disk = psutil.disk_usage(str(target))
    memory = psutil.virtual_memory()
    return {
        "cpu_count": float(psutil.cpu_count() or 0),
        "memory_total_mb": round(memory.total / MB, 1),
        "memory_available_mb": round(memory.available / MB, 1),
        "disk_free_percent": round(100 - disk.percent, 1),
    }
