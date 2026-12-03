"""CPU, memory, and per-frame latency measurement utilities."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import psutil


@dataclass
class ResourceSnapshot:
    """Measured system resource consumption during a benchmark or run."""

    elapsed_s: float
    cpu_percent: float
    memory_mb: float


class ResourceMonitor:
    """Lightweight process CPU and RSS memory monitor using psutil."""

    def __init__(self) -> None:
        self._process = psutil.Process(os.getpid())
        self._start_time: float = 0.0
        self._start_cpu: float = 0.0

    def start(self) -> None:
        """Begin a measurement interval."""
        self._start_time = time.perf_counter()
        cpu_times = self._process.cpu_times()
        self._start_cpu = cpu_times.user + cpu_times.system

    def stop(self) -> ResourceSnapshot:
        """Finish measurement interval and return elapsed time, CPU %, and RSS memory MB."""
        elapsed = max(time.perf_counter() - self._start_time, 1e-6)
        cpu_times = self._process.cpu_times()
        cpu_used = max(0.0, (cpu_times.user + cpu_times.system) - self._start_cpu)
        cpu_pct = min(100.0 * (os.cpu_count() or 1), (cpu_used / elapsed) * 100.0)
        mem_mb = self._process.memory_info().rss / (1024.0 * 1024.0)
        return ResourceSnapshot(
            elapsed_s=round(elapsed, 4),
            cpu_percent=round(cpu_pct, 2),
            memory_mb=round(mem_mb, 2),
        )
