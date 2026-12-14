"""CPU, RAM and latency monitoring built on psutil."""

from __future__ import annotations

import platform
import sys

if sys.platform != "win32":
    import resource
else:
    resource = None

import statistics
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Iterator

import psutil

_MB = 1024 * 1024


def _peak_rss_mb() -> float:
    """Peak resident set size of this process (best effort on Windows)."""
    if resource is None:
        # psutil does not expose peak RSS consistently across platforms.
        return psutil.Process().memory_info().rss / _MB

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / _MB if platform.system() == "Darwin" else peak / 1024


class ResourceMonitor:
    """Thread-safe collector of resource snapshots and latency samples."""

    def __init__(self, max_samples: int = 500) -> None:
        self._process = psutil.Process()
        self._process.cpu_percent(None)  # prime the CPU counter
        self._lock = threading.Lock()
        self._latencies: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=max_samples))

    def snapshot(self) -> dict[str, float]:
        """Return the current CPU/RAM usage of this process and the host."""
        mem = self._process.memory_info()
        vm = psutil.virtual_memory()
        return {
            "process_cpu_percent": round(self._process.cpu_percent(None), 1),
            "process_rss_mb": round(mem.rss / _MB, 1),
            "process_peak_rss_mb": round(_peak_rss_mb(), 1),
            "system_cpu_percent": round(psutil.cpu_percent(None), 1),
            "system_memory_percent": round(vm.percent, 1),
            "system_memory_available_mb": round(vm.available / _MB, 1),
        }

    def record(self, name: str, duration_ms: float) -> None:
        """Record a latency sample (milliseconds) under ``name``."""
        with self._lock:
            self._latencies[name].append(duration_ms)

    def latency_stats(self) -> dict[str, dict[str, float]]:
        """Return count/mean/p50/p95/max per recorded metric."""
        with self._lock:
            data = {k: list(v) for k, v in self._latencies.items()}
        return {name: summarize(values) for name, values in data.items() if values}

    @contextmanager
    def track(self, name: str) -> Iterator[None]:
        """Context manager that records the wall time of its block."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, (time.perf_counter() - start) * 1000)


def summarize(values: list[float]) -> dict[str, float]:
    """Summary statistics for a list of latencies in milliseconds."""
    ordered = sorted(values)
    p95_index = max(0, int(round(0.95 * len(ordered))) - 1)
    return {
        "count": len(ordered),
        "mean_ms": round(statistics.fmean(ordered), 2),
        "p50_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(ordered[p95_index], 2),
        "max_ms": round(ordered[-1], 2),
    }


def hardware_info() -> dict[str, object]:
    """Describe the host so benchmark numbers can be reported with context."""
    info: dict[str, object] = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_memory_gb": round(psutil.virtual_memory().total / (1024**3), 2),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except ImportError:  # pragma: no cover
        info["torch"] = None
    return info


class Stopwatch:
    """Minimal stopwatch returning elapsed milliseconds."""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        """Milliseconds since construction."""
        return round((time.perf_counter() - self._start) * 1000, 2)
