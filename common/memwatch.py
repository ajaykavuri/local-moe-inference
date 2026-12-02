"""Background sampler for process footprint, swap and memory pressure (G3)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from .sysinfo import PRESSURE_NAMES, memory_pressure_level, proc_mem, swap_used_bytes

SWAP_INVALID_BYTES = 64 * 2**20  # G3: >64 MB swap growth flags a run INVALID_SWAP


@dataclass
class MemSummary:
    peak_rss: int
    peak_footprint: int
    peak_mlx_active: int
    swap_start: int
    swap_end: int
    swap_delta: int
    worst_pressure: str
    pressure_counts: dict = field(default_factory=dict)
    disk_bytes_read: int = 0
    n_samples: int = 0

    @property
    def invalid_swap(self) -> bool:
        return self.swap_delta > SWAP_INVALID_BYTES

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["invalid_swap"] = self.invalid_swap
        return d


class MemoryGuardTripped(RuntimeError):
    pass


class MemWatch:
    """Context manager: samples every `interval` seconds on a daemon thread.

    Watchdog: if the process footprint exceeds `max_footprint` bytes or system swap grows by more
    than `max_swap_growth` bytes since entry, the main thread is interrupted and __exit__ raises
    MemoryGuardTripped. This keeps a leaking run from driving the machine into swap."""

    def __init__(self, interval: float = 0.05, max_footprint: int | None = None, max_swap_growth: int | None = None):
        self.interval = interval
        self.max_footprint = max_footprint
        self.max_swap_growth = max_swap_growth
        self.tripped: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_rss = 0
        self.peak_footprint = 0
        self.peak_mlx_active = 0
        self.worst = 1
        self.pressure_counts: dict[str, int] = {}
        self.n = 0

    def _sample(self) -> None:
        import mlx.core as mx

        pm = proc_mem()
        self.peak_rss = max(self.peak_rss, pm.rss)
        self.peak_footprint = max(self.peak_footprint, pm.phys_footprint)
        self.peak_mlx_active = max(self.peak_mlx_active, mx.get_active_memory())
        lvl = memory_pressure_level()
        self.worst = max(self.worst, lvl)
        name = PRESSURE_NAMES.get(lvl, str(lvl))
        self.pressure_counts[name] = self.pressure_counts.get(name, 0) + 1
        self.n += 1

    def _check_guard(self) -> None:
        if self.tripped:
            return
        fp = proc_mem().phys_footprint
        if self.max_footprint and fp > self.max_footprint:
            self.tripped = f"footprint {fp/2**30:.2f} GiB > limit {self.max_footprint/2**30:.2f} GiB"
        elif self.max_swap_growth and swap_used_bytes() - self.swap_start > self.max_swap_growth:
            self.tripped = f"swap grew > {self.max_swap_growth/2**20:.0f} MB"
        if self.tripped:
            import _thread

            _thread.interrupt_main()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            if self.max_footprint or self.max_swap_growth:
                self._check_guard()
            self._stop.wait(self.interval)

    def __enter__(self) -> "MemWatch":
        self.swap_start = swap_used_bytes()
        self.disk_start = proc_mem().diskio_bytesread
        self._thread = threading.Thread(target=self._loop, name="memwatch", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()
        self.swap_end = swap_used_bytes()
        self.disk_end = proc_mem().diskio_bytesread
        if self.tripped:
            raise MemoryGuardTripped(self.tripped)
        return False

    def summary(self) -> MemSummary:
        return MemSummary(
            peak_rss=self.peak_rss,
            peak_footprint=self.peak_footprint,
            peak_mlx_active=self.peak_mlx_active,
            swap_start=self.swap_start,
            swap_end=self.swap_end,
            swap_delta=self.swap_end - self.swap_start,
            worst_pressure=PRESSURE_NAMES.get(self.worst, str(self.worst)),
            pressure_counts=dict(self.pressure_counts),
            disk_bytes_read=self.disk_end - self.disk_start,
            n_samples=self.n,
        )


def now_ns() -> int:
    return time.perf_counter_ns()
