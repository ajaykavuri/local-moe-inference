"""Adaptive expert-cache budget (Sprint 3 items 4 and 5, spec §5.5).

Between two steps of generation, `BudgetManager.tick` reads how much memory macOS could hand out without compressing or swapping
anything, and resizes the expert cache to keep that headroom inside a band:

    available < low                                     ->  shrink now, by enough to get back to `target`
    memory pressure "warn" or worse, or swap grew       ->  shrink by at least a quarter, at most every `signal_interval_s`
                                                            (the kernel sees a shortage our estimate does not)
    available > high for `grow_after_s`, `cooldown_s` after any change  ->  grow, by enough to come down to `target`

While tokens are generated, the two prompt-reading buffers (0.70 GB, engine/runtime/prefill.py) are idle. They go first when memory is
short: nothing is lost but the ~0.1 s to allocate them again, and the cache then shrinks by that much less. Before a prompt, the memory they
are about to take back counts as already gone; if the cache is at its minimum and that is still too much, the prompt runs with one buffer
(half the memory, no overlap of reads with compute, same outputs) and MLX keeps less freed memory. That buffer then stays allocated between
prompts: taking memory back in one jump at every prompt is what pushed other processes' memory into swap.

The cache never goes below `min_bytes` or above `max_bytes`. Only when it is at the minimum and memory is still short does the manager
use its last resort, if one is configured: compress the attention KV of the running conversation (lossy, see docs/reports/sprint3_kv.md;
shrinking the expert cache is cheaper and exact, so it always goes first). Every decision and a sample every `sample_s` are logged.

Available memory = free + speculative + purgeable + file-backed pages: what the system can reclaim without touching any process's own
memory. The kernel's own estimate (kern.memorystatus_level) also counts memory it could compress; it is logged, not used.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

GB = 10**9
LEAN_MLX_CACHE = 64 * 2**20


@dataclass
class BudgetConfig:
    min_bytes: int = int(0.5 * GB)
    max_bytes: int = int(8.3 * GB)
    # macOS starts warning (and swapping) with 1.9-3.7 GB still available by our count; with low = 1.5 GB none of 38 observed shrinks
    # came from our own reading, all waited for the warning, and swap had grown by then (E15, first three sessions).
    low_bytes: int = int(3.0 * GB)       # shrink below this much available memory
    target_bytes: int = int(4.0 * GB)    # ... and resize so that this much is left
    high_bytes: int = int(5.5 * GB)      # grow above this much
    grow_after_s: float = 5.0
    cooldown_s: float = 10.0
    min_step_bytes: int = int(0.25 * GB)
    swap_growth_bytes: int = 64 * 2**20  # swap growth since the last tick that counts as pressure
    sample_s: float = 1.0
    signal_shrink_fraction: float = 0.25  # pressure / swap growth: shrink by at least this share of the cache ...
    signal_interval_s: float = 2.0       # ... at most this often (the kernel's pressure level lags behind relief)
    kv_fallback: object | None = None    # KVConfig / preset name, or None (default: never compress the KV)

    def __post_init__(self):
        if not self.min_bytes <= self.max_bytes or not self.low_bytes < self.target_bytes < self.high_bytes:
            raise ValueError("need min <= max and low < target < high")


class SystemProbe:
    def __call__(self) -> dict:
        from engine.common.sysinfo import memory_pressure_level, proc_mem, swap_used_bytes, sysctl_int

        page = sysctl_int("vm.pagesize")
        pages = {n: sysctl_int(f"vm.page_{n}_count") for n in ("free", "speculative", "purgeable", "pageable_external")}
        return {"available": page * sum(pages.values()), "pressure": memory_pressure_level(), "swap_used": swap_used_bytes(),
                "kernel_free_pct": sysctl_int("kern.memorystatus_level"), "footprint": proc_mem().phys_footprint}


class BudgetManager:
    def __init__(self, eng, cfg: BudgetConfig | None = None, *, probe=None, clock=time.monotonic):
        self.eng, self.cfg = eng, cfg or BudgetConfig()
        self.probe, self.clock = probe or SystemProbe(), clock
        self.nb = eng.runtime.pool.expert_nbytes
        self.log: list[dict] = []
        self._last_change = -1e18
        self._above_since = None
        self._last_sample = -1e18
        self._swap = None
        self.default_kv = eng.kv
        self.kv_compressed = False

    @property
    def cache_bytes(self) -> int:
        return self.eng.runtime.cfg.capacity_slots * self.nb

    def _slots(self, nbytes: float) -> int:
        nbytes = min(max(nbytes, self.cfg.min_bytes), self.cfg.max_bytes)
        return int(nbytes // self.nb)

    def tick(self, kv: list | None = None, where: str = "") -> dict | None:
        """Call between steps (nothing running). `kv`: the conversation's caches, for the last resort."""
        now, s, c = self.clock(), self.probe(), self.cfg
        prefiller = getattr(self.eng, "prefiller", None)
        stage = prefiller.stage if prefiller is not None else None
        full = 2 * self.eng.runtime.E * self.nb if stage is not None else 0
        owed = 0                                 # what the next prompt will allocate again
        if stage is not None:
            owed = full - stage.pool.nbytes
            if where == "request":
                s["available"], owed = s["available"] - owed, 0
        grew = self._swap is not None and s["swap_used"] - self._swap > c.swap_growth_bytes
        self._swap = s["swap_used"]
        signal = s["pressure"] >= 2 or grew
        short = s["available"] < c.low_bytes or signal
        cur, act = self.cache_bytes, None
        if short and where == "decode" and stage is not None and stage.pool.nbytes and not prefiller.lean:
            freed = stage.unload()
            s["available"], owed = s["available"] + freed, freed              # what is missing beyond that comes from the cache, on this same tick
            self._record(now, s, "release_staging", where, {"freed": freed})
            short = s["available"] < c.low_bytes or signal
        if short:
            self._above_since = None
            want = cur - (c.target_bytes - s["available"])
            if signal:
                want = min(want, cur * (1 - c.signal_shrink_fraction)) if now - self._last_change >= c.signal_interval_s else cur
            if want < cur:       # a shrink is never smaller than min_step: a quarter of a small cache is, and was skipped for good
                want = min(want, cur - c.min_step_bytes)
            new = self._slots(want)
            if new < self.eng.runtime.cfg.capacity_slots and (cur - new * self.nb >= c.min_step_bytes or new * self.nb <= c.min_bytes):
                act = ("shrink", new)
            elif c.kv_fallback is not None and cur <= c.min_bytes + self.nb and kv is not None and not self.kv_compressed:
                act = ("compress_kv", None)
        else:
            if s["available"] - owed > c.high_bytes:
                self._above_since = now if self._above_since is None else self._above_since
                if now - self._above_since >= c.grow_after_s and now - self._last_change >= c.cooldown_s:
                    new = self._slots(cur + s["available"] - owed - c.target_bytes)
                    if (new - self.eng.runtime.cfg.capacity_slots) * self.nb >= c.min_step_bytes:
                        act = ("grow", new)
            else:
                self._above_since = None
            if self.kv_compressed and s["available"] > c.high_bytes:
                self.eng.kv, self.kv_compressed = self.default_kv, False      # new conversations get the default again
                self._record(now, s, "kv_default_restored", where, {})
        if where == "request" and stage is not None:
            # last resort for a prompt: the cache is (about to be) at its minimum and memory is still short -> one buffer instead of two
            after = act[1] * self.nb if act and act[1] is not None else cur
            left = s["available"] + cur - after
            lean = after <= c.min_bytes and (left < c.target_bytes if prefiller.lean else short and left < c.low_bytes)
            if lean != prefiller.lean:
                self._set_lean(prefiller, lean)
                self._record(now, s, "lean_prefill" if lean else "full_prefill", where, {})
            if lean and stage.pool.n_slots > self.eng.runtime.E:
                stage.unload()
        if act is None:
            if now - self._last_sample >= c.sample_s:
                self._last_sample = now
                self._record(now, s, "hold", where, {"short": short, "swap_grew": grew})
            return None
        kind, new = act
        if kind == "compress_kv":
            from engine.runtime.kv import compress_in_place, resolve

            info = compress_in_place(self.eng.lm, kv, c.kv_fallback)
            self.eng.kv, self.kv_compressed = resolve(c.kv_fallback), True
        else:
            info = self.eng.runtime.resize(new)
        self._last_change = now
        self._above_since = None
        return self._record(now, s, kind, where, {"swap_grew": grew, **info})

    def _set_lean(self, prefiller, lean: bool) -> None:
        import mlx.core as mx

        prefiller.lean = lean
        if lean:                     # MLX keeps freed buffers for reuse, up to 512 MB here; 64 MB costs no measurable time
            self._mlx_limit = mx.set_cache_limit(LEAN_MLX_CACHE)
            mx.clear_cache()
        else:
            mx.set_cache_limit(self._mlx_limit)

    def _record(self, now, s, action, where, extra) -> dict:
        e = {"t": now, "action": action, "where": where, "cache_bytes": self.cache_bytes, **s, **extra}
        self.log.append(e)
        return e

    def config(self) -> dict:
        d = asdict(self.cfg)
        d["kv_fallback"] = str(d["kv_fallback"])
        return d
