"""Persistent expert cache + prefetch in the engine (Sprint 2 items 4, 5, 9, 10, 11, 13).

Memory: ONE preallocated MLX tensor per weight role (`SlotPool`), shape [n_slots, ...], shared by
all MoE layers (every Flint routed expert has the same shapes and quantization). Expert bytes are
pread straight into a slot row through a writable zero-copy numpy view of that tensor, and cache
hits are used in place: no per-call copy of cached weights (S2.9).

Which slots hold what, pins, admission and eviction: `engine.cache.manager.SlotCache`, the same object the
trace simulator drives, fed the same calls.

Bit-exactness (same rule as Sprint 1, extended in tests/test_pool_exactness.py): the inner SwitchGLU
keeps num_experts = 256. mlx-vlm then passes sorted_indices=False to GatherQMM for calls with
fewer than 4*256 = 1024 indices, and the kernel it picks does not depend on the weight tensor's
leading dimension, so those calls compute DIRECTLY from the pool. Calls with >= 1024 indices
(prefill chunks of >= 171 tokens) use the sorted path, where GatherQMM's B/E >= 4 check reads the
weight tensor's leading dimension: those gather a compact [n_unique, ...] copy of their rows first
(n_unique <= 256 keeps B/E >= 4, matching the full 256-expert stack).

GPU-safety of in-place writes: a slot is written only while it is unpinned. Every slot a call uses
stays pinned until the NEXT call's router readback (np.array(indices)) returns, which requires the
GPU to have finished all earlier layers, including every kernel that read those slots.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from engine.cache.manager import CacheConfig, SlotCache

_MX = {np.dtype(np.uint32): mx.uint32, np.dtype(np.uint16): mx.uint16, np.dtype(np.uint8): mx.uint8,
       np.dtype(np.float16): mx.float16, np.dtype(np.float32): mx.float32}


WAIT_MODES = ("auto", "block", "warm")     # how the main thread waits for reads; see CacheRuntime.wait


class SlotPool:
    """role -> MLX array [n_slots, *per_expert_shape] (+ writable numpy views of the same memory)."""

    def __init__(self, store, n_slots: int):
        shapes = {}
        for l, tensors in store.layers.items():
            sig = {t.role: (t.shape, t.dtype) for t in tensors}
            if shapes and sig != shapes:
                raise ValueError(f"layer {l}: expert shapes differ across layers; SlotPool needs uniform experts")
            shapes = sig
        self.n_slots = n_slots
        self.roles = tuple(store.roles)
        self.bf16 = {r for r in self.roles if shapes[r][1] == np.dtype(np.uint16)}
        self.arrays = {r: mx.zeros((n_slots, *shapes[r][0]), dtype=_MX[shapes[r][1]]) for r in self.roles}
        mx.eval(list(self.arrays.values()))
        self.host = {r: np.asarray(a) for r, a in self.arrays.items()}
        for r, h in self.host.items():  # the reads below depend on these being views, not copies
            if not (h.flags.writeable and not h.flags.owndata):
                raise RuntimeError(f"pool tensor {r} is not exposed as a writable zero-copy view")
        self.expert_nbytes = sum(int(np.prod(s)) * d.itemsize for s, d in shapes.values())
        self.nbytes = self.expert_nbytes * n_slots

    def tensor(self, role: str) -> mx.array:
        a = self.arrays[role]
        return a.view(mx.bfloat16) if role in self.bf16 else a

    def weights(self) -> dict:
        """What `CacheRuntime.apply` computes with: role -> tensor of all slots."""
        return {r: self.tensor(r) for r in self.roles}

    def stack(self, lo: int, hi: int) -> dict:
        """Rows lo..hi in the form of the unmodified model, for MLX's own kernels. No copy here."""
        return {r: self.tensor(r)[lo:hi] for r in self.roles}

    def _views(self) -> None:
        for r, a in self.arrays.items():
            self.host[r] = h = np.asarray(a)
            if not (h.flags.writeable and not h.flags.owndata):
                raise RuntimeError(f"pool tensor {r} is not exposed as a writable zero-copy view")

    def resize(self, n_slots: int) -> None:
        """FREE the old tensors, then allocate tensors of `n_slots` rows (contents undefined: the caller re-reads what it keeps).
        Growing and shrinking alike never hold the old and the new pool at once: a copy would briefly need both, ~12 GB to grow from
        4 to 8.3 GB, which is the spike an adaptive budget exists to avoid (it tripped the golden test's watchdog). The `arrays` and
        `host` dicts are updated in place, so the I/O pools that write through them follow. Nothing may be in flight."""
        if n_slots != self.n_slots:
            shapes = {r: (self.arrays[r].shape[1:], self.arrays[r].dtype) for r in self.roles}
            for r in self.roles:
                self.host[r] = self.arrays[r] = None
            mx.clear_cache()
            for r in self.roles:
                self.arrays[r] = mx.zeros((n_slots, *shapes[r][0]), dtype=shapes[r][1])
            mx.eval(list(self.arrays.values()))
        self._views()
        mx.clear_cache()
        self.n_slots = n_slots
        self.nbytes = self.expert_nbytes * n_slots

    def unload(self) -> int:
        """Give the memory back until `load`. Contents are lost; nothing may be in flight or read by the GPU. Returns the bytes freed."""
        freed = self.nbytes
        if freed:
            self._shapes = {r: (a.shape, a.dtype) for r, a in self.arrays.items()}
            for r in self.roles:
                self.host[r] = self.arrays[r] = None
            mx.clear_cache()
            self.nbytes = 0
        return freed

    def load(self, n_slots: int | None = None) -> None:
        """Undo `unload`, with `n_slots` rows if given (contents undefined). No-op if already loaded at that size. The `host` dict is
        updated in place, so I/O pools that write through it follow."""
        n_slots = self.n_slots if n_slots is None else n_slots
        if self.nbytes and n_slots != self.n_slots:
            self.unload()
        if not self.nbytes:
            self.n_slots = n_slots
            for r, (shape, dtype) in self._shapes.items():
                self.arrays[r] = mx.zeros((n_slots, *shape[1:]), dtype=dtype)
            mx.eval(list(self.arrays.values()))
            self._views()
            self.nbytes = self.expert_nbytes * self.n_slots


class PoolWindow:
    """The rows after the cache's own, lent to a prompt (CacheRuntime.lend), with the interface of a pool of their own."""

    def __init__(self, rt, n_slots: int):
        self.rt, self.n_slots, self.nbytes, self.host = rt, n_slots, 0, {}       # the memory belongs to the cache
        self.roles, self.expert_nbytes = rt.pool.roles, rt.pool.expert_nbytes

    def load(self, n_slots: int | None = None) -> None:
        if n_slots not in (None, self.n_slots) or not self.rt.lent:
            raise RuntimeError("the window has one size and is there only while the cache lends it")
        self.lo = self.rt.cfg.total_slots
        self.host.update({r: h[self.lo : self.lo + self.n_slots] for r, h in self.rt.pool.host.items()})

    def unload(self) -> int:
        self.host.update(dict.fromkeys(self.host))
        return 0

    def tensor(self, role: str) -> mx.array:
        return self.rt.pool.tensor(role)[self.lo : self.lo + self.n_slots]

    def stack(self, lo: int, hi: int) -> dict:
        return self.rt.pool.stack(self.lo + lo, self.lo + hi)


def make_pool(store, n_slots: int) -> SlotPool:
    from engine.storage.packer.compact import CompactStore

    if isinstance(store, CompactStore):
        from engine.runtime.compact import CompactPool

        return CompactPool(store, n_slots)
    return SlotPool(store, n_slots)


@dataclass
class CacheStats:
    calls: int = 0
    experts_requested: int = 0
    demand_reads: int = 0
    bytes_read: int = 0            # demand + prefetch bytes actually read
    prefetch_bytes: int = 0
    sync_ns: int = 0               # waiting for router indices (GPU work up to the router)
    io_wait_ns: int = 0            # main thread blocked on demand reads
    prefetch_wait_ns: int = 0      # main thread blocked on in-flight prefetches it needed
    compact_calls: int = 0         # sorted-path calls that gathered a compact copy
    pool_calls: int = 0            # calls computed straight from the pool (no weight copy)
    resizes: int = 0               # adaptive budget: cache size changes
    restore_reads: int = 0         # ... experts re-read from SSD after a shrink
    resize_ns: int = 0             # ... time spent resizing (main thread blocked)
    stage_wasted_bytes: int = 0    # layer-major prefill: read ahead, then not selected by the router
    stage_busy_ns: int = 0         # ... time with at least one SSD read in flight (union of the reads)
    stage_layers: int = 0          # ... MoE layers processed
    stage_layers_waited: int = 0   # ... MoE layers whose experts were not all there when routing finished
    spec_layers: int = 0           # rolling speculation (branch.py): layers started before their route was read
    spec_hits: int = 0             # ... whose experts were all resident, so the result was kept
    per_phase: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class CacheRuntime:
    """Owns the slot pool, the SlotCache, the I/O pool, the predictor and per-request state."""

    def __init__(self, spec, store, cfg: CacheConfig, phase_ref: dict, *, predictor=None, prefetch_m: int = 8,
                 io_workers: int = 16, record_events: bool = False, overlap: bool = True,
                 min_score: float = 0.0, wait_mode: str = "auto", prefetch_early: bool | None = None, lookahead=None, lookahead_readers: int = 2,
                 warm_queue: bool = False, urgent: bool = False):
        """prefetch_early: predict and submit the next layer's reads right behind this layer's demand reads, instead of after they
        finished. Default: on for the activation predictor, off for the n-gram tables (as measured in Sprint 2).
        lookahead: a engine.prefetch.activation.LookaheadPredictor instead of `predictor`: read for several layers ahead, nearest first, behind the
        demand reads (off by default; numbers in docs/reports/sprint4_drafting.md).
        warm_queue: see `wait`. urgent: the look-ahead readers run with priority (aio.urgent_thread)."""
        from engine.storage.io.aio import IOPool, PriorityIOPool

        if lookahead is not None and predictor is not None:
            raise ValueError("give either a predictor or a lookahead predictor")
        if prefetch_m > 0 and predictor is not None and cfg.prefetch_slots < prefetch_m:
            raise ValueError("prefetch_slots must be >= prefetch_m")
        self.spec = spec
        self.store = store
        self.cfg = cfg
        self.E = spec.num_experts
        self.moe = list(spec.moe_layers)
        self.pos = {l: i for i, l in enumerate(self.moe)}
        self.phase = phase_ref
        self.events: list | None = [] if record_events else None
        self.cache = SlotCache(cfg, self.moe, self.E, events=self.events)
        self.pool = make_pool(store, cfg.total_slots)
        self.look = lookahead is not None
        self.io_workers = io_workers
        self.io = PriorityIOPool(store, self.pool.host, workers=lookahead_readers, urgent=urgent) if self.look else IOPool(store, self.pool.host, workers=io_workers)
        self.predictor = predictor = lookahead if self.look else predictor
        self.M = lookahead.m if self.look else prefetch_m if predictor is not None else 0
        self.from_x = getattr(predictor, "from_activations", False)      # predicts from the router input, not from past routes
        self.early = self.look or (self.from_x if prefetch_early is None else prefetch_early)
        self.stats = CacheStats()
        self.unread: list[int] = []              # experts whose demand read failed: dropped from the cache when the request ends
        self.pending: dict[int, object] = {}     # key -> Future of an in-flight prefetch
        self.read_log: list = [] if record_events else None
        self._reset_routes()
        self.compact_threshold = 4 * self.E   # see module docstring
        self.overlap = overlap
        self.min_score = min_score
        if wait_mode not in WAIT_MODES:
            raise ValueError(f"wait_mode must be one of {WAIT_MODES}")
        self.wait_mode = wait_mode
        self.warm_queue = warm_queue
        self.gated = False                       # inside a gated pass (gated.py): the GPU spins at a gate and stays awake by itself
        self.lent = 0                            # rows of the pool that a prompt is using, see `lend`
        self.filler = None                       # callable: useful GPU work for the stalls, instead of throwaway kernels; see `wait`
        self.guess: dict[int, list[int]] = {}    # MoE position -> the top_k experts last predicted for it (branch.py's gate)
        self._resolve_wait_mode()
        self._warm = mx.ones((256, 256), dtype=mx.float32)
        mx.eval(self._warm)

    # ------------------------------------------------------------------ waiting for reads
    def _resolve_wait_mode(self) -> None:
        """Per request: "auto" keeps the GPU warm on AC power and sleeps on battery. With the GPU warm, n-gram prefetch
        slowed decode down at both cache sizes tested, so "auto" also turns that off then; prefetch from activations stays on
        (docs/reports/sprint3_predictors.md). An explicit "warm" or "block" leaves prefetch as configured."""
        from engine.common.sysinfo import on_ac_power

        self.active_wait = self.wait_mode if self.wait_mode != "auto" else ("warm" if on_ac_power() else "block")
        self.prefetch_on = self.M > 0 and (self.from_x or not (self.wait_mode == "auto" and self.active_wait == "warm"))

    def wait(self, futs) -> None:
        """Decode only: while reads are in flight, optionally keep the GPU busy with tiny throwaway kernels.

        Sleeping through a read lets the chip power down, and the real GPU work that follows runs about twice as
        slowly (docs/reports/gpu_idle_slowdown.md). Bevy (arXiv:2611.04794, §5.1) reports the same GPU clock drop on an
        Apple M6 and runs a dummy kernel in its baselines; the idea of keeping the GPU busy is theirs.
        Faster but hungrier: 0.31 -> 0.86 J/token (CPU+GPU) at a 3.3 GB cache, so "auto" does it on AC power only.
        Only timing changes: no model value depends on the mode. Polling from the CPU instead (no kernels) was
        tried and rejected: it made a 1,123-token prefill take 57-108 s, probably by starving the read threads.
        warm_queue: queue the kernels without waiting for them and sleep on the reads instead. Waiting for a kernel takes a full
        CPU-GPU round trip (~170 us), so on average the reads had been done for ~80 us before the engine noticed.
        filler: queues a small piece of other work and returns how many seconds it keeps the GPU busy, or None if it has none
        (speculative.StallDrafter)."""
        if self.active_wait == "warm" and self.phase.get("phase") == "decode" and not self.gated:
            while self.filler is not None:
                busy = self.filler()
                if busy is None:
                    break
                if not wait_futures(futs, timeout=busy).not_done:
                    return
            if self.warm_queue:
                while True:
                    mx.async_eval(self._warm @ self._warm)
                    if not wait_futures(futs, timeout=1e-4).not_done:
                        return
            while not all(f.done() for f in futs):
                mx.eval(self._warm @ self._warm)

    # ------------------------------------------------------------------ request lifecycle
    def _reset_routes(self):
        L = len(self.moe)
        self.cur = [None] * L
        self.prev = [None] * L
        self.prev2 = [None] * L

    def on_request_start(self) -> None:
        self._resolve_wait_mode()
        self._drain()
        self._reset_routes()
        self.guess.clear()
        if self.predictor is not None:
            self.predictor.reset_session()

    def on_request_end(self) -> None:
        """All GPU work is finished (generate evaluated the last logits): drain reads, unpin all."""
        self._drain()
        self.cache.release()
        for k in self.unread:
            self.cache.invalidate(k)
        self.unread.clear()

    def _drain(self):
        if self.look:
            self._cancel_queued(list(self.pending))
        for k, fut in list(self.pending.items()):
            try:
                fut.result()
                ok = True
            except BaseException:
                ok = False
            self._finish_prefetch(k, fut, ok)

    def close(self) -> None:
        self._drain()
        self.io.close()

    def resize(self, capacity_slots: int) -> dict:
        """Change the expert cache to `capacity_slots`, between two steps of generation. The pool is freed and reallocated, and the
        experts that stay are re-read from SSD (~0.2 s per GB kept), so memory never holds two pools. Waits for every read first, so no read writes into a slot that moves. Waiting for the GPU is
        defensive: today's callers resize right after a token or a request was fully evaluated, and MLX keeps a replaced tensor alive
        while a queued kernel still uses it (a test that drops the wait cannot tell, which is why this says so here)."""
        if self.lent:
            raise RuntimeError("the pool cannot change its size while a prompt uses some of its rows")
        t0 = time.perf_counter_ns()
        mx.synchronize()
        self._drain()
        self.cache.release()
        old = self.cfg.capacity_slots
        keep = self.cache.resize(capacity_slots)
        self.pool.resize(self.cfg.total_slots)
        restored = 0
        if capacity_slots != old:
            items = [(*divmod(k, self.E), slot) for k, (_, slot) in self.cache.where.items()]
            for r in self.io.read_now(items, "demand"):
                self.stats.bytes_read += r.nbytes
            restored = len(items)
        dt = time.perf_counter_ns() - t0
        self.stats.resizes += 1
        self.stats.restore_reads += restored
        self.stats.resize_ns += dt
        return {"old_slots": old, "new_slots": capacity_slots, "kept": len(keep), "restored": restored, "ms": dt / 1e6}

    def lend(self, n: int) -> None:
        """Give the last n rows of the pool to a prompt: the n least useful experts go, and those that stay move out of the way (at most n copies
        in RAM). Between two requests only, when no kernel and no read uses the pool. The memory of the prompt buffers is otherwise idle while
        tokens are generated."""
        if self.lent or n > self.cfg.capacity_slots:
            raise RuntimeError(f"cannot lend {n} rows: {self.lent} are lent already, the cache has {self.cfg.capacity_slots}")
        self._drain()
        self.cache.release()
        moves = list(self.cache.resize(self.cfg.capacity_slots - n, renumber=False).items())
        self.lent = n

        def copy(part):
            for old, new in part:
                for h in self.pool.host.values():
                    h[new] = h[old]

        with ThreadPoolExecutor(4) as ex:
            list(ex.map(copy, [moves[i::4] for i in range(4)]))

    def take_back(self) -> None:
        """The prompt is done with the rows. They are free again; nothing has to be moved."""
        if self.lent:
            n, self.lent = self.lent, 0
            self.cache.resize(self.cfg.capacity_slots + n)

    # ------------------------------------------------------------------ prefetch bookkeeping
    def _finish_prefetch(self, k, fut, ok):
        self.pending.pop(k, None)
        l, e = divmod(k, self.E)
        if fut.cancelled():
            ok = False
        elif ok:
            r = fut.result()
            self.stats.bytes_read += r.nbytes
            self.stats.prefetch_bytes += r.nbytes
            if self.read_log is not None:
                self.read_log.append(r)
        self.cache.prefetch_done(l, e, ok)

    def _reap(self):
        for k, fut in list(self.pending.items()):
            if fut.done():
                self._finish_prefetch(k, fut, fut.exception() is None if not fut.cancelled() else False)

    def _issue_prefetch(self, target_pos: int, scores: np.ndarray):
        """Top-M candidates with predicted membership >= min_score (confidence cutoff, spec §9.4.10:
        low-confidence speculation costs SSD bandwidth that demand reads need)."""
        layer = self.moe[target_pos]
        top = self.predictor.top(scores, self.M)
        self.guess[target_pos] = [int(e) for e in top[: self.spec.top_k]]
        for e in top:
            if scores[e] < self.min_score:
                break                    # candidates come sorted by score
            e = int(e)
            slot = self.cache.prefetch_reserve(layer, e)
            if slot is None:
                continue
            fut = self.io.submit(layer, e, slot, "prefetch")
            if fut is None:     # I/O queue full: give the slot back, never block on speculation
                self.cache.prefetch_done(layer, e, ok=False)
                continue
            self.pending[layer * self.E + e] = fut

    def _issue_prefetch_rows(self, target_pos: int, scores: np.ndarray):
        """Several tokens at once (speculative decoding), [T, E]: every token's best guess first, then every token's second, ..."""
        layer, seen = self.moe[target_pos], set()
        tops = [self.predictor.top(s, self.M) for s in scores]
        for r in range(self.M):
            for s, top in zip(scores, tops):
                e = int(top[r])
                if e in seen or s[e] < self.min_score:
                    continue
                seen.add(e)
                slot = self.cache.prefetch_reserve(layer, e)
                if slot is None:
                    continue
                fut = self.io.submit(layer, e, slot, "prefetch")
                if fut is None:
                    self.cache.prefetch_done(layer, e, ok=False)
                    continue
                self.pending[layer * self.E + e] = fut

    def _cancel_stale(self, layer: int, needed: set):
        for k, fut in list(self.pending.items()):
            l, e = divmod(k, self.E)
            if l == layer and e not in needed and self.io.cancel(fut):
                # never started: release its slot now. A read already running is left to finish; its
                # expert stays in the prefetch FIFO and may still be used later.
                self.cache.prefetch_cancel(l, e)
                self._finish_prefetch(k, fut, False)

    def _cancel_queued(self, keys) -> None:
        """Take back the prefetches among `keys` that no reader has started; the others finish normally."""
        for k in keys:
            fut = self.pending[k]
            if self.io.cancel(fut):
                self.cache.prefetch_cancel(*divmod(k, self.E))
                self._finish_prefetch(k, fut, False)

    def _look_ahead(self, pos: int, logits: np.ndarray) -> None:
        """Predict the next layers from layer `pos`. A layer's new prediction replaces the one made from further away: its queued reads
        are cancelled or moved, and nearer layers go first. logits [H * E], or [T, H * E] for T tokens: a candidate's best probability counts,
        and the next token's layers are left out, because which of these tokens is the last right one is not known yet."""
        if logits.ndim == 1:
            ahead = self.predictor.candidates(pos, logits)
        else:
            best: dict[int, dict[int, float]] = {}
            for row in logits:
                for t, cand in self.predictor.candidates(pos, row):
                    if t > pos:
                        d = best.setdefault(t, {})
                        for e, p in cand:
                            d[e] = max(p, d.get(e, 0.0))
            ahead = [(t, sorted(d.items(), key=lambda c: -c[1])) for t, d in best.items()]
        for h, (t, cand) in enumerate(ahead, 1):
            if h == 1:
                self.guess[t] = [e for e, _ in cand[: self.spec.top_k]]
            layer = self.moe[t]
            base = layer * self.E
            sure = {base + e for e, _ in cand}
            self._cancel_queued([k for k in self.pending if k // self.E == layer and k not in sure])
            for e, p in cand:
                fut = self.pending.get(base + e)
                if fut is not None:
                    self.io.reprioritize(fut, (h, -p))
                    continue
                slot = self.cache.prefetch_reserve(layer, e)
                if slot is None:
                    continue
                fut = self.io.submit(layer, e, slot, "prefetch", (h, -p))
                if fut is None:
                    self.cache.prefetch_done(layer, e, ok=False)
                    continue
                self.pending[base + e] = fut

    def _next(self, pos: int) -> int:
        return pos + 1 if pos + 1 < len(self.moe) else 0        # after the last layer: layer 0 of the next token

    def _predict_next(self, pos: int, routes: np.ndarray, logits=None):
        """After layer `pos` of the current decode token routed: predict + prefetch the next MoE
        layer (or layer 0 of the next token after the last layer)."""
        p = self.predictor
        if self.from_x:
            t, z = self._next(pos), np.array(logits)
            if z.ndim == 1:
                return self._issue_prefetch(t, p.score(t, z))
            if t == 0:
                return None              # which of these tokens is the last right one is not known yet
            return self._issue_prefetch_rows(t, p.score(t, z))
        L = len(self.moe)
        self.cur[pos] = routes
        if pos + 1 < L:
            t = pos + 1
            sp = (self.cur[pos - 1] if pos >= 1 else None, routes)
            tm = (self.prev2[t], self.prev[t])
        else:
            t = 0
            sp = (None, None)
            tm = (self.prev[0], self.cur[0])
        self._issue_prefetch(t, p.score(t, sp, tm))
        if pos == L - 1:        # token complete
            if all(r is not None for r in self.prev):
                p.observe_token(np.stack(self.prev), np.stack(self.cur))
            self.prev2, self.prev, self.cur = self.prev, self.cur, [None] * L

    def predict(self, layer: int, x):
        """Lazy scores for the layers after `layer`, from its router input. For activation predictors only."""
        pos = self.pos[layer]
        return self.predictor.logits(pos if self.look else self._next(pos), x)

    def head_start(self, layer: int, ids: np.ndarray, logits) -> None:
        """Begin reading what a call of `layer` will need, before the call itself: `ids` are routed for certain, more tokens may join them.
        The reads go through the prefetch slots (without any, or when they are full, the call reads as usual), in front of every guess; the
        look-ahead for the layers behind it starts too."""
        self._reap()
        for e in np.unique(ids).tolist():
            slot = self.cache.prefetch_reserve(layer, e)
            if slot is None:
                continue                              # resident or on its way, or no slot free
            fut = self.io.submit(layer, e, slot, "prefetch", self.io.DEMAND) if self.look else self.io.submit(layer, e, slot, "prefetch")
            if fut is None:
                self.cache.prefetch_done(layer, e, ok=False)
                continue
            self.pending[layer * self.E + e] = fut
        if logits is not None and self.look:
            self._look_ahead(self.pos[layer], np.array(logits))

    # ------------------------------------------------------------------ the MoE call
    def run(self, mod: "CachedSwitchGLU", x, indices, args, kwargs):
        layer = mod.layer
        phase = self.phase.get("phase", "decode")
        t0 = time.perf_counter_ns()
        ahead = self.prefetch_on and phase == "decode"
        logits = self.predict(layer, x) if ahead and self.from_x else None
        if logits is not None:
            mx.eval(indices, logits)                  # one evaluation: the prediction does not add a sync
        ids = np.array(indices)                       # sync: GPU finished everything up to this router
        plan = self.fetch(layer, ids, logits, phase, ahead, t0)
        out = self._compute(mod, x, ids, plan, args, kwargs)
        if self.overlap and phase == "decode":
            # Launch this layer's expert kernels now; the host then predicts / submits next-layer reads (or
            # just builds the next layer's graph) while the GPU computes. The slots this call reads stay
            # pinned until the next sync. Applied with AND without a predictor, so that prefetch is
            # compared against a baseline that differs only in prefetching.
            mx.async_eval(out)
        if ahead:
            if not self.early:
                self._predict_next(self.pos[layer], ids.reshape(-1).astype(np.int64), logits)
        elif phase == "prefill":
            # temporal context for the first decode token: the prompt's last (two) routed rows
            self.note_prompt_routes(self.pos[layer], ids)
        return out

    def fetch(self, layer: int, ids: np.ndarray, logits, phase: str, ahead: bool, t0: int, planned=None, ready=None):
        """The host's part of one MoE call, right after its router was read back (`t0`: when waiting for it began): bookkeeping, demand
        reads, early prefetches, and waiting until every expert of the call is in its slot. Returns the CallPlan.
        planned(plan): called once the slots are final and the reads are under way, before waiting for them.
        ready(plan): called right away if every expert is there already, before predictions and prefetches; otherwise not at all."""
        st = self.stats
        st.sync_ns += time.perf_counter_ns() - t0
        self._reap()
        uniq = np.unique(ids)
        # Earlier calls' kernels are complete (see docstring). Behind gates MLX's multiplies could still find the old bytes of a slot that was used one
        # layer ago in the GPU's caches (compact.py), so those slots rest for one more layer, if the ring has room for both.
        rest = self.gated and not getattr(self.pool, "own", False) and self.cache.ring_pinned() + len(uniq) <= self.cfg.ring_slots
        self.cache.release(keep_last=int(rest))
        plan = self.cache.access(layer, uniq, phase)
        st.calls += 1
        st.experts_requested += len(uniq)
        ph = st.per_phase.setdefault(phase, {"calls": 0, "experts": 0, "reads": 0, "sync_ns": 0, "io_wait_ns": 0,
                                             "prefetch_wait_ns": 0})
        ph["calls"] += 1
        ph["experts"] += len(uniq)
        t_sync_end = time.perf_counter_ns()
        ph["sync_ns"] += t_sync_end - t0

        if ready is not None and not plan.reads and not plan.waits:
            ready(plan)
        early_futs = []
        if ahead and self.look:                       # a sorted queue: these go first, whatever else is in it
            early_futs = [self.io.submit(layer, e, s, "demand") for e, s in plan.reads]
        if self.pending:                              # queued reads this layer turned out not to need
            self._cancel_stale(layer, set(int(e) for e in uniq))
        if ahead and self.early:
            if not self.look:
                early_futs = [self.io.submit(layer, e, s, "demand") for e, s in plan.reads]
            if self.look:
                for e in plan.waits:                  # still queued: needed now
                    if layer * self.E + e in self.pending:
                        self.io.reprioritize(self.pending[layer * self.E + e], self.io.DEMAND)
                self._look_ahead(self.pos[layer], np.array(logits))
            else:
                self._predict_next(self.pos[layer], ids.reshape(-1).astype(np.int64), logits)
        reads = [] if early_futs else list(plan.reads)
        if planned is not None:
            if reads:                                 # not submitted early: start them before the caller's work
                early_futs, reads = [self.io.submit(layer, e, s, "demand") for e, s in reads], []
            planned(plan)
        # experts whose prefetch is still in flight: wait (never read twice); demand-read on failure
        if plan.waits:
            tw = time.perf_counter_ns()
            slot_of = dict(zip(plan.experts, plan.slots))
            for e in plan.waits:
                k = layer * self.E + e
                fut = self.pending.get(k)
                ok = False
                if fut is not None:
                    self.wait([fut])
                    try:
                        fut.result()
                        ok = not fut.cancelled()
                    except BaseException:
                        ok = False
                    self._finish_prefetch(k, fut, ok)
                if not ok:
                    self.cache.prefetch_failed_demanded(layer, e)
                    reads.append((e, slot_of[e]))
            st.prefetch_wait_ns += time.perf_counter_ns() - tw
            ph["prefetch_wait_ns"] += time.perf_counter_ns() - tw
        if reads or early_futs:
            tr = time.perf_counter_ns()
            futs = early_futs + [self.io.submit(layer, e, s, "demand") for e, s in reads]
            try:
                res = self.io.gather(futs, wait=self.wait)
            except BaseException:
                # the request dies here, but the cache lives on: these slots may hold anything
                self.unread += [layer * self.E + e for e, _ in {*plan.reads, *reads}]
                raise
            st.io_wait_ns += time.perf_counter_ns() - tr
            ph["io_wait_ns"] += time.perf_counter_ns() - tr
            st.demand_reads += len(res)
            ph["reads"] += len(res)
            for r in res:
                st.bytes_read += r.nbytes
            if self.read_log is not None:
                self.read_log.extend(res)
        if self.events is not None:   # per-call timeline record (S2.7 I/O timeline)
            self.events.append((t0, -1, "call", layer * self.E, phase, t_sync_end, time.perf_counter_ns(),
                                len(uniq), len(early_futs) + len(reads), len(plan.waits)))
        return plan

    def note_prompt_routes(self, pos: int, ids: np.ndarray) -> None:
        flat = ids.reshape(-1, ids.shape[-1])
        self.prev[pos] = flat[-1].astype(np.int64)
        self.prev2[pos] = flat[-2].astype(np.int64) if len(flat) >= 2 else None

    def _compute(self, mod, x, ids, plan, args, kwargs):
        lut = np.zeros(self.E, dtype=ids.dtype)
        if ids.size < self.compact_threshold:
            self.stats.pool_calls += 1
            lut[plan.experts] = np.asarray(plan.slots, dtype=ids.dtype)
            w = self.pool.weights()
        else:
            self.stats.compact_calls += 1
            rows = mx.array(np.asarray(plan.slots, dtype=np.uint32))
            w = self.pool.weights()
            w = {r: a[rows] for r, a in w.items()} if type(w) is dict else w.expanded(rows)
            lut[plan.experts] = np.arange(len(plan.experts), dtype=ids.dtype)
        return self.apply(mod, w, x, mx.array(lut[ids]), args, kwargs)

    def mixture(self, mlp, x, slots, share):
        """The output of the MoE block `mlp` for its input x, given the experts' slots [1, T, k] and their weights: SparseMoeBlock.__call__ after the router."""
        w = self.pool.weights()
        if type(w) is not dict and w.own:
            y = w.mixed(x, slots, share)
        else:
            y = (self.apply(mlp.switch_mlp, w, x, slots).astype(mx.float32) * share[..., None]).sum(axis=-2).astype(x.dtype)
        return y if mlp.shared_expert is None else y + mlp.shared_expert(x)

    @staticmethod
    def apply(mod, w: dict, x, idx, args=(), kwargs={}):
        """Run the upstream SwitchGLU with weight tensors `w` (role -> [n, ...]) and row indices `idx`. Compact weights bring their own multiply."""
        if type(w) is not dict:
            if w.own:
                return w.network(x, idx)
            w, idx = w.expanded(idx.reshape(-1)), mx.arange(idx.size, dtype=mx.uint32).reshape(idx.shape)
        inner = mod._inner
        try:
            for p in ("gate_proj", "up_proj", "down_proj"):
                lin = getattr(inner, p)
                lin.weight, lin.scales, lin.biases = w[f"{p}.weight"], w[f"{p}.scales"], w[f"{p}.biases"]
            return inner(x, idx, *args, **kwargs)
        finally:
            for p, kv in mod._placeholder.items():
                lin = getattr(inner, p)
                lin.weight, lin.scales, lin.biases = kv["weight"], kv["scales"], kv["biases"]


class CachedSwitchGLU(nn.Module):
    def __init__(self, layer_id: int, runtime: CacheRuntime, num_experts: int, input_dims: int, hidden_dims: int,
                 quant: dict[str, dict]):
        super().__init__()
        from mlx_vlm.models.switch_layers import SwitchGLU

        inner = SwitchGLU(input_dims, hidden_dims, 1)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            q = quant[proj]
            setattr(inner, proj, getattr(inner, proj).to_quantized(q["group_size"], q["bits"], q.get("mode", "affine")))
        inner.num_experts = num_experts      # keep the FULL count: see module docstring
        inner.freeze()
        self._inner = inner
        self._placeholder = {p: {k: getattr(inner, p)[k] for k in ("weight", "scales", "biases")}
                            for p in ("gate_proj", "up_proj", "down_proj")}
        self._layer = layer_id
        self._rt = runtime

    @property
    def layer(self) -> int:
        return self._layer

    def __call__(self, x, indices, *args, **kwargs):
        return self._rt.run(self, x, indices, args, kwargs)
