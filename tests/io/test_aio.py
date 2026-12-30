"""S2.6: asynchronous expert I/O + prefetch safety, on flint-tiny (marker synthetic)."""

import threading
import time

import numpy as np
import pytest

from engine.cache.manager import CacheConfig
from engine.prefetch.ngram import NgramConfig, NgramPredictor
from engine.runtime.engine import build_engine, close_engine, generate
from engine.storage.io.aio import IOPool
from engine.storage.io.store import ExpertStore
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same

pytestmark = pytest.mark.synthetic
N = 10


class CountingStore(ExpertStore):
    """Thread-safe: counts reads per (layer, expert); optional random delay."""

    def __init__(self, *a, delay_s=0.0, seed=0, **kw):
        super().__init__(*a, **kw)
        self.lock = threading.Lock()
        self.count = {}
        self.delay_s = delay_s
        self.rng = np.random.default_rng(seed)

    def read_into(self, layer, expert, bufs, row):
        with self.lock:
            self.count[(layer, expert)] = self.count.get((layer, expert), 0) + 1
            d = self.rng.random() * self.delay_s
        if d:
            time.sleep(d)
        return super().read_into(layer, expert, bufs, row)


@pytest.fixture(scope="module")
def refs(tiny_engines):
    return [generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK) for p in PROMPTS[:N]]


@pytest.fixture(scope="module")
def predictor(tiny_spec, refs):
    seqs = [np.concatenate([r.routes["prefill"][1][-1:], r.routes["decode"][1]]).astype(np.int64) for r in refs]
    return NgramPredictor(tiny_spec.num_experts, len(tiny_spec.moe_layers), NgramConfig(tier="combined")).fit(seqs)


def _engine(tiny_spec, tiny_manifest, predictor, store, cfg=None, m=4):
    cfg = cfg or CacheConfig(10, 16, policy="lru", phase_mode="separate", prefetch_slots=8)
    return build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=cfg, predictor=predictor, prefetch_m=m, store=store,
                        wait_mode="block")      # "auto" turns prefetch off on AC power


def test_iopool_reads_into_given_rows(tiny_spec, tiny_manifest):
    store = ExpertStore(tiny_manifest, tiny_spec.path)
    l = tiny_spec.moe_layers[0]
    dest = store.alloc(l, 8)
    with IOPool(store, dest, workers=4) as io:
        io.read_now([(l, e, 7 - e) for e in range(8)])
    for e in range(8):
        ref = store.read_expert(l, e)
        for r in store.roles:
            assert np.array_equal(dest[r][7 - e], ref[r])


def test_duplicate_requests_read_once(tiny_spec, tiny_manifest, predictor):
    """Prefetch + demand + a second prefetch of the same expert while the first read is in flight:
    exactly one read reaches the store."""
    store = CountingStore(tiny_manifest, tiny_spec.path, delay_s=0.02)
    e = _engine(tiny_spec, tiny_manifest, predictor, store)
    rt = e.runtime
    l, x = tiny_spec.moe_layers[1], 3
    slot = rt.cache.prefetch_reserve(l, x)
    rt.pending[l * rt.E + x] = rt.io.submit(l, x, slot, "prefetch")
    assert rt.cache.prefetch_reserve(l, x) is None                  # duplicate prefetch refused
    plan = rt.cache.access(l, [x], "decode")                        # demand while in flight -> wait
    assert plan.waits == [x] and plan.reads == []
    rt.pending.pop(l * rt.E + x).result()
    rt.cache.prefetch_done(l, x)
    rt.cache.release()
    assert store.count[(l, x)] == 1
    close_engine(e)


def test_cancelled_and_late_reads_never_enter_the_cache(tiny_spec, tiny_manifest, predictor):
    store = CountingStore(tiny_manifest, tiny_spec.path, delay_s=0.05)
    cfg = CacheConfig(10, 16, policy="lru", phase_mode="separate", prefetch_slots=8)
    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=cfg, predictor=predictor, prefetch_m=4,
                     store=store, io_workers=1)
    rt = e.runtime
    l = tiny_spec.moe_layers[2]
    futs = {}
    for x in range(4):                       # 1 worker: x=0 runs, 1..3 stay queued
        s = rt.cache.prefetch_reserve(l, x)
        futs[x] = rt.pending[l * rt.E + x] = rt.io.submit(l, x, s, "prefetch")
    time.sleep(0.01)
    rt._cancel_stale(l, needed={9})          # the layer needed none of them
    for x in (1, 2, 3):
        assert futs[x].cancelled()
        assert rt.cache.region(l, x) is None, "cancelled read left a resident entry"
    futs[0].result()                          # the late (already running) read completes...
    rt._reap()
    assert rt.cache.region(l, 0) == "prefetch", "...into the prefetch FIFO, never into the cache"
    assert store.count.get((l, 1), 0) == 0    # cancelled before starting: no I/O happened
    rt.cache.check()
    close_engine(e)


def test_slow_prefetch_never_recycles_referenced_buffers(tiny_spec, tiny_manifest, predictor, refs):
    """Tiny prefetch FIFO + random read delays: if a slot that a pending kernel still reads were
    handed to a new read, outputs would change. They must stay bit-exact."""
    store = CountingStore(tiny_manifest, tiny_spec.path, delay_s=0.004, seed=3)
    cfg = CacheConfig(6, 16, policy="2q", phase_mode="separate", prefetch_slots=4)
    e = _engine(tiny_spec, tiny_manifest, predictor, store, cfg, m=4)
    for p, ref in zip(PROMPTS[:N], refs):
        assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
    pf = e.runtime.cache.prefetch
    assert pf["issued"] > 50 and pf["wasted"] + pf["used"] > 0
    e.runtime.cache.check()
    close_engine(e)


def test_failed_prefetch_falls_back_to_demand_load(tiny_spec, tiny_manifest, predictor, refs):
    store = CountingStore(tiny_manifest, tiny_spec.path)
    e = _engine(tiny_spec, tiny_manifest, predictor, store)
    io = e.runtime.io
    real = io._run
    rng = np.random.default_rng(11)
    lock = threading.Lock()
    failed = {"n": 0}

    def flaky(layer, expert, slot, kind, submit_ns):
        if kind == "prefetch":
            with lock:
                bad = rng.random() < 0.5
                failed["n"] += bad
            if bad:
                # scribble the slot first: a failed read may leave garbage behind
                for a in io.dest.values():
                    a[slot].view(np.uint8)[...] = 0xAB
                raise OSError("injected prefetch failure")
        return real(layer, expert, slot, kind, submit_ns)

    io._run = flaky
    for p, ref in zip(PROMPTS[:N], refs):
        assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
    assert failed["n"] > 20
    e.runtime.cache.check()
    close_engine(e)


def test_prefetch_never_blocks_on_full_queue(tiny_spec, tiny_manifest):
    store = CountingStore(tiny_manifest, tiny_spec.path, delay_s=0.05)
    l = tiny_spec.moe_layers[0]
    dest = store.alloc(l, 8)
    io = IOPool(store, dest, workers=1, queue_limit=2)
    t0 = time.perf_counter()
    got = [io.submit(l, e, e, "prefetch") for e in range(6)]
    assert time.perf_counter() - t0 < 0.03, "prefetch submit blocked"
    assert sum(f is None for f in got) >= 4 and io.dropped_full >= 4
    io.close()
