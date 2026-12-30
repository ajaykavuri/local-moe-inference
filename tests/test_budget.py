"""Adaptive expert-cache budget (Sprint 3 items 4 and 5; synthetic half of S3.5) on flint-tiny: resizing keeps outputs bit-exact,
really frees memory, never touches pinned or in-flight slots, and the manager follows its thresholds."""

import mlx.core as mx
import numpy as np
import pytest

from engine.cache.manager import CacheConfig, SlotCache
from engine.runtime.budget import LEAN_MLX_CACHE, BudgetConfig, BudgetManager
from engine.runtime.engine import DEFAULT_MLX_CACHE_LIMIT, build_engine, close_engine, generate
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same

pytestmark = pytest.mark.synthetic


# ------------------------------------------------------------------------------- SlotCache.resize
def _filled(cap=10, policy="lru"):
    c = SlotCache(CacheConfig(cap, 4, policy=policy, prefetch_slots=3), [1, 2], 16)
    for t, (l, e) in enumerate([(1, 0), (1, 1), (2, 0), (2, 5), (1, 2), (1, 3), (2, 7), (1, 0), (2, 9), (1, 4)]):
        c.access(l, [e], "decode")
        c.release()
    c.prefetch_reserve(1, 9)
    c.prefetch_done(1, 9)
    return c


def test_grow_keeps_every_slot():
    c = _filled()
    before = dict(c.where)
    keep = c.resize(16)
    assert c.where == before and keep == {s: s for _, s in before.values()}
    assert c.cfg.capacity_slots == 16 and c.cfg.total_slots == 23
    c.check()
    for e in range(10, 16):                 # the new slots are usable
        c.access(2, [e], "decode")
        c.release()
    c.check()


@pytest.mark.parametrize("policy", ["lru", "2q", "tinylfu", "lrfu"])
def test_shrink_evicts_victims_and_compacts(policy):
    c = _filled(policy=policy)
    order = []
    while True:          # the order the policy itself would evict in
        v = c._part[1].policy.victim(set(order))
        if v is None:
            break
        order.append(v)
    keep = c.resize(4)
    assert c.counts() == {"cache": 4, "ring": 0, "prefetch": 0}
    assert set(c.where) == set(order[-4:]), "the policy's last four victims stay"
    assert sorted(s for _, s in c.where.values()) == [0, 1, 2, 3]
    assert sorted(keep.values()) == [0, 1, 2, 3]
    c.check()
    assert c.cfg.total_slots == 4 + 4 + 3
    c.resize(0)
    assert not c.where
    c.check()


def test_resize_refuses_pins_and_inflight():
    c = _filled()
    c.access(1, [0], "decode")
    with pytest.raises(RuntimeError, match="pinned"):
        c.resize(2)
    c.release()
    c.prefetch_reserve(2, 11)
    with pytest.raises(RuntimeError, match="in flight"):
        c.resize(2)


# ------------------------------------------------------------------------------- engine resizes
class Script:
    """Fake memory readings: a list of available bytes, one per tick (the last one repeats); clock advances 1 s per tick."""

    def __init__(self, avail, pressure=None):
        self.avail, self.pressure, self.i = list(avail), pressure or {}, 0

    def __call__(self):
        a = self.avail[min(self.i, len(self.avail) - 1)]
        p = self.pressure.get(self.i, 1)
        self.i += 1
        return {"available": a, "pressure": p, "swap_used": 0, "kernel_free_pct": 50, "footprint": 0}

    def clock(self):
        return float(self.i)


def _cfg(nb, **kw):
    d = dict(min_bytes=4 * nb, max_bytes=60 * nb, low_bytes=10 * nb, target_bytes=20 * nb, high_bytes=30 * nb, grow_after_s=2,
             cooldown_s=3, min_step_bytes=2 * nb)
    d.update(kw)
    return BudgetConfig(**d)


@pytest.fixture(scope="module")
def refs(tiny_engines):
    return [generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK, keep_kv=False) for p in PROMPTS[:14]]


@pytest.mark.parametrize("order", ["chunk", "layer"])
def test_outputs_stay_bit_exact_through_resizes(tiny_spec, tiny_manifest, refs, order):
    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(30, 16, policy="tinylfu", phase_mode="separate"),
                     prefill_order=order)
    nb = e.runtime.pool.expert_nbytes
    rng = np.random.default_rng(0)
    probe = Script(rng.choice([5 * nb, 15 * nb, 25 * nb, 80 * nb], size=2000, p=[0.25, 0.25, 0.2, 0.3]))
    e.budget = BudgetManager(e, _cfg(nb, grow_after_s=0, cooldown_s=1), probe=probe, clock=probe.clock)
    sizes = []
    for p, ref in zip(PROMPTS[:14], refs):
        assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
        sizes.append(e.runtime.cfg.capacity_slots)
        e.runtime.cache.check()
    acts = [x["action"] for x in e.budget.log]
    assert acts.count("shrink") >= 5 and acts.count("grow") >= 5, acts
    assert all(4 <= x["cache_bytes"] // nb <= 60 for x in e.budget.log)
    assert e.runtime.stats.restore_reads > 0 and e.runtime.pool.n_slots == e.runtime.cfg.total_slots
    close_engine(e)


def test_shrink_returns_memory_and_cycles_do_not_leak(tiny_spec, tiny_manifest):
    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(80, 16, phase_mode="separate"), prefill_order="chunk")
    rt, nb = e.runtime, e.runtime.pool.expert_nbytes
    generate(e, PROMPTS[0], 8, prefill_chunk=CHUNK)
    mx.synchronize()
    full = mx.get_active_memory()
    rt.resize(10)
    small = mx.get_active_memory()
    assert full - small >= 0.9 * 70 * nb, (full, small)
    peaks = []
    for i in range(12):
        mx.reset_peak_memory()
        base = mx.get_active_memory()
        rt.resize(10 if i % 2 else 80)
        generate(e, PROMPTS[i], 4, prefill_chunk=CHUNK)
        peaks.append(mx.get_peak_memory() - base)
        rt.cache.check()
    rt.resize(10)
    mx.synchronize()
    assert abs(mx.get_active_memory() - small) < 2 * nb, "memory after grow/shrink cycles must come back"
    # neither direction ever holds the old and the new pool at once: the peak never exceeds the larger of the two (+ staging slack)
    for a_, b_ in ((80, 5), (5, 80), (10, 60)):
        rt.resize(a_)
        generate(e, PROMPTS[1], 4, prefill_chunk=CHUNK)
        mx.synchronize()
        base = mx.get_active_memory() - rt.pool.nbytes
        mx.reset_peak_memory()
        rt.resize(b_)
        assert mx.get_peak_memory() <= base + max(a_, b_ + 16) * nb + 2 * nb, (a_, b_)
        rt.cache.check()
    close_engine(e)


def test_idle_staging_buffers_go_first_and_come_back(tiny_spec, tiny_manifest, refs):
    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(30, 16, phase_mode="separate"), prefill_order="layer")
    nb, stage = e.runtime.pool.expert_nbytes, e.prefiller.stage
    size = stage.pool.nbytes
    assert size == 2 * tiny_spec.num_experts * nb
    # a little short (below `low`, but releasing the buffers brings it back above): only the buffers go
    probe = Script([15 * nb, 9 * nb, 15 * nb])
    e.budget = BudgetManager(e, _cfg(nb), probe=probe, clock=probe.clock)
    mx.synchronize()
    base = mx.get_active_memory()
    assert_same(generate(e, PROMPTS[0], NEW_TOKENS, prefill_chunk=CHUNK), refs[0])
    assert [x["action"] for x in e.budget.log if x["action"] != "hold"] == ["release_staging"]
    assert stage.pool.nbytes == 0 and e.runtime.cfg.capacity_slots == 30
    mx.synchronize()
    assert base - mx.get_active_memory() >= 0.9 * size, "the memory really comes back"
    # the next prompts allocate them again, outputs unchanged
    e.budget.probe = probe = Script([200 * nb])
    for p, ref in zip(PROMPTS[1:4], refs[1:4]):
        assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
        assert stage.pool.nbytes == size
    # before a prompt, the memory the buffers will take back counts as gone
    stage.unload()
    e.runtime.resize(30)
    m = e.budget = BudgetManager(e, _cfg(nb), probe=Script([20 * nb]), clock=lambda: 0.0)
    assert m.tick(where="decode") is None
    assert m.tick(where="request")["action"] == "shrink"
    # at the minimum and still short: a prompt runs with one buffer, same outputs; with memory back, two again
    probe = Script([4 * nb])
    e.budget = BudgetManager(e, _cfg(nb), probe=probe, clock=probe.clock)
    for i in range(4, 9):          # long and short prompts
        assert_same(generate(e, PROMPTS[i], NEW_TOKENS, prefill_chunk=CHUNK), refs[i])
        assert e.prefiller.lean and stage.pool.nbytes == size // 2, "one buffer, kept between prompts"
    assert e.runtime.cfg.capacity_slots == 4
    limit = mx.set_cache_limit(2**20)
    mx.set_cache_limit(limit)
    assert limit == LEAN_MLX_CACHE
    e.budget.probe = Script([200 * nb])
    assert_same(generate(e, PROMPTS[9], NEW_TOKENS, prefill_chunk=CHUNK), refs[9])
    assert not e.prefiller.lean and stage.pool.nbytes == size
    assert mx.set_cache_limit(limit := mx.set_cache_limit(0)) == 0 and limit == DEFAULT_MLX_CACHE_LIMIT
    # in use: refuse
    stage.pool.load()
    stage.begin(0, tiny_spec.moe_layers[0])
    with pytest.raises(RuntimeError, match="in use"):
        stage.unload()
    stage.reset()
    e.budget = None
    close_engine(e)


# ------------------------------------------------------------------------------- the manager's decisions
class FakeEngine:
    """Only what the manager touches. Like the real system, available memory rises when the cache shrinks: available = outside[t] - cache."""

    def __init__(self, slots, nb, outside, pressure=None, swap=None):
        from types import SimpleNamespace

        self.kv, self.lm, self.sizes, self.nb, self.i = None, None, [], nb, 0
        self.outside, self.pressure, self.swap = list(outside), pressure or {}, swap or {}

        def resize(n):
            self.sizes.append(n)
            self.runtime.cfg.capacity_slots = n
            return {}

        self.runtime = SimpleNamespace(pool=SimpleNamespace(expert_nbytes=nb), cfg=SimpleNamespace(capacity_slots=slots), resize=resize)

    def probe(self):
        # `outside` is in slots
        o = self.outside[min(self.i, len(self.outside) - 1)]
        r = {"available": (o - self.runtime.cfg.capacity_slots) * self.nb, "pressure": self.pressure.get(self.i, 1),
             "swap_used": self.swap.get(self.i, 0), "kernel_free_pct": 50, "footprint": 0}
        self.i += 1
        return r

    def clock(self):
        return float(self.i)


def _manager(eng, **kw):
    return BudgetManager(eng, _cfg(eng.nb, **kw), probe=eng.probe, clock=eng.clock)


def test_manager_shrinks_at_once_and_grows_only_after_a_wait():
    nb = 10**8
    # 40 slots of cache, 65 of room in all (25 available: hold). Another app takes memory (room 30), then frees it again (room 80).
    eng = FakeEngine(40, nb, [65] * 2 + [30] * 4 + [80] * 8)
    m = _manager(eng)
    for _ in range(14):
        m.tick()
    assert eng.sizes[0] == 10, "available 30 - 40 = -10 < low: shrink so that target 20 is left -> 10 slots"
    assert eng.sizes[1] == 60, "then grow so that 20 is left of 80"
    shrink_t, grow_t = (next(x["t"] for x in m.log if x["action"] == a) for a in ("shrink", "grow"))
    above = next(x["t"] for x in m.log if x["available"] > 30 * nb)
    assert grow_t - above >= 2 and grow_t - shrink_t >= 3, "grow waits for grow_after_s and cooldown_s"
    assert len(eng.sizes) == 2, "and then holds: available is back at the target"


def test_manager_respects_the_limits():
    nb = 10**8
    eng = FakeEngine(40, nb, [1] * 6)               # almost no memory at all
    m = _manager(eng)
    for _ in range(6):
        m.tick()
    assert eng.sizes == [4], "never below min_bytes, and no further shrink once at the minimum"
    eng = FakeEngine(10, nb, [500] * 12)            # all the memory in the world
    m = _manager(eng, cooldown_s=0)
    for _ in range(12):
        m.tick()
    assert eng.sizes == [60], "never above max_bytes"


def test_shrinking_under_pressure_reaches_the_minimum():
    """A quarter of a small cache is less than min_step. That last step was skipped, which left the cache stuck above its minimum
    (0.83 GB instead of 0.5) while the system was swapping."""
    nb = 10**7
    eng = FakeEngine(330, nb, [900] * 60, pressure={i: 2 for i in range(60)})
    m = BudgetManager(eng, BudgetConfig(min_bytes=50 * nb, max_bytes=830 * nb), probe=eng.probe, clock=eng.clock)
    for _ in range(60):
        m.tick()
    assert eng.sizes[-1] == 50, eng.sizes
    assert all(a - b >= 25 or b == 50 for a, b in zip([330] + eng.sizes, eng.sizes)), "steps of at least 0.25 GB until the minimum"


def test_default_thresholds_act_before_the_kernel_warns():
    """Another app takes 0.3 GB/s; macOS would warn at 2.7 GB available. The cache must make room before that, on our own reading."""
    nb = 10**7
    eng = FakeEngine(700, nb, [1150 - 30 * i for i in range(24)])
    m = BudgetManager(eng, BudgetConfig(), probe=eng.probe, clock=eng.clock)
    for _ in range(24):
        m.tick()
    shrinks = [e for e in m.log if e["action"] == "shrink"]
    assert len(shrinks) >= 2 and all(e["pressure"] == 1 for e in shrinks)
    assert min(e["available"] for e in m.log) > 2.69e9, "never as low as the level where the warnings came"


def test_pressure_and_swap_growth_count_as_shortage():
    nb = 10**8
    eng = FakeEngine(40, nb, [70] * 6, pressure={i: 2 for i in range(1, 6)})   # 30 available, but the kernel reports "warn"
    m = _manager(eng)
    for _ in range(6):
        m.tick()
    assert eng.sizes[0] == 30, "a quarter of the cache, though our own estimate saw no shortage"
    assert len(eng.sizes) == 3, "at most one such shrink every 2 s"
    eng = FakeEngine(40, nb, [70] * 4, swap={2: 200 * 2**20})    # swap grows by 200 MB between two ticks
    m = _manager(eng)
    for _ in range(3):
        m.tick()
    assert eng.sizes and m.log[-1]["swap_grew"]
    with pytest.raises(ValueError):
        BudgetConfig(low_bytes=5, target_bytes=4, high_bytes=6)


def test_kv_fallback_only_at_the_minimum_and_only_if_configured(tiny_spec, tiny_manifest):
    from engine.runtime.kv import CompressedKVCache, kv_nbytes

    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(30, 16, phase_mode="separate"), prefill_order="layer")
    nb = e.runtime.pool.expert_nbytes
    p = PROMPTS[5] * 3
    for fallback in (None, "int8"):
        e.kv = None
        e.runtime.resize(30)
        probe = Script([2 * nb])                       # always short
        e.budget = BudgetManager(e, _cfg(nb, kv_fallback=fallback), probe=probe, clock=probe.clock)
        g = generate(e, p, 12, prefill_chunk=CHUNK, keep_kv=True)
        acts = [x["action"] for x in e.budget.log if x["action"] in ("shrink", "grow", "compress_kv")]
        assert acts[0] == "shrink" and e.runtime.cfg.capacity_slots == 4
        compressed = [type(c) is CompressedKVCache for c in g.kv]
        if fallback is None:
            assert "compress_kv" not in acts and not any(compressed)
        else:
            assert acts.count("compress_kv") == 1 and acts.index("compress_kv") > acts.index("shrink")
            assert any(compressed)
            info = next(x for x in e.budget.log if x["action"] == "compress_kv")
            assert info["kv_after"] < info["kv_before"]
            assert generate(e, PROMPTS[6], 4, prefill_chunk=CHUNK, kv=g.kv).tokens       # the conversation goes on
            e.budget.probe = Script([60 * nb])                                            # memory comes back
            for _ in range(3):
                e.budget.tick()
            assert e.kv is None and not e.budget.kv_compressed, "new conversations use the default format again"
    e.budget = None
    close_engine(e)
