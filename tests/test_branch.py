"""Rolling speculation (engine/runtime/branch.py): same tokens, logits, routes and router weights as fully resident execution, same cache
bookkeeping as the normal loop, for right and wrong guesses, every kind of KV cache, and failing reads."""

import gc
import sys

import mlx.core as mx
import numpy as np
import pytest

from engine.cache.manager import CacheConfig
from engine.runtime.branch import rollback
from engine.runtime.engine import build_engine, close_engine, generate
from engine.runtime.kv import make_kv
from tests.test_activation import lens  # noqa: F401  (fixture)
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same

pytestmark = pytest.mark.synthetic

N = 12


@pytest.fixture(scope="module")
def refs(tiny_engines):
    return [generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK) for p in PROMPTS[:N]]


def _engine(tiny_spec, tiny_manifest, slots, **kw):
    kw.setdefault("wait_mode", "block")
    cfg = CacheConfig(slots, 16, policy="lru", phase_mode="separate", prefetch_slots=6 if kw.get("predictor") is not None else 0)
    return build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=cfg, prefetch_m=3, **kw)


def _clean(e):
    e.runtime.cache.check()
    assert not e.runtime.pending and not e.runtime.cache.pins


# 80 routed experts. 8 slots: guesses are nearly always wrong; 40: mixed; 80: all right once warm.
@pytest.mark.parametrize("slots", [8, 40, 80])
@pytest.mark.parametrize("gate,predict,early,wait,queue,mb", [
    ("always", False, None, "block", False, None), ("always", False, None, "warm", True, 1 << 20), ("always", True, True, "warm", True, None),
    ("predicted", True, True, "warm", True, 1 << 20), ("predicted", True, False, "block", False, None)])
def test_bit_exact(tiny_spec, tiny_manifest, refs, lens, slots, gate, predict, early, wait, queue, mb):  # noqa: F811
    e = _engine(tiny_spec, tiny_manifest, slots, predictor=lens if predict else None, prefetch_early=early, wait_mode=wait, speculate=gate,
                warm_queue=queue, decode_buffer_mb=mb, decode_switch_us=20 if queue else None)
    try:
        for p, ref in zip(PROMPTS[:N], refs):
            assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
            _clean(e)
        st = e.runtime.stats
        if gate == "always":
            assert st.spec_layers == N * (NEW_TOKENS - 1) * len(tiny_spec.moe_layers)
        assert slots == 8 or st.spec_hits > 0
        assert slots == 80 or gate == "predicted" or st.spec_hits < st.spec_layers
    finally:
        close_engine(e)


@pytest.mark.parametrize("gate", [None, "always"])
def test_cache_sees_the_same_accesses_as_the_normal_loop(tiny_spec, tiny_manifest, gate):
    from engine.runtime.branch import RollingDecode

    a, b = _engine(tiny_spec, tiny_manifest, 30), _engine(tiny_spec, tiny_manifest, 30, speculate="always")
    b.rolling = RollingDecode(b.runtime, gate=gate, build_early=gate is None)
    try:
        for p in PROMPTS[:N]:
            assert_same(generate(b, p, NEW_TOKENS, prefill_chunk=CHUNK), generate(a, p, NEW_TOKENS, prefill_chunk=CHUNK))
            assert a.runtime.cache.stats == b.runtime.cache.stats
            assert a.runtime.cache.where == b.runtime.cache.where          # same experts in the same slots
        for f in ("calls", "experts_requested", "demand_reads", "bytes_read", "pool_calls"):
            assert getattr(a.runtime.stats, f) == getattr(b.runtime.stats, f), f
    finally:
        close_engine(a)
        close_engine(b)


@pytest.mark.parametrize("name", ["bf16", "int8+swa", "int4-g64+swa", "tq4", "tq4k3v+swa"])
@pytest.mark.parametrize("n0", [1, 20, 33, 40, 300])
def test_rollback_leaves_every_kv_cache_as_if_nothing_happened(tiny_engines, name, n0):
    """Before every real token a garbage token is written and rolled back: across the window's edge (33), its wrap-around, the trim
    after a prompt longer than the window, and the growth step (256)."""
    lm = tiny_engines["resident"].lm
    a, b = make_kv(lm, name), make_kv(lm, name)
    rng = np.random.default_rng(n0)
    kv = lambda n: tuple(mx.array(rng.standard_normal((1, 2, n, 64)).astype(np.float32)).astype(mx.bfloat16) for _ in range(2))
    flat = lambda o: [y for x in o for y in (x if isinstance(x, tuple) else (x,))]
    for ca, cb in list(zip(a, b))[:2]:                    # one full-attention and one sliding-window layer
        k, v = kv(n0)
        mx.eval(flat(ca.update_and_fetch(k, v)), flat(cb.update_and_fetch(k, v)))
        for t in range(270 if n0 == 1 else 80):
            if t % 3 != 2:                                # also: no rollback, and twice in a row
                for _ in range(1 + t % 2):
                    mx.async_eval(flat(cb.update_and_fetch(*kv(1))))
                    rollback(cb)
            k, v = kv(1)
            x, y = flat(ca.update_and_fetch(k, v)), flat(cb.update_and_fetch(k, v))
            assert all(mx.array_equal(p, q).item() for p, q in zip(x, y)), t
            assert ca.offset == cb.offset


@pytest.mark.parametrize("name", ["int8+swa", "tq4+swa"])
def test_compressed_kv_gives_the_normal_loops_outputs(tiny_spec, tiny_manifest, name):
    a, b = _engine(tiny_spec, tiny_manifest, 40, kv=name), _engine(tiny_spec, tiny_manifest, 40, kv=name, speculate="always")
    try:
        for p in PROMPTS[:6]:
            assert_same(generate(b, p, NEW_TOKENS, prefill_chunk=CHUNK), generate(a, p, NEW_TOKENS, prefill_chunk=CHUNK))
        assert 0 < b.runtime.stats.spec_hits < b.runtime.stats.spec_layers
    finally:
        close_engine(a)
        close_engine(b)


def test_long_decode_past_the_growth_step(tiny_spec, tiny_manifest, tiny_engines):
    e = _engine(tiny_spec, tiny_manifest, 40, speculate="always")
    try:
        assert_same(generate(e, PROMPTS[0], 300, prefill_chunk=CHUNK), generate(tiny_engines["resident"], PROMPTS[0], 300, prefill_chunk=CHUNK))
    finally:
        close_engine(e)


@pytest.mark.parametrize("gate", ["predicted", "always"])
def test_failed_prefetches_fall_back_to_demand_reads(tiny_spec, tiny_manifest, refs, lens, gate):  # noqa: F811
    e = _engine(tiny_spec, tiny_manifest, 30, predictor=lens, speculate=gate)
    run, n = e.runtime.io._run, [0]

    def flaky(layer, expert, slot, kind, t):
        if kind == "prefetch":
            n[0] += 1
            if n[0] % 3 == 0:
                raise OSError("injected")
        return run(layer, expert, slot, kind, t)

    e.runtime.io._run = flaky
    try:
        for p, ref in zip(PROMPTS[:N], refs):
            assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
            _clean(e)
        assert n[0] > 10 and e.runtime.stats.spec_hits > 0
    finally:
        close_engine(e)


def test_failed_demand_read_raises_and_leaves_nothing_pinned(tiny_spec, tiny_manifest):
    from tests.test_memory_leaks import _no_hooks

    e = _engine(tiny_spec, tiny_manifest, 8, speculate="always", decode_switch_us=20)
    run, n = e.runtime.io._run, [0]

    def flaky(layer, expert, slot, kind, t):
        n[0] += 1
        if n[0] == 9:
            raise OSError("injected")
        return run(layer, expert, slot, kind, t)

    e.runtime.io._run = flaky
    try:
        with pytest.raises(OSError, match="injected"):
            generate(e, PROMPTS[0], NEW_TOKENS, prefill_chunk=CHUNK)
        _clean(e)
        assert sys.getswitchinterval() > 1e-3
        assert _no_hooks(tiny_spec, e.lm)
    finally:
        close_engine(e)


def test_memory_is_flat_and_the_option_is_off_by_default(tiny_spec, tiny_manifest, lens):  # noqa: F811
    interval = sys.getswitchinterval()
    limit = mx.config.get("MLX_MAX_MB_PER_BUFFER", -1)     # MLX remembers its default at first use, so compare, do not assume
    e = _engine(tiny_spec, tiny_manifest, 30, predictor=lens)
    assert e.rolling is None and not e.runtime.warm_queue and e.decode_buffer_mb is None and e.decode_switch_us is None
    close_engine(e)
    e = _engine(tiny_spec, tiny_manifest, 30, predictor=lens, speculate="always", warm_queue=True, decode_buffer_mb=1 << 20, wait_mode="warm",
                decode_switch_us=20)
    active = []
    for i in range(20):
        generate(e, PROMPTS[i % N], 12, prefill_chunk=CHUNK)
        gc.collect()                                       # leftovers of earlier tests may go at any moment
        active.append(mx.get_active_memory())
    close_engine(e)
    assert max(active[4:]) - min(active[4:]) < 2**20, active
    assert limit in (-1, mx.config.get("MLX_MAX_MB_PER_BUFFER", -1)) and mx.config.get("MLX_MAX_MB_PER_BUFFER", -1) < 1 << 20, "the limit must not leak out of decode"
    assert sys.getswitchinterval() == interval
