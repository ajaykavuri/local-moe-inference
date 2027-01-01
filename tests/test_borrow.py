"""Prompts read into rows that the expert cache lends (CacheRuntime.lend, LayerMajorPrefill.borrow): same outputs, and nothing lost, leaked or left lent."""

import gc
import weakref

import mlx.core as mx
import numpy as np
import pytest

from engine.cache.manager import CacheConfig, SlotCache
from engine.runtime.engine import build_engine, close_engine, generate
from engine.runtime.gated import GatedDecode
from engine.runtime.prefill import Cancelled
from engine.runtime.speculative import generate_speculative
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS
from tests.test_gated import FAST
from tests.test_lookahead import look  # noqa: F401  (fixture)
from tests.test_activation import lens  # noqa: F401  (fixture)
from tests.test_speculative import Scripted, _same_logits

pytestmark = pytest.mark.synthetic


@pytest.fixture(scope="module")
def refs(tiny_engines):
    return [generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK) for p in PROMPTS[:16]]


def _engine(tiny_spec, tiny_manifest, slots, **kw):
    e = build_engine(tiny_spec, "cached", tiny_manifest, wait_mode="block",
                     cache_cfg=CacheConfig(slots, 32, policy=kw.pop("policy", "tinylfu"), phase_mode="separate", prefetch_slots=24 if "lookahead" in kw else 0), **kw)
    e.prefiller.borrow(True)
    return e


def _clean(e, slots):
    rt = e.runtime
    rt.cache.check()
    assert not rt.lent and rt.cfg.capacity_slots == slots and not rt.cache.pins and not rt.pending
    assert e.prefiller.window.state == ["free", "free"] and all(v is None for v in e.prefiller.window.pool.host.values())
    assert not e.prefiller.own.pool.nbytes


def test_shrinking_moves_only_what_is_in_the_way():
    c = SlotCache(CacheConfig(40, 8, policy="lru", phase_mode="separate", prefetch_slots=4), [0, 1, 2], 32)
    rng = np.random.default_rng(0)
    for _ in range(60):
        c.access(int(rng.integers(0, 3)), np.unique(rng.integers(0, 32, 4)), "decode")
        c.release()
    before = dict(c.where)
    moves = c.resize(25, renumber=False)
    c.check()
    assert c.cfg.total_slots == 37 and len(c.where) == 25 and set(c.where) <= set(before)
    for k, (_, slot) in c.where.items():
        old = before[k][1]
        assert slot < 37 and (slot == old if old < 37 else moves[old] == slot)
    assert all(old >= 37 for old in moves)
    where = dict(c.where)
    c.resize(40)
    c.check()
    assert c.where == where and len(c.free) == 52 - 25


@pytest.mark.parametrize("slots", [32, 50, 90])
@pytest.mark.parametrize("policy", ["lru", "tinylfu", "2q"])
def test_bit_exact(tiny_spec, tiny_manifest, refs, look, slots, policy):  # noqa: F811
    """32 slots: every prompt takes the whole cache. 90: all experts fit, and those that stay have to be right after they were moved."""
    e = _engine(tiny_spec, tiny_manifest, slots, policy=policy, lookahead=look((0.0, 0.0)), **{k: v for k, v in FAST.items() if k != "wait_mode"})
    e.gates = GatedDecode(e.runtime, lead=8, threaded=True)
    try:
        for i, (p, ref) in enumerate(zip(PROMPTS[:16], refs)):
            _same_logits(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
            _clean(e, slots)
            d = Scripted(i)
            d.script(ref.tokens)
            _same_logits(generate_speculative(e, p, NEW_TOKENS, d, k=5, prefill_chunk=CHUNK, lean=True), ref)
            _clean(e, slots)
        assert slots == 32 or e.runtime.cache.stats["decode"].hits > 0
    finally:
        close_engine(e)


def test_stopped_and_failed_prompts_give_the_rows_back(tiny_spec, tiny_manifest, refs):
    e = _engine(tiny_spec, tiny_manifest, 60)
    try:
        generate(e, PROMPTS[1], NEW_TOKENS, prefill_chunk=CHUNK)
        for stop_at in (0, 2, 4):
            asked = iter(range(100))
            e.prefiller.cancel = lambda: next(asked) == stop_at
            with pytest.raises(Cancelled):
                generate(e, PROMPTS[2], NEW_TOKENS, prefill_chunk=CHUNK)
            e.prefiller.cancel = None
            _clean(e, 60)
            _same_logits(generate(e, PROMPTS[3], NEW_TOKENS, prefill_chunk=CHUNK), refs[3])
        io = e.prefiller.window.io
        run = io._run

        def broken(*a):
            raise OSError("injected")

        io._run = broken
        e.runtime.resize(40)                                       # a small cache: the prompt has to read
        with pytest.raises(OSError):
            generate(e, PROMPTS[4], NEW_TOKENS, prefill_chunk=CHUNK)
        io._run = run
        _clean(e, 40)
        _same_logits(generate(e, PROMPTS[4], NEW_TOKENS, prefill_chunk=CHUNK), refs[4])
    finally:
        close_engine(e)


def test_switching_back_resizing_and_memory(tiny_spec, tiny_manifest, refs):
    """Own buffers and lent rows in turn, the pool replaced in between: old pools are freed, and memory is flat."""
    e = _engine(tiny_spec, tiny_manifest, 60)
    rt, active, old = e.runtime, [], []
    try:
        for i in range(12):
            e.prefiller.borrow(i % 3 != 2)
            rt.resize(60 if i % 2 else 45)
            _same_logits(generate(e, PROMPTS[i], NEW_TOKENS, prefill_chunk=CHUNK), refs[i])
            old.append([weakref.ref(h) for h in rt.pool.host.values()])
            gc.collect()
            mx.clear_cache()
            if i % 6 == 5:
                active.append(mx.get_active_memory())
        rt.resize(33)
        gc.collect()
        assert not any(r() is not None for refs_ in old for r in refs_)
        assert max(active) - min(active) < 2**20, active
        rt.lend(32)
        with pytest.raises(RuntimeError, match="lent"):
            rt.lend(1)
        with pytest.raises(RuntimeError, match="uses some"):
            rt.resize(50)
        rt.take_back()
        with pytest.raises(RuntimeError, match="cannot lend"):
            rt.lend(34)
    finally:
        close_engine(e)
