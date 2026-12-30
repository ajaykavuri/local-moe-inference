"""Gated decoding (engine/runtime/gated.py): the GPU waits for the host inside a kernel. Same bits as fully resident execution, same cache
bookkeeping as the normal loop, and no way to hang: gates that give up, failing reads and errors of the host all end the pass quickly."""

import gc
import time

import mlx.core as mx
import numpy as np
import pytest

from engine.cache.manager import CacheConfig
from engine.runtime.engine import build_engine, close_engine, generate
from engine.runtime.speculative import CopyDrafter, SelfDrafter, StallDrafter, generate_speculative
from tests.test_activation import lens  # noqa: F401  (fixture)
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same
from tests.test_lookahead import look  # noqa: F401  (fixture)
from tests.test_speculative import Scripted, _same_logits

pytestmark = pytest.mark.synthetic

N = 12
FAST = dict(warm_queue=True, decode_buffer_mb=1 << 20, decode_switch_us=20, wait_mode="warm")


@pytest.fixture(scope="module")
def refs(tiny_engines):
    return [generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK) for p in PROMPTS[:N]]


def _engine(tiny_spec, tiny_manifest, slots, gates=3, **kw):
    kw.setdefault("wait_mode", "block")
    pf = kw.pop("prefetch_slots", 24 if {"predictor", "lookahead"} & set(kw) else 0)
    return build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(slots, 32, policy="lru", phase_mode="separate", prefetch_slots=pf),
                        prefetch_m=3, gates=gates, **kw)


def _clean(e):
    e.runtime.cache.check()
    assert not e.runtime.pending and not e.runtime.cache.pins and not e.runtime.gated


# 80 routed experts. 8 slots: nearly every layer reads; 80: none once warm.
@pytest.mark.parametrize("slots", [8, 40, 80])
@pytest.mark.parametrize("gates,predict,options", [(1, None, {}), (2, None, FAST), (2, "early", FAST), (2, "late", {}), (2, "look", FAST), (3, "look", {}),
                                                   (9, "look", FAST)])
def test_bit_exact(tiny_spec, tiny_manifest, refs, lens, look, slots, gates, predict, options):  # noqa: F811
    kw = {None: {}, "early": dict(predictor=lens, prefetch_early=True), "late": dict(predictor=lens, prefetch_early=False), "look": dict(lookahead=look((0.0, 0.0)))}[predict]
    e = _engine(tiny_spec, tiny_manifest, slots, gates, **kw, **options)
    try:
        for p, ref in zip(PROMPTS[:N], refs):
            _same_logits(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
            _clean(e)
        assert e.gates.passes == N * (NEW_TOKENS - 1) and e.gates.failures == 0
    finally:
        close_engine(e)


def test_cache_sees_the_same_accesses_as_the_normal_loop(tiny_spec, tiny_manifest):
    a, b = _engine(tiny_spec, tiny_manifest, 30, 0), _engine(tiny_spec, tiny_manifest, 30, 2)
    try:
        for p in PROMPTS[:N]:
            assert_same(generate(b, p, NEW_TOKENS, prefill_chunk=CHUNK), generate(a, p, NEW_TOKENS, prefill_chunk=CHUNK))
            assert a.runtime.cache.stats == b.runtime.cache.stats and a.runtime.cache.where == b.runtime.cache.where
        for f in ("calls", "experts_requested", "demand_reads", "bytes_read", "pool_calls"):
            assert getattr(a.runtime.stats, f) == getattr(b.runtime.stats, f), f
    finally:
        close_engine(a)
        close_engine(b)


@pytest.mark.parametrize("k, head_start, predict", [(1, False, False), (4, False, True), (7, False, False), (7, True, True)])
@pytest.mark.parametrize("give_up", [False, True])
def test_drafting(tiny_spec, tiny_manifest, refs, look, k, head_start, predict, give_up):  # noqa: F811
    """Every accepted length; with `give_up`, every other pass fails and has to be taken back."""
    e, seen = _engine(tiny_spec, tiny_manifest, 20, **FAST, **(dict(lookahead=look((0.0, 0.0))) if predict else {})), set()
    drive = e.gates.drive

    def flaky(*a, **kw):
        e.gates.spins = 0 if give_up and e.gates.passes % 2 else 2_000_000
        return drive(*a, **kw)

    e.gates.drive = flaky
    try:
        for i, (p, ref) in enumerate(zip(PROMPTS, refs)):
            d = Scripted(i, capture=(1, 4))
            d.script(ref.tokens)
            g = generate_speculative(e, p, NEW_TOKENS, d, k=k, prefill_chunk=CHUNK, head_start=head_start)
            _same_logits(g, ref)
            seen |= {(a, b) for a, b, *_ in g.spec.log}
            _clean(e)
        assert {n for t, n in seen if t == k} == set(range(k + 1))
        assert e.gates.failures == (e.gates.passes // 2 if give_up else 0)
    finally:
        close_engine(e)


def test_other_drafters(tiny_spec, tiny_manifest, refs):
    e = _engine(tiny_spec, tiny_manifest, 40)
    try:
        for d in (CopyDrafter(), SelfDrafter(e)):
            for p, ref in zip(PROMPTS[:4], refs):
                _same_logits(generate_speculative(e, p, NEW_TOKENS, d, k=3, prefill_chunk=CHUNK), ref)
        with pytest.raises(ValueError, match="not with gates"):
            generate_speculative(e, PROMPTS[0], NEW_TOKENS, StallDrafter(e), k=1, prefill_chunk=CHUNK)
    finally:
        close_engine(e)


@pytest.mark.parametrize("kv", [None, "int8+swa", "tq4+swa"])
def test_gates_that_give_up(tiny_spec, tiny_manifest, tiny_engines, look, kv):  # noqa: F811
    """No tries at all: every pass fails, is taken back out of the attention caches (also when the window wraps) and repeated normally."""
    n = 80
    e, plain = _engine(tiny_spec, tiny_manifest, 30, lookahead=look((0.0, 0.0)), kv=kv), _engine(tiny_spec, tiny_manifest, 30, 0, kv=kv)
    e.gates.spins = 0
    try:
        for p in PROMPTS[:4]:
            _same_logits(generate(e, p, n, prefill_chunk=CHUNK), generate(plain, p, n, prefill_chunk=CHUNK))
            _clean(e)
        assert e.gates.failures == e.gates.passes == 4 * (n - 1)
    finally:
        close_engine(e)
        close_engine(plain)


def test_a_read_slower_than_the_gate_is_patient(tiny_spec, tiny_manifest, refs):
    e, slow = _engine(tiny_spec, tiny_manifest, 8), [0]
    e.gates.spins = 20_000                                 # ~5 ms
    run = e.runtime.io._run

    def sometimes(*a):
        slow[0] += 1
        if slow[0] % 200 == 0:
            time.sleep(0.05)
        return run(*a)

    e.runtime.io._run = sometimes
    try:
        for p, ref in zip(PROMPTS[:4], refs):
            _same_logits(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
            _clean(e)
        assert 0 < e.gates.failures < e.gates.passes
    finally:
        close_engine(e)


@pytest.mark.parametrize("speculative", [False, True])
def test_failed_demand_read_ends_the_pass_at_once(tiny_spec, tiny_manifest, refs, speculative):
    from tests.test_memory_leaks import _no_hooks

    e = _engine(tiny_spec, tiny_manifest, 8, **FAST)
    e.gates.spins = 40_000_000                             # ~10 s: nobody may wait for that
    run, go = e.runtime.io._run, lambda: generate_speculative(e, PROMPTS[0], NEW_TOKENS, CopyDrafter(), prefill_chunk=CHUNK) if speculative else generate(
        e, PROMPTS[0], NEW_TOKENS, prefill_chunk=CHUNK)

    def broken(*a):
        if e.gates.passes >= 3:
            raise OSError("injected")
        return run(*a)

    e.runtime.io._run = broken
    try:
        t = time.perf_counter()
        with pytest.raises(OSError, match="injected"):
            go()
        assert time.perf_counter() - t < 3
        _clean(e)
        assert _no_hooks(tiny_spec, e.lm)
        e.runtime.io._run = run
        _same_logits(go(), refs[0])
    finally:
        close_engine(e)


def test_off_by_default_memory_flat_and_options_checked(tiny_spec, tiny_manifest, look):  # noqa: F811
    e = _engine(tiny_spec, tiny_manifest, 30, lookahead=look((0.0, 0.0)), **FAST)
    ops, active = mx.config.get("MLX_MAX_OPS_PER_BUFFER", -1), []
    for i in range(20):
        generate(e, PROMPTS[i % N], 12, prefill_chunk=CHUNK)
        gc.collect()
        active.append(mx.get_active_memory())
    close_engine(e)
    assert max(active[4:]) - min(active[4:]) < 2**20, active
    assert mx.config.get("MLX_MAX_OPS_PER_BUFFER", -1) == ops or ops == -1
    e = _engine(tiny_spec, tiny_manifest, 30, 0)
    assert e.gates is None
    close_engine(e)
    with pytest.raises(ValueError):
        _engine(tiny_spec, tiny_manifest, 30, 2, speculate="always")
    with pytest.raises(ValueError):
        build_engine(tiny_spec, "offload", tiny_manifest, gates=2)


def test_the_answer_is_only_taken_when_complete(tiny_spec, tiny_manifest):
    """The flag alone does not open a gate: the slot words must carry the pass number too."""
    from engine.runtime.branch import Front
    from engine.runtime.gated import OPEN, SLOTS, GatedDecode

    e = _engine(tiny_spec, tiny_manifest, 30, 0)
    try:
        g, layer = GatedDecode(e.runtime, spins=2_000_000), tiny_spec.moe_layers[0]
        ids = mx.array([[[3, 5]]], dtype=mx.uint32)
        for gen in (1, 2, 70_000):
            g.gen = gen
            out = g._gate(Front(layer, layer, ids, ids, ids, ids, None))
            mx.async_eval(out)
            g.c[0, OPEN] = gen
            time.sleep(0.01)
            assert not (g.c[0, 16:18] == gen).any()
            g.c[0, SLOTS : SLOTS + 2] = np.array([7, 9 + gen % 5], np.uint32) | np.uint32((gen & 0xFFFF) << 16)
            assert np.array(out).tolist() == [[[7, 9 + gen % 5]]] and not g.failed()
    finally:
        close_engine(e)
