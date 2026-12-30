"""Prefetch several layers ahead: exact outputs, no leaked slots, pins or threads, demand reads first."""

import threading
import time

import numpy as np
import pytest

from cache.manager import CacheConfig
from prefetch.activation import LookaheadPredictor
from prefetch.lookahead_savings import SSD, A, B, Policy, simulate
from runtime.mlx.engine import build_engine, close_engine, generate
from storage.io.aio import PriorityIOPool
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same

pytestmark = pytest.mark.synthetic


@pytest.fixture(scope="module")
def look(tiny_engines, tiny_spec):
    """Each layer's own router as the map for every horizon, confident enough to issue a lot."""
    import mlx.core as mx

    mlps = [tiny_engines["resident"].lm.model.layers[l].mlp for l in tiny_spec.moe_layers]
    W = np.stack([np.array(m.gate.weight.astype(mx.bfloat16).view(mx.uint16)) for m in mlps])
    bias = np.stack([np.array(m.expert_bias.astype(mx.float32)) for m in mlps])
    L = len(mlps)

    def make(cuts, m=4):
        H = len(cuts)
        return LookaheadPredictor(np.stack([W] * H), np.zeros((H, *W.shape[:2]), np.float32), bias, np.tile([20.0, 0.5], (H, L, 1)),
                                  cuts=cuts, m=m, top_k=tiny_spec.top_k)

    return make


def _engine(tiny_spec, tiny_manifest, p, **kw):
    kw = {"wait_mode": "block", "lookahead_readers": 2, **kw}
    return build_engine(tiny_spec, "cached", tiny_manifest, lookahead=p,
                        cache_cfg=CacheConfig(8, 16, policy="tinylfu", phase_mode="separate", prefetch_slots=kw.pop("slots", 10)), **kw)


def _check(e, tiny_engines, prompts):
    for p in prompts:
        assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK))
        e.runtime.cache.check()
        assert not e.runtime.pending and not e.runtime.cache.pins and not e.runtime.cache.inflight and not e.runtime.cache.cancelled
        assert not e.runtime.io._heap or not e.runtime.io._prio, "reads left in the queue"


@pytest.mark.parametrize("cuts,slots,wait", [((0.0,), 10, "block"), ((0.0, 0.0), 10, "warm"), ((0.0, 0.3), 4, "block"), ((0.4, 0.4, 0.4), 12, "block")])
def test_outputs_are_bit_exact(tiny_spec, tiny_manifest, tiny_engines, look, cuts, slots, wait):
    H = min(len(cuts), len(tiny_spec.moe_layers) - 1)
    e = _engine(tiny_spec, tiny_manifest, look(cuts[:H]), slots=slots, wait_mode=wait)
    try:
        _check(e, tiny_engines, PROMPTS[:12])
        assert e.runtime.cache.prefetch["issued"] > 0 and e.runtime.cache.prefetch["used"] > 0
    finally:
        close_engine(e)
    assert not [t for t in threading.enumerate() if t.name.startswith("expert-prio-io")], "reader threads left behind"


def test_failed_and_slow_prefetches(tiny_spec, tiny_manifest, tiny_engines, look):
    e = _engine(tiny_spec, tiny_manifest, look((0.0, 0.0)))
    run, n = e.runtime.io._run, [0]

    def flaky(layer, expert, slot, kind, t):
        if kind == "prefetch":
            n[0] += 1
            if n[0] % 3 == 0:
                raise OSError("injected")
            if n[0] % 5 == 0:
                time.sleep(0.003)
        return run(layer, expert, slot, kind, t)

    e.runtime.io._run = flaky
    try:
        _check(e, tiny_engines, PROMPTS[:8])
        assert n[0] > 10
    finally:
        close_engine(e)


def test_resize_with_reads_queued(tiny_spec, tiny_manifest, tiny_engines, look):
    e = _engine(tiny_spec, tiny_manifest, look((0.0, 0.0)))
    sizes, n, queued = (20, 5, 12, 8), [0], [0]

    class Resizer:
        def tick(self, *a, where):
            n[0] += 1
            queued[0] += bool(e.runtime.pending)
            if n[0] % 3 == 0:
                e.runtime.resize(sizes[n[0] // 3 % 4])

    e.budget = Resizer()
    try:
        _check(e, tiny_engines, PROMPTS[:8])
        assert e.runtime.stats.resizes > 5 and queued[0] > 0
    finally:
        close_engine(e)


def test_candidates_follow_the_offline_formula(tiny_spec, look):
    """Stacked maps, wrap-around past the last layer, cutoffs."""
    import mlx.core as mx

    p = look((0.0, 0.0), m=3)
    L, E = p.bias.shape[0], p.bias.shape[2]
    x = mx.random.normal((1, 1, p.maps[0].shape[1])).astype(mx.bfloat16)
    lg = np.array(p.logits(L - 1, x))
    got = p.candidates(L - 1, lg)
    assert [t for t, _ in got] == [0, 1]
    sc = 1 / (1 + np.exp(-lg.reshape(2, E))) + p.bias[L - 1]
    for h, (_, c) in enumerate(got):
        assert [e for e, _ in c] == np.argsort(-sc[h], kind="stable")[:3].tolist()
        assert all(a[1] >= b[1] for a, b in zip(c, c[1:]))
    p.cuts = (0.0, 1.1)
    assert len(p.candidates(0, lg)[0][1]) == 3 and p.candidates(0, lg)[1][1] == []


def test_reads_are_served_by_priority():
    order, gate = [], threading.Event()

    class Store:
        def read_into(self, layer, expert, dest, slot):
            if expert == 99:
                gate.wait()
            order.append(expert)
            return type("S", (), {"bytes": 1})()

    io = PriorityIOPool(Store(), {}, workers=1, queue_limit=6)
    first = io.submit(0, 99, 0, "prefetch", (9,))
    while not first.running():
        time.sleep(0.001)
    far, near, moved, gone = (io.submit(0, e, 0, "prefetch", p) for e, p in ((1, (2, -0.9)), (2, (1, -0.5)), (3, (3, 0)), (4, (1, -1))))
    demand = io.submit(0, 5, 0)
    assert io.submit(0, 6, 0, "prefetch", (1,)) is None, "queue full: speculation is dropped"
    io.reprioritize(moved, io.DEMAND)
    assert io.cancel(gone) and gone.cancelled() and not io.cancel(first)
    gate.set()
    for f in (first, far, near, moved, demand):
        f.result(timeout=5)
    assert order == [99, 5, 3, 2, 1]
    assert io._sem._value == 6
    io.close()
    with pytest.raises(RuntimeError):
        io.submit(0, 1, 0)


# ------------------------------------------------------------------ timing model
def test_ssd_model_by_hand():
    s = SSD(2)
    for i in range(4):
        s.put(0.0, i, (1, i))
    s.run(0.0)
    assert set(s.finish) == {0, 1} and s.finish[1] == pytest.approx(A + 2 * B)
    s.put(0.1, 9, (0,))                           # overtakes 2 and 3, not the started ones
    assert s.wait(0.1, [9]) == pytest.approx(max(A + 2 * B, A + B + A) + B)
    assert 2 not in s.finish
    s.cancel(2)
    assert s.wait(5.0, [3]) == pytest.approx(5.0) and 2 not in s.finish


def test_perfect_look_ahead_saves_time_and_nothing_is_read_twice():
    from cache.sim import Dataset, Trace

    dec = np.arange(48).reshape(4, 6, 2) % 16
    ds = Dataset({"r": Trace("r", "c", "test", None, dec[:0], dec)}, ["r"], list(range(6)), 16, 2, 8)
    ids = np.repeat(np.repeat(dec[:, :, None], 3, 2), 6, 3)[..., [0, 6]]
    cand = (ids, np.ones(ids.shape))
    kw = dict(cache_slots=80, policy_kw={})           # no expert comes back, so the cache never hits; it only pays for the maps
    r = {n: simulate(ds, ["r"], cand, p, **kw) for n, p in (("none", Policy(slots=0)), ("one", Policy((0.5,), 2, 3, 12)), ("three", Policy((0.5,) * 3, 2, 3, 12)))}
    assert r["none"]["reads"] == r["one"]["reads"] == r["three"]["reads"] == 12
    assert r["three"]["wait_ms"] < r["one"]["wait_ms"] < r["none"]["wait_ms"]


@pytest.mark.parametrize("options", [{}, {"warm_queue": True, "decode_buffer_mb": 1 << 20, "decode_switch_us": 20, "wait_mode": "warm"}])
def test_with_speculative_decoding_and_rolling_steps(tiny_spec, tiny_manifest, tiny_engines, look, options):
    """Every Sprint 4 option together: several tokens per pass, then one-token steps that guess residency."""
    from runtime.mlx.branch import RollingDecode
    from runtime.mlx.speculative import generate_speculative
    from tests.test_speculative import Scripted

    e = _engine(tiny_spec, tiny_manifest, look((0.0, 0.3)), slots=30, **options)
    try:
        for i, p in enumerate(PROMPTS[:10]):
            ref = generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK)
            d = Scripted(i)
            d.script(ref.tokens)
            assert_same(generate_speculative(e, p, NEW_TOKENS, d, k=4, prefill_chunk=CHUNK, head_start=i % 2 == 1), ref)
            assert not e.runtime.pending and not e.runtime.cache.pins and not e.runtime.cache.inflight
        assert e.runtime.cache.prefetch["used"] > 0
        e.rolling = RollingDecode(e.runtime, gate="predicted")
        _check(e, tiny_engines, PROMPTS[:10])
        assert e.runtime.stats.spec_layers > 0
    finally:
        close_engine(e)
