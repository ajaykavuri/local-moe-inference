"""S3.1 and S3.10 (synthetic half): layer-major prefill with double-buffered reads is bit-exact with fully
resident chunk-major execution, reads each expert at most once per prompt, never reuses a buffer the GPU may
still read, and leaves nothing behind after errors."""

import threading
import time

import mlx.core as mx
import numpy as np
import pytest

from engine.cache.manager import CacheConfig
from engine.prefetch.ngram import NgramConfig, NgramPredictor
from engine.runtime.engine import build_engine, close_engine, generate
from engine.runtime.prefill import StageBuffers, busy_ns
from engine.storage.io.store import ExpertStore
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same
from tests.test_memory_leaks import _no_hooks

pytestmark = pytest.mark.synthetic
LONG = [np.random.default_rng(77 + i).integers(2, 512, size=n).tolist() for i, n in enumerate((300, 513, 641))]
ALL = PROMPTS[:14] + LONG      # the full 50-prompt mix runs against E1; includes multi-chunk prompts past the window
CFG = CacheConfig(24, 16, policy="lru", phase_mode="separate")


@pytest.fixture(scope="module")
def refs(tiny_engines):
    return [generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK) for p in ALL]


def _engine(spec, man, cfg=CFG, **kw):
    kw.setdefault("prefill_ahead_min_tokens", 0)
    return build_engine(spec, "cached", man, cache_cfg=cfg, prefill_order="layer", **kw)


def _assert_idle(e):
    s = e.prefiller.stage
    assert s.state == ["free", "free"] and s.futs == [{}, {}] and s.owner == [None, None] and not s.src.resident


_CFGS = {"no-cache": CacheConfig(0, 16), "small-shared": CacheConfig(8, 16, phase_mode="shared"), "medium-separate": CFG,
         "everything-fits": CacheConfig(80, 16)}


# read-ahead with every cache setup; demand-only reads (the short-prompt path) with the two that differ most
@pytest.mark.parametrize("name,ahead", [(n, 0) for n in _CFGS] + [("no-cache", 10**9), ("medium-separate", 10**9)],
                         ids=[f"read-ahead-{n}" for n in _CFGS] + ["demand-only-no-cache", "demand-only-medium-separate"])
def test_bit_exact(tiny_spec, tiny_manifest, refs, name, ahead):
    e = _engine(tiny_spec, tiny_manifest, _CFGS[name], prefill_ahead_min_tokens=ahead)
    for p, ref in zip(ALL, refs):
        g = generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK)
        assert_same(g, ref)
        assert g.prefill_chunks == ref.prefill_chunks and g.kv_bytes == ref.kv_bytes
        _assert_idle(e)
    e.runtime.cache.check()
    assert not e.runtime.cache.pins
    close_engine(e)


def test_bit_exact_on_the_sorted_kernel_path(tiny_spec, tiny_manifest, tiny_engines):
    """Chunks of 512 tokens give 1024 indices (top-2), GatherQMM's sorted path on the real model's 512-token chunks."""
    e = _engine(tiny_spec, tiny_manifest)
    for p in LONG:
        assert_same(generate(e, p, 8, prefill_chunk=512), generate(tiny_engines["resident"], p, 8, prefill_chunk=512))
    close_engine(e)


def test_bit_exact_with_decode_prefetch(tiny_spec, tiny_manifest, refs):
    """The decode predictor gets the same temporal context from a layer-major prompt as from a chunk-major one."""
    seqs = [np.concatenate([r.routes["prefill"][1][-1:], r.routes["decode"][1]]).astype(np.int64) for r in refs]
    ctx = {}
    for order in ("chunk", "layer"):
        pred = NgramPredictor(tiny_spec.num_experts, len(tiny_spec.moe_layers), NgramConfig(tier="combined")).fit(seqs)
        e = build_engine(tiny_spec, "cached", tiny_manifest, predictor=pred, prefetch_m=4, prefill_order=order, wait_mode="block",
                         cache_cfg=CacheConfig(12, 16, phase_mode="separate", prefetch_slots=8))
        for p, ref in zip(PROMPTS[:12], refs):
            assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
        generate(e, LONG[0], 1, prefill_chunk=CHUNK)
        ctx[order] = np.sort(np.array([e.runtime.prev, e.runtime.prev2]), -1)
        close_engine(e)
    assert np.array_equal(ctx["chunk"], ctx["layer"])


class SlowStore(ExpertStore):
    def __init__(self, *a, delay_s=0.0, **kw):
        super().__init__(*a, **kw)
        self.lock, self.count, self.delay_s, self.rng = threading.Lock(), {}, delay_s, np.random.default_rng(5)
        self.fail: dict = {}

    def read_into(self, layer, expert, bufs, row):
        with self.lock:
            self.count[(layer, expert)] = self.count.get((layer, expert), 0) + 1
            d = self.rng.random() * self.delay_s
            boom = self.fail.get((layer, expert), 0) > 0
            if boom:
                self.fail[(layer, expert)] -= 1
        if d:
            time.sleep(d)
        if boom:
            raise OSError("injected I/O failure")
        return super().read_into(layer, expert, bufs, row)


def test_each_expert_is_read_at_most_once_per_prompt(tiny_spec, tiny_manifest, refs):
    ref, p = refs[-1], ALL[-1]
    reads = {}
    for order in ("chunk", "layer"):
        st = SlowStore(tiny_manifest, tiny_spec.path)
        e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(0, 16), store=st, prefill_order=order,
                         prefill_ahead_min_tokens=10**9)
        generate(e, p, 1, prefill_chunk=CHUNK)
        reads[order] = dict(st.count)
        close_engine(e)
    assert max(reads["layer"].values()) == 1 < max(reads["chunk"].values())
    # ... and exactly the experts the router selected (last layer: last chunk only)
    ex, last = ref.routes["prefill"][1], len(p) - (len(p) % CHUNK or CHUNK)
    want = {(l, int(x)) for i, l in enumerate(tiny_spec.moe_layers)
            for x in np.unique(ex[last if i == len(tiny_spec.moe_layers) - 1 else 0 :, i])}
    assert set(reads["layer"]) == want


def test_cached_experts_come_from_ram_and_cache_is_untouched(tiny_spec, tiny_manifest, refs):
    st = SlowStore(tiny_manifest, tiny_spec.path)
    E, L = tiny_spec.num_experts, tiny_spec.moe_layers
    e = _engine(tiny_spec, tiny_manifest, CacheConfig(E * len(L), 16), store=st)
    rt = e.runtime
    for l in L[:3]:
        plan = rt.cache.access(l, range(E), "decode")
        rt.io.read_now([(l, x, s) for x, s in plan.reads])
        rt.cache.release()
    st.count.clear()
    before, t = dict(rt.cache.where), rt.cache.t
    assert_same(generate(e, ALL[-1], 1, prefill_chunk=CHUNK),
                generate(_engine(tiny_spec, tiny_manifest), ALL[-1], 1, prefill_chunk=CHUNK))
    assert rt.cache.where == before and rt.cache.t == t
    assert {l for l, _ in st.count} <= set(L[3:])
    assert rt.cache.stats["prefill"].hits > 0
    close_engine(e)


# ------------------------------------------------------------------------------- buffer life cycle (S3.1)
def test_buffer_lifecycle_over_10k_randomized_layer_steps(tiny_spec, tiny_manifest, tiny_engines):
    """Slow, jittery reads; random prompt lengths, chunk sizes and read-ahead order. On release every byte of the
    buffer is overwritten with garbage: if a kernel could still read it, the outputs would change. The log of state
    transitions must show that reads only ever run in a buffer that is in `reading`."""
    st = SlowStore(tiny_manifest, tiny_spec.path, delay_s=0.0001)
    rng = np.random.default_rng(3)
    e = _engine(tiny_spec, tiny_manifest, CacheConfig(6, 16), store=st, prefill_hot=rng.random((5, 16)))
    stage, rt = e.prefiller.stage, e.runtime
    stage.log, rt.read_log = [], []
    outside, real_read, real_release, E = [], stage.src.read_into, stage.release, stage.E

    def read_into(layer, expert, bufs, row):
        b = row // E
        s0 = (stage.state[b], stage.owner[b])
        r = real_read(layer, expert, bufs, row)
        if not (s0 == (stage.state[b], stage.owner[b]) == ("reading", layer)):
            outside.append((layer, expert, s0, stage.state[b]))
        return r

    def release(b):
        real_release(b)
        for h in stage.pool.host.values():
            h[b * E : (b + 1) * E] = 0xA5

    stage.src.read_into, stage.release = read_into, release
    steps, i = 0, 0
    while steps < 10_000:
        p = rng.integers(2, 512, size=int(rng.integers(1, 400))).tolist()
        chunk = int(rng.choice([1, 2, 3, 7, 16])) if len(p) < 250 else int(rng.choice([8, 32, 64]))
        e.prefiller.ahead_min_tokens = int(rng.choice([0, 10**9], p=[0.8, 0.2]))
        g = generate(e, p, 2, prefill_chunk=chunk)
        if i % 10 == 0:
            assert_same(g, generate(tiny_engines["resident"], p, 2, prefill_chunk=chunk))
        steps += g.prefill_chunks * len(tiny_spec.moe_layers)
        i += 1
    assert not outside, outside[:3]
    cyc = {"free": "reading", "reading": "ready", "ready": "in_use", "in_use": "free"}
    for b in (0, 1):
        ts = [x for x in stage.log if x[1] == b]
        assert ts and all(x[3] == cyc[x[2]] for x in ts), "only full free-reading-ready-in_use-free cycles"
        assert all(a[3] == c[2] for a, c in zip(ts, ts[1:]))
    # double buffering really happens: some buffer is being filled while the other is in use
    state, both = ["free", "free"], 0
    for _, b, _, new, _ in stage.log:
        state[b] = new
        both += set(state) == {"reading", "in_use"}
    assert both > 100
    assert rt.stats.stage_layers_waited <= rt.stats.stage_layers
    close_engine(e)


def test_illegal_transitions_raise(tiny_spec, tiny_manifest):
    st = ExpertStore(tiny_manifest, tiny_spec.path)
    from engine.runtime.cached import SlotPool

    s = StageBuffers(st, SlotPool(st, 1).host, workers=2)
    l = tiny_spec.moe_layers[0]
    s.begin(0, l, [0, 1])
    for bad in (lambda: s.begin(0, l), lambda: s.use(0)):
        with pytest.raises(RuntimeError, match="illegal"):
            bad()
    s.require(0, [1, 2])
    s.finish(0, [1, 2])
    s.use(0)
    with pytest.raises(RuntimeError, match="illegal"):
        s.begin(0, l)
    s.release(0)
    s.close()
    st.close()


# ------------------------------------------------------------------------------- failures and leaks
def test_failed_read_is_retried_once_then_raised_and_engine_recovers(tiny_spec, tiny_manifest, refs):
    st = SlowStore(tiny_manifest, tiny_spec.path, delay_s=0.0005)
    e = _engine(tiny_spec, tiny_manifest, CacheConfig(0, 16), store=st)
    p, ref = ALL[-1], refs[-1]
    used = {(l, int(x)) for i, l in enumerate(tiny_spec.moe_layers[:-1]) for x in np.unique(ref.routes["prefill"][1][:, i])}
    st.fail = {k: 1 for k in used}
    assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)          # every read fails once
    st.fail = {sorted(used)[len(used) // 2]: 2}
    with pytest.raises(OSError, match="injected"):
        generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK)
    _assert_idle(e)
    assert _no_hooks(tiny_spec, e.lm) and not e.runtime.cache.pins
    assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
    close_engine(e)


def test_memory_flat_and_weights_detached(tiny_spec, tiny_manifest):
    e = _engine(tiny_spec, tiny_manifest)
    active = []
    for i in range(20):
        generate(e, ALL[(i * 7) % len(ALL)], 6, prefill_chunk=CHUNK)
        active.append(mx.get_active_memory())
        inner = e.lm.model.layers[tiny_spec.moe_layers[0]].mlp.switch_mlp._inner
        assert inner.gate_proj.weight.shape[0] == 1, "stage buffer still attached to the layer"
    assert max(active[4:]) - min(active[4:]) < 1 * 2**20, active
    io = e.prefiller.stage.io
    close_engine(e)
    assert io._closed


def test_stage_weights_are_not_copied(tiny_spec, tiny_manifest):
    st = ExpertStore(tiny_manifest, tiny_spec.path)
    from engine.runtime.cached import SlotPool

    s = StageBuffers(st, SlotPool(st, 1).host, workers=2)
    for b in (0, 1):
        s.begin(b, tiny_spec.moe_layers[b], range(s.E))
        s.finish(b, range(s.E))
        base = mx.get_active_memory()
        w = s.use(b)
        mx.eval(list(w.values()))
        assert mx.get_active_memory() - base < 4096
        full = st.read_experts(tiny_spec.moe_layers[b], range(s.E))[0]
        for r, a in w.items():
            assert np.array_equal(np.array(a.view(mx.uint8)), full[r].view(np.uint8)), r
        s.release(b)
    s.close()
    st.close()


def test_busy_ns_is_the_union_of_intervals():
    from engine.storage.io.aio import ReadResult

    r = lambda a, b, n=1: ReadResult(0, 0, 0, "demand", 0, a, b, n)
    assert busy_ns([r(5, 10), r(0, 6), r(20, 30), r(22, 25), r(40, 90, 0)]) == 20


def test_layer_order_needs_cached_mode(tiny_spec, tiny_manifest):
    with pytest.raises(ValueError, match="prefill_order"):
        build_engine(tiny_spec, "offload", tiny_manifest, prefill_order="layer")


def test_recording_routes_does_not_keep_full_router_outputs_alive(tiny_spec, tiny_manifest, monkeypatch):
    """The router's top-k indices are a slice of a [tokens, num_experts] array. Keeping the slices of a whole prompt kept
    those arrays too: 1.6 GB on the 32k prompt, in recording runs only."""
    import engine.runtime.prefill as prefill

    e = _engine(tiny_spec, tiny_manifest)
    p = np.random.default_rng(1).integers(2, 512, size=6000).tolist()
    active, real = [], prefill.busy_ns

    def busy_ns(results):                 # called once per prompt, after the last layer and before the routes are stored
        mx.synchronize()
        active.append(mx.get_active_memory())
        return real(results)

    monkeypatch.setattr(prefill, "busy_ns", busy_ns)
    for record in (False, False, True):
        generate(e, p, 1, prefill_chunk=512, record_routes=record)
    extra = active[2] - active[1]
    full = len(p) * len(tiny_spec.moe_layers) * tiny_spec.num_experts * 4
    assert extra < full / 2, (extra, full)
    close_engine(e)


@pytest.mark.parametrize("queued", [None, 1, 2])
def test_no_chunk_is_queued_behind_another_by_default(tiny_spec, tiny_manifest, refs, monkeypatch, queued):
    """Several chunks in flight locked up the GPU on real long prompts (docs/reports/gpu_lockup.md). The queue length never changes an output."""
    e = _engine(tiny_spec, tiny_manifest)
    assert e.prefiller.max_queued == 0
    if queued is not None:
        e.prefiller.max_queued = queued
    open_, most, launch, wait = [0], [0], mx.async_eval, mx.eval

    def launched(*a):
        open_[0] += 1
        most[0] = max(most[0], open_[0])
        launch(*a)

    def waited(*a):
        open_[0] = 0
        wait(*a)

    try:
        with monkeypatch.context() as m:
            m.setattr("engine.runtime.prefill.mx.async_eval", launched)
            m.setattr("engine.runtime.prefill.mx.eval", waited)
            g = generate(e, LONG[-1], 1, prefill_chunk=CHUNK)              # the prompt only: decoding launches kernels of its own
        assert g.tokens == refs[-1].tokens[:1] and np.array_equal(g.routes["prefill"][2], refs[-1].routes["prefill"][2])
        assert (most[0] == 1) if queued is None else (most[0] > 1), most
    finally:
        close_engine(e)
