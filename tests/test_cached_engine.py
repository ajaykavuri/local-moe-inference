"""S2.2 (synthetic half) and S2.9: the persistent-cache engine is bit-exact with fully resident
execution on flint-tiny, at >= 2 byte budgets, shared and phase-separated, with and without
prefetch; cache hits are used in place (no weight copy); memory stays flat across requests."""

import mlx.core as mx
import numpy as np
import pytest

from engine.cache.manager import CacheConfig
from engine.prefetch.ngram import NgramConfig, NgramPredictor
from engine.runtime.engine import build_engine, close_engine, generate
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same

pytestmark = pytest.mark.synthetic

N = 15  # prompts per configuration (the full 50 run under E1 already); includes multi-chunk ones


@pytest.fixture(scope="module")
def refs(tiny_engines):
    return [generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK) for p in PROMPTS[:N]]


@pytest.fixture(scope="module")
def predictor(tiny_spec, refs):
    seqs = [np.concatenate([r.routes["prefill"][1][-1:], r.routes["decode"][1]]).astype(np.int64) for r in refs]
    return NgramPredictor(tiny_spec.num_experts, len(tiny_spec.moe_layers), NgramConfig(tier="combined")).fit(seqs)


def _cached(tiny_spec, tiny_manifest, cfg, **kw):
    kw.setdefault("prefill_order", "chunk")       # layer-major prefill has its own tests (test_layer_prefill.py)
    return build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=cfg, **kw)


CONFIGS = {
    # two byte budgets (8 and 40 of the 80 routed experts) x shared / phase-separated
    "small-shared-lru": CacheConfig(8, 16, policy="lru", phase_mode="shared"),
    "small-separate-2q": CacheConfig(8, 16, policy="2q", phase_mode="separate"),
    "large-shared-lrfu": CacheConfig(40, 16, policy="lrfu", phase_mode="shared", policy_kw={"lam": 0.999}),
    "large-separate-tinylfu": CacheConfig(40, 16, policy="tinylfu", phase_mode="separate"),
    "large-perlayer-lfu": CacheConfig(40, 16, policy="lfu", allocation="per_layer", phase_mode="separate"),
}


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_cached_bit_exact(tiny_spec, tiny_manifest, refs, name):
    e = _cached(tiny_spec, tiny_manifest, CONFIGS[name])
    for p, ref in zip(PROMPTS[:N], refs):
        assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
    st, c = e.runtime.stats, e.runtime.cache
    assert st.pool_calls > 0 and st.compact_calls > 0, "both compute paths must be exercised"
    if CONFIGS[name].capacity_slots >= 40:
        assert c.stats["decode"].hits > 0
    c.check()
    assert not c.pins, "pins left after generate()"
    close_engine(e)


@pytest.mark.parametrize("mode", ["shared", "separate"])
def test_cached_with_prefetch_bit_exact(tiny_spec, tiny_manifest, refs, predictor, mode):
    cfg = CacheConfig(12, 16, policy="lru", phase_mode=mode, prefetch_slots=8)
    e = _cached(tiny_spec, tiny_manifest, cfg, predictor=predictor, prefetch_m=4, wait_mode="block")  # "auto" depends on the charger
    for p, ref in zip(PROMPTS[:N], refs):
        assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
    pf = e.runtime.cache.prefetch
    assert pf["issued"] > 0 and pf["used"] > 0
    assert not e.runtime.pending, "prefetch reads left in flight after generate()"
    e.runtime.cache.check()
    close_engine(e)


def test_all_hit_decode_makes_no_weight_copy(tiny_spec, tiny_manifest, tiny_engines):
    """S2.9: once every expert is resident, a request reads nothing, every call computes on the pool
    tensors themselves (leading dim = pool size, not a gathered copy), and the request's peak memory
    equals the fully resident engine's on the same prompt to within one expert's bytes."""
    E, L = tiny_spec.num_experts, len(tiny_spec.moe_layers)
    e = _cached(tiny_spec, tiny_manifest, CacheConfig(E * L, 16, policy="lru"))   # everything fits
    rt = e.runtime
    for l in tiny_spec.moe_layers:                                          # make every expert resident
        plan = rt.cache.access(l, range(E), "decode")
        rt.io.read_now([(l, x, s) for x, s in plan.reads])
        rt.cache.release()
    assert rt.cache.counts()["cache"] == E * L
    reads0, compact0 = e.runtime.stats.demand_reads, e.runtime.stats.compact_calls
    seen = []
    mod = e.lm.model.layers[e.spec.moe_layers[0]].mlp.switch_mlp
    real_call = type(mod._inner).__call__

    def spy(self, x, idx, *a, **k):
        seen.append(self.gate_proj["weight"].shape[0])
        return real_call(self, x, idx, *a, **k)

    prompt = [5, 6, 7]

    def peak(engine):
        mx.synchronize()
        mx.reset_peak_memory()
        base = mx.get_active_memory()
        generate(engine, prompt, NEW_TOKENS, prefill_chunk=CHUNK)
        return mx.get_peak_memory() - base

    type(mod._inner).__call__ = spy
    try:
        p_cached = peak(e)
    finally:
        type(mod._inner).__call__ = real_call
    p_res = peak(tiny_engines["resident"])
    assert e.runtime.stats.demand_reads == reads0, "an all-hit request must not read"
    assert e.runtime.stats.compact_calls == compact0, "short calls must not gather a compact copy"
    assert seen and all(n == e.runtime.pool.n_slots for n in seen), f"weights passed to the kernel: {set(seen)}"
    assert p_cached - p_res < tiny_spec.expert_nbytes(tiny_spec.moe_layers[0]), (p_cached, p_res)
    close_engine(e)


def test_cached_engine_memory_flat_and_clean(tiny_spec, tiny_manifest, predictor):
    cfg = CacheConfig(20, 16, policy="lrfu", phase_mode="separate", prefetch_slots=8, policy_kw={"lam": 0.999})
    e = _cached(tiny_spec, tiny_manifest, cfg, predictor=predictor, prefetch_m=4, wait_mode="block")  # "auto" depends on the charger
    active = []
    for i in range(20):
        generate(e, PROMPTS[i % N], 12, prefill_chunk=CHUNK)
        assert not e.runtime.pending and not e.runtime.cache.pins
        active.append(mx.get_active_memory())
    assert max(active[4:]) - min(active[4:]) < 1 * 2**20, active
    io = e.runtime.io
    close_engine(e)
    assert io._closed


@pytest.mark.parametrize("prefetch", [False, True])
def test_warm_wait_is_bit_exact_and_decode_only(tiny_spec, tiny_manifest, refs, predictor, prefetch):
    """Keeping the GPU busy while waiting for reads changes timing only, and never runs during prefill."""
    cfg = CacheConfig(8, 16, policy="lru", phase_mode="separate", prefetch_slots=8 if prefetch else 0)
    e = _cached(tiny_spec, tiny_manifest, cfg, predictor=predictor if prefetch else None, prefetch_m=4, wait_mode="warm")
    rt, real, phases = e.runtime, e.runtime._warm, []

    class Spy:
        def __matmul__(self, other):
            phases.append(rt.phase["phase"])
            return real @ real

    rt._warm = Spy()
    read = e.store.read_into

    def slow(*a, **k):                      # make every read slow enough that decode has to wait
        import time
        time.sleep(0.0005)
        return read(*a, **k)

    e.store.read_into = slow
    for p, ref in zip(PROMPTS[:8], refs):
        assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
    assert phases and set(phases) == {"decode"}
    close_engine(e)


@pytest.mark.parametrize("ac", [True, False])
def test_auto_wait_mode_follows_power_source(tiny_spec, tiny_manifest, refs, predictor, monkeypatch, ac):
    """auto: GPU kept warm and prefetch off on AC power; sleep and prefetch as configured on battery; re-checked per
    request, and explicit modes override it."""
    import engine.common.sysinfo as si

    monkeypatch.setattr(si, "on_ac_power", lambda: ac)
    e = _cached(tiny_spec, tiny_manifest, CacheConfig(8, 16, phase_mode="separate", prefetch_slots=8), predictor=predictor, prefetch_m=4)
    rt = e.runtime
    assert rt.wait_mode == "auto"
    assert_same(generate(e, PROMPTS[0], NEW_TOKENS, prefill_chunk=CHUNK), refs[0])
    assert (rt.active_wait, rt.prefetch_on) == (("warm", False) if ac else ("block", True))
    assert (rt.cache.prefetch["issued"] == 0) == ac
    monkeypatch.setattr(si, "on_ac_power", lambda: not ac)          # charger plugged in / pulled between requests
    assert_same(generate(e, PROMPTS[1], NEW_TOKENS, prefill_chunk=CHUNK), refs[1])
    assert rt.active_wait == ("block" if ac else "warm")
    for m in ("warm", "block"):
        rt.wait_mode = m
        assert_same(generate(e, PROMPTS[2], NEW_TOKENS, prefill_chunk=CHUNK), refs[2])
        assert (rt.active_wait, rt.prefetch_on) == (m, True)
    close_engine(e)


def test_failed_demand_read_does_not_poison_later_requests(tiny_spec, tiny_manifest, refs):
    """A demand read that fails ends its request. The expert must not stay in the cache as if it had been read."""
    from engine.cache.manager import CacheConfig

    e = _cached(tiny_spec, tiny_manifest, CacheConfig(30, 32, policy="lru", phase_mode="separate"))
    n, real, errors = {"i": 0}, e.store, 0

    class Flaky:
        def read_into(self, *a):
            n["i"] += 1
            if n["i"] % 41 == 0:
                raise OSError("injected")
            return real.read_into(*a)

    e.runtime.io.store = Flaky()
    try:
        for _ in range(4):
            for p, ref in zip(PROMPTS[:8], refs):
                try:
                    assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
                except OSError:
                    errors += 1
                e.runtime.cache.check()
        assert errors > 3
    finally:
        close_engine(e)
