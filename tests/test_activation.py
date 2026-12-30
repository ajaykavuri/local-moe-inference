import numpy as np
import pytest

from engine.prefetch.activation import ActivationPredictor, hits_at, ridge

pytestmark = pytest.mark.synthetic


def test_ridge_recovers_a_linear_map_and_shrinks():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 12)).astype(np.float32) + 3
    W, b = rng.normal(size=(5, 12)).astype(np.float32), rng.normal(size=5).astype(np.float32)
    (w0, b0), (w1, _) = ridge(X, X @ W.T + b, (1e-8, 100.0))
    assert np.allclose(w0, W, atol=1e-3) and np.allclose(b0, b, atol=1e-2)
    assert np.linalg.norm(w1) < 0.1 * np.linalg.norm(w0)


def test_hits_and_scores_match_a_direct_count():
    rng = np.random.default_rng(1)
    p = ActivationPredictor(rng.normal(size=(2, 20, 6)).astype(np.float32), np.zeros((2, 20), np.float32), rng.normal(size=(2, 20)).astype(np.float32) * .1)
    x = rng.normal(size=(30, 6)).astype(np.float32)
    s = p.score(1, x)
    assert np.allclose(s[4], p.score(1, x[4]), atol=1e-6)
    truth = np.stack([rng.choice(20, 3, replace=False) for _ in range(30)])
    h = hits_at(s, truth, (3, 7))
    for i in range(30):
        for j, m in enumerate((3, 7)):
            assert h[i, j] == len(set(np.argsort(-s[i])[:m]) & set(truth[i]))


# ------------------------------------------------------------------ in the engine
@pytest.fixture(scope="module")
def lens(tiny_engines, tiny_spec):
    """Each layer's own router as the map: the untrained variant."""
    import mlx.core as mx

    from engine.prefetch.activation import EnginePredictor

    mlps = [tiny_engines["resident"].lm.model.layers[l].mlp for l in tiny_spec.moe_layers]
    W = np.stack([np.array(m.gate.weight.astype(mx.float32)) for m in mlps])
    return EnginePredictor(W, np.zeros(W.shape[:2], np.float32), np.stack([np.array(m.expert_bias.astype(mx.float32)) for m in mlps]))


def test_engine_scores_match_the_offline_formula(lens):
    import mlx.core as mx

    x = mx.random.normal((1, 1, lens.maps[0].shape[1])).astype(mx.bfloat16)
    p = ActivationPredictor(np.stack([np.array(m.astype(mx.float32)) for m in lens.maps]), np.zeros((len(lens.maps), len(lens.bias[0])), np.float32), lens.bias)
    got = lens.score(2, np.array(lens.logits(2, x)))
    assert np.allclose(got, p.score(2, np.array(x.astype(mx.float32)).reshape(-1)), atol=0.02)      # BF16 product
    assert lens.top(got, 4).tolist() == np.argsort(-got, kind="stable")[:4].tolist()


@pytest.mark.parametrize("early,wait,order", [(True, "block", "chunk"), (True, "warm", "layer"), (False, "block", "layer"), (True, "auto", "layer")])
def test_engine_is_bit_exact_with_activation_prefetch(tiny_spec, tiny_manifest, tiny_engines, lens, early, wait, order, monkeypatch):
    import engine.common.sysinfo
    from engine.cache.manager import CacheConfig
    from engine.runtime.engine import build_engine, close_engine, generate
    from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same

    monkeypatch.setattr(engine.common.sysinfo, "on_ac_power", lambda: True)
    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(8, 16, policy="lru", phase_mode="separate", prefetch_slots=6),
                     predictor=lens, prefetch_m=3, prefetch_early=early, wait_mode=wait, prefill_order=order)
    try:
        for p in PROMPTS[:12]:
            assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK))
            e.runtime.cache.check()
            assert not e.runtime.pending and not e.runtime.cache.pins
        assert e.runtime.prefetch_on and e.runtime.cache.prefetch["issued"] > 0 and e.runtime.cache.prefetch["used"] > 0
    finally:
        close_engine(e)


def test_failed_prefetches_fall_back_to_demand_reads(tiny_spec, tiny_manifest, tiny_engines, lens):
    from engine.cache.manager import CacheConfig
    from engine.runtime.engine import build_engine, close_engine, generate
    from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same

    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(8, 16, policy="lru", phase_mode="separate", prefetch_slots=6),
                     predictor=lens, prefetch_m=3, wait_mode="block")
    run, n = e.runtime.io._run, [0]

    def flaky(layer, expert, slot, kind, t):
        if kind == "prefetch":
            n[0] += 1
            if n[0] % 3 == 0:
                raise OSError("injected")
        return run(layer, expert, slot, kind, t)

    e.runtime.io._run = flaky
    try:
        for p in PROMPTS[:6]:
            assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK))
            e.runtime.cache.check()
        assert n[0] > 10
    finally:
        close_engine(e)


def test_adaptive_budget_with_activation_prefetch(tiny_spec, tiny_manifest, tiny_engines, lens):
    """The cache is resized between tokens while predicted reads are in flight."""
    from engine.cache.manager import CacheConfig
    from engine.runtime.engine import build_engine, close_engine, generate
    from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same

    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(8, 16, policy="tinylfu", phase_mode="separate", prefetch_slots=6),
                     predictor=lens, prefetch_m=3, wait_mode="block")
    sizes, n, in_flight = (20, 5, 12, 8), [0], [0]

    class Resizer:
        def tick(self, *a, where):
            n[0] += 1
            in_flight[0] += bool(e.runtime.pending)
            if n[0] % 3 == 0:
                e.runtime.resize(sizes[n[0] // 3 % 4])

    e.budget = Resizer()
    try:
        for p in PROMPTS[:8]:
            assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK))
            e.runtime.cache.check()
        assert e.runtime.stats.resizes > 5 and e.runtime.cache.prefetch["used"] > 0
        assert in_flight[0] > 0, "no resize ever met a read in flight"
    finally:
        close_engine(e)
