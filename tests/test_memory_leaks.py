"""Memory-leak regression tests (run on every commit).

Each test pins down a leak found during Sprint 1:
  * MLX buffer cache growing ~0.25 GB per MoE layer during offloaded prefill (varying slot sizes)
  * route hooks stacking on every generate() call (wrapper chain kept every old recorder alive)
  * slot tensors staying attached to OffloadedSwitchGLU after a failed fetch
"""

import mlx.core as mx
import numpy as np
import pytest

from engine.runtime.engine import DEFAULT_MLX_CACHE_LIMIT, build_engine, generate
from engine.runtime.layerstream import LayerStreamer, stream_generate
from engine.runtime.routing import route_hook_installed

pytestmark = pytest.mark.synthetic


def _prompt(seed, n):
    return np.random.default_rng(seed).integers(2, 512, size=n).tolist()


def _no_hooks(spec, lm):
    return not any(route_hook_installed(lm, l) for l in spec.moe_layers)


@pytest.mark.parametrize("mode", ["resident", "offload"])
def test_repeated_generate_is_flat(tiny_spec, tiny_engines, mode):
    eng = tiny_engines[mode]
    active = []
    for i in range(25):
        generate(eng, _prompt(i, 90), 12, prefill_chunk=64)
        assert _no_hooks(tiny_spec, eng.lm), "route hook left installed after generate()"
        active.append(mx.get_active_memory())
    # After warm-up, active memory must not trend upward across requests.
    assert max(active[5:]) - min(active[5:]) < 1 * 2**20, f"active memory drifts: {active}"


def test_hook_removed_and_slots_released_on_error(tiny_spec, tiny_manifest):
    eng = build_engine(tiny_spec, "offload", tiny_manifest)
    calls = {"n": 0}
    real = eng.store.read_into

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 7:
            raise OSError("injected I/O failure")
        return real(*a, **k)

    eng.store.read_into = flaky
    with pytest.raises(OSError, match="injected"):
        generate(eng, _prompt(0, 40), 8, prefill_chunk=64)
    assert _no_hooks(tiny_spec, eng.lm)
    for l in tiny_spec.moe_layers:
        inner = eng.lm.model.layers[l].mlp.switch_mlp._inner
        assert inner.gate_proj.weight.shape[0] == 1, "slot tensors still attached after failure"
    eng.store.read_into = real
    generate(eng, _prompt(0, 40), 8, prefill_chunk=64)   # engine still usable


def test_double_install_refused(tiny_spec, tiny_engines):
    from engine.runtime.routing import RouteRecorder

    lm = tiny_engines["resident"].lm
    with RouteRecorder(tiny_spec.moe_layers).install(lm):
        with pytest.raises(RuntimeError, match="already has a route hook"):
            RouteRecorder(tiny_spec.moe_layers).install(lm)
    assert _no_hooks(tiny_spec, lm)


def test_offload_caps_mlx_buffer_cache(tiny_spec, tiny_manifest):
    eng = build_engine(tiny_spec, "offload", tiny_manifest)
    for i in range(10):
        generate(eng, _prompt(100 + i, 200), 4, prefill_chunk=64)
        assert mx.get_cache_memory() <= DEFAULT_MLX_CACHE_LIMIT


def test_fill_budget_never_exceeded(tiny_spec, tiny_manifest):
    nb = tiny_spec.expert_nbytes(tiny_spec.moe_layers[0])
    eng = build_engine(tiny_spec, "offload-fill", tiny_manifest, budget_bytes=17 * nb + nb // 2)
    for i in range(8):
        generate(eng, _prompt(200 + i, 120), 10, prefill_chunk=64)
        assert eng.residency.used <= 17 * nb + nb // 2
        assert len(eng.residency.cache) * nb == eng.residency.used


def test_stream_generate_repeated_is_flat(tiny_spec):
    st = LayerStreamer(tiny_spec)
    active = []
    for i in range(6):
        stream_generate(st, [_prompt(i, 50)], 4, prefill_chunk=64)
        assert _no_hooks(tiny_spec, st.lm)
        active.append(mx.get_active_memory())
    assert max(active[2:]) - min(active[2:]) < 1 * 2**20, active


@pytest.mark.parametrize("order", ["chunk", "layer"])
def test_closed_cached_engines_free_their_pool(tiny_spec, tiny_manifest, order):
    """Building and closing cached engines in one process (as the golden tests do) must not accumulate pools."""
    import weakref

    from engine.cache.manager import CacheConfig
    from engine.runtime.engine import close_engine

    mx.clear_cache()
    base = mx.get_active_memory()
    slots = int(100e6 // tiny_spec.expert_nbytes(tiny_spec.moe_layers[0]))     # ~100 MB pool each
    for i in range(3):
        eng = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(slots, 16), prefill_order=order)
        generate(eng, _prompt(i, 60), 4, prefill_chunk=64)
        pools = [weakref.ref(eng.runtime.pool)] + ([weakref.ref(eng.prefiller.stage.pool)] if eng.prefiller else [])
        close_engine(eng)                       # the handle `eng` stays alive, like a pytest fixture's
        assert all(p() is None for p in pools), "closed engine still holds its expert pool"
        assert mx.get_active_memory() - base < 5 * 2**20
