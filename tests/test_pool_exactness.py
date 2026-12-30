"""Rule behind engine/runtime/cached.py's two compute paths, at real Flint expert shapes:
computing straight from a slot POOL (leading dim != 256) is bit-exact with the full 256-expert
stack while indices.size < 4*256 (mlx-vlm then passes sorted_indices=False); at >= 1024 indices
the sorted GatherQMM path reads the weight tensor's leading dim, so the runtime gathers a compact
copy instead. The negative control documents why."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

pytestmark = pytest.mark.synthetic

H, I, E, K, P = 2048, 512, 256, 6, 300   # pool of 300 slots ~ 0.4 GB


@pytest.fixture(scope="module")
def mods():
    from mlx_vlm.models.switch_layers import SwitchGLU

    mx.random.seed(0)
    ref = SwitchGLU(H, I, E)
    nn.quantize(ref, group_size=64, bits=3)
    pool = SwitchGLU(H, I, 1)
    nn.quantize(pool, group_size=64, bits=3)
    rng = np.random.default_rng(1)
    pos = rng.permutation(P)[:E].astype(np.uint32)
    for p in ("gate_proj", "up_proj", "down_proj"):
        for k in ("weight", "scales", "biases"):
            a = getattr(ref, p)[k]
            t = mx.zeros((P,) + a.shape[1:], dtype=a.dtype)
            t[mx.array(pos)] = a
            getattr(pool, p)[k] = t
    pool.num_experts = E
    mx.eval(ref.parameters(), pool.parameters())
    yield ref, pool, pos
    del ref, pool
    mx.clear_cache()


def _io(L, seed):
    r = np.random.default_rng(seed)
    x = mx.array(r.standard_normal((1, L, H)).astype(np.float32) * 0.5).astype(mx.bfloat16)
    sc = r.random((1, L, E)).astype(np.float32)
    sc[..., r.permutation(E)[:40]] += 2
    return x, np.argpartition(sc, -K, axis=-1)[..., -K:].astype(np.uint32)


@pytest.mark.parametrize("L", [1, 2, 8, 9, 16, 64, 100, 170])
def test_pool_path_bit_exact_below_threshold(mods, L):
    ref, pool, pos = mods
    x, idx = _io(L, L)
    assert idx.size < 4 * E
    assert mx.array_equal(ref(x, mx.array(idx)), pool(x, mx.array(pos[idx]))).item()


def test_pool_path_diverges_at_threshold(mods):
    """Negative control: why calls with >= 1024 indices must not use the pool directly."""
    ref, pool, pos = mods
    x, idx = _io(171, 171)
    assert idx.size >= 4 * E
    assert not mx.array_equal(ref(x, mx.array(idx)), pool(x, mx.array(pos[idx]))).item()
