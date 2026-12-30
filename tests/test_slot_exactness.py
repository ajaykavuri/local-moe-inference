"""Regression test for the slot-remap bit-exactness rule (engine/runtime/offload.py docstring).

Real Flint routed-expert shapes (hidden 2048, moe_intermediate 512, 256 experts, top-6, 3-bit
g64) with random weights. Covers decode (L=1), the mlx-vlm "exact" short-block path (L=2..8),
unsorted and sorted gather_qmm, and the B/E>=4 kernel switch around L=170/171 where the full
stack changes kernel. Skewed routing makes the slot count small, the case that broke
moe-offload's k_hdr fast path.
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

pytestmark = pytest.mark.synthetic

H, I, E, K = 2048, 512, 256, 6


@pytest.fixture(scope="module")
def ref():
    from mlx_vlm.models.switch_layers import SwitchGLU

    mx.random.seed(0)
    m = SwitchGLU(H, I, E)
    nn.quantize(m, group_size=64, bits=3)
    mx.eval(m.parameters())
    return m


def _slot_module(ref, uniq: np.ndarray, num_experts: int):
    from mlx_vlm.models.switch_layers import SwitchGLU

    s = SwitchGLU(H, I, 1)
    nn.quantize(s, group_size=64, bits=3)
    u = mx.array(uniq)
    for p in ("gate_proj", "up_proj", "down_proj"):
        src, dst = getattr(ref, p), getattr(s, p)
        dst.weight, dst.scales, dst.biases = (mx.contiguous(src[k][u]) for k in ("weight", "scales", "biases"))
    s.num_experts = num_experts
    return s


def _case(ref, L, hot, seed, num_experts_mode):
    rng = np.random.default_rng(seed)
    x = mx.array(rng.standard_normal((1, L, H)).astype(np.float32) * 0.5).astype(mx.bfloat16)
    scores = rng.random((1, L, E)).astype(np.float32)
    hot_ids = rng.permutation(E)[:hot]
    scores[..., hot_ids] += 2.0                    # only `hot` experts are ever selected
    idx = mx.array(np.argpartition(scores, -K, axis=-1)[..., -K:].astype(np.uint32))
    out_ref = ref(x, idx)
    ids = np.array(idx)
    uniq = np.unique(ids)
    extra = rng.permutation(np.setdiff1d(np.arange(E), uniq))[:7]   # unrelated resident experts
    slots = rng.permutation(np.concatenate([uniq, extra])).astype(np.uint32)  # arbitrary slot order
    lut = np.zeros(E, np.uint32)
    lut[slots] = np.arange(len(slots), dtype=np.uint32)
    s = _slot_module(ref, slots, E if num_experts_mode == "full" else len(slots))
    out = s(x, mx.array(lut[ids]))
    return bool(mx.array_equal(out, out_ref).item())


LENGTHS = [1, 2, 4, 8, 9, 16, 63, 64, 100, 170, 171, 172, 512]


@pytest.mark.parametrize("L", LENGTHS)
@pytest.mark.parametrize("hot", [6, 13, 40, 256])
def test_slot_remap_bit_exact(ref, L, hot):
    assert _case(ref, L, hot, seed=L * 1000 + hot, num_experts_mode="full")


def test_slot_count_as_num_experts_diverges(ref):
    """Negative control documenting WHY num_experts must stay at the full count."""
    results = [_case(ref, L, 6, seed=L, num_experts_mode="slots") for L in (16, 64, 100)]
    assert not all(results), "kernel selection no longer depends on num_experts; revisit the rule"
