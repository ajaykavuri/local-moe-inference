"""Our own versions of MLX's quantized matrix-vector product, with exactly its arithmetic and therefore its bits.

The arithmetic is not copied: `load_vector` and `qdot` are taken from the source of the installed MLX (MIT license,
mlx/backend/metal/kernels/quantized.h), and the loop around them follows its `qmv_fast_impl`: which rows, blocks and SIMD lanes are summed together
decides the last bit. What differs is only where the numbers come from. `same_bits` compares with MLX on this machine; callers fall back to MLX's own
kernel if it says no, for example after an MLX update."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import mlx.core as mx


@cache
def mlx_functions() -> str:
    """Metal source of MLX's `load_vector` and `qdot`."""
    import mlx

    src = (Path(next(iter(mlx.__path__))) / "include/mlx/backend/metal/kernels/quantized.h").read_text()

    def grab(name: str) -> str:
        at = src.rindex("template", 0, src.index(f"inline U {name}("))
        return src[at : src.index("\n}\n", at) + 3]

    return grab("load_vector") + grab("qdot")


# ---------------------------------------------------------------------------------- several rows, one matrix
# Every SIMD group does what one of MLX's does: 4 rows of the matrix, ONE token. The groups of all tokens for the same rows sit in one threadgroup
# and share its cache, so the matrix is read from memory once and not once per token.
_ROWS = """
  constexpr int VPT = BITS == 8 ? 8 : 16, BLOCK = VPT * 32, STEP = 64 / VPT, RPS = 4, WB = C * BITS / 8;
  const uint NV = p[0], gid = simdgroup_index_in_threadgroup, lid = thread_index_in_simdgroup, t = gid % NV, part = gid / NV;
  const int row0 = threadgroup_position_in_grid.y * (RPS * p[1]) + part * RPS;
  const device uint8_t* ws = (const device uint8_t*)w + size_t(row0) * WB + lid * (VPT * BITS / 8);
  size_t g = size_t(row0) * (C / 64) + lid / STEP;
  const device X* xp = x + t * C + lid * VPT;
  float xt[VPT]; float res[RPS] = {0};
  for (int k = 0; k < C; k += BLOCK) {
    float sum = load_vector<X, float, VPT, BITS>(xp, xt);
    for (int r = 0; r < RPS; r++) res[r] += qdot<float, VPT, BITS>(ws + r * WB, xt, float(sc[g + r * (C / 64)]), float(bi[g + r * (C / 64)]), sum);
    ws += BLOCK * BITS / 8; g += BLOCK / 64; xp += BLOCK;
  }
  for (int r = 0; r < RPS; r++) { float v = simd_sum(res[r]); if (lid == 0) y[size_t(t) * R + row0 + r] = static_cast<X>(v); }
"""


@cache
def _rows_kernel():
    return mx.fast.metal_kernel(name="qmv_rows_once", input_names=["x", "w", "sc", "bi", "p"], output_names=["y"], header=mlx_functions(), source=_ROWS)


def fits(layer) -> bool:
    """Does `rows_once` cover this quantized layer?"""
    rows, words = layer["weight"].shape
    c = words * 32 // layer.bits
    return (layer.bits in (4, 8) and layer.group_size == 64 and layer.mode == "affine" and layer.get("biases") is not None and "bias" not in layer
            and rows % 8 == 0 and c % 512 == 0)


def rows_once(layer, x) -> mx.array:
    """x [T, C] times a quantized layer, T <= 16: the bits of T separate one-row products."""
    T, C = x.shape
    R, parts = layer["weight"].shape[0], 2 if T <= 8 else 1
    return _rows_kernel()(inputs=[x, layer["weight"], layer["scales"], layer["biases"], mx.array([T, parts], mx.uint32)],
                          template=[("X", x.dtype), ("BITS", layer.bits), ("C", C), ("R", R)],
                          grid=(32 * T * parts, R // (4 * parts), 1), threadgroup=(32 * T * parts, 1, 1),
                          output_shapes=[(T, R)], output_dtypes=[x.dtype])[0]


def same_bits(layer, dtype=mx.float32) -> bool:
    """Does `rows_once` agree with MLX's one-row product for this layer, on random rows? False also if it cannot be built."""
    if not fits(layer):
        return False
    try:
        x = mx.random.normal((3, layer["weight"].shape[1] * 32 // layer.bits), key=mx.random.key(0)).astype(dtype)
        one = mx.concatenate([mx.quantized_matmul(x[j : j + 1], layer["weight"], layer["scales"], layer["biases"], transpose=True, group_size=64,
                                                  bits=layer.bits) for j in range(3)])
        return mx.array_equal(rows_once(layer, x), one).item()
    except (OSError, ValueError, RuntimeError):         # the header moved or no longer has these functions
        return False


# ---------------------------------------------------------------------------------- the best few of a long row
PIECE = 512                     # entries sorted at once: what fits one GPU sort


def top_k(x, k: int):
    """Indices of the k largest per row, [n, V] -> [n, k]: the best of every piece of 512, then the best of those."""
    n, ids = x.shape[0], None
    while x.shape[1] > PIECE:
        pad = -x.shape[1] % PIECE
        if pad:
            x = mx.concatenate([x, mx.full((n, pad), -mx.inf, x.dtype)], 1)
            ids = ids if ids is None else mx.concatenate([ids, mx.zeros((n, pad), ids.dtype)], 1)
        v = x.reshape(n, -1, PIECE)
        i = mx.argpartition(v, -k, axis=-1)[..., -k:]
        x = mx.take_along_axis(v, i, -1).reshape(n, -1)
        ids = ((i + mx.arange(v.shape[1])[None, :, None] * PIECE) if ids is None else mx.take_along_axis(ids.reshape(n, -1, PIECE), i, -1)).reshape(n, -1)
    i = mx.argpartition(x, -k, axis=-1)[:, -k:]
    return i if ids is None else mx.take_along_axis(ids, i, -1)
