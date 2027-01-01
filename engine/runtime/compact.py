"""Computing with compact experts (engine/storage/packer/compact.py) without unpacking them.

A decode pass multiplies with our versions of MLX's kernel for one row and one expert (`qmv_fast_impl`, MIT license). They give the same bits, because every
number goes through the same float operations in the same order, but they take 11 to 15% less time than MLX's three separate products:
  * each scale and bias is built from its word while the weights are read;
  * the weights are read as 16-bit words, not bytes. A field then counts more by a power of two, which is taken out of x: no rounding changes;
  * gate and up projection share one kernel, which also applies the activation; the down projection of a token's experts and their weighted sum share another.
The weights are read through system-coherent pointers (SSD in the source below). A slot may be overwritten soon after a kernel has used it, and through ordinary
pointers the next kernel behind a gate can still get the OLD bytes from the GPU's caches (tests/test_compact.py shows it). Metal does not document this.

Prompts use the sorted path of `gather_qmm`, a different kernel, so for them scales and biases are written out first. `agrees` compares our kernels with the
installed MLX; if it ever says no, everything takes that way."""

from __future__ import annotations

from functools import cache

import mlx.core as mx
import numpy as np

from engine.runtime.cached import SlotPool
from engine.runtime.gated import _HEADER
from engine.storage.packer.compact import BASE, PROJ, TABLE_MAX, encode

COHERENT, ORDINARY = (_HEADER + f"#define SSD const {q}device\n" for q in ("coherent(system) ", ""))
_UNPACK = f"""
constant float TIMES[7] = {{-4.0f, -5.0f, -5.0f, -5.0f, -3.0f, -3.0f, -3.0f}};
constant int STEPS[7] = {{0, -1, 0, 1, -1, 0, 1}};
inline void unpack(ushort v, const device uint* table, uint first, thread float& s, thread float& b) {{
  uint c = (v >> 12) & 7;
  if (c == 7) {{ uint e = table[first + ((v & 0xfff) | ((v >> 3) & 0x1000))]; s = as_type<float>(e << 16); b = as_type<float>(e & 0xffff0000u); return; }}
  s = as_type<float>((uint(v & 0x8000) | (uint(v & 0xfff) + {BASE})) << 16);
  uint p = as_type<uint>(s * TIMES[c]);
  b = as_type<float>((((p + 0x7fff + ((p >> 16) & 1)) >> 16) + STEPS[c]) << 16);
}}
"""
# MLX's load_vector and qdot for 16 weights of 3 bits. A field at bit p of its 16-bit word counts 2^p, so x is scaled by 2^-p. Two weights lie across a byte border;
# MLX adds their parts one after the other, and so do we (x[2], x[5], x[10] and x[13] appear twice).
_DOT = """
inline float load_x(const device bfloat* x, thread float* t) {
  float s = 0;
  for (int i = 0; i < 16; i += 8) s += float(x[i]) + float(x[i+1]) + float(x[i+2]) + float(x[i+3]) + float(x[i+4]) + float(x[i+5]) + float(x[i+6]) + float(x[i+7]);
  t[0] = x[0]; t[1] = x[1] / 8.0f; t[2] = x[2] / 64.0f; t[3] = x[3] / 512.0f; t[4] = x[4] / 4096.0f; t[5] = x[5] / 32768.0f; t[6] = x[5] * 2.0f;
  t[7] = x[6] / 4.0f; t[8] = x[7] / 32.0f; t[9] = x[8] / 256.0f; t[10] = x[9] / 2048.0f; t[11] = x[10] / 16384.0f; t[12] = x[10] * 4.0f;
  t[13] = x[11] / 2.0f; t[14] = x[12] / 16.0f; t[15] = x[13] / 128.0f; t[16] = x[14] / 1024.0f; t[17] = x[15] / 8192.0f;
  return s;
}
inline float dot3(SSD uchar* bytes, const thread float* t, float scale, float bias, float sum) {
  SSD ushort* w = (SSD ushort*)bytes;
  const uint a = w[0], b = w[1], c = w[2];
  float r = 0;
  r += float(a & 0x0007) * t[0]; r += float(a & 0x0038) * t[1]; r += float(a & 0x00c0) * t[2]; r += float(a & 0x0100) * t[2];
  r += float(a & 0x0e00) * t[3]; r += float(a & 0x7000) * t[4]; r += float(a & 0x8000) * t[5]; r += float(b & 0x0003) * t[6];
  r += float(b & 0x001c) * t[7]; r += float(b & 0x00e0) * t[8];
  r += float(b & 0x0700) * t[9]; r += float(b & 0x3800) * t[10]; r += float(b & 0xc000) * t[11]; r += float(c & 0x0001) * t[12];
  r += float(c & 0x000e) * t[13]; r += float(c & 0x0070) * t[14]; r += float(c & 0x0080) * t[15]; r += float(c & 0x0300) * t[15];
  r += float(c & 0x1c00) * t[16]; r += float(c & 0xe000) * t[17];
  return scale * r + sum * bias;
}
"""
# Threads: 2 SIMD groups of 4 matrix rows each per threadgroup, as in MLX; z counts (row of x, expert) pairs.
_START = """
  constexpr int RPS = 4, WB = C * 3 / 8, G = C / 64;
  const uint lid = thread_index_in_simdgroup;
  const int row0 = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * RPS;
  float xt[18];
"""
_MULTIPLY = _START + """
  const uint pair = threadgroup_position_in_grid.z, slot = idx[pair];
  const size_t row = size_t(slot) * R + row0;
  SSD uchar* wp = (SSD uchar*)w + row * WB + lid * 6;
  SSD ushort* gp = (SSD ushort*)words + row * G + lid / 4;
  const device bfloat* xp = x + size_t(pair / K) * C + lid * 16;
  const uint from = ((SSD uint*)first)[slot];
  float res[RPS] = {0};
  for (int k = 0; k < C; k += 512, wp += 192, gp += 8, xp += 512) {
    float sum = load_x(xp, xt);
    for (int r = 0; r < RPS; r++) {
      float s, b;
      unpack(gp[r * G], table, from, s, b);
      res[r] += dot3(wp + r * WB, xt, s, b, sum);
    }
  }
  for (int r = 0; r < RPS; r++) { float v = simd_sum(res[r]); if (lid == 0) y[size_t(pair) * R + row0 + r] = static_cast<bfloat>(v); }
"""
# MLX's sigmoid, and the products of its compiled `swiglu`: every step rounded to BF16
_GLU = _START + """
  const uint pair = threadgroup_position_in_grid.z, slot = idx[pair];
  const size_t row = size_t(slot) * R + row0;
  SSD uchar* wp = (SSD uchar*)w + row * WB + lid * 6;
  SSD uchar* up_wp = (SSD uchar*)up_w + row * WB + lid * 6;
  SSD ushort* gp = (SSD ushort*)words + row * G + lid / 4;
  SSD ushort* up_gp = (SSD ushort*)up_words + row * G + lid / 4;
  const device bfloat* xp = x + size_t(pair / K) * C + lid * 16;
  const uint from = ((SSD uint*)first)[slot], up_from = ((SSD uint*)up_first)[slot];
  float gate[RPS] = {0}, up[RPS] = {0};
  for (int k = 0; k < C; k += 512, wp += 192, up_wp += 192, gp += 8, up_gp += 8, xp += 512) {
    float sum = load_x(xp, xt);
    for (int r = 0; r < RPS; r++) {
      float s, b;
      unpack(gp[r * G], table, from, s, b);
      gate[r] += dot3(wp + r * WB, xt, s, b, sum);
      unpack(up_gp[r * G], up_table, up_from, s, b);
      up[r] += dot3(up_wp + r * WB, xt, s, b, sum);
    }
  }
  for (int r = 0; r < RPS; r++) {
    float a = simd_sum(gate[r]), c = simd_sum(up[r]);
    if (lid == 0) {
      bfloat g = static_cast<bfloat>(a), u = static_cast<bfloat>(c);
      auto e = 1 / (1 + metal::precise::exp(metal::abs(g)));
      bfloat sigmoid = (g < 0) ? e : 1 - e;
      bfloat silu = g * sigmoid;
      y[size_t(pair) * R + row0 + r] = silu * u;
    }
  }
"""
# One token per z: its K experts one after the other, summed in the order of the route, each product rounded before it is added
_DOWN = """
  #pragma METAL fp contract(off)
""" + _START + """
  const uint token = threadgroup_position_in_grid.z;
  float total[RPS] = {0};
  for (uint e = 0; e < K; e++) {
    const uint pair = token * K + e, slot = idx[pair];
    const size_t row = size_t(slot) * R + row0;
    SSD uchar* wp = (SSD uchar*)w + row * WB + lid * 6;
    SSD ushort* gp = (SSD ushort*)words + row * G + lid / 4;
    const device bfloat* xp = x + size_t(pair) * C + lid * 16;
    const uint from = ((SSD uint*)first)[slot];
    float res[RPS] = {0};
    for (int k = 0; k < C; k += 512, wp += 192, gp += 8, xp += 512) {
      float sum = load_x(xp, xt);
      for (int r = 0; r < RPS; r++) {
        float s, b;
        unpack(gp[r * G], table, from, s, b);
        res[r] += dot3(wp + r * WB, xt, s, b, sum);
      }
    }
    for (int r = 0; r < RPS; r++) {
      float weighted = float(static_cast<bfloat>(simd_sum(res[r]))) * share[pair];
      total[r] = total[r] + weighted;
    }
  }
  if (lid == 0) for (int r = 0; r < RPS; r++) y[size_t(token) * R + row0 + r] = static_cast<bfloat>(total[r]);
"""
_EXPAND = """
  uint n = thread_position_in_grid.y, i = thread_position_in_grid.x;
  float s, b;
  unpack(words[size_t(n) * N + i], table, first[n], s, b);
  scales[size_t(n) * N + i] = bfloat(s);
  biases[size_t(n) * N + i] = bfloat(b);
"""


@cache
def _kernels() -> dict:
    one = ["x", "w", "words", "table", "first", "idx"]
    make = lambda name, ins, src: mx.fast.metal_kernel(name=name, input_names=ins, output_names=["y"], header=COHERENT + _UNPACK + _DOT, source=src)
    return {"multiply": make("compact_multiply", one, _MULTIPLY), "glu": make("compact_glu", [*one, "up_w", "up_words", "up_table", "up_first"], _GLU),
            "down": make("compact_down", [*one, "share"], _DOWN),
            "expand": mx.fast.metal_kernel(name="expand_words", input_names=["words", "table", "first"], output_names=["scales", "biases"], header=_UNPACK, source=_EXPAND)}


def _run(name: str, inputs: list, rows: int, groups: int, per: int, n: int):
    """n results of `rows` numbers. per: the K of the kernel."""
    return _kernels()[name](inputs=inputs, template=[("R", rows), ("C", groups * 64), ("K", per)], grid=(64, rows // 8, n), threadgroup=(64, 1, 1),
                            output_shapes=[(n, rows)], output_dtypes=[mx.bfloat16])[0]


def expand(words, table, first):
    """BF16 scales and biases of all experts in `words` [n, R, groups]."""
    n, N = len(words), words.shape[1] * words.shape[2]
    return _kernels()["expand"](inputs=[words, table, first], template=[("N", N)], grid=(N, n, 1), threadgroup=(256, 1, 1), output_shapes=[words.shape] * 2, output_dtypes=[mx.bfloat16] * 2)


class CompactWeights(dict):
    """role -> tensor of a CompactPool, with the experts' network on top: what CacheRuntime.apply needs."""

    def __init__(self, parts: dict, tables: dict, own: bool):
        super().__init__(parts)
        self.tables, self.own = tables, own

    def _of(self, p: str, idx=None) -> list:
        a = [self[f"{p}.weight"], self[f"{p}.words"], self[f"{p}.first"]]
        a = a if idx is None else [v[idx] for v in a]
        return [*a[:2], self.tables[p], a[2]]

    def expanded(self, idx=None) -> dict:
        """The experts (or those at `idx`) in the checkpoint's form, lazy: for MLX's own kernels."""
        out = {}
        for p in PROJ:
            w, words, table, first = self._of(p, idx)
            out[f"{p}.weight"] = w
            out[f"{p}.scales"], out[f"{p}.biases"] = expand(words, table, first)
        return out

    def _shape(self, p: str) -> tuple:
        return self[f"{p}.words"].shape[1:]

    def network(self, x, idx):
        """SwitchGLU: x [..., T, d], idx [..., T, k] -> [..., T, k, d]."""
        k, i = idx.shape[-1], idx.reshape(-1).astype(mx.uint32)
        return _run("multiply", [self._glu(x, i, k), *self._of("down_proj"), i], *self._shape("down_proj"), 1, i.size).reshape(*idx.shape, -1)

    def mixed(self, x, idx, share):
        """The experts' outputs weighted with `share` [..., T, k] float32 and summed: [..., T, d]."""
        k, i = idx.shape[-1], idx.reshape(-1).astype(mx.uint32)
        return _run("down", [self._glu(x, i, k), *self._of("down_proj"), i, share.reshape(-1)], *self._shape("down_proj"), k, i.size // k).reshape(x.shape)

    def _glu(self, x, i, k: int):
        return _run("glu", [x.reshape(-1, x.shape[-1]), *self._of("gate_proj"), i, *self._of("up_proj")], *self._shape("up_proj"), k, i.size)


class CompactPool(SlotPool):
    def __init__(self, store, n_slots: int):
        super().__init__(store, n_slots)
        self.bf16 = set()
        # a row whose read has failed may point past its own exceptions, but never past the table
        self.tables = {p: mx.array(np.concatenate([store.tables[p], np.zeros(TABLE_MAX, np.uint32)])) for p in PROJ}
        mx.eval(list(self.tables.values()))
        self.own = self._agrees()

    def weights(self, lo: int | None = None, hi: int | None = None) -> CompactWeights:
        return CompactWeights({r: self.tensor(r) if lo is None else self.tensor(r)[lo:hi] for r in self.roles}, self.tables, self.own)

    def stack(self, lo: int, hi: int) -> dict:
        w = self.weights(lo, hi).expanded()
        mx.eval(list(w.values()))
        return w

    def _agrees(self) -> bool:
        """Does our multiply give MLX's bits, on random experts of this shape?"""
        return agrees(tuple(tuple(self.arrays[f"{p}.words"].shape[1:]) for p in PROJ))


@cache
def agrees(shapes: tuple, n: int = 9) -> bool:
    """shapes: (rows, groups of 64 weights) of the three projections. n: at least 8, because MLX hands smaller arrays to kernels in another address space."""
    if any(r % 8 or g % 8 for r, g in shapes):
        return False                                    # MLX uses another kernel then
    rng, parts, tables, plain = np.random.default_rng(0), {}, {}, {}
    for p, (R, G) in zip(PROJ, shapes):
        s = mx.array(rng.uniform(1e-3, 2e-2, (n, R, G)).astype(np.float32) * rng.choice([-1, 1], (n, R, G))).astype(mx.bfloat16)
        z = mx.array(np.array(s.astype(mx.float32)) * rng.choice([-5, -4, -4, -4, -3, 0.5], (n, R, G), p=[.1, .3, .3, .19, .1, .01])).astype(mx.bfloat16)
        table: list = []
        words, first = encode(np.array(s.view(mx.uint16)), np.array(z.view(mx.uint16)), table)
        w = mx.array(rng.integers(0, 2**32, (n, R, G * 6), dtype=np.uint32))
        parts |= {f"{p}.weight": w, f"{p}.words": mx.array(words), f"{p}.first": mx.array(first)}
        tables[p] = mx.array(np.array(table + [0] * 8, np.uint32))
        plain |= {f"{p}.weight": w, f"{p}.scales": s, f"{p}.biases": z}
    x = mx.array(rng.normal(size=(1, 3, shapes[0][1] * 64)).astype(np.float32)).astype(mx.bfloat16)
    idx = mx.array(rng.integers(0, n, (1, 3, 4)).astype(np.uint32))
    try:
        c = CompactWeights(parts, tables, True)
        full = c.expanded()
        same = all(mx.array_equal(full[r].view(mx.uint16), plain[r].view(mx.uint16)).item() for r in plain if not r.endswith("weight"))
        y, share = _mlx_network(plain, x, idx), mx.array(rng.random((1, 3, 4)).astype(np.float32))
        want = (y.astype(mx.float32) * share[..., None]).sum(axis=-2).astype(mx.bfloat16)
        return same and mx.array_equal(c.network(x, idx).view(mx.uint16), y.view(mx.uint16)).item() and mx.array_equal(c.mixed(x, idx, share).view(mx.uint16), want.view(mx.uint16)).item()
    except (OSError, ValueError, RuntimeError):
        return False


def _mlx_network(w: dict, x, idx):
    from mlx_vlm.models.activations import swiglu

    x = x[..., None, None, :]
    f = lambda p, a: mx.gather_qmm(a, w[f"{p}.weight"], w[f"{p}.scales"], w[f"{p}.biases"], rhs_indices=idx, transpose=True, group_size=64, bits=3)
    return f("down_proj", swiglu(f("gate_proj", x), f("up_proj", x))).squeeze(-2)
