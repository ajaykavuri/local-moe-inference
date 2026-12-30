"""Compressed attention KV caches (Sprint 3 item 3, S3.4).

Each key or value vector (one head, one token: `head_dim` numbers) is encoded on its own into fixed-width codes plus a little
metadata. The upstream KVCache / RotatingKVCache store both like ordinary numbers, so growing, trimming and the sliding window need no
new code, and the size of `state` IS the compressed size.

Attention then works in one of two ways:
  * decode the layer's whole context to BF16 and use the normal fused kernel: prompts, sliding-window layers, and the affine formats.
  * one token (decode) in a full-attention layer with TurboQuant on both sides: `_packed_attention`, directly on the encoded data, because
    undoing the rotation of a 32k context for every generated token cost ~140 ms over the 14 layers. For the affine formats the
    direct way was slower than decoding. benchmarks/latency/kv_attention.py measures the cost of both.
Flint's attention has a learned sink per head, which the library's attention on quantized data refuses. In MLX's kernel a sink is one
more key with logit `sink` and value zero, which is what `_packed_attention` adds.

Codecs (spec string):
  affine:BITS:GROUP   mx.quantize: scale and offset (BF16 each) per GROUP numbers -> BITS + 32/GROUP bits per number
  tq:BITS             TurboQuant-style (arXiv:2504.19874): the vector's norm (float16), then a random rotation and a scalar codebook
                      that is optimal for the rotated distribution -> BITS + 16/head_dim bits per number. Uses mlx-vlm's codec,
                      without the paper's inner-product (QJL) correction.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
from mlx_vlm.models.cache import KVCache, RotatingKVCache


class RawCodec:
    """Not compressed (the other half of a keys-only or values-only configuration)."""

    def encode(self, x):
        return x, mx.zeros((*x.shape[:-1], 0), mx.uint16)

    def decode(self, codes, meta, dtype):
        return codes


class AffineCodec:
    """`bits` per number plus a BF16 scale and offset per `group` numbers, unpacked by mx.dequantize.

    Quantizing BF16 data with mx.quantize rounds the scale and offset to BF16 AFTER choosing the codes, and the offset's lost precision
    then shows in every number: on Flint's real keys, 27-39% more error than the scheme itself has (benchmarks/kv_sensitivity.py).
    Here the codes are chosen for the already-rounded scale and offset, so the rounding is absorbed. Storing the scale and offset as
    float16 fixed the error as well, but unpacking from float16 cost ~8 ms more per token at 32k. `exact_meta=False` is plain mx.quantize."""

    def __init__(self, dim: int, bits: int, group: int, exact_meta: bool = True):
        if dim % group or (dim * bits) % 32:
            raise ValueError(f"affine:{bits}:{group} does not fit head_dim {dim}")
        self.dim, self.bits, self.group, self.exact_meta = dim, bits, group, exact_meta
        self.top = 2**bits - 1
        self._shift = mx.array([bits * i for i in range(32 // bits)], mx.uint32)
        self._encode = None

    def encode(self, x: mx.array) -> tuple[mx.array, mx.array]:
        if not self.exact_meta:
            q, scales, biases = mx.quantize(x, group_size=self.group, bits=self.bits)
            return q, mx.concatenate([scales, biases], axis=-1).astype(mx.bfloat16)
        if self._encode is None:     # one fused kernel graph instead of ~10 launches per new token and layer
            self._encode = mx.compile(self._encode_exact)
        return self._encode(x)

    def _encode_exact(self, x: mx.array) -> tuple[mx.array, mx.array]:
        g = x.astype(mx.float32).reshape(*x.shape[:-1], self.dim // self.group, self.group)
        lo, hi = g.min(axis=-1, keepdims=True), g.max(axis=-1, keepdims=True)
        # the stored offset may not be above the smallest number and the stored scale may not shrink the range: nudge by more than
        # half a BF16 step (2^-9 relative) before rounding (an offset of exactly 0 stays 0)
        b = (lo - mx.abs(lo) * 2**-8).astype(mx.bfloat16)
        s = (mx.maximum(hi - b.astype(mx.float32), 1e-20) / self.top * (1 + 2**-7)).astype(mx.bfloat16)
        q = mx.clip(mx.round((g - b.astype(mx.float32)) / s.astype(mx.float32)), 0, self.top).astype(mx.uint32)
        per = 32 // self.bits                                    # MLX packs the lowest bits first
        q = (q.reshape(*x.shape[:-1], self.dim // per, per) << self._shift).sum(axis=-1).astype(mx.uint32)
        return q, mx.concatenate([s[..., 0], b[..., 0]], axis=-1)

    def decode(self, codes: mx.array, meta: mx.array, dtype) -> mx.array:
        scales, biases = mx.split(meta, 2, axis=-1)
        return mx.dequantize(codes, scales, biases, group_size=self.group, bits=self.bits).astype(dtype)


class TurboCodec:
    def __init__(self, dim: int, bits: int):
        from mlx_vlm.turboquant import DEFAULT_TURBOQUANT_SEED, _TurboQuantMSECodec

        if dim & (dim - 1) or (dim * bits) % 32:
            raise ValueError(f"tq:{bits} does not fit head_dim {dim}")
        self.codec = _TurboQuantMSECodec(dim, bits, DEFAULT_TURBOQUANT_SEED)

    def encode(self, x: mx.array) -> tuple[mx.array, mx.array]:
        st = self.codec.quantize(x)
        return st.indices, st.norms[..., None]

    def _state(self, codes, meta):
        from mlx_vlm.turboquant import TurboQuantMSEState

        return TurboQuantMSEState(mx.contiguous(meta[..., 0]), mx.contiguous(codes))

    def decode(self, codes: mx.array, meta: mx.array, dtype) -> mx.array:
        return self.codec.dequantize(self._state(codes, meta)).astype(dtype)

    def scores(self, q: mx.array, codes, meta) -> mx.array:
        """q [B, kv_heads, R, dim] . every stored vector -> [B, kv_heads, R, tokens]"""
        return self.codec.score(q[:, :, :, None, :], self._state(codes, meta))[:, :, :, 0, :]

    def weighted_sum(self, w: mx.array, codes, meta) -> mx.array:
        """w [B, kv_heads, R, tokens] -> [B, kv_heads, R, dim]"""
        return self.codec.weighted_sum(w[:, :, :, None, :], self._state(codes, meta))[:, :, :, 0, :]


def make_codec(spec: str | None, dim: int):
    if spec is None:
        return RawCodec()
    kind, *args = spec.split(":")
    if kind == "affine" and len(args) == 2:
        return AffineCodec(dim, int(args[0]), int(args[1]))
    if kind == "tq" and len(args) == 1:
        return TurboCodec(dim, int(args[0]))
    raise ValueError(f"unknown KV codec {spec!r}")


@dataclass(frozen=True)
class KVConfig:
    """Codec specs per layer type, keys and values separately. None = BF16, stored as is."""

    full_k: str | None = None
    full_v: str | None = None
    swa_k: str | None = None
    swa_v: str | None = None


def _both(k: str, v: str) -> dict[str, KVConfig]:
    """A format for the full-attention layers only, and for every layer. The 35 sliding-window layers hold ~37 MB at any length."""
    return {"": KVConfig(k, v), "+swa": KVConfig(k, v, k, v)}


PRESETS: dict[str, KVConfig] = {"bf16": KVConfig()}
for _name, _k, _v in (("int8", "affine:8:64", "affine:8:64"), ("int4", "affine:4:32", "affine:4:32"), ("int4-g64", "affine:4:64", "affine:4:64"),
                      ("tq4", "tq:4", "tq:4"), ("tq4k3v", "tq:4", "tq:3"), ("tq3", "tq:3", "tq:3")):
    for _suffix, _cfg in _both(_k, _v).items():
        PRESETS[_name + _suffix] = _cfg


class _Compressed:
    """Mixin in front of an upstream cache class. The upstream code stores the codes; a second cache of the same class, updated in step,
    stores the metadata. Attention gets decoded numbers."""

    packed_decode = False

    def set_codecs(self, k, v, meta_cache):
        self._kc, self._vc, self._meta = k, v, meta_cache
        self._packed = self.packed_decode and isinstance(k, TurboCodec) and isinstance(v, TurboCodec)
        return self

    def update_and_fetch(self, keys, values):
        (kc, km), (vc, vm) = self._kc.encode(keys), self._vc.encode(values)
        kc, vc = super().update_and_fetch(kc, vc)
        km, vm = self._meta.update_and_fetch(km, vm)
        if self._packed and keys.shape[2] == 1:
            return (kc, km), (vc, vm)             # encoded: `attention` below knows what to do with them
        return self._kc.decode(kc, km, keys.dtype), self._vc.decode(vc, vm, values.dtype)

    @property
    def state(self):
        return (*super().state, *self._meta.state)


class CompressedKVCache(_Compressed, KVCache):
    packed_decode = True


class CompressedRotatingKVCache(_Compressed, RotatingKVCache):
    pass


def _packed_attention(queries, k: tuple, v: tuple, cache, scale, sinks):
    """Attention of ONE new token to the whole encoded context (nothing to mask)."""
    B, H, _, D = queries.shape
    G = k[0].shape[1]                                      # kv heads; each serves R = H / G query heads, which share one matmul
    q = queries.reshape(B, G, H // G, D).astype(mx.float32) * scale
    s = cache._kc.scores(q, *k)
    if sinks is not None:
        s = mx.concatenate([mx.broadcast_to(sinks.astype(mx.float32).reshape(1, G, H // G, 1), (B, G, H // G, 1)), s], axis=-1)
    w = mx.softmax(s, axis=-1, precise=True)
    if sinks is not None:
        w = w[..., 1:]                                  # the sink's value is zero
    return cache._vc.weighted_sum(mx.contiguous(w), *v).reshape(B, H, 1, D).astype(queries.dtype)


def install_attention() -> None:
    """Teach the upstream Flint attention about encoded keys and values. Every other cache takes the original path unchanged."""
    import mlx_vlm.models.flint.language as language

    if getattr(language.scaled_dot_product_attention, "_packed", False):
        return
    original = language.scaled_dot_product_attention

    def attention(queries, keys, values, cache=None, scale=1.0, mask=None, sinks=None):
        if isinstance(keys, tuple):
            if mask is not None:
                raise ValueError("attention on encoded keys and values takes one token and no mask")
            return _packed_attention(queries, keys, values, cache, scale, sinks)
        return original(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)

    attention._packed = True
    language.scaled_dot_product_attention = attention


def resolve(cfg: KVConfig | str | None) -> KVConfig:
    if isinstance(cfg, str):
        if cfg not in PRESETS:
            raise ValueError(f"unknown KV preset {cfg!r}; one of {sorted(PRESETS)}")
        return PRESETS[cfg]
    return cfg or KVConfig()


def make_kv(lm, cfg: KVConfig | str | None = None) -> list:
    """One cache per layer. Layers without compression get the upstream cache object itself (bit-exact path)."""
    cfg = resolve(cfg)
    out = []
    for layer in lm.model.layers:
        a = layer.self_attn
        ks, vs = (cfg.full_k, cfg.full_v) if a.window_size is None else (cfg.swa_k, cfg.swa_v)
        if ks is None and vs is None:
            out.append(KVCache() if a.window_size is None else RotatingKVCache(max_size=a.window_size, keep=0))
            continue
        install_attention()
        if a.window_size is None:
            c, meta = CompressedKVCache(), KVCache()
        else:
            c, meta = (cls(max_size=a.window_size, keep=0) for cls in (CompressedRotatingKVCache, RotatingKVCache))
        out.append(c.set_codecs(make_codec(ks, a.head_dim), make_codec(vs, a.head_dim), meta))
    return out


def compress_in_place(lm, caches: list, cfg) -> dict:
    """Last resort of the adaptive budget: re-store the full-attention KV of a running conversation in `cfg`'s format, one layer at a
    time, replacing the list entries. One-way: the lost precision does not come back. Sliding-window layers are left alone."""
    cfg = resolve(cfg)
    before, n = kv_nbytes(caches), 0
    for i, (layer, c) in enumerate(zip(lm.model.layers, caches)):
        a = layer.self_attn
        if type(c) is not KVCache or c.keys is None or (cfg.full_k is None and cfg.full_v is None):
            continue
        install_attention()
        nc = CompressedKVCache().set_codecs(make_codec(cfg.full_k, a.head_dim), make_codec(cfg.full_v, a.head_dim), KVCache())
        k, v = c.state
        nc.update_and_fetch(k, v)
        mx.eval(nc.state)
        caches[i] = nc
        del c, k, v
        n += 1
    mx.clear_cache()
    return {"layers": n, "kv_before": before, "kv_after": kv_nbytes(caches)}


def kv_nbytes(caches: list) -> int:
    """Bytes of the stored context, metadata included, unused capacity excluded."""
    return int(sum(a.nbytes for c in caches for a in c.state if a is not None))


def kv_scalars(lm, caches: list) -> int:
    """How many key and value numbers the caches represent."""
    return sum(2 * c.state[0].shape[1] * c.state[0].shape[2] * l.self_attn.head_dim
               for l, c in zip(lm.model.layers, caches) if c.state[0] is not None)


def checkpoint(caches: list) -> list:
    """What `restore` needs to take back everything fed after this point, however far it got in each layer. For the full-attention layers
    that is only the length, because entries beyond it are overwritten; holding on to their arrays would double the memory of a long context.
    The sliding-window layers (~37 MB together) overwrite their oldest entries, so their arrays are kept."""
    out = []
    for c in caches:
        if type(c) not in (KVCache, RotatingKVCache):
            raise ValueError("only uncompressed attention caches can be taken back")
        keep = c.keys is not None and type(c) is RotatingKVCache
        out.append((c.keys is None, c.keys[:] if keep else None, c.values[:] if keep else None, c.offset, getattr(c, "_idx", None)))
    return out


def restore(caches: list, saved: list) -> None:
    for c, (empty, keys, values, offset, idx) in zip(caches, saved):
        if empty:
            c.keys = c.values = None
        elif keys is not None:
            c.keys, c.values = keys, values
        c.offset = offset
        if idx is not None:
            c._idx = idx
