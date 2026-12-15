"""Why does even 8-bit KV change Flint's next token so often? (S3.4 follow-up, layer-slice weight: real layers 0-5, < 6 GB)

Runs the first six real layers (full attention at 0, 1 and 5; experts at 2-5) over 8,192 WikiText-2 tokens in 512-token chunks with the
KV of the full-attention layers stored in different ways, and reports against BF16 storage:
  * the error of each codec on the real keys and values, next to a NumPy implementation of the same affine scheme;
  * how much the layer-5 output changes;
  * how often each MoE layer's router picks a different set of six experts.
Controls: storing through the compression wrapper without compressing (must be bit-identical), 384-token chunks (rounding only), and
Gaussian noise as large as the 8-bit error.

    python -m benchmarks.kv_sensitivity --out reports/data/sprint3/kv/sensitivity.json
"""

from __future__ import annotations

import argparse
import json
import pathlib

import mlx.core as mx
import numpy as np

from common.sysinfo import on_ac_power, run_manifest

N_LAYERS, TOKENS = 6, 8192


class _Noise:
    """BF16 storage plus Gaussian noise whose size is `rel` of each vector's norm."""

    def __init__(self, rel: float):
        self.rel = rel

    def encode(self, x):
        k = mx.random.key(int(x.shape[2]) * 7 + 1)
        n = mx.random.normal(x.shape, key=k) * (mx.linalg.norm(x.astype(mx.float32), axis=-1, keepdims=True) / x.shape[-1] ** 0.5 * self.rel)
        return (x.astype(mx.float32) + n).astype(x.dtype), mx.zeros((*x.shape[:-1], 0), mx.uint16)

    def decode(self, codes, meta, dtype):
        return codes


def numpy_affine(x: np.ndarray, bits: int, group: int) -> np.ndarray:
    """The affine scheme in float64: per group, offset = min, scale = range / (2^bits - 1), round to nearest."""
    g = x.reshape(*x.shape[:-1], -1, group).astype(np.float64)
    lo, hi = g.min(-1, keepdims=True), g.max(-1, keepdims=True)
    sc = np.where(hi > lo, (hi - lo) / (2**bits - 1), 1.0)
    return (np.round((g - lo) / sc) * sc + lo).reshape(x.shape)


def rel_err(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(y - x, axis=-1) / np.maximum(np.linalg.norm(x, axis=-1), 1e-6)


def main() -> None:
    from mlx_vlm.models.cache import KVCache, RotatingKVCache

    from adapters.flint.spec import spec_from_config
    from benchmarks.kv_quality import wikitext_ids
    from runtime.mlx.kv import AffineCodec, CompressedKVCache, RawCodec, install_attention
    from runtime.mlx.layerstream import LayerStreamer
    from runtime.mlx.routing import install_route_hook, uninstall_route_hook

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = spec_from_config(a.config)
    from transformers import AutoTokenizer

    ids = wikitext_ids(AutoTokenizer.from_pretrained(str(spec.path)), 32_768)[:TOKENS]
    st = LayerStreamer(spec)
    st.materialize(range(N_LAYERS))
    win = [l.self_attn.window_size for l in st.layers[:N_LAYERS]]
    full = [i for i, w in enumerate(win) if w is None]
    moe = [i for i in range(N_LAYERS) if i in spec.moe_layers]
    install_attention()
    codecs = {"raw": RawCodec(), "int8": AffineCodec(128, 8, 64), "int8-plain-quantize": AffineCodec(128, 8, 64, exact_meta=False),
              "int4": AffineCodec(128, 4, 32), "noise-0.65%": _Noise(0.0065)}

    def run(kind: str, chunk: int = 512):
        kv = [KVCache() if w is None else RotatingKVCache(max_size=w, keep=0) for w in win]
        if kind in codecs:
            kv = [CompressedKVCache().set_codecs(codecs[kind], codecs[kind], KVCache()) if w is None else c for w, c in zip(win, kv)]
        got, owner, hs = {l: [] for l in moe}, object(), []
        install_route_hook(st.lm, moe, lambda l, idx, w: got[l].append(idx), owner)
        try:
            for s in range(0, len(ids), chunk):
                x = st.embed(ids[s : s + chunk])
                for i in range(N_LAYERS):
                    x = st.run_layer(i, x, kv[i])
                mx.eval(x, [c.state for c in kv])
                hs.append(x)
        finally:
            uninstall_route_hook(st.lm, moe, owner)
        routes = {l: np.sort(np.concatenate([np.array(r)[0] for r in v]), -1) for l, v in got.items()}
        return mx.concatenate(hs, axis=1).astype(mx.float32), kv, routes

    ref, kv_ref, r_ref = run("bf16")
    out = {"run": run_manifest(), "ac_power": on_ac_power(), "tokens": len(ids), "layers": N_LAYERS, "full_attention_layers": full,
           "moe_layers": moe, "codec_error": {}, "variants": {}}
    for name, c in (("int8", codecs["int8"]), ("int8-plain-quantize", codecs["int8-plain-quantize"]), ("int4", codecs["int4"])):
        for i in full:
            for kv_name, x in zip("KV", kv_ref[i].state):
                xn = np.array(x.astype(mx.float32))
                e = rel_err(np.array(c.decode(*c.encode(x), mx.float32)), xn)
                r = rel_err(numpy_affine(xn, c.bits, c.group), xn)
                out["codec_error"][f"{name} layer {i} {kv_name}"] = {"mean": float(e.mean()), "p99": float(np.percentile(e, 99)),
                                                                    "numpy_mean": float(r.mean()), "numpy_p99": float(np.percentile(r, 99))}
    for kind, chunk in (("raw", 512), ("bf16", 384), ("noise-0.65%", 512), ("int8", 512), ("int8-plain-quantize", 512), ("int4", 512)):
        h, _, r = run(kind, chunk)
        d = np.array(mx.linalg.norm(h - ref, axis=-1) / mx.linalg.norm(ref, axis=-1))[0]
        name = "bf16, 384-token chunks" if kind == "bf16" else kind
        out["variants"][name] = {"bit_identical": bool(mx.array_equal(h, ref).item()), "output_rel_diff_mean": float(d.mean()),
                                 "output_rel_diff_p99": float(np.percentile(d, 99)),
                                 "routes_changed": {str(l): float((r[l] != r_ref[l]).any(-1).mean()) for l in moe}}
        v = out["variants"][name]
        print(f"{name:22s} identical={v['bit_identical']!s:5s} output diff {v['output_rel_diff_mean']:.5f}  routes changed "
              + " ".join(f"L{l} {100 * x:.2f}%" for l, x in v["routes_changed"].items()), flush=True)
    for k, v in out["codec_error"].items():
        print(f"{k:24s} rel err mean {v['mean']:.5f} p99 {v['p99']:.5f}  (NumPy scheme {v['numpy_mean']:.5f} / {v['numpy_p99']:.5f})")
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
