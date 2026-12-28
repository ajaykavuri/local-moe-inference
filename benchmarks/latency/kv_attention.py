"""Cost of compressed KV in attention alone (S3.4): one real full-attention layer, no experts, no SSD.

The cache is filled with `context` encoded vectors, then single tokens (decode) and 512-token chunks (prefill) go through the
layer's attention. Reported per layer; Flint has 14 full-attention layers, so a token costs 14x the difference.

    python -m benchmarks.latency.kv_attention --out runs/kv_attention.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from adapters.flint.spec import spec_from_config
from common.sysinfo import on_ac_power, run_manifest
from runtime.mlx.kv import PRESETS, kv_nbytes, make_kv
from runtime.mlx.layerstream import LayerStreamer


def main() -> None:
    from mlx_vlm.models.base import create_attention_mask

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--contexts", type=int, nargs="*", default=[1024, 8192, 32768])
    ap.add_argument("--presets", nargs="*", default=[p for p in PRESETS if "+" not in p])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = spec_from_config(a.config)
    st = LayerStreamer(spec)
    layer = st.layers[a.layer]
    att = layer.self_attn
    if att.window_size is not None:
        raise SystemExit(f"layer {a.layer} is a sliding-window layer")
    mx.eval(att.parameters())
    lm = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    rng = np.random.default_rng(0)
    x1 = mx.array(rng.standard_normal((1, 1, 2048)), mx.bfloat16)
    xs = mx.array(rng.standard_normal((1, 512, 2048)), mx.bfloat16)

    def step(x, kv):
        mask = create_attention_mask(x, kv, window_size=None)
        out = att(x, mask, kv)
        mx.eval(out, kv.state)

    acc: dict = {}
    for rnd in range(a.rounds):
        for ctx in a.contexts:
            for name in (a.presets if rnd % 2 == 0 else a.presets[::-1]):
                kv = make_kv(lm, name)[0]
                for s in range(0, ctx, 512):           # real projections of random inputs: shapes and dtypes as in the model
                    n = min(512, ctx - s)
                    step(xs[:, :n], kv)
                mx.synchronize()
                nb = kv_nbytes([kv])
                step(x1, kv)
                step(x1, kv)
                mx.reset_peak_memory()
                base = mx.get_active_memory()
                t = []
                for _ in range(a.n):
                    t0 = time.perf_counter()
                    step(x1, kv)
                    t.append(time.perf_counter() - t0)
                peak = mx.get_peak_memory() - base
                c = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    step(xs, kv)
                    c.append(time.perf_counter() - t0)
                r = acc.setdefault((ctx, name), {"decode": [], "chunk": [], "kv_bytes": nb, "decode_temp_bytes": 0})
                r["decode"] += t
                r["chunk"] += c
                r["decode_temp_bytes"] = max(r["decode_temp_bytes"], peak)
                del kv
    rows = []
    for ctx in a.contexts:
        b = np.median(acc[(ctx, a.presets[0])]["decode"]) * 1e3
        for name in a.presets:
            r = acc[(ctx, name)]
            d, c = np.median(r["decode"]) * 1e3, np.median(r["chunk"]) * 1e3
            rows.append({"context": ctx, "preset": name, "decode_ms_per_layer_p50": d, "chunk512_ms_per_layer_p50": c, "kv_bytes_per_layer": r["kv_bytes"],
                         "bits_per_number": r["kv_bytes"] * 8 / (2 * 4 * 128 * ctx), "decode_temp_bytes": r["decode_temp_bytes"]})
            print(f"{ctx:6d} {name:9s} decode {d:6.2f} ms/layer ({14 * (d - b):+6.1f} ms/token over 14 layers)  chunk {c:7.2f} ms/layer  "
                  f"{rows[-1]['bits_per_number']:.3f} bits  temp {r['decode_temp_bytes'] / 1e6:.0f} MB", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run": run_manifest(), "ac_power": on_ac_power(), "args": vars(a), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
