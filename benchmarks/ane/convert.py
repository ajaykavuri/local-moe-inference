"""Flint-DFlash2's body as a Core ML program for the Neural Engine (Sprint 4 item 7, step b). Public API only.

    <env with coremltools>/python benchmarks/ane/convert.py --bits 16 --window 512 --out runs/s4/ane/dflash_w512_fp16.mlpackage

Runs in its own environment (coremltools is not a project dependency). The program is one fixed-shape pass of the 5-layer drafter:

    in   block  [1, 8, 2048]        embeddings of the pending token and 7 mask tokens
         ctx    [1, 8, 10240]       Flint's hidden states of the tokens accepted since the last pass, padded to 8 rows
         cos/sin_b [8, 64], cos/sin_c [8, 64]     rotary angles of the block's and the new context rows' positions
         keys, values [5, 8, W, 128]              the drafter's context so far; the host keeps it as a ring (order does not matter: the
                                                  positions are already in the keys)
         mask   [1, 1, 1, W + 8]    0, or -1e4 for empty places
    out  hidden [1, 8, 2048], new_keys, new_values [5, 8, 8, 128]

The output head (150,144 rows), shared with Flint, and the choice among the 16 best candidates stay outside: the head is Flint's own 4-bit matrix.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

L, H, KV, D, d, B = 5, 32, 8, 128, 2048, 8
SCALE = np.float16(1 / 16)   # the residual stream passes 65,504 in layer 4 and overflows fp16 (bf16 on the GPU does not); it is only ever read through an RMSNorm, so its scale is free


def tensors(path):
    raw = np.memmap(path, np.uint8, "r")
    n = struct.unpack("<Q", raw[:8].tobytes())[0]
    head = json.loads(raw[8 : 8 + n].tobytes())
    def get(k):
        t = head[k]
        a, b = t["data_offsets"]
        u = raw[8 + n + a : 8 + n + b].view(np.uint16).astype(np.uint32) << 16       # BF16
        return u.view(np.float32).reshape(t["shape"])
    return get


def build(get, W: int):
    f16 = lambda a: a.astype(np.float16)
    lin = lambda x, k, name=None: mb.linear(x=x, weight=f16(get(k)), **({"name": name} if name else {}))

    def rms(x, w):
        """RMSNorm without overflow in 16-bit: divide by the largest entry first."""
        m = mb.add(x=mb.reduce_max(x=mb.abs(x=x), axes=[-1], keep_dims=True), y=np.float16(1e-4))
        y = mb.real_div(x=x, y=m)
        r = mb.sqrt(x=mb.reduce_mean(x=mb.mul(x=y, y=y), axes=[-1], keep_dims=True))
        return mb.mul(x=mb.real_div(x=y, y=mb.add(x=r, y=np.float16(1e-4))), y=f16(w))

    def heads(x, n, rows):
        return mb.transpose(x=mb.reshape(x=x, shape=[1, rows, n, D]), perm=[0, 2, 1, 3])

    def rope(x, cos, sin):                                      # split-half pairing
        a, b = mb.split(x=x, num_splits=2, axis=-1)
        return mb.concat(values=[mb.sub(x=mb.mul(x=a, y=cos), y=mb.mul(x=b, y=sin)), mb.add(x=mb.mul(x=a, y=sin), y=mb.mul(x=b, y=cos))], axis=-1)

    def conv(x, dyn, base):                                     # two-tap grouped dynamic convolution over the block
        g = d // 16
        blocks = mb.reshape(x=x, shape=[1, B, g, 16])
        prev = mb.concat(values=[np.zeros((1, 1, g, 16), np.float16), mb.slice_by_size(x=blocks, begin=[0, 0, 0, 0], size=[1, B - 1, g, 16])], axis=1)
        out = None
        for o, v in enumerate((blocks, prev)):
            k = mb.reshape(x=mb.slice_by_size(x=dyn, begin=[0, 0, o, 0], size=[1, B, 1, g]), shape=[1, B, g, 1])
            t = mb.mul(x=mb.add(x=k, y=f16(base[o].reshape(1, 1, g, 16))), y=v)
            out = t if out is None else mb.add(x=out, y=t)
        return mb.reshape(x=out, shape=[1, B, d])

    F = types.fp16
    S = lambda *s: mb.TensorSpec(shape=s, dtype=F)

    @mb.program(input_specs=[S(1, B, d), S(1, B, 5 * d), S(B, 64), S(B, 64), S(B, 64), S(B, 64), S(L, KV, W, D), S(L, KV, W, D), S(1, 1, 1, W + B)],
                opset_version=ct.target.macOS15)
    def prog(block, ctx, cos_b, sin_b, cos_c, sin_c, keys, values, mask):
        x = mb.mul(x=block, y=SCALE)
        c = rms(lin(ctx, "fc.weight"), get("hidden_norm.weight"))
        full = mb.concat(values=[mask, np.zeros((1, 1, 1, B), np.float16)], axis=-1)
        nk, nv = [], []
        for i in range(L):
            p = f"layers.{i}."
            a = p + "self_attn."
            for part in ("attention", "mlp"):
                h = rms(x, get(p + ("input_layernorm" if part == "attention" else "post_attention_layernorm") + ".weight"))
                dyn = mb.reshape(x=lin(h, p + f"{part}_conv.kernel_projection.weight"), shape=[1, B, 4, d // 16])
                base = get(p + f"{part}_conv.base_kernel")
                h = conv(h, mb.slice_by_size(x=dyn, begin=[0, 0, 0, 0], size=[1, B, 2, d // 16]), base[0])
                if part == "attention":
                    q = rope(rms(heads(lin(h, a + "q_proj.weight"), H, B), get(a + "q_norm.weight")), cos_b, sin_b)
                    kb = rope(rms(heads(lin(h, a + "k_proj.weight"), KV, B), get(a + "k_norm.weight")), cos_b, sin_b)
                    kc = rope(rms(heads(lin(c, a + "k_proj.weight"), KV, B), get(a + "k_norm.weight")), cos_c, sin_c)
                    vb, vc = heads(lin(h, a + "v_proj.weight"), KV, B), heads(lin(c, a + "v_proj.weight"), KV, B)
                    nk.append(kc)
                    nv.append(vc)
                    one = lambda t: mb.slice_by_size(x=t, begin=[i, 0, 0, 0], size=[1, KV, W, D])
                    n = W + 2 * B
                    k = mb.concat(values=[one(keys), kc, kb], axis=2)
                    v = mb.concat(values=[one(values), vc, vb], axis=2)
                    # 4 query heads share a key head: [KV, 4 * 8 queries, D] x [KV, n, D]
                    q = mb.reshape(x=q, shape=[KV, H // KV * B, D])
                    s = mb.matmul(x=q, y=mb.reshape(x=k, shape=[KV, n, D]), transpose_y=True)
                    s = mb.add(x=mb.mul(x=s, y=np.float16(D**-0.5)), y=mb.reshape(x=full, shape=[1, 1, n]))
                    o = mb.matmul(x=mb.softmax(x=s, axis=-1), y=mb.reshape(x=v, shape=[KV, n, D]))
                    o = mb.transpose(x=mb.reshape(x=o, shape=[1, H, B, D]), perm=[0, 2, 1, 3])
                    h = lin(mb.reshape(x=o, shape=[1, B, H * D]), a + "o_proj.weight")
                else:
                    m = p + "mlp."
                    h = lin(mb.mul(x=mb.silu(x=lin(h, m + "gate_proj.weight")), y=lin(h, m + "up_proj.weight")), m + "down_proj.weight")
                h = conv(mb.mul(x=h, y=SCALE), mb.slice_by_size(x=dyn, begin=[0, 0, 2, 0], size=[1, B, 2, d // 16]), base[1])
                x = mb.add(x=x, y=h)
        return (mb.identity(x=rms(x, get("norm.weight")), name="hidden"), mb.concat(values=nk, axis=0, name="new_keys"), mb.concat(values=nv, axis=0, name="new_values"))

    return prog


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="model.safetensors of incoai/Flint-DFlash2")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--bits", type=int, choices=(4, 8, 16), default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = ct.convert(build(tensors(a.weights), a.window), convert_to="mlprogram", compute_precision=None, compute_units=ct.ComputeUnit.CPU_AND_NE,
                   minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
    if a.bits == 8:
        m = cto.linear_quantize_weights(m, cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")))
    elif a.bits == 4:
        m = cto.palettize_weights(m, cto.OptimizationConfig(global_config=cto.OpPalettizerConfig(mode="kmeans", nbits=4, granularity="per_grouped_channel", group_size=16)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    m.save(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
