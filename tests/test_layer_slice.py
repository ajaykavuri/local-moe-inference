"""S1.3b (T2): every MoE layer of the REAL checkpoint, in windows of <= 4 layers.

The resident window is the unmodified upstream mlx-vlm DecoderLayer. The offloaded window is the
same layers with OffloadedSwitchGLU reading experts in place. Hidden states and router
selections/weights must be bit-identical for every step. Inputs are the real activations: each
window's input is the previous window's (resident) output. The steps are two prefill chunks
(512 + 88 tokens, past the 513-token sliding window) followed by 3 decode tokens, each with its
own KV caches.
"""

import mlx.core as mx
import numpy as np
import pytest

from engine.common.sysinfo import proc_mem
from engine.runtime.layerstream import LayerStreamer, StreamRouteHook
from engine.runtime.offload import NoCache, OffloadedSwitchGLU, OffloadStats
from engine.storage.io.store import ExpertStore

pytestmark = pytest.mark.layer_slice

WINDOW = 4
PREFILL, CHUNK, DECODE = 600, 512, 3


def _token_ids(spec, n):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(spec.path))
    text = ("Mixture-of-experts models route each token to a few experts. "
            "def merge(intervals):\n    intervals.sort()\n    out = []\n    for s, e in intervals:\n"
            "        if out and s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n"
            "        else:\n            out.append([s, e])\n    return out\n") * 40
    ids = tok.encode(text)
    assert len(ids) >= n
    return ids[:n]


def test_layer_slices_bit_exact(real_spec, real_manifest):
    spec = real_spec
    st = LayerStreamer(spec)
    ids = _token_ids(spec, PREFILL + DECODE)
    steps = [(0, ids[:CHUNK]), (CHUNK, ids[CHUNK:PREFILL])] + [(PREFILL + d, [ids[PREFILL + d]]) for d in range(DECODE)]
    xs = [st.embed(chunk) for _, chunk in steps]

    def run(layer_ids, inputs, hook):
        caches = {i: c for i, c in zip(range(spec.num_layers), st.lm.make_cache()) if i in layer_ids}
        outs, routes = [], []
        for k, x in enumerate(inputs):
            if hook:
                hook.current = k
            for i in layer_ids:
                x = st.run_layer(i, x, caches[i])
            mx.eval(x, [caches[i].state for i in layer_ids])
            outs.append(x)
            moe = [i for i in layer_ids if i in spec.moe_layers]
            if hook and moe:
                routes.append(hook.take(k, moe))
        return outs, routes

    # Dense layers 0-1 (resident only), producing real inputs for the first MoE window.
    st.materialize(spec.dense_layers)
    xs, _ = run(spec.dense_layers, xs, None)
    st.release(spec.dense_layers)

    store = ExpertStore(real_manifest, spec.path, nocache=True)
    stats = OffloadStats()
    residency = NoCache(store, stats)
    cfg = spec.config
    windows = [spec.moe_layers[i : i + WINDOW] for i in range(0, len(spec.moe_layers), WINDOW)]
    covered = []
    for win in windows:
        hook = StreamRouteHook(st.lm, win)
        st.materialize(win)
        ref_out, ref_routes = run(win, xs, hook)

        originals = {i: st.layers[i].mlp.switch_mlp for i in win}
        for i in win:
            quant = {p: spec.proj_quant(i, p) for p in ("gate_proj", "up_proj", "down_proj")}
            st.layers[i].mlp.switch_mlp = OffloadedSwitchGLU(i, residency, spec.num_experts, cfg["hidden_size"],
                                                             cfg["moe_intermediate_size"], quant, {})
        off_out, off_routes = run(win, xs, hook)
        for i in win:
            st.layers[i].mlp.switch_mlp = originals[i]

        for k in range(len(steps)):
            assert mx.array_equal(off_out[k], ref_out[k]).item(), f"window {win} step {k}: hidden states differ"
            assert np.array_equal(off_routes[k][0], ref_routes[k][0]), f"window {win} step {k}: experts differ"
            assert np.array_equal(off_routes[k][1], ref_routes[k][1]), f"window {win} step {k}: router weights differ"
        hook.uninstall()
        st.release(win)
        covered += win
        xs = ref_out
        assert proc_mem().lifetime_max_footprint < 6 * 2**30, "T2 must stay <= 6 GB"

    assert covered == spec.moe_layers
    assert stats.misses > 0
    store.close()


def test_layer_major_prefill_bit_exact_on_real_layers(real_spec, real_manifest):
    """S3.10 on real weights: layers 0-5 (2 dense + 4 MoE) over a 3-chunk prompt. Layer-major prefill with read-ahead
    against the upstream layers run chunk by chunk: last chunk's hidden states, every route, every KV cache."""
    from types import SimpleNamespace

    from engine.cache.manager import CacheConfig
    from engine.runtime.cached import CachedSwitchGLU, CacheRuntime
    from engine.runtime.prefill import LayerMajorPrefill
    from engine.runtime.routing import RouteRecorder

    spec, n = real_spec, 6
    moe = [l for l in spec.moe_layers if l < n]
    st = LayerStreamer(spec)
    ids = (_token_ids(spec, 600) * 2)[:1123]
    st.materialize(range(n))
    lm = SimpleNamespace(model=SimpleNamespace(layers=st.layers[:n], embed_tokens=st.lm.model.embed_tokens, norm=st.lm.model.norm))

    kv_ref = st.lm.make_cache()[:n]
    with RouteRecorder(moe).install(lm) as rec:
        for s in range(0, len(ids), CHUNK):
            x = st.embed(ids[s : s + CHUNK])
            for i in range(n):
                x = st.run_layer(i, x, kv_ref[i])
            ref = st.lm.model.norm(x)
            mx.eval(ref, [c.state for c in kv_ref])
            rec.flush("prefill", s)
        ref_routes = rec.stacked("prefill")

    store = ExpertStore(real_manifest, spec.path, nocache=True)
    view = SimpleNamespace(moe_layers=moe, num_experts=spec.num_experts)
    phase = {"phase": "prefill"}
    rt = CacheRuntime(view, store, CacheConfig(300, 16), phase)
    for l in moe[:2]:       # some experts already in the decode cache: these are copied, not read
        plan = rt.cache.access(l, range(0, 256, 4), "decode")
        rt.io.read_now([(l, e, s) for e, s in plan.reads])
        rt.cache.release()
    cfg = spec.config
    for i in moe:
        quant = {p: spec.proj_quant(i, p) for p in ("gate_proj", "up_proj", "down_proj")}
        st.layers[i].mlp.switch_mlp = CachedSwitchGLU(i, rt, spec.num_experts, cfg["hidden_size"], cfg["moe_intermediate_size"], quant)
    pre = LayerMajorPrefill(rt)
    for _ in range(2):
        kv = st.lm.make_cache()[:n]
        with RouteRecorder(moe).install(lm) as rec:
            h = pre.run(lm, ids, kv, CHUNK, rec)
            routes = rec.stacked("prefill")
        assert mx.array_equal(h, ref).item()
        assert all(np.array_equal(a, b) for a, b in zip(routes, ref_routes))
        for a, b in zip(kv, kv_ref):
            assert all(mx.array_equal(x, y).item() for x, y in zip(a.state, b.state))
    assert rt.cache.stats["prefill"].hits > 0
    assert proc_mem().lifetime_max_footprint < 6 * 2**30, "T2 must stay <= 6 GB"
    mx.synchronize()
    pre.close()
    rt.close()
    store.close()
