"""What a stop at every MoE layer costs, and which ways around it help (Sprint 4 experiment, step 1). HEAVY: real layers, real reads, ~6 GB.

    python -m benchmarks.latency.branch_micro

Residency is faked: 12 experts per layer are loaded and expert e uses number e % 12, so every layer is "all resident" with real kernels and
shapes (the outputs are meaningless). With n misses per layer, n of the 6 experts are read again from the SSD before they are used.
Not in here: cache bookkeeping, prediction and prefetch, which take host time as well. Arms:
    normal          the engine's loop: read the route, look up the slots, wait for reads, send the experts, send the next router
    roll            send the experts and the next router before reading the route (runtime/mlx/branch.py)
    block-K         read the routes only every K layers
    split           experts that are there and the shared expert are computed while the others are read
    queue           wait on the reads, not on the kernels that keep the GPU warm (CacheRuntime.wait, warm_queue)
    queue+build     ... and build the rest of the layer's graph while the reads run
    /mb             with MLX's command-buffer size limit lifted
Also checks that computing the 6 experts in two calls gives the same bits as in one.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import wait as wait_futures

import mlx.core as mx
import numpy as np

K = 12          # experts loaded per layer


def main() -> None:
    from adapters.flint.spec import spec_from_config
    from benchmarks.run import ACTIVATION_MAPS
    from cache.manager import CacheConfig
    from common.memwatch import MemWatch
    from prefetch.activation import EnginePredictor
    from runtime.mlx.engine import build_engine, close_engine, generate
    from storage.manifest.build import manifest_path_from_config
    from storage.packer.pack import PackedStore, default_out

    cfg = "configs/flint.yaml"
    spec, rng = spec_from_config(cfg), np.random.default_rng(0)
    with MemWatch(max_footprint=int(10e9), max_swap_growth=2**30):
        eng = build_engine(spec, "cached", json.loads(manifest_path_from_config(cfg).read_text()), wait_mode="warm", cache_cfg=CacheConfig(900, 256, phase_mode="separate"),
                           store=PackedStore(default_out(cfg), ckpt_path=spec.path, nocache=True))
        rt, lm, moe, pred = eng.runtime, eng.lm, spec.moe_layers, EnginePredictor.load(ACTIVATION_MAPS)
        layers = lm.model.layers
        kv = generate(eng, list(range(100, 400)), 4, keep_kv=True).kv
        base = {l: i * K for i, l in enumerate(moe)}
        rt.io.read_now([(l, e, base[l] + e) for l in moe for e in range(K)])
        W = {r: rt.pool.tensor(r) for r in rt.pool.roles}
        host = {l: (base[l] + np.arange(256) % K).astype(np.uint32) for l in moe}
        table = {l: mx.array(t) for l, t in host.items()}
        mx.eval(list(table.values()))
        experts = lambda l, z, slots: rt.apply(layers[l].mlp.switch_mlp, W, z, slots)

        bad = 0
        for i in range(320):
            l = moe[i % len(moe)]
            z = (mx.random.normal((1, 1, spec.config["hidden_size"])) * 0.5).astype(mx.bfloat16)
            slots, order, n = base[l] + rng.choice(K, 6, replace=False).astype(np.uint32), rng.permutation(6), int(rng.integers(1, 6))
            a, b = (experts(l, z, mx.array(slots[o][None, None])) for o in (order[:n], order[n:]))
            mx.eval(a)
            bad += not mx.array_equal(mx.concatenate([a, b], axis=2)[:, :, mx.array(np.argsort(order))], experts(l, z, mx.array(slots[None, None]))).item()
        print(f"6 experts in two calls instead of one: {bad} of 320 random splits differ")

        def front(l, x):                    # up to and including the next router
            while l not in base:
                x, l = layers[l](x, None, kv[l]), l + 1
            h = x + layers[l].self_attn(layers[l].input_layernorm(x), None, kv[l])
            z = layers[l].post_attention_layernorm(h)
            return (l, h, z, *layers[l].mlp.route(z), pred.logits(rt._next(rt.pos[l]), z))

        def finish(st, slots, routed=None, shared=None):
            l, h, z, _, w, _ = st
            routed = experts(l, z, slots) if routed is None else routed
            return h + ((routed.astype(mx.float32) * w[..., None]).sum(axis=-2).astype(z.dtype) + (layers[l].mlp.shared_expert(z) if shared is None else shared))

        def wait(futs, queue):
            while not all(f.done() for f in futs):
                if queue:
                    mx.async_eval(rt._warm @ rt._warm)
                    wait_futures(futs, timeout=1e-4)
                else:
                    mx.eval(rt._warm @ rt._warm)

        send = lambda st: mx.async_eval(st[3], st[5])
        head = lambda x: mx.argmax(lm.lm_head(lm.model.norm(x).astype(mx.float32)))
        first = lambda: lm.model.embed_tokens(mx.array([[5]]))

        def token(mode, misses):
            st = front(0, first())
            send(st)
            while True:
                l, z, nxt = st[0], st[2], None
                if mode == "roll":
                    x = finish(st, table[l][st[3]])
                    if l + 1 < len(layers):
                        nxt = front(l + 1, x)
                        send(nxt)
                    else:
                        mx.async_eval(x)
                mx.eval(st[3], st[5])
                ids = np.array(st[3])
                np.array(st[5]), np.unique(ids)
                if mode != "roll":
                    slots = host[l][ids]
                    s, build = slots.reshape(-1), mode == "queue+build"
                    futs = [rt.io.submit(l, int(i) - base[l], int(i), "demand") for i in np.unique(s[:misses])]
                    if mode == "split" and misses:
                        there, shared = experts(l, z, mx.array(s[None, None, misses:])), layers[l].mlp.shared_expert(z)
                        mx.async_eval(there, shared)
                        wait(futs, False)
                        x = finish(st, None, mx.concatenate([experts(l, z, mx.array(s[None, None, :misses])), there], axis=2), shared)
                    else:
                        if build:
                            x = finish(st, mx.array(slots))
                            nxt = front(l + 1, x) if l + 1 < len(layers) else None
                        wait(futs, mode.startswith("queue"))
                        if not build:
                            x = finish(st, mx.array(slots))
                    mx.async_eval(x)
                    if nxt is not None:
                        send(nxt)
                if l + 1 == len(layers):
                    return mx.eval(head(x))
                st = nxt if nxt is not None else front(l + 1, x)

        def block(k):
            x, l, routes = first(), 0, []
            while l < len(layers):
                st = front(l, x)
                x, l = finish(st, table[st[0]][st[3]]), st[0] + 1
                routes.append(st[3])
                if len(routes) == k:
                    mx.eval(x, routes)
                    for r in routes:
                        np.array(r)
                    routes = []
            mx.eval(head(x), routes)

        arms = [(m, 0) for m in ("normal", "normal/mb", "roll", "roll/mb", "block-2", "block-4", "block-8", "block-47")]
        arms += [(m + s, n) for n in (1, 2, 3) for m in ("normal", "split", "queue", "queue+build") for s in ("", "/mb")]
        T = {a: [] for a in arms}
        for rnd in range(-1, 6):
            for a in arms if rnd % 2 == 0 else arms[::-1]:
                name = a[0].removesuffix("/mb")
                with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=1 << 20 if a[0].endswith("/mb") else 50):
                    for i in range(8):
                        t = time.perf_counter()
                        block(int(name[6:])) if name.startswith("block") else token(name, a[1])
                        if rnd >= 0 and i >= 2:
                            T[a].append(1e3 * (time.perf_counter() - t))
        for a in arms:
            p25, p50, p75 = np.percentile(T[a], [25, 50, 75])
            print(f"{a[1]} misses per layer {a[0]:15s} {p50:6.2f} ms/token [{p25:.2f}, {p75:.2f}]  vs normal {p50 - np.median(T['normal', a[1]]):+6.2f}", flush=True)
        close_engine(eng)


if __name__ == "__main__":
    main()
