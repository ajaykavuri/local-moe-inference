"""Can the GPU wait for the CPU inside a kernel, and is that cheaper than stopping at every MoE layer? Synthetic weights, no checkpoint, ~1.5 GB.

    python -m benchmarks.latency.handoff_micro probe            # does it work at all in MLX: visibility both ways, time per spin, giving up
    python -m benchmarks.latency.handoff_micro exact            # same bits as with stops, experts replaced behind every gate (--tokens 200)
    python -m benchmarks.latency.handoff_micro time [--out f]   # ms per token: stops, gates, no stops; with and without waits for reads

Today the engine ends a command buffer at every router, waits for it, looks up the slots and sends the next piece. A gate is a one-thread kernel
that writes the route to memory the CPU sees, spins until the CPU has answered with the slots, and passes them on. The layers behind it are
already queued by then. The idea is from nanoattention (github.com/justrach/nanoattention, docs/MEGAKERNEL.md 4a, one gate per token).

Every gate is bounded: after `spins` loads it gives up, sets a flag and the run fails. Layer shapes and bit widths are Flint's; the numbers are random."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

L, TOP, H, E = 47, 6, 2048, 256
WORDS = 64                       # one cache line pair per direction and layer
SPINS = 200_000

# Plain device atomics are not enough: the CPU saw them only when the kernel ended. MLX's own fences (backend/metal/kernels/fence.metal) use
# system-coherent memory and a system-scope fence, and so does this.
_HEADER = """
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
#define SYSTEM_FENCE() metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, static_cast<metal::thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__))
"""
_GATE = mx.fast.metal_kernel(
    name="handoff_gate", input_names=["ids", "box", "p"], output_names=["slots"], header=_HEADER,
    source="""
        volatile coherent(system) device uint* b = (volatile coherent(system) device uint*)(box) + p[0];
        uint gen = p[1], n = p[2], it = 0;
        for (uint i = 0; i < n; ++i) b[1 + i] = ids[i];
        SYSTEM_FENCE();
        b[0] = gen;
        for (; it < p[3]; ++it) {
            SYSTEM_FENCE();
            if (b[32] == gen) break;
        }
        SYSTEM_FENCE();
        if (it == p[3]) b[17] = gen;
        b[16] = it;
        for (uint i = 0; i < n; ++i) slots[i] = b[33 + i];
    """)


class Gates:
    def __init__(self, spins=SPINS):
        self.box = mx.zeros((L * WORDS,), dtype=mx.uint32)
        mx.eval(self.box)
        self.h, self.spins, self.gen = np.asarray(self.box), spins, 0
        assert self.h.flags.writeable and not self.h.flags.owndata

    def kernel(self, layer, ids, gen):
        p = mx.array([layer * WORDS, gen, TOP, self.spins], dtype=mx.uint32)
        return _GATE(inputs=[ids.reshape(-1).astype(mx.uint32), self.box, p], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(TOP,)], output_dtypes=[mx.uint32])[0]

    def read(self, layer, gen, timeout=0.5) -> np.ndarray:
        b, end = self.h[layer * WORDS:(layer + 1) * WORDS], time.perf_counter() + timeout
        while b[0] != gen:
            if time.perf_counter() > end:
                raise TimeoutError(f"layer {layer}: the GPU did not publish its route")
        return b[1:1 + TOP].copy()

    def open(self, layer, gen, slots) -> None:
        b = self.h[layer * WORDS:(layer + 1) * WORDS]
        b[33:33 + TOP] = slots
        b[32] = gen

    def gave_up(self, gen) -> int:
        return int((self.h.reshape(L, WORDS)[:, 17] == gen).sum())


class Synthetic:
    """47 layers with Flint's shapes: attention over 512 cached tokens, router, 6 experts at 3 bits, shared expert at 4 bits."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)

        def q(*shape, bits):
            *lead, out, inp = shape
            words = rng.integers(0, 2**32, (*lead, out, inp * bits // 32), dtype=np.uint32)
            s = lambda v: mx.array(np.full((*lead, out, inp // 64), v, np.float32)).astype(mx.bfloat16)
            unit = 0.02 / 2 ** (bits - 1)
            return mx.array(words), s(unit), s(-unit * (2**bits - 1) / 2)

        self.lay = [dict(q=q(4096, H, bits=4), kv=q(1024, H, bits=4), o=q(H, 4096, bits=4), gu=q(2048, H, bits=4), d=q(H, 1024, bits=4),
                         r=mx.array(rng.normal(0, 0.02, (E, H)).astype(np.float32)).astype(mx.bfloat16)) for _ in range(L)]
        self.kv = [mx.array(rng.normal(0, 1, (2, 1, 4, 512, 128)).astype(np.float32)).astype(mx.bfloat16) for _ in range(4)]
        self.pool = {"g": q(L * TOP, 512, H, bits=3), "u": q(L * TOP, 512, H, bits=3), "d": q(L * TOP, H, 512, bits=3)}
        self.norm = mx.ones((H,), dtype=mx.bfloat16)
        self.x0 = mx.array(rng.normal(0, 1, (1, 1, H)).astype(np.float32)).astype(mx.bfloat16)
        self.table = [mx.array(l * TOP + np.arange(E) % TOP, dtype=mx.uint32) for l in range(L)]
        mx.eval(self.lay, self.kv, self.pool, self.norm, self.x0, self.table)
        self.host = {k: np.asarray(v[0]) for k, v in self.pool.items()}

    def front(self, l, x):
        w, k = self.lay[l], self.kv[l % 4]
        mul = lambda a, m, bits=4: mx.quantized_matmul(a, *m, transpose=True, group_size=64, bits=bits)
        y = mx.fast.rms_norm(x, self.norm, 1e-6)
        kv = mul(y, w["kv"]).reshape(1, 1, 2, 4, 128).transpose(2, 0, 3, 1, 4)
        kv = mx.concatenate([k, kv], axis=3)
        a = mx.fast.scaled_dot_product_attention(mul(y, w["q"]).reshape(1, 1, 32, 128).transpose(0, 2, 1, 3), kv[0], kv[1], scale=128**-0.5)
        h = x + mul(a.transpose(0, 2, 1, 3).reshape(1, 1, 4096), w["o"])
        z = mx.fast.rms_norm(h, self.norm, 1e-6)
        s = mx.sigmoid((z @ w["r"].T).astype(mx.float32))
        ids = mx.argpartition(-s, kth=TOP - 1, axis=-1)[..., :TOP]
        p = mx.take_along_axis(s, ids, axis=-1)
        g, u = mx.split(mul(z, w["gu"]), 2, axis=-1)
        return h, z, ids, p / p.sum(axis=-1, keepdims=True), mul(mx.sigmoid(g) * g * u, w["d"])

    def finish(self, st, slots):
        h, z, _, p, shared = st
        g = lambda a, m: mx.gather_qmm(a, *m, rhs_indices=slots.reshape(1, 1, TOP), transpose=True, group_size=64, bits=3)
        zz = z[..., None, None, :]
        a, b = g(zz, self.pool["g"]), g(zz, self.pool["u"])
        y = g(mx.sigmoid(a) * a * b, self.pool["d"]).squeeze(-2)
        return h + ((y.astype(mx.float32) * p[..., None]).sum(axis=-2).astype(mx.bfloat16) + shared)


def probe() -> None:
    for spins in (1_000, 10_000, 100_000):
        g, t = Gates(spins), time.perf_counter()
        mx.eval(g.kernel(0, mx.arange(TOP), 1))
        print(f"never answered, {spins} spins: gave up {g.gave_up(1)}, {1e3 * (time.perf_counter() - t):.2f} ms")
    g, seen, back, spins, gave = Gates(), [], [], [], 0
    for i in range(1, 201):
        ids = mx.array(np.random.default_rng(i).integers(0, 256, TOP), dtype=mx.uint32) * 1
        out = g.kernel(3, ids, i)
        mx.async_eval(out)
        got = g.read(3, i)
        time.sleep((i % 4) * 0.0005)
        t = time.perf_counter()
        g.open(3, i, got + i)
        back.append(1e6 * (time.perf_counter() - t))
        mx.eval(out)
        seen.append(np.array_equal(np.array(out), got + i) and np.array_equal(got, np.array(ids)))
        spins.append(int(g.h[3 * WORDS + 16]))
        gave += g.gave_up(i)
        if i == 5 and gave:
            break
    print(f"route read by the CPU while the kernel runs, answer read by the GPU: {sum(seen)} of {len(seen)} right, gave up {gave}, most spins {max(spins)}")


def token(m: Synthetic, mode: str, gates: Gates, serve):
    """One token. serve(layer, ids) -> slots: what the CPU does at a stop; it returns when the experts are in place."""
    x = m.x0
    if mode == "free":
        for l in range(L):
            st = m.front(l, x)
            x = m.finish(st, m.table[l][st[2]])
        mx.eval(x)
        return x
    if mode == "stop":
        for l in range(L):
            st = m.front(l, x)
            mx.async_eval(st[2])
            x = m.finish(st, mx.array(serve(l, np.array(st[2]).reshape(-1))))
            mx.async_eval(x)
        mx.eval(x)
        return x
    lead, sent = int(mode.removeprefix("gate-")), 0
    gates.gen += 1
    gen = gates.gen
    for l in range(L):
        while sent < min(L, l + lead):
            st = m.front(sent, x)
            x = m.finish(st, gates.kernel(sent, st[2], gen))
            mx.async_eval(x)
            sent += 1
        gates.open(l, gen, serve(l, gates.read(l, gen)))
    mx.eval(x)
    if n := gates.gave_up(gen):
        raise RuntimeError(f"{n} gates gave up")
    return x


def exact(tokens) -> None:
    """The last arm is a control that must differ: one layer in ten opens its gate before the new expert is written."""
    m, gates, bad, ref = Synthetic(), Gates(), {}, None
    for mode in ("stop", "gate-1", "gate-2", "gate-3", "gate-2 too early"):
        early = mode.endswith("early")
        rng, outs = np.random.default_rng(1), []

        def serve(l, ids):                       # new contents in this layer's slots, written right before the gate opens
            slots = l * TOP + np.arange(TOP, dtype=np.uint32)
            key = np.uint32(rng.integers(1, 2**32))
            out = slots[np.argsort(np.argsort(ids))]
            if early and l % 10 == 0:
                gates.open(l, gates.gen, out)
                time.sleep(0.0005)
            for h in m.host.values():
                h[slots] ^= key
            return out

        keep = {k: h.copy() for k, h in m.host.items()}
        for _ in range(tokens):
            outs.append(np.array(token(m, mode.split()[0], gates, serve).astype(mx.float32)))
        for k, h in m.host.items():
            h[...] = keep[k]
        ref = outs if mode == "stop" else ref
        assert len({o.tobytes() for o in ref}) == tokens and np.isfinite(ref).all()
        bad[mode] = sum(not np.array_equal(a, b) for a, b in zip(outs, ref))
        print(f"{mode}: {bad[mode]} of {tokens} tokens differ from the engine's way", flush=True)


def timing(a) -> None:
    from common.sysinfo import on_ac_power, run_manifest

    m, gates, rows = Synthetic(), Gates(), []
    warm = mx.ones((256, 256), dtype=mx.float32)
    modes = ("stop", "gate-1", "gate-2", "gate-3", "free")
    cases = [(0, 0.0), (12, 0.35), (12, 1.0), (47, 0.35)]            # layers that wait for a read, ms each
    with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=1 << 20):
        for rnd in range(-1, a.rounds):
            for n, ms in cases:
                late = set(np.linspace(0, L - 1, n).round().astype(int).tolist())
                for mode in modes if rnd % 2 == 0 else modes[::-1]:
                    if mode == "free" and n:
                        continue

                    def serve(l, ids):
                        if l in late:
                            end = time.perf_counter() + ms / 1e3
                            while (left := end - time.perf_counter()) > 0:
                                if mode == "stop":
                                    mx.async_eval(warm @ warm)
                                time.sleep(min(left, 1e-4))
                        return (l * TOP + ids % TOP).astype(np.uint32)

                    for i in range(a.tokens):
                        t = time.perf_counter()
                        token(m, mode, gates, serve)
                        if rnd >= 0 and i >= 2:
                            rows.append((mode, n, ms, rnd, 1e3 * (time.perf_counter() - t)))
    out = {"manifest": run_manifest(), "ac_power": on_ac_power(), "rows": rows}
    print("AC power" if out["ac_power"] else "BATTERY")
    for n, ms in cases:
        med = {mode: np.median([r[4] for r in rows if r[:3] == (mode, n, ms)]) for mode in modes if not (mode == "free" and n)}
        print(f"{n:2d} layers wait {ms} ms (sum {n * ms:4.1f}): " + "  ".join(f"{k} {v:.2f}" for k, v in med.items()))
        per = [np.median([r[4] for r in rows if r[:4] == ("gate-2", n, ms, k)]) - np.median([r[4] for r in rows if r[:4] == ("stop", n, ms, k)]) for k in range(a.rounds)]
        print("     gate-2 against stop, by round: " + " ".join(f"{x:+.1f}" for x in per))
    if a.out:
        Path(a.out).write_text(json.dumps(out) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("probe", "exact", "time"))
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=12, help="per arm and round (time), per arm (exact)")
    ap.add_argument("--out")
    a = ap.parse_args()
    {"probe": probe, "exact": lambda: exact(a.tokens), "time": lambda: timing(a)}[a.what]()


if __name__ == "__main__":
    main()
