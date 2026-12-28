"""Run the converted drafter on the Neural Engine (Sprint 4 item 7, steps b and c). In the coremltools environment:

    python benchmarks/ane/measure.py plan   --model M.mlpackage            # which device Core ML picks for every operation
    python benchmarks/ane/measure.py speed  --model M.mlpackage --units ne gpu cpu
    python benchmarks/ane/measure.py replay --model M.mlpackage --rounds rounds.npz --out M.hidden.npz
"""

from __future__ import annotations

import argparse
import collections
import json
import time

import coremltools as ct
import numpy as np

UNITS = {"ne": ct.ComputeUnit.CPU_AND_NE, "gpu": ct.ComputeUnit.CPU_AND_GPU, "cpu": ct.ComputeUnit.CPU_ONLY, "all": ct.ComputeUnit.ALL}
B, F = 8, np.float16


def window(m) -> int:
    return next(i for i in m.get_spec().description.input if i.name == "keys").type.multiArrayType.shape[2]


def angles(pos):
    f = 1.0 / 10000.0 ** (np.arange(0, 128, 2) / 128)
    a = np.asarray(pos, np.float64)[:, None] * f
    return np.cos(a).astype(F), np.sin(a).astype(F)


class Ring:
    """The drafter's context: the last W accepted tokens' keys and values, in any order."""

    def __init__(self, m, W):
        self.m, self.W, self.pos = m, W, 0
        self.k, self.v = np.zeros((5, 8, W, 128), F), np.zeros((5, 8, W, 128), F)
        self.mask = np.full((1, 1, 1, W + B), -1e4, F)
        self.ms = []

    def step(self, embed, ctx):
        """ctx: the [n <= 8, 10240] states of the newly accepted tokens. Returns the block's hidden states."""
        n = len(ctx)
        c = np.zeros((1, B, 10240), F)
        c[0, :n] = ctx
        self.mask[..., self.W :] = -1e4
        self.mask[..., self.W : self.W + n] = 0
        cb, sb = angles(self.pos + n + np.arange(B))
        cc, sc = angles(self.pos + np.arange(B))
        t = time.perf_counter()
        o = self.m.predict({"block": embed[None].astype(F), "ctx": c, "cos_b": cb, "sin_b": sb, "cos_c": cc, "sin_c": sc, "keys": self.k, "values": self.v, "mask": self.mask})
        self.ms.append((time.perf_counter() - t) * 1e3)
        at = (self.pos + np.arange(n)) % self.W
        self.k[:, :, at], self.v[:, :, at] = o["new_keys"][:, :, :n], o["new_values"][:, :, :n]
        self.mask[..., at] = 0
        self.pos += n
        return o["hidden"][0]


def plan(a) -> None:
    from coremltools.models.compute_plan import MLComputePlan

    m = ct.models.MLModel(a.model, compute_units=UNITS["ne"])
    p = MLComputePlan.load_from_path(m.get_compiled_model_path(), compute_units=UNITS["ne"])
    ops, cost, where = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    for op in p.model_structure.program.functions["main"].block.operations:
        u = p.get_compute_device_usage_for_mlprogram_operation(op)
        if u is None:
            continue
        dev = type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
        c = p.get_estimated_cost_for_mlprogram_operation(op)
        ops[dev] += 1
        cost[dev] += c.weight if c else 0
        where[dev][op.operator_name] += 1
    print(json.dumps({"ops": ops, "estimated_cost_share": {k: round(v, 3) for k, v in cost.items()}, "not_on_ane": {k: dict(v) for k, v in where.items() if k != "NeuralEngine"}}))


def speed(a) -> None:
    for u in a.units:
        t = time.perf_counter()
        m = ct.models.MLModel(a.model, compute_units=UNITS[u])
        load = time.perf_counter() - t
        r, rng = Ring(m, window(m)), np.random.default_rng(0)
        e, c = rng.normal(size=(B, 2048)).astype(F), rng.normal(size=(4, 10240)).astype(F)
        for _ in range(a.warm):
            r.step(e, c)
        r.ms.clear()
        t_start = time.time()
        t_end = t_start + a.seconds
        while time.time() < t_end:
            r.step(e, c)
            if a.every_ms:                                   # one block per verification pass, as in real use
                time.sleep(max(0, a.every_ms - r.ms[-1]) / 1e3)
        print(json.dumps({"units": u, "load_s": round(load, 1), "calls": len(r.ms), "seconds": a.seconds, "every_ms": a.every_ms, "from": round(t_start, 2), "to": round(time.time(), 2), "ms_p50": round(float(np.median(r.ms)), 2), "ms_p95": round(float(np.percentile(r.ms, 95)), 2)}), flush=True)


def windows(a) -> None:
    """Off, Neural Engine, off, GPU, ... in short windows while Flint decodes in another process, so that slow drifts cancel out."""
    R = {}
    e, c = np.random.default_rng(0).normal(size=(B, 2048)).astype(F), np.random.default_rng(1).normal(size=(4, 10240)).astype(F)
    for u in a.units:
        m = ct.models.MLModel(a.model, compute_units=UNITS[u])
        R[u] = Ring(m, window(m))
        for _ in range(a.warm):
            R[u].step(e, c)
    for k in range(a.rounds_n):
        for u in (a.units if k % 2 == 0 else a.units[::-1]):
            for on in (False, True):
                t0, r = time.time(), R[u]
                r.ms.clear()
                while time.time() < t0 + a.seconds:
                    if on:
                        r.step(e, c)
                        time.sleep(max(0, a.every_ms - r.ms[-1]) / 1e3)
                    else:
                        time.sleep(0.05)
                print(json.dumps({"round": k, "units": u, "on": on, "from": t0, "to": time.time(), "blocks": len(r.ms), "ms": [round(x, 2) for x in r.ms]}), flush=True)


def replay(a) -> None:
    m = ct.models.MLModel(a.model, compute_units=UNITS[a.units[0]])
    W, R, out = window(m), np.load(a.rounds), {}
    ms = []
    for p in range(len(R["ids"])):
        r, i = Ring(m, W), 0
        while f"{p}/{i}/ctx" in R.files:
            ctx, embed = R[f"{p}/{i}/ctx"], R[f"{p}/{i}/embed"]
            if i == 0:
                r.pos = int(R[f"{p}/{i}/offset"]) + max(0, len(ctx) - W)
                ctx = ctx[-W:]
            r.ms.clear()
            for s in range(0, len(ctx), B):                  # a long prompt goes in 8 rows at a time; only the last answer counts
                h = r.step(embed, ctx[s : s + B])
            ms += r.ms if i else []
            out[f"{p}/{i}"] = h
            i += 1
    bad = sum(not np.isfinite(h).all() for h in out.values())
    err = [np.abs(h[1:].astype(np.float32) - R[k + "/hidden"][1:]).max() / np.abs(R[k + "/hidden"][1:]).max() for k, h in out.items()]
    np.savez(a.out, **out)
    print(json.dumps({"rounds": len(out), "non_finite": bad, "largest_relative_difference_p50": float(np.median(err)), "p95": float(np.percentile(err, 95)), "ms_p50": float(np.median(ms))}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "speed", "windows", "replay"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--units", nargs="+", default=["ne"])
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--every-ms", type=float, default=0)
    ap.add_argument("--rounds")
    ap.add_argument("--rounds-n", type=int, default=6, help="windows: repetitions")
    ap.add_argument("--out")
    a = ap.parse_args()
    {"plan": plan, "speed": speed, "windows": windows, "replay": replay}[a.cmd](a)


if __name__ == "__main__":
    main()
