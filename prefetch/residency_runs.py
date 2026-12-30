"""Would guessing "all chosen experts are resident" pay? (Sprint 4 experiment, step 1; no model needed)

    python -m prefetch.residency_runs --split val

Replays recorded routes through the engine's cache with prefetch early-M and the timing model of prefetch/savings.py. Prints how often a layer
finds all 6 experts resident, how long the runs of such layers are, how often a guess gated by the prediction would be right, and the time
per token saved if a right guess hides one CPU-GPU round trip (RT, from benchmarks/latency/branch_micro.py: 10.6 ms / 47 layers).
"""

from __future__ import annotations

import argparse

import numpy as np

from cache.manager import CacheConfig, SlotCache
from cache.sim import load
from prefetch.savings import A, B, GAP

RT = 0.225          # ms


def simulate(ds, z, split: str, gb: float, m: int, guess: bool, policy_kw: dict, max_decode: int = 63):
    """Second of two passes over the split (the first warms the cache). -> ms per token, resident [tokens, L], gated [tokens, L]"""
    E, L = ds.num_experts, len(ds.moe_layers)
    c = SlotCache(CacheConfig(int(gb * 1e9 // 1_376_256), 48, policy="tinylfu", phase_mode="separate", policy_kw=policy_kw, prefetch_slots=max(1, 2 * m)), ds.moe_layers, E)
    cand, times, resident, gated = z[f"{split}_P6_ids"], [], [], []
    for keep in (False, True):
        row = 0
        for rid in (str(x) for x in z[f"{split}_rids"]):
            now = free = 0.0
            flight: dict[int, float] = {}
            for t, dec in enumerate(ds.traces[rid].decode):
                row += 1
                if t >= max_decode:
                    continue
                t0, gate, res, gat = now, True, [], []
                for l, layer in enumerate(ds.moe_layers):
                    for k in [k for k, f in flight.items() if f <= now]:
                        del flight[k]
                        c.prefetch_done(*divmod(k, E))
                    plan = c.access(layer, np.unique(dec[l]), "decode")
                    c.release()
                    done, waits = now, [layer * E + e for e in plan.waits]
                    for _ in plan.reads:
                        free = max(free, now + A) + B
                        done = max(done, free)
                    done = max([done] + [flight[k] for k in waits])
                    hit = not plan.reads and not waits
                    res.append(hit)
                    gat.append(gate)
                    gap, gate = GAP - (RT if guess and gate and hit else 0), True
                    if m and l + 1 < L:
                        nxt = ds.moe_layers[l + 1]
                        for e in cand[row - 1, l + 1, :m]:
                            if c.prefetch_reserve(nxt, int(e)) is not None:
                                free = max(free, now + 0.03 + A) + B
                                flight[nxt * E + int(e)] = free
                        gate = not any(k // E == nxt for k in flight)
                    for k in waits:
                        del flight[k]
                        c.prefetch_done(layer, k - layer * E)
                    now = done + gap
                if keep:
                    times.append(now - t0)
                    resident.append(res)
                    gated.append(gat)
            for k in list(flight):
                c.prefetch_done(*divmod(k, E))
                del flight[k]
    return float(np.mean(times)), np.array(resident), np.array(gated)


def main() -> None:
    from benchmarks.run import tuned_policy_kw
    from common.sysinfo import REPO_ROOT
    from traces.collect import dataset_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test"), default="val")
    a = ap.parse_args()
    ds, z = load(dataset_dir("configs/flint.yaml")), np.load(REPO_ROOT / "runs/predictor_candidates.npz")
    for gb in (3.3, 8.3, 12.0):
        kw = tuned_policy_kw("tinylfu", min(gb, 8.3))          # not tuned for 12 GB
        for m in (0, 6):
            t0, _, _ = simulate(ds, z, a.split, gb, m, False, kw)
            t1, res, gat = simulate(ds, z, a.split, gb, m, True, kw)
            d = np.diff(np.r_[0, res.reshape(-1).astype(int), 0])
            runs = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
            print(f"{a.split} {gb:4} GB early-{m}: all resident in {res.mean():.0%} of layers, mean run {runs.mean():.1f}, {runs[runs >= 4].sum() / res.size:.0%} of layers in runs of 4+ | "
                  f"guess {gat.sum(1).mean():.1f} of 47 layers, {res[gat].mean():.0%} right | {t0:.1f} -> {t1:.1f} ms/token ({(t1 - t0) / t0:+.1%})", flush=True)


if __name__ == "__main__":
    main()
