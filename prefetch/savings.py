"""How much decode time could prefetching with a given predictor save? (S3.3, second half of the gate)

    python -m prefetch.savings        # after prefetch.activation_eval; -> reports/data/sprint3/predictor_savings.json

A timing model of one-layer-ahead prefetch, replayed over the routes of real requests with the engine's own cache (cache.manager.SlotCache).
Its three constants come from recorded decode calls with the GPU kept warm (runs/warm, 74,025 calls per run):

    n misses in a layer cost  A + B * n  (0.30 + 0.34 n ms: the measured medians for n = 1..6 are 0.64, 1.00, 1.34, 1.68, 2.01, 2.35)
    GAP between "reads done" of a layer and "router ready" of the next (0.56 ms): all the compute there is to hide a read behind

The SSD serves reads in the order they are submitted; a started read is never cancelled (16 workers start up to 16 at once). Prefetches are
submitted either `after` the layer's demand reads finished, as the engine does today, or `early`, right behind them, which is the best
order possible. The predictor's measured latency delays the submission. CPU cost of the prefetch machinery is NOT modelled: the saving here
is what has to pay for it.
"""

from __future__ import annotations

import json

import numpy as np

from cache.manager import CacheConfig, SlotCache
from cache.sim import load
from common.sysinfo import REPO_ROOT

A, B, GAP = 0.30, 0.34, 0.56        # ms
MS, QS = (1, 2, 3, 4, 6, 8), (0.0, 0.25, 0.5, 0.75, 0.9)


def simulate(ds, rids, cand, cand_score, *, slots: int, policy_kw, m: int, cutoff: float, latency_ms: float, order: str) -> dict:
    """cand [tokens, L, 8]: predicted experts, best first; row t predicts decode token t's layers (tokens of `rids` concatenated)."""
    cache = SlotCache(CacheConfig(slots, 48, policy="tinylfu", phase_mode="separate", policy_kw=policy_kw), ds.moe_layers, ds.num_experts)
    E, L = ds.num_experts, len(ds.moe_layers)
    base = total = issued = used = tokens = row = 0
    for r in rids:
        now, free, flight = 0.0, 0.0, {}
        for dec in ds.traces[r].decode:
            tokens += 1
            for l in range(L):
                layer = ds.moe_layers[l]
                miss = [e for e, _ in cache.access(layer, np.unique(dec[l]), "decode").reads]
                cache.release()
                base += A + B * len(miss) if miss else 0.0
                done, demand_t = now, now
                for e in miss:
                    if e in flight:
                        done = max(done, flight[e])
                        used += 1
                    else:
                        free = max(free, demand_t + A) + B
                        done = max(done, free)
                total += done - now
                flight = {}
                if m and l + 1 < L:                       # predict the next layer
                    t = (now if order == "early" else done) + latency_ms
                    nxt = ds.moe_layers[l + 1]
                    for e, s in zip(cand[row, l + 1, :m], cand_score[row, l + 1, :m]):
                        if s < cutoff:
                            break
                        if nxt * E + int(e) in cache.where:
                            continue
                        free = max(free, t + A) + B
                        flight[int(e)] = free
                        issued += 1
                now = done + GAP
            row += 1
    return {"wait_ms_per_token": total / tokens, "saving_ms_per_token": (base - total) / tokens, "baseline_wait_ms_per_token": base / tokens,
            "issued_per_token": issued / tokens, "used_share": used / issued if issued else None}


def main() -> None:
    from benchmarks.run import tuned_policy_kw
    from traces.collect import dataset_dir

    ds = load(dataset_dir("configs/flint.yaml"))
    lat = json.loads((REPO_ROOT / "reports/data/sprint3/predictors.json").read_text())["latency"]
    z = np.load(REPO_ROOT / "runs/predictor_candidates.npz")
    rids = {s: [str(x) for x in z[f"{s}_rids"]] for s in ("val", "test")}
    lat_ms = {"P4": 0.023, "P5": lat["P5"]["p50_us"] / 1e3, "P6": lat["P6"]["p50_us"] / 1e3, "P7": lat["P7"]["p50_us"] / 1e3, "oracle": 0.0}
    res = {"model": {"A_ms": A, "B_ms": B, "gap_ms": GAP}, "latency_ms": lat_ms, "runs": []}
    for gb in (3.3, 8.3):
        kw = dict(slots=int(gb * 1e9 // 1_376_256), policy_kw=tuned_policy_kw("tinylfu", gb))
        for order in ("after", "early"):
            for p in lat_ms:
                c = {s: (z[f"{s}_{p}_ids"], z[f"{s}_{p}_scores"]) for s in ("val", "test")}
                if p == "oracle":
                    m, cut = 6, 0.5
                else:                            # how many, and how sure: chosen on the val split
                    grid = [(m, float(np.quantile(c["val"][1], q)) if q else -np.inf) for m in MS for q in QS]
                    m, cut = max(grid, key=lambda g: simulate(ds, rids["val"], *c["val"], m=g[0], cutoff=g[1], latency_ms=lat_ms[p], order=order, **kw)["saving_ms_per_token"])
                r = simulate(ds, rids["test"], *c["test"], m=m, cutoff=cut, latency_ms=lat_ms[p], order=order, **kw)
                res["runs"].append({"cache_gb": gb, "order": order, "predictor": p, "m": m, "cutoff": cut, **r})
                print(f"{gb} GB {order:5s} {p:6s} M={m} saving {r['saving_ms_per_token']:+.1f} of {r['baseline_wait_ms_per_token']:.1f} ms/token, "
                      f"issued {r['issued_per_token']:.0f}/token, used {r['used_share']}", flush=True)
        # check of the model: the configuration measured with the GPU kept warm (combined, M = 8, cutoff 0.175)
        r = simulate(ds, rids["test"], z["test_P4_ids"], z["test_P4_scores"], m=8, cutoff=0.175, latency_ms=lat_ms["P4"], order="after", **kw)
        res["runs"].append({"cache_gb": gb, "order": "after", "predictor": "P4 as measured", "m": 8, "cutoff": 0.175, **r})
        print("as measured:", r, flush=True)
    (REPO_ROOT / "reports/data/sprint3/predictor_savings.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
