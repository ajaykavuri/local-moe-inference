"""How much decode time could a deeper read queue save? Timing model for prefetch several layers ahead.

    python -m prefetch.lookahead_savings      # after prefetch.lookahead_eval; -> reports/data/lookahead/savings.json

Replays recorded routes through the engine's own cache (cache.manager.SlotCache, prefetch slots included), like prefetch.savings, with an SSD
that has a queue. Measured with benchmarks.latency.queue_depth, GPU kept warm: reads finish in the order they started, the first one A + B
after it was submitted to an idle SSD, the following ones every B; three outstanding reads already reach the full rate, so B is a floor on the time per
expert whatever the queue depth. A read finishes at max(finish of the read before it, start + A) + B.

    depth   reads handed to the SSD at once (a started read cannot be overtaken or cancelled)
    queue   the rest, sorted: demand reads, then the nearest layer, then confidence. FIFO for the engine as it is.

Every configuration pays for its memory: prefetch slots beyond the current 12 and maps beyond the first horizon come out of the cache.
Per layer the main thread needs CPU_MS + CPU_H_MS per extra horizon before it starts waiting, then GAP until the next router is ready.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace

import numpy as np

from cache.manager import CacheConfig, SlotCache
from cache.sim import load
from common.sysinfo import REPO_ROOT

A, B, SEEN = 0.32, 0.32, 0.12       # ms, queue_depth.json (bursts); SEEN: read finished -> main thread goes on
GAP, TAIL = 0.56, 3.4               # ms: reads done -> next router ready; per token outside the MoE layers (29.7 ms in all, measured)
CPU_MS, CPU_H_MS = 0.08, 0.03       # ms per layer: predicting and submitting (measured for one horizon; assumed per extra one)
EXPERT, MAP_BYTES = 1_376_256, 47 * 256 * 2048 * 2


@dataclass(frozen=True)
class Policy:
    cuts: tuple = ()                # least confidence per horizon; () = no prefetch
    m: int = 8                      # most candidates per layer and horizon
    depth: int = 3
    slots: int = 48                 # prefetch slots
    fifo: bool = False              # the engine as it is: submission order, nothing but stale reads of the current layer cancelled
    rank32: bool = False            # maps of rank 32 for horizons > 1

    @property
    def extra_bytes(self) -> int:
        far = max(0, len(self.cuts) - 1)
        return max(0, self.slots - 12) * EXPERT + far * (MAP_BYTES * 32 * (2048 + 256) // (256 * 2048) if self.rank32 else MAP_BYTES)


NONE, EARLY6 = Policy(slots=12), Policy((-1.0,), 6, 16, 12, fifo=True)


class SSD:
    def __init__(self, depth: int):
        self.depth, self.q, self.live, self.out, self.last, self.finish, self.seq = depth, [], {}, [], 0.0, {}, itertools.count()

    def put(self, t: float, key: int, prio: tuple) -> None:
        """Queue a read, or change the priority of a queued one."""
        self.live[key] = prio
        heapq.heappush(self.q, (prio, next(self.seq), t, key))

    def cancel(self, key: int) -> None:
        self.live.pop(key, None)

    def run(self, until: float) -> None:
        """Start every read that can start by `until`."""
        while self.q:
            prio, _, t, key = self.q[0]
            if self.live.get(key) != prio:
                heapq.heappop(self.q)
                continue
            while self.out and self.out[0] <= t:
                self.out.pop(0)
            start = t if len(self.out) < self.depth else max(t, self.out[len(self.out) - self.depth])
            if start > until:
                return
            heapq.heappop(self.q)
            del self.live[key]
            self.last = max(self.last, start + A) + B
            self.out.append(self.last)
            self.finish[key] = self.last

    def wait(self, now: float, keys) -> float:
        for k in keys:
            while k not in self.finish:
                t = min((x[2] for x in self.q), default=now)
                self.run(max(now, t, self.out[-self.depth] if len(self.out) >= self.depth else 0.0))
                now = max(now, t)
        return max([now] + [self.finish[k] for k in keys])


def simulate(ds, rids, cand, p: Policy, *, cache_slots: int, policy_kw: dict, tokens: int | None = None) -> dict:
    """cand = (ids, confidence) [tokens, L, H, 12] of all of `rids`, row (t, l, h-1): prediction of decode token t's layer l from h layers before."""
    ids, conf = cand
    E, L, H = ds.num_experts, len(ds.moe_layers), len(p.cuts)
    cache = SlotCache(CacheConfig(cache_slots - -(-p.extra_bytes // EXPERT), 48, policy="tinylfu", phase_mode="separate", prefetch_slots=p.slots,
                                  policy_kw=policy_kw), ds.moe_layers, E)
    wait = reads = busy_reads = 0.0
    n_tok = row0 = 0
    cpu = CPU_MS + CPU_H_MS * (H - 1) if H else 0.0
    out = {}
    for r in rids:
        dec = ds.traces[r].decode
        T = len(dec) if tokens is None else min(tokens, len(dec))
        now, ssd, pend, w0 = 0.0, SSD(p.depth), {}, wait
        for t in range(T):
            for l in range(L):
                layer = ds.moe_layers[l]
                ssd.run(now)
                for k in [k for k, h in pend.items() if ssd.finish.get(k, np.inf) <= now]:
                    del pend[k]
                    cache.prefetch_done(*divmod(k, E))
                cache.release()
                need = np.unique(dec[t, l])
                plan = cache.access(layer, need, "decode")
                keep = set((layer * E + need).tolist())
                for k in [k for k in pend if k // E == layer and k not in keep and k in ssd.live]:       # queued, turned out useless
                    ssd.cancel(k)
                    cache.prefetch_cancel(*divmod(k, E))
                    cache.prefetch_done(*divmod(k, E), ok=False)
                    del pend[k]
                want = [layer * E + e for e, _ in plan.reads]
                for i, k in enumerate(want):
                    ssd.finish.pop(k, None)
                    ssd.put(now, k, (0, 0, i) if not p.fifo else (now, 0, i))
                reads += len(want)
                for e in plan.waits:
                    k = layer * E + e
                    want.append(k)
                    if k in ssd.live and not p.fifo:
                        ssd.put(now, k, (0, 1, 0))
                ssd.run(now)
                t_cpu = now + cpu
                for h in range(1, H + 1):
                    tt, tl = (t, l + h) if l + h < L else (t + 1, l + h - L)
                    if tt >= T:
                        break
                    i, c = ids[row0 + tt, tl, h - 1, : p.m], conf[row0 + tt, tl, h - 1, : p.m]
                    base = ds.moe_layers[tl] * E
                    sure = [(base + int(e), float(q)) for e, q in zip(i, c) if q >= p.cuts[h - 1]]
                    if not p.fifo:                           # this prediction replaces the one made further away
                        ok = {k for k, _ in sure}
                        for k in [k for k in pend if k // E == base // E and k not in ok and k in ssd.live]:
                            ssd.cancel(k)
                            cache.prefetch_cancel(*divmod(k, E))
                            cache.prefetch_done(*divmod(k, E), ok=False)
                            del pend[k]
                    for n, (k, q) in enumerate(sure):
                        prio = (t_cpu, 1, n) if p.fifo else (h, -q, 0)
                        if k in ssd.live and k in pend and not p.fifo:
                            ssd.put(t_cpu, k, prio)
                        if cache.prefetch_reserve(*divmod(k, E)) is None:
                            continue
                        ssd.finish.pop(k, None)
                        pend[k] = h
                        ssd.put(t_cpu, k, prio)
                        reads += 1
                done = ssd.wait(now, want)
                for e in plan.waits:
                    k = layer * E + e
                    if pend.pop(k, None) is not None:
                        cache.prefetch_done(layer, e)
                if done > t_cpu:
                    done += SEEN
                wait += max(0.0, done - t_cpu)
                now = max(done, t_cpu) + GAP
            now += TAIL
            n_tok += 1
        for k in list(pend):
            cache.prefetch_done(*divmod(k, E))
        cache.release()
        out[r] = (wait - w0) / T + L * (GAP + cpu) + TAIL
        row0 += len(dec)
    pf = cache.prefetch
    return {"tpot_ms": float(np.mean(list(out.values()))), "wait_ms": wait / n_tok, "reads": (cache.stats["decode"].misses + pf["issued"]) / n_tok,
            "demand_reads": cache.stats["decode"].misses / n_tok, "issued": pf["issued"] / n_tok, "used": pf["used"] / n_tok,
            "no_slot": pf["dropped_no_slot"] / n_tok, "cache_slots": cache.cfg.capacity_slots, "per_request": out}


_G = {}


def _init(split_rids):
    from traces.collect import dataset_dir

    z = np.load(REPO_ROOT / "runs/lookahead_candidates.npz")
    _G.update(ds=load(dataset_dir("configs/flint.yaml")), rids=split_rids,
              cand={q: (z[f"{q}_ids"], z[f"{q}_conf"]) for q in split_rids}, low={q: (z[f"{q}_ids_rank32"], z[f"{q}_conf_rank32"]) for q in split_rids})


def _job(a):
    from benchmarks.run import tuned_policy_kw

    gb, split, p, tokens = a
    cand = _G["cand"][split]
    if p.rank32:                                    # horizon 1 keeps its full map
        lo = _G["low"][split]
        cand = tuple(np.concatenate([f[:, :, :1], g[:, :, 1:]], 2) for f, g in zip(cand, lo))
    return a, simulate(_G["ds"], _G["rids"][split], cand, p, cache_slots=int(gb * 1e9 // EXPERT), policy_kw=tuned_policy_kw("tinylfu", gb), tokens=tokens)


def grid() -> list[Policy]:
    """Near-layer cutoff x far cutoff x horizons x device depth x slots, varied around a centre in two passes (see main)."""
    g = [NONE, EARLY6]
    for c1 in (0.1, 0.2, 0.3, 0.4, 0.5):
        g.append(Policy((c1,), 8, 3, 16))
        for H, cf in itertools.product((2, 3, 4, 6, 8), (0.4, 0.6, 0.75, 0.85, 0.92)):
            g.append(Policy((c1,) + (cf,) * (H - 1), 8, 3, 32))
    return g


def neighbours(p: Policy) -> list[Policy]:
    v = [replace(p, depth=d) for d in (2, 3, 4, 6, 16)] + [replace(p, slots=s) for s in (12, 16, 24, 32, 48, 72, 96)] + [replace(p, m=m) for m in (6, 8, 10, 12)]
    if len(p.cuts) > 1:
        c1, cf, H = p.cuts[0], p.cuts[1], len(p.cuts)
        v += [replace(p, rank32=True)] + [replace(p, cuts=(c1,) + tuple(min(0.98, cf + d * i) for i in range(H - 1))) for d in (-0.05, 0.03, 0.06)]
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=64)
    a = ap.parse_args()
    z = np.load(REPO_ROOT / "runs/lookahead_candidates.npz")
    rids = {s: [str(x) for x in z[f"{s}_rids"]] for s in ("val", "test")}
    res = {"model": {"A_ms": A, "B_ms": B, "gap_ms": GAP, "tail_ms": TAIL, "cpu_ms": CPU_MS, "cpu_h_ms": CPU_H_MS, "tokens": a.tokens}, "budgets": {}}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(rids,)) as ex:
        # the engine's own arms on val, for comparison with reports/data/sprint3/activation_ab/val.jsonl
        for (gb, _, p, _), r in ex.map(_job, [(3.3, "val", Policy((-1.0,), m, 16, 2 * m, fifo=True), a.tokens) for m in (4, 5, 6, 7, 8)]):
            print(f"check: early-{p.m} at {gb} GB: tpot {r['tpot_ms']:.1f}, wait {r['wait_ms']:.1f}, demand {r['demand_reads']:.1f}, issued {r['issued']:.1f}, used {r['used']:.1f}", flush=True)
        for gb in (3.3, 8.3):
            runs = dict((p, r) for (_, _, p, _), r in ex.map(_job, [(gb, "val", p, a.tokens) for p in grid()]))
            best = lambda one: min((p for p in runs if p.cuts and not p.fifo and (len(p.cuts) == 1) == one), key=lambda p: runs[p]["tpot_ms"])
            for one in (True, False):
                for _ in range(3):
                    p0 = best(one)
                    new = [p for p in neighbours(p0) if p not in runs]
                    runs.update((p, r) for (_, _, p, _), r in ex.map(_job, [(gb, "val", p, a.tokens) for p in new]))
                    if best(one) == p0:
                        break
            picks = {"none": NONE, "early-6": EARLY6, "one layer, calibrated": best(True), "several layers": best(False)}
            test = dict(zip(picks, (r for _, r in ex.map(_job, [(gb, "test", p, a.tokens) for p in picks.values()]))))
            base = np.array(list(test["early-6"]["per_request"].values()))
            out = {}
            for n, p in picks.items():
                d = np.array(list(test[n]["per_request"].values())) - base
                b = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1)
                out[n] = {"policy": asdict(p), "val": runs[p], "test": test[n], "vs_early6_ms": float(d.mean()), "vs_early6_ci": np.percentile(b, (2.5, 97.5)).tolist(),
                          "vs_early6_pct": float(100 * d.mean() / base.mean())}
                t = test[n]
                print(f"{gb} GB {n:22s} val {runs[p]['tpot_ms']:.1f} test {t['tpot_ms']:.1f} ms ({out[n]['vs_early6_pct']:+.1f}% {np.round(out[n]['vs_early6_ci'], 1).tolist()} ms) wait {t['wait_ms']:.1f} "
                      f"reads {t['reads']:.0f} demand {t['demand_reads']:.0f} used {t['used']:.0f}/{t['issued']:.0f} no slot {t['no_slot']:.1f} | {p}", flush=True)
            top = sorted(runs, key=lambda p: runs[p]["tpot_ms"])[:15]
            res["budgets"][str(gb)] = {"picks": out, "val_top": [{"policy": asdict(p), "tpot_ms": runs[p]["tpot_ms"]} for p in top], "n_policies": len(runs),
                                       "val_all": [{"cuts": p.cuts, "m": p.m, "depth": p.depth, "slots": p.slots, "rank32": p.rank32, "tpot_ms": r["tpot_ms"], "reads": r["reads"]} for p, r in runs.items()]}
    (REPO_ROOT / "reports/data/lookahead/savings.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
