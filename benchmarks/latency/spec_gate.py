"""The S4.2 gate: is drafting, with the drafts moved into the SSD stalls, at least 15% faster than not drafting?

    python -m benchmarks.latency.spec_gate runs/s4/test_gate_1.jsonl runs/s4/test_gate_2.jsonl [--out reports/data/sprint4/drafting_gate.json]

Projection, best case for drafting: drafting costs nothing as long as it fits into the time the pass waits for the SSD anyway:
    projected = measured time per token - min(draft time, measured stall time) per token
Compared with two arms: `none`, the best Sprint 2 configuration (what the postcondition asks), and the plain arm of the SAME engine, so that
prefetch and cheaper waits are not credited to drafting. Intervals: prompts resampled with replacement; runs flagged for swap growth are left out.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

GATE = 0.15


def load(files) -> tuple[list, dict, list]:
    rows, arms, heads = [], None, []
    for f in files:
        head, *rs = [json.loads(s) for s in Path(f).read_text().splitlines()]
        if arms is not None and arms != head["arms"]:
            raise ValueError(f"{f}: different arms")
        arms = head["arms"]
        heads.append({"file": str(f), **{k: head[k] for k in ("git", "args", "drafter_bytes") if k in head}})
        rows += [r | {"session": str(f)} for r in rs]
    return rows, arms, heads


def twin(arm: str, arms: dict) -> str:
    """The plain arm on the same engine."""
    a = arms[arm]
    return next(k for k, b in arms.items() if b["kind"] == "plain" and (b["pf"], b["w"], b.get("g", 0), b.get("t", 0)) == (a["pf"], a["w"], a.get("g", 0), a.get("t", 0)))


def projected(r) -> float:
    draft = r["spec"]["draft_ms"] / r["tokens"] if "spec" in r else 0.0
    return r["tpot_mean_ms"] - min(draft, r["io_wait_ms"])


def paired(rows, arm, base, f) -> tuple[float, list]:
    """Relative change of f(arm) against the measured time of `base`, mean over prompts, with a 95% interval."""
    per = {a: defaultdict(list) for a in (arm, base)}
    get = {(r["session"], r["round"], r["id"], r["arm"]): r for r in rows if not r["INVALID_SWAP"]}
    for (s, n, i, a), r in get.items():
        if a == arm and (b := get.get((s, n, i, base))):
            per[arm][i].append(f(r))
            per[base][i].append(b["tpot_mean_ms"])
    x, y = (np.array([np.mean(per[a][i]) for i in per[arm]]) for a in (arm, base))
    idx = np.random.default_rng(0).integers(0, len(x), (10_000, len(x)))
    return float(x.mean() / y.mean() - 1), np.percentile(x[idx].mean(1) / y[idx].mean(1) - 1, [2.5, 97.5]).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--reference", default="none")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows, arms, heads = load(a.files)
    out = {"sessions": heads, "gate": GATE, "arms": {}}
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        ok = [r for r in rs if not r["INVALID_SWAP"]]
        q = lambda k: float(np.mean([r[k] for r in ok]))
        o = {"runs": len(rs), "swap_flagged": len(rs) - len(ok), "slots": rs[0]["slots"], "tpot_mean_ms": q("tpot_mean_ms"), "tpot_p50_ms": float(np.median([r["tpot_p50_ms"] for r in ok])),
             "tpot_p95_ms": float(np.median([r["tpot_p95_ms"] for r in ok])), "stall_ms": q("io_wait_ms"), "ssd_mb_per_token": q("ssd_mb"), "peak_footprint_gb": max(r["peak_footprint"] for r in rs) / 1e9}
        if "spec" in rs[0]:
            s = {k: sum(r["spec"][k] for r in ok) for k in ("rounds", "drafted", "accepted", "draft_ms", "verify_ms")}
            o |= {"tokens_per_pass": sum(r["tokens"] for r in ok) / s["rounds"], "drafted_per_pass": s["drafted"] / s["rounds"], "accepted_share": s["accepted"] / max(1, s["drafted"]),
                  "draft_ms_per_token": s["draft_ms"] / sum(r["tokens"] for r in ok), "projected_ms": float(np.mean([projected(r) for r in ok]))}
        for name, base in {"reference": a.reference if a.reference in arms else None, "same_engine": twin(arm, arms)}.items():
            if base and base != arm:
                o[name] = {"arm": base, "measured": paired(rows, arm, base, lambda r: r["tpot_mean_ms"]), "projected": paired(rows, arm, base, projected)}
                o[name]["go"] = o[name]["projected"][0] <= -GATE
        out["arms"][arm] = o
        print(f"{arm:28s} {o['tpot_mean_ms']:6.1f} ms p50 {o['tpot_p50_ms']:.1f} p95 {o['tpot_p95_ms']:.1f} stall {o['stall_ms']:.1f} SSD {o['ssd_mb_per_token']:.0f} MB swap {o['swap_flagged']}"
              + (f" | {o['tokens_per_pass']:.2f} tok/pass, {o['accepted_share']:.0%} of {o['drafted_per_pass']:.1f}, draft {o['draft_ms_per_token']:.1f}/token, projected {o['projected_ms']:.1f}" if "spec" in rs[0] else ""))
        for name in ("reference", "same_engine"):
            if name in o:
                m, p = o[name]["measured"], o[name]["projected"]
                print(f"    vs {o[name]['arm']:18s} measured {m[0]:+.1%} [{m[1][0]:+.1%}, {m[1][1]:+.1%}]  projected {p[0]:+.1%} [{p[1][0]:+.1%}, {p[1][1]:+.1%}] -> {'GO' if o[name]['go'] else 'no'}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
