"""From validation logs of spec_ab to the stopping rule of S4.2 (configs/spec_stopper.json).

    python -m benchmarks.latency.spec_calibrate runs/s4/val_*.jsonl --budget-gb 3.3

For each drafter: cost_ms[T], the median ms of a pass over T tokens (measured lengths, linear in between; T = 1 from the drafter's own one-token
passes if there are enough, else from the plain arm), the ms of one draft, and a, b of p_true = a * p_own ** b, fitted by maximum likelihood on the
drafted tokens whose predecessors were all right (the only ones whose own probability was tested).

`"pays": false` in the file is written by hand after the held-out comparison: the chat then does not draft in that setup."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.latency.spec_ab import parse, stop_key

OUT = Path("configs/spec_stopper.json")


def fit(p, y):
    best = (-np.inf, 1.0, 1.0)
    for a in np.linspace(0.5, 1.0, 26):
        for b in np.linspace(0.1, 3.0, 59):
            q = np.clip(a * p**b, 1e-4, 1 - 1e-4)
            best = max(best, (float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))), float(a), float(b)))
    return best[1:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--budget-gb", type=float, default=3.3)
    a = ap.parse_args()
    cost, draft, ps, ys, plain, uses = defaultdict(lambda: defaultdict(list)), defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), set()
    same = {}
    for f in a.files:
        for r in map(json.loads, Path(f).read_text().splitlines()):
            if r.get("type") == "header":
                assert r["args"]["split"] == "val" and r["args"]["budget_gb"] == a.budget_gb, f"{f}: tune on validation, at one cache size"
                continue
            arm = parse(r["arm"])
            kind = stop_key(arm, a.budget_gb)
            if "spec" not in r:
                plain[arm["pf"], arm["w"], arm["g"], arm["t"]].append(r["tpot_mean_ms"])
                continue
            same[kind] = arm["pf"], arm["w"], arm["g"], arm["t"]
            uses.add(f)
            for k, n, p, d_ns, v_ns, _ in r["spec"]["log"]:
                cost[kind][k + 1].append(v_ns / 1e6)
                if p:
                    draft[kind].append(d_ns / 1e6)
                for j in range(min(n + 1, k)):
                    ps[kind].append(p[j])
                    ys[kind].append(j < n)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for kind, c in cost.items():
        med = {T: float(np.median(v)) for T, v in c.items() if len(v) >= 20}
        if 1 not in med:
            med[1] = float(np.mean(plain[same[kind]]))
        top, T = max(med), sorted(med)
        p, y = np.array(ps[kind]), np.array(ys[kind], float)
        A, B = fit(p, y)
        out[kind] = {"cost_ms": [0.0] + [round(float(np.interp(t, T, [med[u] for u in T])), 2) for t in range(1, top + 1)],
                                                      "draft_ms": round(float(np.median(draft[kind])), 2), "calib": [round(A, 3), round(B, 3)], "fitted_on": sorted(uses)}
        print(kind, out[kind], "passes per length", {t: len(v) for t, v in sorted(c.items())})
        for lo, hi in ((0, 0.3), (0.3, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01)):
            m = (p >= lo) & (p < hi)
            if m.any():
                print(f"   own probability {lo:.2f}-{hi:.2f}: {m.sum():5d} tokens, said {p[m].mean():.2f}, right {y[m].mean():.2f}, fitted {np.mean(A * p[m] ** B):.2f}")
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
