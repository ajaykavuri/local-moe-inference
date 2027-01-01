"""Two setups measured by spec_ab in different processes, for example with the packed and with the compact expert files.

    python -m benchmarks.spec_compare --a runs/x/packed_*.jsonl --b runs/x/compact_*.jsonl [--arm-a NAME --arm-b NAME]

Run the processes in alternating order (a b b a ...). Every prompt counts once, with its mean over all rounds; the interval resamples prompts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np


def load(files, arm=None) -> tuple[dict, list]:
    by, rows = defaultdict(list), []
    for f in files:
        for r in map(json.loads, open(f)):
            if r.get("type") != "header" and arm in (None, r["arm"]):
                by[r["id"]].append(r["tpot_mean_ms"])
                rows.append(r)
    arms = {r["arm"] for r in rows}
    if len(arms) != 1:
        raise SystemExit(f"name one arm of {sorted(arms)}")
    return {k: float(np.mean(v)) for k, v in by.items()}, rows


def interval(d, n: int = 10_000) -> tuple[float, float]:
    d = np.asarray(d)
    lo, hi = np.percentile(d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1), (2.5, 97.5))
    return float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--arm-a")
    ap.add_argument("--arm-b")
    x = ap.parse_args()
    a, b = load(x.a, x.arm_a), load(x.b, x.arm_b)
    if set(a[0]) != set(b[0]):
        raise SystemExit("the two sides have different prompts")
    for name, (by, rows) in (("a", a), ("b", b)):
        n = len(rows) / len(by)
        extra = f", SSD idle between passes {np.mean([r['ssd']['idle_between_ms'] for r in rows]):.1f} ms, busy {np.mean([r['ssd']['busy'] for r in rows]):.0%}" if "ssd" in rows[0] else ""
        print(f"{name}: {rows[0]['arm']}  {np.mean(list(by.values())):.1f} ms per token, {len(by)} prompts x {n:g}, slots {rows[0]['slots']}, peak {max(r['peak_footprint'] for r in rows) / 1e9:.1f} GB, "
              f"swap flagged {sum(r['INVALID_SWAP'] for r in rows)}, all checked: {sorted({r['checked'] for r in rows})}{extra}")
    d = [b[0][k] - a[0][k] for k in a[0]]
    lo, hi = interval(d)
    print(f"b - a: {np.mean(d):+.2f} ms per token, 95% interval {lo:+.2f} to {hi:+.2f}; faster on {sum(x < 0 for x in d)} of {len(d)} prompts")


if __name__ == "__main__":
    main()
