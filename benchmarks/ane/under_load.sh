#!/usr/bin/env bash
# The drafter's speed while Flint decodes, and what it costs Flint (Sprint 4 item 7, step c). HEAVY: full checkpoint. ~3 minutes.
#   benchmarks/ane/under_load.sh <environment with coremltools> <Core ML model> <output prefix> [ms between blocks]
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=$1/bin/python; M=$2; OUT=$3; EVERY=${4:-70}; F=$(mktemp)
uv run python -m benchmarks.ane.exchange decode --seconds 175 --out "$OUT.flint.txt" > "$F" 2>/dev/null &
D=$!; trap 'kill $D 2>/dev/null || true' EXIT
until grep -q READY "$F"; do kill -0 $D; sleep 1; done
$PY benchmarks/ane/measure.py windows --model "$M" --units ne gpu --seconds 6 --every-ms "$EVERY" 2>/dev/null | grep '^{' > "$OUT.windows.jsonl"
wait $D; trap - EXIT; rm "$F"
uv run python - "$OUT" <<'P'
import json, sys
import numpy as np
W, T = [json.loads(x) for x in open(sys.argv[1] + ".windows.jsonl")], np.loadtxt(sys.argv[1] + ".flint.txt")
f = lambda w: float(T[(T[:, 0] - T[:, 1] / 1e3 >= w["from"]) & (T[:, 0] <= w["to"]), 1].mean())
for u in ("ne", "gpu"):
    d = [(f(off), f(on)) for off, on in zip(W[::2], W[1::2]) if on["units"] == u]
    ms, x = np.concatenate([w["ms"] for w in W if w["units"] == u and w["on"]]), np.array([b - a for a, b in d])
    print(f"{u:3s} block p50 {np.median(ms):.1f} p95 {np.percentile(ms, 95):.1f} ms; Flint {np.mean([a for a, _ in d]):.1f} -> {np.mean([b for _, b in d]):.1f} ms/token, "
          f"change {x.mean():+.1f} +- {x.std(ddof=1) / len(x) ** .5:.1f}, by pair {np.round(x, 1).tolist()}")
P
