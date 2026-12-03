#!/usr/bin/env bash
# Checks before merging gpu-warm into sprint-2 (~75 min, default wired limit, peak ~11 GiB, lid open):
#   1. golden tests of the cached engine with the GPU kept warm
#   2. prefetch on top of it: none / combined at 3.3 and 8.3 GB, mirrored order (A B B A)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/warm; mkdir -p "$OUT"
[ "$(sysctl -n iogpu.wired_limit_mb)" -eq 0 ] || { echo "wired limit is not default"; exit 1; }
uv run pytest -m golden -k cached -q -p no:cacheprovider 2>&1 | tee "$OUT/golden.log"
for b in 3.3 8.3; do
  for r in none-1 combined-1 combined-2 none-2; do
    uv run python -m benchmarks.run --mode cached --prefill-order chunk --budget-gb $b --packed --bench-set --cache warm --policy tinylfu --policy-kw tuned \
        --phase-mode separate --wait-mode warm --prefetch "${r%-*}" --events --out "$OUT/${b}_$r.jsonl" 2>&1 | grep -v PyTorch | tee -a "$OUT/log.txt"
  done
done
echo "warm GPU checks finished"
