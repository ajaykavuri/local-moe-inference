#!/usr/bin/env bash
# Prefetch at an 8.3 GB cache (S2.7 only covered 3.3 GB). Mirrored order A B C C B A so slow drift cancels out.
# Peak footprint ~11 GiB, default wired limit, ~25 min.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/h2_8gb; mkdir -p "$OUT"
[ "$(sysctl -n iogpu.wired_limit_mb)" -eq 0 ] || { echo "wired limit is not default"; exit 1; }
run() { local name=$1; shift
  uv run python -m benchmarks.run --mode cached --prefill-order chunk --wait-mode block --budget-gb 8.3 --packed --bench-set --cache warm --policy tinylfu --policy-kw tuned \
      --phase-mode separate --events --out "$OUT/${name}.jsonl" "$@" 2>&1 | grep -v PyTorch | tee -a "$OUT/log.txt"
}
run none-1
run combined-1 --prefetch combined
run trigram-1  --prefetch trigram
run trigram-2  --prefetch trigram
run combined-2 --prefetch combined
run none-2
echo "8.3 GB prefetch runs finished"
