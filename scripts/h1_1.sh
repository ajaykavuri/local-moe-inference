#!/usr/bin/env bash
# Heavy session H1.1 (SPRINTS.md G5) — needs the RAISED wired limit. Run by the user:
#   sudo sysctl iogpu.wired_limit_mb=20480 && ./scripts/h1_1.sh
# Steps: E0 golden files (test split, 128 tokens) -> route traces for all 111 requests ->
#        E0 benchmark set, cold and warm, 5 repeats. Every step has a footprint/swap watchdog.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/h1; mkdir -p "$OUT"
limit=$(sysctl -n iogpu.wired_limit_mb)
if [ "$limit" -lt 20480 ]; then echo "wired limit is $limit; run: sudo sysctl iogpu.wired_limit_mb=20480"; exit 1; fi
echo "swap before: $(sysctl -n vm.swapusage)" | tee "$OUT/h1_1.log"
uv run python -m benchmarks.correctness.golden make --mode resident 2>&1 | grep -v PyTorch | tee -a "$OUT/h1_1.log"
uv run python -m traces.collect --mode resident --max-new 128 2>&1 | grep -v PyTorch | tee -a "$OUT/h1_1.log"
uv run python -m traces.schema.validate 2>&1 | tee -a "$OUT/h1_1.log"
for c in cold warm; do
  uv run python -m benchmarks.run --mode resident --bench-set --cache $c --out "$OUT/e0_$c.jsonl" 2>&1 | grep -v PyTorch | tee -a "$OUT/h1_1.log"
done
echo "swap after: $(sysctl -n vm.swapusage)" | tee -a "$OUT/h1_1.log"
echo "H1.1 done. Reset the limit with: sudo sysctl iogpu.wired_limit_mb=0   (or reboot)"
