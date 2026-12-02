#!/usr/bin/env bash
# Heavy session H1.2 (SPRINTS.md G5) — DEFAULT wired limit (sudo sysctl iogpu.wired_limit_mb=0).
# Needs H1.1's golden files. Long (~2-2.5 h) but low memory (<= ~3 GiB for E1/E0-ref); keep other
# apps closed so latency numbers are clean. Safe to leave unattended.
# Steps: E1 vs golden (pytest -m golden) -> E0-ref cross-check (5 prompts) -> expert read
#        microbenchmark -> E1 benchmark set cold+warm -> E0-max budget sweep + benchmark cold+warm.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/h1; mkdir -p "$OUT"
limit=$(sysctl -n iogpu.wired_limit_mb)
if [ "$limit" -ne 0 ]; then echo "wired limit is $limit; run: sudo sysctl iogpu.wired_limit_mb=0"; exit 1; fi
log() { tee -a "$OUT/h1_2.log"; }
echo "swap before: $(sysctl -n vm.swapusage)" | log
uv run pytest -m golden -q -p no:cacheprovider 2>&1 | log
uv run python -m benchmarks.correctness.golden crosscheck --n 5 2>&1 | grep -v PyTorch | log
uv run python -m benchmarks.latency.expert_read --n 400 --out "$OUT/expert_read.json" 2>&1 | log
for c in cold warm; do
  uv run python -m benchmarks.run --mode offload --bench-set --cache $c --out "$OUT/e1_$c.jsonl" 2>&1 | grep -v PyTorch | log
done
# E0-max: largest expert budget with zero swap growth at the default limit (long prompt fills it fastest).
best=0
for b in 8 10 12 14; do
  if uv run python -m benchmarks.run --mode offload-fill --budget-gb $b --ids long_context-005 math-000 --max-new 64 \
       --cache warm --no-nocache --max-footprint-gb 17 --max-swap-growth-gb 0.25 --out "$OUT/e0max_sweep_$b.jsonl" 2>&1 | grep -v PyTorch | log \
     && ! grep -q '"INVALID_SWAP": true' "$OUT/e0max_sweep_$b.jsonl"; then best=$b; else break; fi
done
echo "E0-max budget: ${best} GB" | log
if [ "$best" -gt 0 ]; then
  for c in cold warm; do
    uv run python -m benchmarks.run --mode offload-fill --budget-gb $best --bench-set --cache $c --out "$OUT/e0max_$c.jsonl" 2>&1 | grep -v PyTorch | log
  done
fi
echo "swap after: $(sysctl -n vm.swapusage)" | log
uv run python -m benchmarks.report_baseline "$OUT"/e0_*.jsonl "$OUT"/e1_*.jsonl "$OUT"/e0max_cold.jsonl "$OUT"/e0max_warm.jsonl \
  --expert-read "$OUT/expert_read.json" --sweep "$OUT"/e0max_sweep_*.jsonl 2>&1 | log
uv run python -m traces.analyze 2>&1 | tail -5 | log
echo "H1.2 done."
