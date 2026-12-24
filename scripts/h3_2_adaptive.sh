#!/usr/bin/env bash
# Adaptive expert-cache budget on the real model (S3.5 / E15, and the adaptive half of S3.9). ~25 min, full checkpoint.
# Default wired limit, AC power, lid open. Another process deliberately takes memory: expect swap in the fixed runs.
#   1. E15: 20 golden prompts per run while the workload takes, holds and returns memory. Every run is squeezed alike: the workload
#      takes what is available when that run starts + 1 GB. Adaptive (0.5-8.3 GB) and fixed (3.3 GB) alternate.
#      Pass mark, set before the run: ALL THREE adaptive runs without an INVALID_SWAP row and with run-wide swap growth <= 64 MB.
#   2. the 32k conversation with the adaptive budget, no added pressure (fixed budget: reports/data/sprint3/long_32k)
# Usage: script [output directory]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-runs/h3_adaptive_e15}; mkdir -p "$OUT"
[ "$(sysctl -n iogpu.wired_limit_mb)" -eq 0 ] || { echo "wired limit is not default"; exit 1; }
pmset -g batt | grep -q "AC Power" || { echo "plug in the charger first"; exit 1; }
run() { uv run python -m "$@" 2>&1 | grep -v PyTorch | tee -a "$OUT/log.txt"; }
for r in adaptive-1 fixed-1 adaptive-2 fixed-2 adaptive-3; do
  run benchmarks.adaptive --arm "${r%-*}" --overshoot-gb 1.0 --out "$OUT/$r"
  sleep 30                                   # let macOS settle (and swap drain) before the next run measures available memory
done
run benchmarks.long_context run --adaptive --wait-mode warm --repeats 2 --no-check --out "$OUT/long32k_adaptive.jsonl"
echo "adaptive runs finished"
