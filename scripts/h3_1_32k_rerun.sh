#!/usr/bin/env bash
# Repeat the layer-major 32k run after fixing the route recorder's 1.6 GB (first repeat of scripts/h3_1_32k.sh grew swap by 723 MB).
# One untimed check of 128 tokens against the reference, then 3 timed two-turn conversations. Default wired limit, AC power, lid open.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/h3_32k; mkdir -p "$OUT"
[ "$(sysctl -n iogpu.wired_limit_mb)" -eq 0 ] || { echo "wired limit is not default"; exit 1; }
pmset -g batt | grep -q "AC Power" || { echo "plug in the charger first"; exit 1; }
uv run python -m benchmarks.long_context run --prefill-order layer --repeats 3 --out "$OUT/layer-fixed.jsonl" 2>&1 | grep -v PyTorch | tee -a "$OUT/log.txt"
echo "32k rerun finished"
