#!/usr/bin/env bash
# KV compression on the real model (S3.4). Default wired limit, AC or battery (do not switch during the run), lid open, peak ~8 GiB.
#   1. attention alone, one real layer, no experts
#   2. quality, memory and speed per KV format on one engine (limits: configs/tolerances.yaml)
#   3. stacked with expert offloading: the 32k conversation with BF16 at a 3.3 GB expert cache against 4-bit KV whose freed
#      0.65 GB went to the expert cache, mirrored order
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/h3_kv; mkdir -p "$OUT"
[ "$(sysctl -n iogpu.wired_limit_mb)" -eq 0 ] || { echo "wired limit is not default"; exit 1; }
pmset -g | grep -Eq "(lowpowermode|powermode) +1" && { echo "turn Low Power Mode off first"; exit 1; }
pmset -g batt | tee -a "$OUT/log.txt"      # works on battery too: GPU kept warm in every run, power source recorded per result
run() { uv run python -m "$@" 2>&1 | grep -v PyTorch | tee -a "$OUT/log.txt"; }
[ -s "$OUT/attention.json" ] || run benchmarks.latency.kv_attention --out "$OUT/attention.json"
run benchmarks.kv_quality --out "$OUT"
for r in bf16-1 int4-1 int4-2 bf16-2; do
  k=${r%-*}; b=3.3; [ "$k" = int4 ] && b=3.95
  run benchmarks.long_context run --kv "$k" --budget-gb "$b" --wait-mode warm --repeats 2 --no-check --out "$OUT/stacked_$r.jsonl"
done
pmset -g batt | tee -a "$OUT/log.txt"
echo "KV runs finished"
