#!/usr/bin/env bash
# Power and energy per token of Sprint 4 (items 6 and 7): Flint with and without drafting, the drafter on the Neural Engine and on the GPU.
# Run it yourself: it asks for your password, because CPU and Neural Engine power need `sudo powermetrics` (only that command runs as root).
# Full checkpoint, 3.3 GB cache. Leave the Mac alone while it runs.
#   scripts/h4_power.sh [environment with coremltools] [Core ML model] [arms...]
set -euo pipefail
cd "$(dirname "$0")/.."
CT=${1:-runs/s4/ane/venv}; M=${2:-runs/s4/ane/dflash_w512_int8.mlpackage}; shift $(( $# < 2 ? $# : 2 ))
ARMS=("$@"); [ ${#ARMS[@]} -gt 0 ] || ARMS=("plain:pf=look,w=1" "dflash:k=7,stop=1,h=1,pf=look,w=1")
OUT=runs/s4/energy; mkdir -p "$OUT"
[ -x "$CT/bin/python" ] && [ -d "$M" ] || { echo "need the coremltools environment ($CT) and the model ($M)"; exit 1; }
sudo -v
sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 250 -b 1 2>/dev/null | .venv/bin/python -m benchmarks.latency.energy stamp > "$OUT/power.tsv" &
STAMP=$!
trap 'kill $STAMP 2>/dev/null || true' EXIT               # without its reader the recorder ends at its next sample; no second password prompt
sleep 3
[ -s "$OUT/power.tsv" ] || { echo "powermetrics gives no samples"; exit 1; }
E="uv run python -m benchmarks.latency.energy"
for u in ne gpu; do
  $E cmd --name "drafter $u, flat out" --out "$OUT/draft_${u}_full.json" -- "$CT/bin/python" benchmarks/ane/measure.py speed --model "$M" --units $u --seconds 20
  $E cmd --name "drafter $u, 1 block per 100 ms" --out "$OUT/draft_${u}_paced.json" -- "$CT/bin/python" benchmarks/ane/measure.py speed --model "$M" --units $u --seconds 20 --every-ms 100
done
$E run --arms "${ARMS[@]}" --rounds 4 --out "$OUT/flint.json"
$E report "$OUT"/draft_*.json "$OUT/flint.json" --power "$OUT/power.tsv" | tee "$OUT/summary.txt"
