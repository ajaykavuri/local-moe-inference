#!/usr/bin/env bash
# The 32k-token case (S3.9 at BF16 KV, S3.10). Default wired limit, on AC power, lid open.
#   1. golden tests with layer-major prefill again (its queue limit was added after the first run)
#   2. reference for the 32k prompt from the unmodified model, one layer in RAM at a time (skipped if it exists)
#   3. the two-turn 32k conversation at a 3.3 GB cache: layer-major x 3, chunk-major x 1
#   4. event log of one 1,123-token prompt, for the overlap timeline (S3.2)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/h3_32k; mkdir -p "$OUT"
[ "$(sysctl -n iogpu.wired_limit_mb)" -eq 0 ] || { echo "wired limit is not default"; exit 1; }
pmset -g batt | grep -q "AC Power" || { echo "plug in the charger first"; exit 1; }
run() { uv run python -m "$@" 2>&1 | grep -v PyTorch | tee -a "$OUT/log.txt"; }
uv run pytest -m golden -k layer-major -q -p no:cacheprovider 2>&1 | tee "$OUT/golden.log"
ls tests/golden/flint-*/long_context_32768.npz >/dev/null 2>&1 || run benchmarks.long_context ref
run benchmarks.long_context run --prefill-order layer --repeats 3 --out "$OUT/layer.jsonl"
run benchmarks.long_context run --prefill-order chunk --repeats 1 --out "$OUT/chunk.jsonl"
run benchmarks.run --mode cached --budget-gb 3.3 --packed --cache warm --policy tinylfu --policy-kw tuned --phase-mode separate \
    --ids long_context-005 --max-new 16 --repeats 2 --events --out "$OUT/timeline.jsonl"
echo "32k runs finished"
