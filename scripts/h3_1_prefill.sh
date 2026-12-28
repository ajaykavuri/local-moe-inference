#!/usr/bin/env bash
# Layer-major prefill on the real model (S3.1 golden half, S3.10). Default wired limit, peak ~7 GiB, on AC power, lid open.
#   1. golden tests of the cached engine with layer-major prefill
#   2. TTFT at a 3.3 GB cache, mirrored order: chunk-major, layer-major, layer-major reading ahead for short prompts too
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/h3_prefill; mkdir -p "$OUT"
[ "$(sysctl -n iogpu.wired_limit_mb)" -eq 0 ] || { echo "wired limit is not default"; exit 1; }
pmset -g batt | grep -q "AC Power" || { echo "plug in the charger first"; exit 1; }
uv run pytest -m golden -k layer-major -q -p no:cacheprovider 2>&1 | tee "$OUT/golden.log"
for r in chunk-1 layer-1 ahead0-1 ahead0-2 layer-2 chunk-2; do
  case "${r%-*}" in
    chunk) f="--prefill-order chunk" ;;
    layer) f="--prefill-order layer" ;;
    ahead0) f="--prefill-order layer --prefill-ahead-min-tokens 0" ;;
  esac
  # shellcheck disable=SC2086
  uv run python -m benchmarks.run --mode cached --budget-gb 3.3 --packed --cache warm --policy tinylfu --policy-kw tuned \
      --phase-mode separate --ids general_qa-008 coding-001 math-000 repeated_session-00-t2 long_context-005 \
      --max-new 16 --repeats 5 $f --out "$OUT/$r.jsonl" 2>&1 | grep -v PyTorch | tee -a "$OUT/log.txt"
done
echo "prefill runs finished"
