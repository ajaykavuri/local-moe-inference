#!/usr/bin/env bash
# Heavy session H2.2 (SPRINTS.md G5) — DEFAULT wired limit. Needs H2.1's S2.4 winner as the base config:
#   ./scripts/h2_2.sh <policy> <phase-mode>        e.g.  ./scripts/h2_2.sh tinylfu separate
# S2.7: E5 (base, no prefetch) vs E6 spatial / E7 temporal / E8 combined / E9 trigram (+ M sweep for E9)
# at a fixed 3.3 GB budget, benchmark set x 5 repeats, event stream on. Peak footprint ~6 GiB.
set -euo pipefail
cd "$(dirname "$0")/.."
POLICY=${1:?policy}; MODE=${2:?phase mode}
OUT=runs/h2; mkdir -p "$OUT"
limit=$(sysctl -n iogpu.wired_limit_mb)
if [ "$limit" -ne 0 ]; then echo "wired limit is $limit; run: sudo sysctl iogpu.wired_limit_mb=0"; exit 1; fi
log() { tee -a "$OUT/h2_2.log"; }
echo "swap before: $(sysctl -n vm.swapusage)  base: $POLICY $MODE" | log
KW=$([ "$POLICY" = lru ] && echo '{}' || echo tuned)
pf() { local name=$1; shift
  uv run python -m benchmarks.run --mode cached --prefill-order chunk --wait-mode block --budget-gb 3.3 --packed --bench-set --repeats 5 --cache warm \
      --policy "$POLICY" --policy-kw "$KW" --phase-mode "$MODE" --events --out "$OUT/s27_${name}.jsonl" "$@" 2>&1 \
      | grep -v PyTorch | log
}
pf E5-base
pf E6-spatial     --prefetch spatial
pf E7-temporal    --prefetch temporal
pf E8-combined    --prefetch combined
pf E9-trigram     --prefetch trigram
pf E9-trigram-M4  --prefetch trigram --prefetch-m 4
pf E9-trigram-M12 --prefetch trigram --prefetch-m 12
echo "swap after: $(sysctl -n vm.swapusage)" | log
uv run python -m benchmarks.report_sprint2 prefetch --runs "$OUT" 2>&1 | log
echo "H2.2 done."
