#!/usr/bin/env bash
# Rest of H2.2: the first attempt stopped at E9 (trigram tables took 2.1 GB; now 0.34 GB).
# Also runs the corrected no-prefetch baseline (early GPU start) before and after the E9 runs, as a drift check.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/h2
[ "$(sysctl -n iogpu.wired_limit_mb)" -eq 0 ] || { echo "wired limit is not default"; exit 1; }
pf() { local name=$1; shift
  uv run python -m benchmarks.run --mode cached --prefill-order chunk --wait-mode block --budget-gb 3.3 --packed --bench-set --cache warm --policy tinylfu \
      --policy-kw tuned --phase-mode separate --events --out "$OUT/s27_${name}.jsonl" "$@" 2>&1 | grep -v PyTorch | tee -a "$OUT/h2_2.log"
}
pf E5-earlystart
pf E9-trigram     --prefetch trigram
pf E9-trigram-M4  --prefetch trigram --prefetch-m 4
pf E9-trigram-M12 --prefetch trigram --prefetch-m 12
pf E5-earlystart-end
uv run python -m benchmarks.report_sprint2 prefetch --runs "$OUT"
echo "H2.2 rest finished"
