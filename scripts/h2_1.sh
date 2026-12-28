#!/usr/bin/env bash
# Heavy session H2.1 (SPRINTS.md G5) — DEFAULT wired limit (sudo sysctl iogpu.wired_limit_mb=0).
# Peak footprint <= ~11 GiB (8.3 GB expert budget); every run has a footprint/swap watchdog.
# Steps: cached-engine golden tests (S2.2 / S2.6 / S2.8) -> E1-E5 x 3 budgets on the benchmark set
#        (S2.3) -> 4-way prefill/decode comparison on the pollution workload (S2.4) -> all-hit floor (S2.9)
#        -> cache report.  Needs: packed store (python -m storage.packer.pack), configs/cache_tuned.json.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/h2; mkdir -p "$OUT"
limit=$(sysctl -n iogpu.wired_limit_mb)
if [ "$limit" -ne 0 ]; then echo "wired limit is $limit; run: sudo sysctl iogpu.wired_limit_mb=0"; exit 1; fi
log() { tee -a "$OUT/h2_1.log"; }
echo "swap before: $(sysctl -n vm.swapusage)" | log
uv run python -m storage.packer.pack --dry-run >/dev/null 2>&1 || true
test -f ~/.cache/moe_inference/packed/flint-b1c3058/manifest.json || { echo "packed store missing"; exit 1; }

# 1. golden: cached engine, 3 configs x 20 golden prompts
uv run pytest -m golden -k cached -q -p no:cacheprovider 2>&1 | log

# 2. S2.3: E1-E5 on the benchmark set (5 requests x 3 repeats, 64 new tokens), packed store, cache persists
run() { # name budget extra-args...
  local name=$1 b=$2; shift 2
  uv run python -m benchmarks.run --mode cached --prefill-order chunk --wait-mode block --budget-gb "$b" --packed --bench-set --repeats 3 --cache warm \
      --out "$OUT/s23_${name}_${b}.jsonl" "$@" 2>&1 | grep -v PyTorch | log
}
run E1 0 --policy lru
for b in 0.83 3.3 8.3; do
  run E2-lru     $b --policy lru
  run E3-lrfu    $b --policy lrfu --policy-kw tuned
  run E4a-2q     $b --policy 2q --policy-kw tuned
  run E4b-tinylfu $b --policy tinylfu --policy-kw tuned
  run E5-sep-lru $b --policy lru --phase-mode separate
done

# 3. S2.4: pollution workload (session turns with two ~2k-token prompts in between), 3.3 GB, 3 repeats
IDS="repeated_session-00-t0 repeated_session-00-t1 long_context-015 repeated_session-00-t2 long_context-019 repeated_session-00-t3"
pol() { local name=$1; shift
  uv run python -m benchmarks.run --mode cached --prefill-order chunk --wait-mode block --budget-gb 3.3 --packed --ids $IDS --max-new 64 --repeats 3 --cache warm \
      --out "$OUT/s24_${name}.jsonl" "$@" 2>&1 | grep -v PyTorch | log
}
pol 1-shared-lru            --policy lru --phase-mode shared
pol 2-separate-lru          --policy lru --phase-mode separate
pol 3-separate-tinylfu      --policy tinylfu --policy-kw tuned --phase-mode separate
pol 4-separate-lru-chunk128 --policy lru --phase-mode separate --prefill-chunk 128

# 4. S2.9: all-hit floor (coding-001 refills nothing after its first run), 10 GB budget
uv run python -m benchmarks.run --mode cached --prefill-order chunk --wait-mode block --budget-gb 10 --packed --ids coding-001 --max-new 64 --repeats 4 \
    --cache warm --policy lru --out "$OUT/s29_allhit.jsonl" 2>&1 | grep -v PyTorch | log

echo "swap after: $(sysctl -n vm.swapusage)" | log
uv run python -m benchmarks.report_sprint2 cache --runs "$OUT" 2>&1 | log
echo "H2.1 done."
