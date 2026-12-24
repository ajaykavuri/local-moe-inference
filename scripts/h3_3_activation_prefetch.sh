#!/usr/bin/env bash
# Prefetch from the activation predictor against no prefetch, on the held-out test prompts (S3.3, and the decode half of S3.2).
# ~55 min, full checkpoint, AC power, default wired limit; peak footprint ~12 GiB at the 8.3 GB cache.
# Before it: python -m traces.router_inputs (heavy), python -m prefetch.activation_eval, python -m prefetch.savings.
# The setting (early, 6 experts, no cutoff) was chosen on validation prompts: reports/data/sprint3/activation_ab/val.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-runs/act_ab}; mkdir -p "$OUT"
ab() { uv run python -m benchmarks.latency.activation_ab --split test --arms none early-6 "$@" 2>&1 | grep -v PyTorch; }
ab --prompts 6 --rounds 2 --timeline --out "$OUT/overlap-3.3.jsonl"; sleep 15
ab --prompts 20 --rounds 6 --budget-gb 3.3 --out "$OUT/test-3.3.jsonl"; sleep 15
ab --prompts 20 --rounds 6 --budget-gb 8.3 --out "$OUT/test-8.3.jsonl"
echo "activation runs finished"
