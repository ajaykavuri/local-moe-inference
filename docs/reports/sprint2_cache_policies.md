# Sprint 2 — Expert-cache policies and prefill/decode separation

Model: flint-mixed-3-4bit @ b1c3058 · routed experts 16.56 GB (12,032 × 1.38 MB) · M4 Pro 24 GB, default wired limit · experts read with F_NOCACHE from the packed store through the async I/O pool (16 workers) unless stated · policy parameters chosen on the VAL split (`configs/cache_tuned.json`).

## S2.3a Simulator: E1–E5 on the 20 held-out test requests

Requests replayed in suite order with one persistent cache (prefill chunk 512, 127 decode tokens each).

| budget | % of routed | config | decode hit | prefill hit | total hit | SSD GB / request | evictions / access |
|---|---|---|---|---|---|---|---|
| 0 GB | 0% | E1 no cache | 0.000 | 0.000 | 0.000 | 59.3 | 0.000 |
| 0.83 GB | 5% | E2 LRU | 0.228 | 0.001 | 0.189 | 48.1 | 0.810 |
| 0.83 GB | 5% | E3 LRFU | 0.244 | 0.010 | 0.204 | 47.2 | 0.795 |
| 0.83 GB | 5% | E4a 2Q | 0.230 | 0.040 | 0.197 | 47.6 | 0.802 |
| 0.83 GB | 5% | E4b TinyLFU | 0.309 | 0.051 | 0.266 | 43.6 | 0.046 |
| 0.83 GB | 5% | E5 separate + LRU | 0.233 | 0.055 | 0.203 | 47.3 | 0.641 |
| 0.83 GB | 5% | E5′ separate + TinyLFU | 0.303 | 0.057 | 0.261 | 43.8 | 0.038 |
| 3.3 GB | 20% | E2 LRU | 0.521 | 0.042 | 0.440 | 33.2 | 0.557 |
| 3.3 GB | 20% | E3 LRFU | 0.530 | 0.170 | 0.469 | 31.5 | 0.528 |
| 3.3 GB | 20% | E4a 2Q | 0.538 | 0.189 | 0.479 | 30.9 | 0.519 |
| 3.3 GB | 20% | E4b TinyLFU | 0.560 | 0.205 | 0.500 | 29.7 | 0.117 |
| 3.3 GB | 20% | E5 separate + LRU | 0.526 | 0.215 | 0.473 | 31.3 | 0.396 |
| 3.3 GB | 20% | E5′ separate + TinyLFU | 0.552 | 0.214 | 0.494 | 30.0 | 0.099 |
| 8.3 GB | 50% | E2 LRU | 0.820 | 0.237 | 0.721 | 16.5 | 0.272 |
| 8.3 GB | 50% | E3 LRFU | 0.829 | 0.381 | 0.753 | 14.7 | 0.240 |
| 8.3 GB | 50% | E4a 2Q | 0.812 | 0.483 | 0.756 | 14.5 | 0.237 |
| 8.3 GB | 50% | E4b TinyLFU | 0.830 | 0.545 | 0.781 | 13.0 | 0.053 |
| 8.3 GB | 50% | E5 separate + LRU | 0.816 | 0.526 | 0.767 | 13.9 | 0.150 |
| 8.3 GB | 50% | E5′ separate + TinyLFU | 0.828 | 0.539 | 0.779 | 13.1 | 0.044 |

## S2.3b Engine: E1–E5 on the benchmark set, simulator cross-check

Benchmark set (5 requests × 5 repeats, 64 new tokens), one engine per row whose cache persists across requests and repeats. Timings exclude rows whose swap grew (INVALID_SWAP). *sim decode hit* replays the identical request sequence through the simulator with the configuration recorded in the run header; S2.3 requires |Δ| ≤ 2 points.

| config | budget | decode hit | sim decode hit | Δ (pts) | total hit | sim total hit | SSD GB / req | evictions / access | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | peak footprint p50 / max (GiB) | rows excluded (INVALID_SWAP) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | 0 GB | 0.000 | 0.000 | +0.00 | 0.000 | 0.000 | 36.07 | 0.000 | 1.40 / 11.02 | 169 / 178 | 2.23 / 2.71 | 0 |
| E2-lru | 0.83 GB | 0.222 | 0.222 | +0.00 | 0.151 | 0.151 | 30.64 | 0.848 | 1.49 / 11.70 | 147 / 154 | 3.02 / 3.48 | 0 |
| E3-lrfu | 0.83 GB | 0.237 | 0.237 | +0.00 | 0.163 | 0.163 | 30.18 | 0.836 | 1.51 / 12.31 | 148 / 152 | 2.99 / 3.46 | 0 |
| E4a-2q | 0.83 GB | 0.214 | 0.214 | +0.00 | 0.155 | 0.155 | 30.47 | 0.844 | 1.49 / 12.01 | 150 / 157 | 2.99 / 3.48 | 0 |
| E4b-tinylfu | 0.83 GB | 0.291 | 0.291 | +0.00 | 0.210 | 0.210 | 28.48 | 0.049 | 1.49 / 12.08 | 145 / 150 | 3.00 / 3.48 | 0 |
| E5-sep-lru | 0.83 GB | 0.232 | 0.232 | +0.00 | 0.173 | 0.173 | 29.84 | 0.526 | 1.50 / 11.71 | 149 / 158 | 3.00 / 3.46 | 0 |
| E2-lru | 3.3 GB | 0.489 | 0.489 | +0.00 | 0.342 | 0.342 | 23.73 | 0.654 | 1.43 / 12.36 | 123 / 128 | 5.30 / 5.78 | 0 |
| E3-lrfu | 3.3 GB | 0.494 | 0.494 | +0.00 | 0.384 | 0.384 | 22.23 | 0.613 | 1.29 / 11.22 | 123 / 130 | 5.30 / 5.78 | 0 |
| E4a-2q | 3.3 GB | 0.499 | 0.499 | +0.00 | 0.394 | 0.394 | 21.85 | 0.602 | 1.25 / 10.40 | 120 / 126 | 5.30 / 5.77 | 0 |
| E4b-tinylfu | 3.3 GB | 0.523 | 0.523 | +0.00 | 0.414 | 0.414 | 21.14 | 0.126 | 1.26 / 10.19 | 119 / 128 | 5.31 / 5.80 | 0 |
| E5-sep-lru | 3.3 GB | 0.497 | 0.497 | +0.00 | 0.399 | 0.399 | 21.68 | 0.343 | 1.30 / 10.24 | 117 / 126 | 5.29 / 5.76 | 0 |
| E2-lru | 8.3 GB | 0.802 | 0.802 | +0.00 | 0.606 | 0.606 | 14.23 | 0.385 | 1.05 / 11.84 | 88 / 92 | 9.97 / 10.44 | 0 |
| E3-lrfu | 8.3 GB | 0.799 | 0.799 | +0.00 | 0.655 | 0.655 | 12.46 | 0.336 | 0.99 / 9.58 | 89 / 94 | 9.96 / 10.44 | 0 |
| E4a-2q | 8.3 GB | 0.791 | 0.791 | +0.00 | 0.689 | 0.689 | 11.21 | 0.302 | 0.95 / 7.50 | 91 / 92 | 9.95 / 10.41 | 1 |
| E4b-tinylfu | 8.3 GB | 0.797 | 0.797 | +0.00 | 0.712 | 0.712 | 10.41 | 0.062 | 0.86 / 6.94 | 89 / 94 | 9.96 / 10.44 | 2 |
| E5-sep-lru | 8.3 GB | 0.784 | 0.784 | +0.00 | 0.695 | 0.695 | 11.00 | 0.143 | 0.89 / 6.94 | 90 / 96 | 9.97 / 10.45 | 1 |

**Simulator vs engine: largest |Δ| = 0.00 points** (within the 2-point requirement).

### Repeatability: four configurations measured again in a later session

The table above is one session (on battery). These configurations were re-run hours later (on AC, with other apps open) because the originals had swap-flagged rows or a 15 s laptop sleep nearby. They are NOT substituted into the table: the drift between sessions is as large as the differences between policies, so mixing sessions would bias the comparison. One TinyLFU 3.3 GB row near the sleep remains in the table.

| config | budget | TPOT p50 table / re-run (ms) | rows excluded table / re-run |
|---|---|---|---|
| E4b-tinylfu | 3.3 GB | 119 / 113 | 0 / 0 |
| E4a-2q | 8.3 GB | 91 / 89 | 1 / 2 |
| E4b-tinylfu | 8.3 GB | 89 / 88 | 2 / 0 |
| E5-sep-lru | 8.3 GB | 90 / 88 | 1 / 2 |

**Session-to-session drift reaches 6 ms in TPOT p50, so TPOT differences of that size between policies at the same budget are not meaningful.** Hit rates and bytes read are deterministic and unaffected.

## S2.4 Prefill/decode separation on the pollution workload (§8.4)

Workload: a 4-turn session with two ~2k-token prompts arriving between turns — `repeated_session-00-t0 → repeated_session-00-t1 → long_context-015 → repeated_session-00-t2 → long_context-019 → repeated_session-00-t3` — 64 new tokens each, 3 repeats, 3.3 GB decode cache, one engine per configuration. *Decode hit after long prefill* = decode-cache hit rate of the session turns that directly follow a long prompt.

| configuration | decode hit after long prefill | decode hit (all) | SSD GB total | TPOT p50 (session turns, ms) | TTFT p50 long prompts (s) | TTFT p50 turns (s) | peak footprint max (GiB) | end-to-end (s) |
|---|---|---|---|---|---|---|---|---|
| 1-shared-lru | 0.442 | 0.507 | 605.5 | 127 | 17.43 | 2.10 | 5.81 | 268 |
| 2-separate-lru | 0.449 | 0.519 | 529.0 | 124 | 15.15 | 1.76 | 5.79 | 249 |
| 3-separate-tinylfu | 0.454 | 0.522 | 525.1 | 123 | 15.41 | 1.71 | 5.78 | 251 |
| 4-separate-lru-chunk128 | 0.449 | 0.520 | 1024.0 | 125 | 36.87 | 1.77 | 5.40 | 380 |

**Winner (lowest session-turn TPOT p50, ties broken by total SSD bytes): `3-separate-tinylfu`.** Later Sprint 2 work (S2.7) uses this configuration.
The margin between configurations 2 and 3 is ~1 ms, within the drift above: separation itself is supported by the SSD-byte and long-prompt TTFT columns, the choice of TinyLFU over LRU is not.
Configuration 4 changes the prefill chunk size, which changes floating-point accumulation order, so its outputs are not expected to be bit-identical to the 512-chunk golden files (S2.2 covers configurations 1–3).

## S2.9 Fixed-pool cache: the all-hit floor

`coding-001` with a 10 GB cache: the first run fills the cache; later runs find every expert resident. Sprint 1's E0-max (fill-until-budget, concatenated slot tensors) had a 42 ms floor for exactly this case; E0 (fully resident) is 14 ms.

| repeat | demand reads | TPOT (ms) | TTFT (s) |
|---|---|---|---|
| 0 | 6939 | 91.1 | 1.32 |
| 1 | 0 | 23.6 | 0.12 |
| 2 | 0 | 24.2 | 0.08 |
| 3 | 0 | 23.8 | 0.08 |

All-hit TPOT p50: **23.8 ms** (Sprint 1 floor 42 ms, E0 14 ms).

## S2.8 Packed expert store

One preadv per expert into page-aligned slot rows (9 iovecs), vs Sprint 1's in-place 9 extents.

| cache | Sprint 1: 9 extents p50 (ms) | Sprint 1: 1 coalesced read p50 (ms) | **packed p50 (ms)** | packed p95 (ms) |
|---|---|---|---|---|
| cold | 1.59 | 0.54 | **0.45** | 0.58 |
| warm | 0.08 | 0.07 | **0.13** | 0.16 |

One decode token's worth of misses (6 random experts × 47 layers) through the async I/O pool:

| cache | extents: ms / token | packed: ms / token | packed GB/s |
|---|---|---|---|
| cold | 125 | 69 | 5.61 |
| warm | 107 | 58 | 6.71 |

Destination alignment matters: the same packed read into misaligned buffers costs ~1.4 ms cold (F_NOCACHE cannot DMA into them); the engine's MLX pool rows are 16 KiB-aligned.

## Correctness (S2.2 / S2.6 / S2.8 golden half)

`pytest -m golden -k cached`, 20 golden prompts per configuration: no cache on the packed store (E1), 2 GB shared LRU on the in-place store, 6 GB phase-separated TinyLFU on the packed store, and 4 GB separate LRU with prefetch on the packed store: **80 passed, 173 deselected in 1743.07s (0:29:03)**.
