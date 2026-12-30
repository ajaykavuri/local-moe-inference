# Sprint 1 — Baseline: E0 / E1 / E0-max on mlx-community/flint-mixed-3-4bit @ b1c3058

Hardware: Apple M4 Pro · 24 GiB unified memory · macOS 27.0.1 · mlx 0.32.5 · mlx-vlm 0.8.2 · git 462a94d926

Raw per-request rows (with full run manifests) are in `reports/data/sprint1/`. p50/p95 are over all (request × repeat) rows of each configuration.

## Latency, memory and I/O

| Config | wired limit | rows | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | decode tok/s p50 | peak footprint p50 / max (GiB) | swap Δ max (MB) | SSD read / request p50 (GB) | INVALID_SWAP |
|---|---|---|---|---|---|---|---|---|---|
| E0 · cold | 20480 | 25 | 0.08 / 1.62 | 14 / 15 | 71.68 | 17.40 / 17.87 | +0 | 0.00 | 0 |
| E0 · warm | 20480 | 25 | 0.08 / 1.61 | 14 / 14 | 73.62 | 17.41 / 17.87 | +0 | 0.00 | 0 |
| E1 · cold | default | 25 | 6.71 / 49.75 | 567 / 593 | 1.76 | 2.00 / 2.42 | +0 | 32.63 | 0 |
| E1 · warm | default | 25 | 6.70 / 50.50 | 562 / 586 | 1.78 | 2.00 / 2.49 | +0 | 32.63 | 0 |
| E0-max (10 GB) · cold | default | 25 | 2.50 / 24.19 | 225 / 243 | 4.45 | 11.44 / 11.90 | +0 | 9.20 | 0 |
| E0-max (10 GB) · warm | default | 25 | 2.52 / 24.09 | 225 / 240 | 4.44 | 11.44 / 11.87 | +0 | 9.20 | 0 |

Per-request breakdown (p50 over repeats):

| Config | request | prompt tok | chunks | TTFT (s) | TPOT (ms) | experts/MoE call | syscall s | materialize s | router-sync s |
|---|---|---|---|---|---|---|---|---|---|
| E0 · cold | coding-001 | 18 | 1 | 0.07 | 14 | nan | 0.00 | 0.00 | 0.00 |
| E0 · cold | general_qa-008 | 18 | 1 | 0.07 | 14 | nan | 0.00 | 0.00 | 0.00 |
| E0 · cold | long_context-005 | 1123 | 3 | 1.61 | 14 | nan | 0.00 | 0.00 | 0.00 |
| E0 · cold | math-000 | 24 | 1 | 0.08 | 14 | nan | 0.00 | 0.00 | 0.00 |
| E0 · cold | repeated_session-00-t2 | 65 | 1 | 0.19 | 14 | nan | 0.00 | 0.00 | 0.00 |
| E0 · warm | coding-001 | 18 | 1 | 0.07 | 14 | nan | 0.00 | 0.00 | 0.00 |
| E0 · warm | general_qa-008 | 18 | 1 | 0.07 | 14 | nan | 0.00 | 0.00 | 0.00 |
| E0 · warm | long_context-005 | 1123 | 3 | 1.61 | 14 | nan | 0.00 | 0.00 | 0.00 |
| E0 · warm | math-000 | 24 | 1 | 0.08 | 14 | nan | 0.00 | 0.00 | 0.00 |
| E0 · warm | repeated_session-00-t2 | 65 | 1 | 0.19 | 14 | nan | 0.00 | 0.00 | 0.00 |
| E1 · cold | coding-001 | 18 | 1 | 5.72 | 568 | 6.9 | 34.99 | 0.79 | 4.54 |
| E1 · cold | general_qa-008 | 18 | 1 | 5.58 | 570 | 6.9 | 35.17 | 0.73 | 4.59 |
| E1 · cold | long_context-005 | 1123 | 3 | 49.51 | 572 | 14.2 | 73.66 | 2.63 | 7.64 |
| E1 · cold | math-000 | 24 | 1 | 6.71 | 562 | 7.1 | 35.65 | 0.76 | 4.65 |
| E1 · cold | repeated_session-00-t2 | 65 | 1 | 11.57 | 563 | 8.0 | 39.91 | 0.97 | 4.93 |
| E1 · warm | coding-001 | 18 | 1 | 5.70 | 560 | 6.9 | 34.59 | 0.68 | 4.51 |
| E1 · warm | general_qa-008 | 18 | 1 | 5.57 | 567 | 6.9 | 34.87 | 0.68 | 4.49 |
| E1 · warm | long_context-005 | 1123 | 3 | 50.22 | 562 | 14.2 | 74.07 | 2.63 | 7.62 |
| E1 · warm | math-000 | 24 | 1 | 6.70 | 558 | 7.1 | 35.45 | 0.72 | 4.52 |
| E1 · warm | repeated_session-00-t2 | 65 | 1 | 11.80 | 564 | 8.0 | 40.19 | 0.95 | 4.84 |
| E0-max (10 GB) · cold | coding-001 | 18 | 1 | 0.27 | 42 | 6.9 | 0.00 | 0.00 | 1.52 |
| E0-max (10 GB) · cold | general_qa-008 | 18 | 1 | 1.42 | 225 | 6.9 | 8.61 | 0.22 | 3.39 |
| E0-max (10 GB) · cold | long_context-005 | 1123 | 3 | 24.11 | 206 | 14.2 | 23.56 | 1.05 | 6.36 |
| E0-max (10 GB) · cold | math-000 | 24 | 1 | 2.50 | 241 | 7.1 | 10.17 | 0.28 | 3.66 |
| E0-max (10 GB) · cold | repeated_session-00-t2 | 65 | 1 | 4.31 | 235 | 8.0 | 11.29 | 0.33 | 3.73 |
| E0-max (10 GB) · warm | coding-001 | 18 | 1 | 0.26 | 42 | 6.9 | 0.00 | 0.00 | 1.51 |
| E0-max (10 GB) · warm | general_qa-008 | 18 | 1 | 1.42 | 225 | 6.9 | 8.54 | 0.22 | 3.42 |
| E0-max (10 GB) · warm | long_context-005 | 1123 | 3 | 24.05 | 206 | 14.2 | 23.55 | 1.06 | 6.28 |
| E0-max (10 GB) · warm | math-000 | 24 | 1 | 2.52 | 237 | 7.1 | 10.09 | 0.27 | 3.55 |
| E0-max (10 GB) · warm | repeated_session-00-t2 | 65 | 1 | 4.35 | 234 | 8.0 | 11.23 | 0.34 | 3.71 |

## Read-to-ready per expert (1.31 MiB, n=400 random experts)

| cache | 9 extents (in place) p50 / p95 ms | 1 coalesced read p50 / p95 ms | materialize p50 / p95 ms | extents ÷ coalesced (mean) |
|---|---|---|---|---|
| cold | 1.59 / 2.08 | 0.54 / 0.64 | 0.06 / 0.12 | 2.29× |
| warm | 0.08 / 0.10 | 0.07 / 0.07 | 0.05 / 0.06 | 1.26× |

## E0-max budget sweep (default wired limit)

Expert budget filled by long_context-005 then math-000 (64 new tokens, warm cache); the watchdog aborts a run when system swap grows > 256 MB.

| budget (GB) | result | peak footprint max (GiB) | swap Δ max (MB) | TPOT p50 (ms) |
|---|---|---|---|---|
| 8 | zero swap growth | 10.30 | +0 | 148 |
| 10 | zero swap growth | 12.19 | +14 | 128 |
| 12 | **aborted by swap guard (> 256 MB)** | – | – | – |

**Largest zero-swap expert budget on this 24 GB machine: 10 GB** (default wired limit). Swap Δ is system-wide, so small values within the 64 MB INVALID_SWAP tolerance count as zero.

## Memory accounting (spec §5.1)

**Checkpoint weight bytes by category** (exact, from the safetensors headers):

| category | GB | resident in E0 | resident in E1 / E0-max |
|---|---|---|---|
| routed experts (47 x 256) | 16.559 | yes | no (SSD; E0-max: up to budget) |
| attention (all 49 layers) | 0.520 | yes | yes |
| embeddings (8-bit) | 0.327 | yes | yes |
| output head (lm_head) | 0.173 | yes | yes |
| shared experts (47) | 0.166 | yes | yes |
| routers (BF16) | 0.049 | yes | yes |
| dense MLP (layers 0-1) | 0.042 | yes | yes |
| norms | 0.000 | yes | yes |
| **total** | **17.838** | | |

**Measured breakdown per configuration** (median request; `runtime + other` = peak footprint minus the categories above that are resident, KV and resident experts; it includes MLX buffer cache, activations, staging buffers and the Python process):

| Config | non-routed weights | resident routed experts | KV cache | runtime + other | **peak footprint** | metric |
|---|---|---|---|---|---|---|
| E0 · cold | 1.19 GiB | 15.42 GiB | 8 MiB | 0.78 GiB | **17.40 GiB** | phys_footprint peak |
| E0 · warm | 1.19 GiB | 15.42 GiB | 8 MiB | 0.79 GiB | **17.41 GiB** | phys_footprint peak |
| E1 · cold | 1.19 GiB | 0.00 GiB | 8 MiB | 0.80 GiB | **2.00 GiB** | phys_footprint peak |
| E1 · warm | 1.19 GiB | 0.00 GiB | 8 MiB | 0.80 GiB | **2.00 GiB** | phys_footprint peak |
| E0-max (10 GB) · cold | 1.19 GiB | 9.31 GiB | 8 MiB | 0.92 GiB | **11.44 GiB** | phys_footprint peak |
| E0-max (10 GB) · warm | 1.19 GiB | 9.31 GiB | 8 MiB | 0.93 GiB | **11.44 GiB** | phys_footprint peak |

**Spec §5.3 provisional figures (17.5 / 9.6 / 4.9 / 2.5 GB at 100 / 50 / 20 / 5 %) are retired.** They came from a different model/quantization with an unrecorded accounting basis (unknown whether dense/shared weights, KV, runtime or buffers were included, and whether RSS or footprint was measured), so they are not comparable. The table above replaces them: same checkpoint, a stated metric, and an explicit split into the §5.1 categories.

Metric definitions: *peak footprint* = max of `ri_phys_footprint` sampled every 50 ms (what Activity Monitor reports as Memory; includes Metal buffers, unlike RSS). *SSD read* = `ri_diskio_bytesread` delta (page-cache hits excluded). Swap Δ is system-wide `vm.swapusage` used delta during the request.
