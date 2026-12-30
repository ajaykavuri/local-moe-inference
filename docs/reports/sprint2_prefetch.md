# Sprint 2 — Runtime prefetch (S2.7)

> **Superseded on AC power.** These gains were measured while the GPU clocked down during read waits. With the GPU kept warm (now the default on AC), combined prefetch made decode ~4-5 ms *slower* at both cache sizes: see `gpu_idle_slowdown.md`.

Fixed decode-cache budget 3.3 GB, base configuration = the S2.4 winner (`tinylfu`, separate), packed store, async I/O pool. One-layer lookahead: after layer l routes, the predictor scores layer l+1 and the top-M candidates whose predicted membership clears the tier's confidence cutoff (chosen on the val split, `configs/prefetch_tuned.json`) are read into the prefetch FIFO. Benchmark set, 5 repeats, 64 new tokens. Decode-phase metrics only.

| run | predictor | M | cutoff | TPOT p50 / p95 (ms) | ΔTPOT vs E5 mean [95% CI] (ms) | demand-miss stall / token (ms) | demanded experts served by prefetch | prefetch accuracy (used / issued) | wasted prefetch GB / request | lead time p10 / p50 / p90 (ms) | late (in flight at demand) | candidates skipped as resident/in-flight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E5-base | none | 8 | — | 121 / 128 | +3.1 [+1.6, +4.6] | 61.5 | 0.000 | 0.000 | 0.00 | — | — | 0.0% |
| E5-earlystart | none | 8 | — | 117 / 124 | — | 61.3 | 0.000 | 0.000 | 0.00 | — | — | 0.0% |
| E5-earlystart-end | none | 8 | — | 116 / 124 | +0.1 [-0.7, +0.8] | 61.5 | 0.000 | 0.000 | 0.00 | — | — | 0.0% |
| E6-spatial | spatial | 8 | 0.175 | 110 / 116 | -8.1 [-9.1, -7.1] | 56.3 | 0.107 | 0.677 | 1.24 | -0.58 / -0.01 / 0.37 | 50.6% | 63.6% |
| E7-temporal | temporal | 8 | 0.3 | 115 / 124 | -0.6 [-1.4, +0.0] | 61.3 | 0.002 | 0.997 | 0.00 | 0.12 / 115.31 / 2361.25 | 3.5% | 97.4% |
| E8-combined | combined | 8 | 0.175 | 109 / 117 | -8.7 [-9.5, -7.8] | 56.0 | 0.089 | 0.738 | 0.76 | -0.55 / 0.04 / 0.40 | 48.8% | 67.3% |
| E9-trigram | trigram | 8 | 0.175 | 109 / 116 | -8.4 [-9.7, -7.1] | 51.2 | 0.258 | 0.700 | 2.70 | -0.87 / -0.17 / 0.23 | 68.6% | 51.8% |
| E9-trigram-M12 | trigram | 12 | 0.175 | 111 / 118 | -7.2 [-8.7, -5.6] | 51.3 | 0.258 | 0.695 | 2.77 | -0.87 / -0.16 / 0.24 | 67.7% | 51.9% |
| E9-trigram-M4 | trigram | 4 | 0.175 | 111 / 122 | -6.1 [-8.8, -2.9] | 53.1 | 0.191 | 0.802 | 1.15 | -0.55 / -0.07 / 0.27 | 59.1% | 55.3% |

Runs were sequential on a Mac in normal use (browser and music player open), so treat differences of a few ms between predictors as ties. Between-run activity is not captured by the CIs, which resample repeats within a run; `E5-earlystart` and `E5-earlystart-end` bracket the trigram runs and show how far the machine drifted.

Duplicate prefetch reads are impossible by construction (a candidate that is resident or already in flight is skipped; a demand for an in-flight expert waits on that read), so the duplicate-prefetch rate is 0; the last column is how often deduplication fired. Stall = decode-phase main-thread time blocked on demand reads plus in-flight prefetches it needed, per decode token.

## Did prefetch lower TPOT beyond noise?

- `E5-base`: ΔTPOT +3.1 ms [+1.6, +4.6] → **no — slower**
- `E5-earlystart-end`: ΔTPOT +0.1 ms [-0.7, +0.8] → **no (within noise)**
- `E6-spatial`: ΔTPOT -8.1 ms [-9.1, -7.1] → **yes**
- `E7-temporal`: ΔTPOT -0.6 ms [-1.4, +0.0] → **no (within noise)**
- `E8-combined`: ΔTPOT -8.7 ms [-9.5, -7.8] → **yes**
- `E9-trigram`: ΔTPOT -8.4 ms [-9.7, -7.1] → **yes**
- `E9-trigram-M12`: ΔTPOT -7.2 ms [-8.7, -5.6] → **yes**
- `E9-trigram-M4`: ΔTPOT -6.1 ms [-8.8, -2.9] → **yes**

## Prefetch at an 8.3 GB cache

Same base configuration and benchmark set, 5 repeats per run, run in the order none-1 → combined-1 → trigram-1 → trigram-2 → combined-2 → none-2 so slow drift cancels out (on battery, other apps open). Δ is the mean TPOT difference against both no-prefetch runs pooled, with a 95% bootstrap CI; swap-flagged rows are excluded from timings.

| setup | TPOT p50 run 1 / run 2 (ms) | pooled p50 (ms) | ΔTPOT mean [95% CI] (ms) | read stall / token (ms) | demand reads / token | prefetches issued / token | used / issued | late | rows excluded |
|---|---|---|---|---|---|---|---|---|---|
| none | 86.9 / 87.8 | 87.4 | — | 33.1 | 62 | 0 | — | — | 4/50 |
| combined | 83.4 / 82.3 | 83.1 | -4.1 [-5.6, -2.6] | 30.9 | 56 | 8 | 0.77 | 35% | 0/50 |
| trigram | 80.3 / 79.3 | 79.5 | -6.1 [-8.3, -3.9] | 25.8 | 38 | 39 | 0.71 | 55% | 3/50 |

Drift between the first and last run (both without prefetch): +1.5 ms [-0.6, +3.7]. The trigram tables use 0.34 GB outside the cache budget, so trigram's lead over combined is not at equal memory.
