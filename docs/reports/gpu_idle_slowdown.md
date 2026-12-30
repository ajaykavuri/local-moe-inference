# The GPU slows down while we wait for the SSD

**Status: on by default on AC power, off on battery.**

Decoding with expert misses took about 30 ms per token longer than the read waits explained. The extra time is real GPU (and some CPU) work running slower because the chip powers down while the engine sleeps waiting for a read.

**Credit:** Bevy (Yu et al., [arXiv:2611.04794](https://arxiv.org/abs/2611.04794), §5.1) reports that the Apple M6 GPU clock drops whenever the GPU idles, and runs a dummy kernel in its baselines so the effect does not skew comparisons. Keeping the GPU busy is their observation; here it is applied as an optimization and measured on an M4 Pro.

## Pauses alone cause it (no SSD reads)

All-hit decode of 32 tokens (`coding-001`), with artificial pauses in 2 of every 3 MoE layers; medians of 6 runs (`benchmarks/latency/idle_gap.py`). "Extra" is time per token beyond the pauses themselves, against no pauses.

| pause | CPU thread sleeps | CPU polls, GPU idle | GPU kept busy |
|---|---|---|---|
| 0.5 ms | +30.5 ms | -0.4 ms | -0.8 ms |
| 1.0 ms | +40.7 ms | +4.7 ms | -0.5 ms |
| 2.0 ms | +39.9 ms | +14.3 ms | -1.1 ms |

## With real reads

Benchmark set, 64 tokens, TinyLFU + separate prefill, packed store, no prefetch, one engine per cache size with modes in mirrored order; every output matched the golden files (`benchmarks/latency/wait_mode_ab.py`). On battery, other apps open. Swap-flagged requests dropped: 0 at 3.3 GB, 2 at 8.3 GB.

| cache | mode | requests | TPOT p50 (ms) | GPU wait (mean) | read wait (mean) | rest (mean) | TTFT, 1,123-token prompt (s) |
|---|---|---|---|---|---|---|---|
| 3.3 GB | sleep (current) | 15 | 118.9 | 45.7 | 62.1 | 12.5 | 9.8 |
| 3.3 GB | CPU polls | 15 | 106.7 | 32.5 | 64.1 | 11.0 | 108.4 |
| 3.3 GB | **GPU kept warm** | 15 | **100.0** | 23.2 | 65.2 | 10.6 | 9.5 |
| 8.3 GB | sleep (current) | 14 | 86.5 | 42.3 | 32.4 | 12.3 | 6.9 |
| 8.3 GB | CPU polls | 14 | 66.6 | 23.9 | 33.8 | 8.6 | 57.1 |
| 8.3 GB | **GPU kept warm** | 15 | **61.3** | 20.6 | 33.5 | 8.5 | 6.7 |

CPU polling was removed because of the prefill collapse, probably from starving the read threads of the GIL. These runs kept the GPU warm in prefill too, with no clear benefit; the committed version does it only while decoding.

## The GPU clock really does drop

`powermetrics` at 1 Hz on battery, 3.3 GB cache, mirrored 60 s blocks, 3 per mode, outputs checked against the golden files (`benchmarks/latency/power_ab.py`). CPU + GPU + ANE only; the SSD and display are not included.

| mode | TPOT (ms) | GPU clock while active (MHz) | CPU+GPU+ANE power (W) | energy per token (J) |
|---|---|---|---|---|
| sleep while waiting | 120.4 | **342** (near its 338 MHz minimum) | 2.6 | 0.31 |
| GPU kept warm | 95.0 | **1,574** (maximum 1,578) | 9.0 | 0.86 |

The GPU never gets a long enough run of work to clock up. Keeping it busy is 21% faster here and costs about 2.8x the energy per token (+0.55 J).

## Prefetch no longer pays when the GPU is kept warm

Benchmark set, 5 repeats per run, order none / combined / combined / none, on AC power, GPU kept warm in all runs.

| cache | no prefetch, TPOT p50 of the two runs (ms) | combined prefetch, p50 of the two runs (ms) | mean change from prefetch [95% CI] (ms) | drift between the no-prefetch runs (ms) |
|---|---|---|---|---|
| 3.3 GB | 90.7 / 89.8 | 95.9 / 97.4 | +4.7 [+4.0, +5.3] | -0.0 |
| 8.3 GB | 59.9 / 62.1 | 66.4 / 64.1 | +3.9 [+2.3, +5.8] | +3.2 |

Prefetch still removes misses (139 to 114 per token at 3.3 GB), but the time spent waiting on reads does not fall and it adds about 3 ms of CPU work. The 8.3 GB effect is close to that session's drift. The gains in `sprint2_prefetch.md` were measured with the old waiting behaviour; a likely but untested reason for them is that prefetching kept the chip busier. 3 of 100 requests at 8.3 GB were dropped for swap growth. Only combined prefetch was re-tested.

## What the engine does now

`wait_mode="auto"` (default) keeps the GPU warm, with prefetch off, on AC power, and keeps the old behaviour on battery, re-checked at every request. `--wait-mode warm` or `block` forces either. Golden tests with the GPU kept warm: 80 of 80 pass.

## Not established

- Whether smaller or less frequent kernels hold the clock up for less energy.
- Whole-machine energy, including the SSD.
- Comparisons across sessions: AC and battery runs differ by several ms, so only compare rows within one table.
