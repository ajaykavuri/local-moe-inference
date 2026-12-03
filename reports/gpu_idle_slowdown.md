# The GPU slows down while we wait for the SSD

**Status: measured, off by default (`--wait-mode warm`). Golden tests, prefetch on top, and power use are still to do.**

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

## Not established

- The cause is inferred from timing. Clock frequencies were not read (that needs `sudo powermetrics`), so "clock drop" rests on Bevy's report plus the pause experiment.
- Energy cost of the throwaway kernels, which matters on battery.
- Whether prefetch still helps on top.
