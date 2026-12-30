# Letting the GPU wait for the CPU inside a kernel

Before Sprint 5 · Apple M4 Pro, 24 GB, macOS 27.0.1, MLX 0.32.5 · code `runtime/mlx/gated.py`, `benchmarks/latency/handoff_micro.py` · data `reports/data/handoff/`

**With 8.3 GB for experts the engine goes from 43.0 to 35.3 ms per token without drafting and to 31.4 ms with it, bit-exact. The best before was 36.4 ms in the same runs. With 3.3 GB the gain is small (61.9 to 59.8 ms, and 57.2 with drafting). Off by default.**

## The problem

At each of Flint's 47 expert layers the engine ends its GPU work, waits for the chosen experts, looks up where they are, and sends the next piece. With every expert in RAM that costs 9 ms per token on the real layers (23.4 against 14.4 ms, `reports/data/sprint4/branch_ab/micro.txt`).

## The idea

A **gate** is a one-thread kernel. It writes the route to memory the CPU can see, spins until the CPU answers with the slots, and passes them on. The next layers are already queued behind it, so nothing has to be started again. nanoattention ([github](https://github.com/justrach/nanoattention), `docs/MEGAKERNEL.md` 4a) uses one gate per token; here it is one per expert layer.

Ordinary atomics fail: the CPU saw the route only after the kernel had ended. MLX's own fences use system-coherent memory and a system-wide fence, and with those it works. That is an undocumented Metal feature, so an update of macOS or MLX could break it.

## Small test: synthetic weights, on battery

Flint's shapes, no checkpoint. ms per token, median, two processes. "Wait" imitates SSD reads.

| layers that wait for a read | stops (today) | gates, 1 layer queued | gates, 2 layers queued | gates, 3 layers queued | no stops at all |
|---|---|---|---|---|---|
| none | 19.5 / 19.7 | 17.4 / 17.0 | **10.6 / 10.3** | 10.6 / 10.6 | 11.6 / 12.0 |
| 12, 0.35 ms each | 24.9 / 24.7 | 20.5 / 21.6 | **14.8 / 14.9** | 15.0 / 15.0 | – |
| 12, 1 ms each | 32.9 / 33.0 | 28.3 / 29.2 | **22.6 / 22.8** | 22.7 / 22.9 | – |
| 47, 0.35 ms each | 38.2 / 36.8 | 33.4 / 34.0 | **27.9 / 27.8** | 28.1 / 27.9 | – |

- In the second process, gates won all 16 comparisons by round, by 8.7 to 10.6 ms.
- The gain stays the same when layers wait for reads. The GPU does not slow down behind a gate, so the throwaway kernels that keep it awake would not be needed.
- "No stops" is slower than gates because it builds the whole token before the GPU starts.

**Exactness.** Every token got new expert contents, written by the CPU just before the gate opened: 0 of 200 tokens differed in each of the three gate settings (9,400 gates each). A control that opened some gates too early differed in 200 of 200, so the test does notice stale weights.

**Limits on waiting.** A gate gives up after 200,000 tries (about 55 ms) and sets a flag. None did.

## In the engine

`build_engine(..., gates=3)`, or `g=3` in `benchmarks/latency/spec_ab.py`. Three layers are always queued on the GPU. Only decoding uses gates; prompts are processed as before, because queued prompt chunks are what triggered the GPU lockup (`gpu_lockup.md`).

20 held-out prompts, 64 tokens, 6 repeats in 3 sessions per cache size, plugged in. All setups read ahead two layers and use the same total memory. Mean ms per token; brackets are 95% intervals.

| setup | 8.3 GB | against the first row | 3.3 GB | against the first row |
|---|---|---|---|---|
| stops, no drafting | 43.0 | | 61.9 | |
| **gates**, no drafting | 35.3 | −18% [−20, −16] | 59.8 | −3% [−6, −1] |
| stops, drafting with head start (best before) | 36.4 | −15% [−20, −10] | 58.7 | −5% [−8, −2] |
| **gates**, drafting | **31.4** | −27% [−31, −22] | **57.2** | −7% [−10, −5] |
| **gates**, drafting with head start | 31.4 | −27% [−31, −23] | 58.0 | −6% [−10, −2] |

- Against the best before, gates with drafting are 13.5% faster at 8.3 GB (interval 10 to 17%) and 2.6% at 3.3 GB (1 to 4%).
- The head start adds nothing once there are gates, so the simpler setup without it is the one to use.
- At 3.3 GB most of the saved time turns into waiting for the SSD: 27 ms per token with stops, 37 ms with gates. The SSD is the limit there.
- At 3.3 GB one of the six passes with gates and no drafting averaged 69.6 ms, the others 57.0 to 58.8. It is included in the mean; the cause is unknown.
- Four of the 1,200 runs were marked for swapping, all at 8.3 GB: two with stops and no drafting, two with gates and drafting. They are included.

**Exactness.** All 1,200 runs gave the same tokens, logits, expert choices and expert weights as the reference. The full test suites on the final code: 365 tests on a tiny model, 12 on single real layers, and 323 of 324 with the whole model, including two setups with gates. The last one was stopped by the memory guard, not by a wrong output: swap had grown by more than 1 GB while other programs were running. Repeated on its own, that setup passed all 20 prompts and swap did not grow.

**If something goes wrong.** A gate gives up after about half a second. The pass is then undone and repeated with stops. If an SSD read fails, all gates are opened at once and the error is raised.

**Trap.** MLX refuses new work while more than 10 command buffers are pending, and it splits large ones by size. Behind a closed gate that is a deadlock, so gated passes raise both size limits.

**Energy.** GPU only, 3.3 GB, 4 rounds: 0.229 J per token with stops, 0.264 with gates, 0.276 with gates and drafting. The rounds differ a lot (gates: 0.200 to 0.323), so the size is uncertain, but it probably costs more, not less. Whole-chip power was not measured.

## What did not help

- Queueing up to 8 layers while the SSD is busy: 34.1 to 34.9 ms against 33.4 to 34.2 without drafting, 41.0 to 41.9 against 39.6 with it (8.3 GB, validation prompts). Removed.
- Two layers queued instead of three: 34.6 and 35.8 ms against 33.4 and 34.2.

## Limits

- It depends on an undocumented Metal feature. After an update of macOS or MLX, rerun `tests/test_gated.py`.
- No GPU lockup occurred in these runs, but that is no proof that none can.
- Power on battery was not tested.
