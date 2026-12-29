# Letting the GPU wait for the CPU inside a kernel

Small test before Sprint 5 · Apple M4 Pro, 24 GB, macOS 27.0.1, MLX 0.32.5, **on battery** · synthetic weights with Flint's shapes, no checkpoint · code `benchmarks/latency/handoff_micro.py` · data `reports/data/handoff/`

**It works in MLX, the results are bit-identical, and it saves about 9 ms per pass. Not yet built into the engine.**

## The problem

At each of Flint's 47 expert layers the engine ends its GPU work, waits for the chosen experts, looks up where they are, and sends the next piece. With every expert in RAM that costs 9 ms per token on the real layers (23.4 against 14.4 ms, `reports/data/sprint4/branch_ab/micro.txt`).

## The idea

A **gate** is a one-thread kernel. It writes the route to memory the CPU can see, spins until the CPU answers with the slots, and passes them on. The next layers are already queued behind it, so nothing has to be started again. nanoattention ([github](https://github.com/justrach/nanoattention), `docs/MEGAKERNEL.md` 4a) uses one gate per token; here it is one per expert layer.

Ordinary atomics fail: the CPU saw the route only after the kernel had ended. MLX's own fences use system-coherent memory and a system-wide fence, and with those it works. That is an undocumented Metal feature, so an update of macOS or MLX could break it.

## Results

ms per token, median, two processes. "Wait" imitates SSD reads.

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

## What this does not show

- The real engine. Its cache bookkeeping, look-ahead predictions and drafting are not in the test.
- With drafting, one pass yields about 3 tokens at 8.3 GB, so 9 ms per pass is at most 3 ms per token (of 35.7).
- Power use while a gate spins.
- Whether queueing work behind a gate can bring back the GPU lockup (`gpu_lockup.md`), which was triggered by queued prompt chunks. No lockup occurred here. Gates should be used for decoding only.
