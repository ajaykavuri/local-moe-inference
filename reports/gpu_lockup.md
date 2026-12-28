# GPU lockups on long prompts

Apple M4 Pro, 24 GB, macOS 27.0.1, MLX 0.32.5 · found and fixed December 28, 2026 · affected: every version since layer-by-layer prompt processing (Sprint 3), including `main` at `f64219f`

**What happened.** When prompts of 1,100–2,000 tokens ran back to back, the GPU stopped responding about once in 28 of them. macOS reset it and the process died with `Caused GPU Hang Error` or `Discarded (victim of GPU error/recovery)`. The reports in `/Library/Logs/DiagnosticReports/gpuEvent-python*.ips` all say `firmware-detected lockup`, signature 579. No request that finished had a wrong result.

**What triggers it.** Long prompts are cut into chunks of 512 tokens. The engine handed the GPU up to two more chunks while one was still running. With that queue switched off, the lockups stopped:

| prompt processing, prompts only | long prompts | lockups | seconds per prompt |
|---|---|---|---|
| `main`, up to 2 chunks queued | 58 + 19 | 2 | 3.8, 3.6 |
| same, no read-ahead from the SSD | 19 | 1 | 5.6 |
| **wait for every chunk (`max_queued=0`)** | 89 + 219 | **0** | 3.6 |
| at most 1 chunk queued | 102 | 0 | 3.9 |
| one staging buffer | 62 | 0 | 5.2 |
| Sprint 2 order (each chunk through all layers) | 26 | 0 | 12.7 |

Including runs with token generation, the old setting locked up in 8 of 8 stress runs, after 10–58 prompts. (The 3.6 s is from the 89-prompt run; the Mac fell asleep during the longer one, so its time is not usable.)

**The fix.** `LayerMajorPrefill` now waits for each chunk before it submits the next (`max_queued=0`). Reads for the next layer still overlap with the GPU's work, so the time per prompt did not change. Outputs are the same bits for every queue length (`test_no_chunk_is_queued_behind_another_by_default`).

**What is not known.** Why the queue locks up the GPU. The oMLX project saw the same lockup and signature on an M3 Ultra and traced it to several busy command queues in one process ([issue 4224](https://github.com/jundot/omlx/issues/4224), [fix 4637](https://github.com/jundot/omlx/pull/4637)). This engine uses one queue, so its trigger is related at most. The fault itself is below MLX, in the driver or firmware; this change avoids it and does not repair it. Prompts of many more chunks (32k tokens) were not stress-tested.
