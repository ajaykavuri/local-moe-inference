# Sprint 6: the lowest time per token

Apple M4 Pro, 24 GB, macOS 27.0.1, MLX 0.32.5, plugged in · 8.3 GB for experts, drafting on

**Status 2026-12-31: on the test bench, one token takes 20.6 ms instead of 29.7. The full model has not confirmed this yet.** Every change keeps the output identical bit for bit; that is checked on a tiny model and on Flint's real layers, and still has to be checked on the whole model.

## How it was measured

The **test bench** runs the engine's own code with real SSD reads and real GPU work, on recorded passes of the 20 held-out prompts, 64 tokens each. Only the contents of the experts are stand-ins, so the text it computes means nothing. It says today's engine takes 29.7 to 30.5 ms per token on these prompts, depending on the session; the full model took 32.2 when it was recorded. About 0.4 ms of that difference is a step that only the old benchmark did.

Brackets are 95% intervals over prompts, both setups in alternating order. The **simulator** replays the same passes without any hardware and is used only to decide what is worth building.

## What was kept

| change | ms per token on the bench | |
|---|---|---|
| today | 30.5 | |
| 1. less work between two passes | 27.8 | −2.7 [−3.3, −2.1] |
| 2. + compact experts, 3. with a faster multiply | 22.7 | −7.8 [−8.4, −7.3] against today |
| + word vectors on the SSD | | −1.1 [−1.4, −0.8] |
| + prompts borrow the cache's memory | | −2.1 [−2.4, −1.7] |
| **all of it** | **20.6** | **−9.0 [−9.6, −8.5]** against today, 29.7 ms in the same runs |

The rows come from three sessions, so compare each with the setup named in it. The two memory savings were measured against compact experts at 23.1 ms.

**1. Less work between two passes.** The SSD used to be idle for about 14 ms between two passes, now for 7.6.
- A thread of its own tells the waiting GPU where the experts are. In short passes the GPU had been waiting for Python in most layers.
- The output layer reads its weights once for all tokens of a pass (three tokens: 1.6 ms).
- The next draft is queued on the GPU before the CPU knows which tokens were right. The GPU works that out itself and hides the states of wrong tokens from the draft model.

**2. Compact experts.** Every group of 64 weights has a scale and a bias, 16 bits each, and the bias is nearly always −4, −5 or −3 times the scale. One 16-bit word holds both; 55,097 exceptions are in a table of 0.2 MB. An expert takes 78 instead of 84 pages of 16 KiB, and 6,057 instead of 5,620 fit into the same memory. All 12,032 experts were compared with the checkpoint, bit for bit.

**3. A faster multiply.** The GPU computes with the compact words directly. Gate and up projection share one kernel, and so do the down projection and the weighted sum. The weights are read as 16-bit words instead of bytes. GPU time for the experts of a pass, against three separate products:

| tokens | separate | now | |
|---|---|---|---|
| 1 | 4.74 ms | 3.82 ms | −21% |
| 3 | 9.65 ms | 7.80 ms | −19% |
| 4 | 12.18 ms | 9.83 ms | −19% |

A slower first version was worth 0.32 ms per token on the bench [0.04, 0.69].

**Word vectors on the SSD.** Flint's input table takes 327 MB, but a pass needs one row of 2 KB per token. 4,096 rows stay in RAM, the others are read when needed: about one read in 16 tokens, 0.14 ms each. That frees 317 MB, room for 248 experts.

**Prompts borrow the cache's memory.** Two buffers for reading prompts took 0.65 GB and were idle while Flint answered. Now the cache is 512 experts larger, and lends that many rows to each prompt. Its least useful experts go; the others move out of the way.

**Smaller:** the cache's bookkeeping takes 27 instead of 43 µs per layer, with the same decisions.

## What was dropped

| idea | result |
|---|---|
| Tables that guess the next pass's experts | bench: −0.1 ms [−0.4, +0.2] for all layers, −0.3 [−0.6, −0.1] for the first ten; the gate was 0.5 |
| Running ahead with the experts in RAM | simulator: −0.4 ms on top of the rest; the gate was 0.5, so it was not built |
| Draft model on the Neural Engine | bench: 1.1 to 1.8 ms slower |
| Look-ahead on the Neural Engine | nothing to gain: without it the GPU is no faster (+0.03 ms) |
| Dropping a wrong draft in the middle of a pass | simulator: −0.05 ms [−0.22, +0.12]. Wrong drafts are recognised too late: 34% of them twelve layers before the end, at the price of 2% of the right ones |
| Metal's own SSD queue | slower than ordinary reads: 2.6 against 4.2 GB/s with two reads at a time |
| Computing the experts in RAM while the others are read | bench: −0.5 ms [−0.7, −0.3] with the smaller cache, but +0.1 on top of everything else (20.7 against 20.6 ms) |
| Faster SSD reads | bench: halves with four readers 0.0 ms [−0.9, +1.3], thirds +0.2, quarters +0.7, tiny reads that keep the SSD awake +0.1 [−0.3, +0.5]. Readers in a Python interpreter of their own: −0.5 [−1.1, 0.0], 3.93 → 4.07 GB/s while busy, not certain enough |

**The Neural Engine question of Sprint 4 has an answer.** There, drafting on it through Core ML slowed Flint by about 10 ms per token. Jobs of similar size sent through [ane-native](https://github.com/paoloanzn/ane-native) (commit `0cb30b5`), which bypasses Core ML, do not slow Flint at all: −0.2 ms [−0.8, +0.4] with one job every 70 ms, −0.1 [−1.0, +0.9] with one every 25 ms. So shared memory bandwidth was not the cause; Core ML's own work is the likely one. The job was not the draft model itself, and the engine has changed since Sprint 4.


The SSD itself ends at about 4.4 to 4.5 GB/s. The engine stays below that mainly because reading stops and starts again about three times per token.

## A bug found on the way

A cache slot can be overwritten by the SSD right after the GPU has used it. Behind a gate, the next kernel could then still find the **old** bytes in the GPU's caches. In a test built to provoke this, an extra experiment saw it in 49 of 384 layers. It has never been seen in the engine: every full-model run so far matched the reference. But the engine does reuse slots that quickly now and then, so the danger was real.

The compact kernels now read weights through system-coherent pointers, which costs no measurable time. The older packed files use MLX's own multiply, which cannot be changed; there, a slot rests for one more layer when there is room for it. Metal documents neither behaviour.

## With a second SSD

**These numbers are emulated: no external drive was connected.** Its reads were given the time that published tests of such drives suggest; the reads from the internal SSD and the GPU work were real. The start was an earlier version of the engine at 23.8 ms per token, without the two memory savings, so the gain today would be smaller.

| second drive | ms per token | |
|---|---|---|
| 1 GB/s (USB, 10 Gbit/s) | 22.0 | −1.8 [−2.3, −1.4] |
| 3 GB/s (USB4, Thunderbolt 4) | 19.2 | −4.6 [−5.6, −3.7] |
| 6 GB/s (Thunderbolt 5) | 17.6 | −6.2 [−7.4, −5.1] |

The code is there (`engine/storage/io/mirror.py`), off and not connected to the chat. Every expert from the second drive is checked against a checksum before it is used, and the first fault switches the drive off for good.

## Not checked yet

- Everything above on the full model: speed, identical output, memory and swap.
- The setup with 3.3 GB for experts.
- The rule for how many drafted tokens to check is still the one fitted to the old engine.
- Energy.

## Prior work

- Our multiplies follow MLX's kernel for one row (MIT license) operation by operation.
- Dropping wrong drafts between layers: FASER ([2604.20503](https://arxiv.org/abs/2604.20503)).
- Drafting while the last tokens are still being checked: Speculative Speculative Decoding ([2603.03251](https://arxiv.org/abs/2603.03251)) and D3D ([2611.06425](https://arxiv.org/abs/2611.06425)), on a second GPU.
- Letting requests run ahead to find out which experts they need: Bevy ([2611.04794](https://arxiv.org/abs/2611.04794)).
