# Sprint 6: the lowest time per token

Apple M4 Pro, 24 GB, macOS 27.0.1, MLX 0.32.5, plugged in · 8.3 GB for experts, drafting on

**On the full model, one token takes 22.5 ms instead of 31.2: 44 tokens per second. With 3.3 GB for experts it takes 43.8 ms instead of 57.1.** The output is still the same bit for bit: all 444 full-model tests pass.

## Full model

20 held-out prompts, 64 tokens each, 6 repeats, greedy. The old and the new setup ran in separate processes in alternating order. Every run was compared with the stored reference (tokens, logits, expert choices and weights), and none grew swap.

| experts in RAM | old | new | difference | whole process |
|---|---|---|---|---|
| 8.3 GB | 31.2 ms | **22.5 ms** | −8.70 [−9.56, −7.87], faster on 20 of 20 prompts | 11.5 GB |
| 3.3 GB | 57.1 ms | **43.8 ms** | −13.36 [−14.66, −12.07], faster on 20 of 20 prompts | 6.5 GB |

**Step by step at 8.3 GB**

| step | ms per token | |
|---|---|---|
| less work between two passes | 30.3 → 29.1 | −1.22 [−2.33, −0.06] against the code on `main`, **less than the 2 ms we first aimed for**; SSD idle between two passes: 11.3 → 7.5 ms |
| compact experts with the faster multiply | 29.0 → 24.9 | −4.08 [−4.61, −3.55], 6,057 instead of 5,620 experts in the same memory |

**The first step missed its original target of 2 ms (S6.1).** The target was lowered to 1 ms after these measurements. All five of them:

| compared with | repeats | difference | |
|---|---|---|---|
| old setup, same engine, old drafting rule | 6 | −1.2 [−2.0, −0.3] | |
| old setup, same engine, new rule | 6 | −1.8 [−3.2, −0.3] | Mac busy |
| code on `main`, new rule | 6 | −2.6 [−4.1, −1.2] | Mac busy; 3 runs of `main` grew swap, so this one does not count |
| **code on `main`, new rule** | 8 | **−1.2 [−2.3, −0.1]** | quiet |
| old setup, same engine, new rule | 6 | −1.1 [−2.1, −0.2] | quiet |

The bench had promised −2.7. It replays the recorded drafts, while in the real engine the faster draft step makes slightly different ones. With the same drafting rule a pass yielded 2.82 instead of 2.88 tokens on these prompts, and three prompts became 2 to 4 ms slower. That explains a bit less than half of the gap; the rest is open. The SSD part worked as planned: it is idle for 7.5 ms between two passes, and the limit was 8.

Two attempts to close the gap changed nothing on the validation prompts, both with the complete setup: a drafting rule with more realistic costs for long passes (21.7 against 21.6 ms) and fewer layers queued ahead (21.6 and 21.7 ms).

**Drafting rules.** The rule for how many drafted tokens to check was fitted again on validation prompts, separately for drawn tokens. At 3.3 GB the new rule was 1.8 ms slower [0.0, 3.8] than the one from before the sprint, so that size keeps the old one. What drafting is worth in the new setup, on held-out prompts:

| | most likely token | drawn |
|---|---|---|
| 8.3 GB | −3.2 ms [−4.1, −2.2] | −3.8 [−4.9, −2.8] |
| 3.3 GB | −0.1 [−2.3, +2.0] | +0.1 [−1.2, +1.5], with the new rule |

So at 3.3 GB drafting no longer pays measurably. The chat does not draft there when it draws tokens.

**Chat.** 20 turns, three times per setting. The chat is as fast as the engine alone, swap did not grow, and after `/new` and one message the memory is at most 3 MB above where it was after the first turn.

| | 8.3 GB | 3.3 GB |
|---|---|---|
| most likely token: chat / engine alone | 22.0 / 22.6 ms | 42.3 / 41.9 ms |
| drawn: chat / engine alone | 24.4 / 25.0 ms | 44.9 / 44.6 ms |
| largest footprint | 11.7 GB | 6.9 GB |

**Reading the prompt.** Time to the first token with the complete setup, measured on January 1, 2027, after the sprint. Synthetic documents with a question, one per length, 128 tokens of answer; medians of 3 repeats, which differ by up to 4.2%. The speed is prompt tokens divided by the time to the first token.

| prompt tokens | 8.3 GB: first token | speed | ms per token after it | 3.3 GB: first token | speed | ms per token after it |
|---|---|---|---|---|---|---|
| 1,016 | 1.72 s | 591 tokens/s | 20.0 | 2.64 s | 385 tokens/s | 46.5 |
| 2,045 | 3.10 s | 659 | 17.4 | 3.08 s | 663 | 33.7 |
| 4,088 | 6.23 s | 656 | 19.1 | 6.13 s | 667 | 40.7 |
| 8,174 | 13.24 s | 617 | 21.6 | 12.86 s | 635 | 41.2 |
| 16,376 | 29.67 s | 552 | 25.3 | 29.11 s | 562 | 40.0 |
| 32,749 | 71.72 s | 457 | 31.4 | 71.02 s | 461 | 44.1 |

- From about 2,000 tokens the GPU sets the speed, not the SSD: each expert is read at most once per prompt, 2 to 3 s in total, while the GPU computes. So the size of the cache no longer matters.
- Short prompts of the 20 held-out ones, medians of 6 repeats: 24 tokens take 0.71 s with 8.3 GB and 1.15 s with 3.3 GB, 90 tokens 1.17 and 2.05 s. Here the SSD is the limit, because even a few tokens need many different experts.
- At 32,749 tokens the first 128 tokens and their top-8 logits were identical to the stored reference in all 6 runs.
- At 8.3 GB swap grew in some runs: by 109 MB in one of 8,174 tokens, 586 MB in one of 16,376, and 710 and 768 MB in two of 32,749. Their times to the first token were within 4% of the others. The process took up to 14.4 GB, against 9.4 GB with the smaller cache, where swap did not grow.
- The longest prompt is 6% slower than in [Sprint 3](sprint3_long_context.md) (66.9 s, 3.3 GB). The two were measured in different sessions, and the cause was not looked for.

**A guess that was wrong.** The new draft step looks only at the first 65,536 of 150,144 vocabulary entries, and seemed to cost good drafts. With all entries it is no faster: +0.1 ms [−0.1, +0.4], with 2.78 against 2.77 tokens per pass.

## The test bench

The **test bench** runs the engine's own code with real SSD reads and real GPU work, on recorded passes of the 20 held-out prompts, 64 tokens each. Only the contents of the experts are stand-ins, so the text it computes means nothing. It says today's engine takes 29.7 to 30.5 ms per token on these prompts, depending on the session; the full model took 32.2 when it was recorded. About 0.4 ms of that difference is a step that only the old benchmark did.

Brackets are 95% intervals over prompts, both setups in alternating order. The **simulator** replays the same passes without any hardware and is used only to decide what is worth building.

## What was kept (test bench)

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

## Not checked

- Energy, and the gates on battery: there the chat leaves them off.
- The word vectors and the borrowed memory one by one on the full model; only the bench separates them.

## Prior work

- Our multiplies follow MLX's kernel for one row (MIT license) operation by operation.
- Dropping wrong drafts between layers: FASER ([2604.20503](https://arxiv.org/abs/2604.20503)).
- Drafting while the last tokens are still being checked: Speculative Speculative Decoding ([2603.03251](https://arxiv.org/abs/2603.03251)) and D3D ([2611.06425](https://arxiv.org/abs/2611.06425)), on a second GPU.
- Letting requests run ahead to find out which experts they need: Bevy ([2611.04794](https://arxiv.org/abs/2611.04794)).
