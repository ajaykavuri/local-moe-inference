# Drafting on an engine that waits for its SSD

Sprint 4 items 2–5, postconditions S4.2, S4.3 and S4.4 · Apple M4 Pro, 24 GB, AC power, 3.3 GB of RAM for experts · code `runtime/mlx/speculative.py`, `benchmarks/latency/spec_ab.py`, `spec_gate.py` · data `reports/data/sprint4/`

**S4.2: go. S4.3: outputs are bit-exact. S4.4: built and measured; drafting while the SSD works is the fastest configuration so far, by a small margin.**

- On the best Sprint 2 engine, a small draft model saves 19% of the time per token (95.0 → 76.9 ms).
- On today's best engine, which reads ahead, the same drafting saves 5% (interval 1 to 8%): the two fix the same waiting.
- Drafting during the first reads of the next pass gives 57.2 ms per token, against 60.3 without drafting and 95.1 for the Sprint 2 engine. Its lead over ordinary drafting (0.9 ms) is not statistically certain.
- With 8.3 GB for experts, drafting saves 18%, much more than at 3.3 GB: 43.4 → **35.7 ms per token**. The head start adds nothing there.
- The original idea, drafting inside every single wait, helps the Sprint 2 engine by 3% and slows the best one down by 7%.

## How it works

**Speculative decoding** (Leviathan et al., [2211.17192](https://arxiv.org/abs/2211.17192)): a cheap drafter guesses the next few tokens, Flint checks all of them in one pass, and keeps the ones it would have produced itself. The output is Flint's; only the speed changes.

On an ordinary GPU, checking five tokens costs little more than producing one. Here it does not: each extra token asks for its own experts, and they come from the SSD. Measured on the best engine:

| tokens in one pass | 1 | 2 | 3 | 4 | 5 | 8 |
|---|---|---|---|---|---|---|
| ms | 64 | 106 | 150 | 193 | 232 | 350 |

An extra token costs about 43 ms, right or wrong; producing it normally takes 60 ms. **A guess has to be right about three times in four just to break even.** So the engine asks the drafter how sure it is of each token and checks only the prefix that is expected to pay (item 4). The costs and the calibration of that confidence were fitted on validation prompts.

Drafters:

- **copy**: find the last place in the text where the same 2–4 tokens occurred, propose what followed. Free.
- **DFlash-2**: [Flint-DFlash2](https://huggingface.co/incoai/Flint-DFlash2), a 400M-parameter model trained for Flint, proposes 7 tokens at once. Its 428 MB are taken out of the expert cache.
- **self**: Flint itself, using only the experts that are in RAM.

## S4.2: is it worth it?

20 held-out prompts, 64 tokens each, 4 repeats in alternating order, GPU kept warm in every arm. Every run's expert choices, weights, tokens and logits were compared with the stored reference.

| | ms per token, mean | p50 | p95 | waiting for the SSD | drafting | tokens per pass |
|---|---|---|---|---|---|---|
| **Sprint 2 engine**, no drafting (the reference of the gate) | 95.0 | 96.4 | 116.5 | 65.3 | – | 1 |
| + copy | 93.4 | 92.4 | 117.4 | 64.7 | 0.0 | 1.13 |
| + DFlash-2 | **76.9** | 66.4 | 118.1 | 57.8 | 2.2 | 2.87 |
| **best engine** (look-ahead prefetch, cheaper waits), no drafting | 60.5 | 59.1 | 73.7 | 27.1 | – | 1 |
| + copy | 59.6 | 59.1 | 73.8 | 25.4 | 0.0 | 1.00 |
| + DFlash-2 | **56.9** | 52.4 | 77.5 | 32.9 | 2.5 | 2.55 |
| + self | 72.4 | 63.2 | 137.7 | 32.2 | 17.8 | 2.48 |

The gate asks for a projection: how fast would it be if drafting cost nothing as long as it fits into the time spent waiting for the SSD?

| DFlash-2 | compared with | measured | projected | 15%? |
|---|---|---|---|---|
| on the Sprint 2 engine | the same without drafting | −19.0% (−22.8 to −14.9) | **−21.3%** (−24.8 to −17.4) | **go** |
| on the best engine | the same without drafting | −6.0% (−9.2 to −2.4) | −10.1% (−12.9 to −6.9) | no |

**The gate is passed as it was written**, against the best Sprint 2 configuration, and passed without help from later work on prefetching. But prefetching and drafting go after the same waiting time. Prefetching takes 36% off by itself; after that there is less for drafting to win. So we expected little from the next step, and built it because the gate said so.

- **Copying from the prompt does not pay** here. The benchmark prompts give it little to copy, and on the best engine it is never sure enough to be used. Summaries or code edits, which repeat their input, would suit it better.
- **Flint as its own drafter guesses well** (79% accepted) and needs no extra memory, but 44 ms per draft is too slow.

## S4.4: drafting while the SSD works

Two ways to hide the drafting time.

**1. Inside the waits.** While a layer waits for its experts, the GPU computes the next half layer of a draft made with the experts in RAM, instead of the throwaway kernels that keep it warm. This was the original idea of this sprint.

**2. Head start.** The next token is known before drafting begins. So it goes ahead alone to the first expert layer and requests its experts, and the draft is computed while they are read. The drafted tokens then catch up and join it. Nothing is guessed about what to read, and the draft always starts from the current state.

The same 20 held-out prompts, 64 tokens, 6 repeats in alternating order, 3.3 GB in every arm. No run grew swap; all 720 matched the reference in tokens, logits, expert choices and weights.

| | ms per token, mean | p50 | p95 | waiting for the SSD | SSD read per accepted token | peak memory |
|---|---|---|---|---|---|---|
| Sprint 2 engine, no drafting | 95.1 | 96.4 | 116.6 | 64.9 | 193 MB | 6.9 GB |
| + drafting inside the waits | 92.1 | 86.7 | 143.3 | 63.9 | 203 MB | 7.0 GB |
| best prefetcher, no drafting | 60.3 | 58.7 | 73.5 | 26.6 | 214 MB | 6.9 GB |
| + DFlash-2, one after the other | 58.1 | 53.6 | 79.3 | 33.3 | 214 MB | 6.4 GB |
| **+ DFlash-2 with a head start** | **57.2** | 52.8 | 78.0 | 31.9 | 214 MB | 6.5 GB |
| + drafting inside the waits | 64.8 | 62.5 | 82.0 | 25.9 | 217 MB | 6.9 GB |

| comparison | change in time per token (95% interval over prompts) |
|---|---|
| head start against no drafting, same prefetcher | **−5.1%** (−8.6 to −1.5) |
| head start against one after the other | −1.5% (−3.4 to +0.4): not certain |
| one after the other against no drafting | −3.6% (−7.0 to −0.2); with the S4.2 runs, 10 repeats: −4.6% (−7.7 to −1.3) |
| drafting inside the waits, Sprint 2 engine | −3.2% (−4.7 to −1.7) |
| drafting inside the waits, best prefetcher | +7.4% (+5.0 to +9.8) |

Drafting makes the slowest tokens slower (p95 78 against 74 ms): a rejected guess has been paid for.

Why the first idea fails on the best engine: one drafted token is about 100 pieces of GPU work and takes 13–16 ms, however the pieces are packed (compiling the layers did not change that). With prefetching, a one-token pass waits 27 ms in about 80 separate waits, half of them under 0.3 ms. The draft hardly gets ahead of the text, only about 1 pass in 14 had something to check, and every piece that overruns a wait delays the real token.

Two more variants were measured on validation prompts and not built:

- **Starting the draft two layers before the end of a pass**, by guessing the next token from the unfinished state: right only 59% of the time, with 3 ms of waiting left to hide 6 ms of drafting.
- **Drafting the next block while the current one is checked**, from the older state: usable at 40% of the points tested, at best about 1 ms per pass.

## With 8.3 GB for experts

Half of the experts fit into RAM. Same 20 held-out prompts, 64 tokens, 6 repeats in alternating order; the stopping rule was fitted again on validation prompts. All 600 runs matched the reference. In 10 of them swap grew by more than 64 MB, none with drafting; they are left out of the averages.

| | ms per token, mean | p50 | p95 | waiting for the SSD | tokens per pass |
|---|---|---|---|---|---|
| Sprint 2 engine, no drafting | 61.9 | 61.5 | 88.4 | 31.9 | 1 |
| look-ahead prefetch | 44.4 | 43.2 | 55.1 | 9.9 | 1 |
| + cheaper waits | 43.4 | 41.9 | 55.5 | 9.4 | 1 |
| **+ DFlash-2, one after the other** | **35.7** | 30.3 | 62.4 | 10.4 | 3.00 |
| + DFlash-2 with a head start | 35.9 | 29.9 | 62.0 | 9.8 | 3.00 |

| comparison | change in time per token (95% interval over prompts) |
|---|---|
| drafting against no drafting, same engine | **−17.7%** (−22.4 to −12.5) |
| cheaper waits against look-ahead alone | −1.8% (−3.7 to +0.1): not certain |
| head start against one after the other | +0.4% (−1.0 to +1.7): no difference |

We had expected drafting to gain less here, because there is less waiting to save. The opposite is true: more of the experts a guessed token needs are in RAM, so an extra token in a pass costs about 19 ms instead of 43. A guess now has to be right a little less than half of the time to pay, not three times in four, so the engine checks 2.5 guesses per pass and gets 3.0 tokens out of it.

The session averages moved by up to 6 ms for the arm without drafting (40.8 to 46.7), probably from other programs. Drafting was ahead in every session.

## S4.3: are the outputs still exact?

**Yes, bit for bit.** Tokens, logits, expert choices and router weights are those of ordinary one-token decoding.

That took work. In the first probe 7 of 396 checked tokens differed. The cause was rounding: MLX multiplies several rows at once with another GPU kernel than a single row, which adds the numbers up in another order. Two places matter:

- **The quantized layers** (attention projections, shared expert, dense layers, output head). They now receive T tokens as T separate one-row problems in one call.
- **The router.** 0.2% of (token, layer) pairs round differently, 0.04% end up with another router weight. It now runs one token at a time.

Attention also runs token by token, over exactly the cache it would have seen, and rejected tokens are removed from the cache again. The expert layers and norms give the same bits either way. If a future MLX version changes this, tests on the real weights fail (`tests/test_speculative.py`).

**`pytest -m golden` passes with drafting enabled** (2026-12-28). All 20 reference prompts (up to 1,123 tokens, 128 new tokens each) ran with four drafting setups: copy, DFlash-2, DFlash-2 with a head start on the best engine, and drafting inside the waits. All 80 runs match the stored output of the fully loaded model in tokens, logits, expert choices and router weights. The other setups passed as well: 284 golden tests in total, plus 12 on real layers and 326 on the synthetic model.

What is guaranteed: the same bits as this engine without drafting, on the same machine and MLX version, with uncompressed attention caches and greedy decoding. Sampling is not implemented.

## Limits

One machine, one model, 64 new tokens per prompt, two cache sizes. Drafting with the other drafters and inside the waits was measured at 3.3 GB only. The drafter was trained for the full-precision Flint, not for this 3/4-bit version.

## Prior work

Drafting from the experts in RAM: SpecMoE ([2604.10152](https://arxiv.org/abs/2604.10152)) and CCAMoE ([2611.28550](https://arxiv.org/abs/2611.28550)). Drafting while checking: PEARL ([2408.11850](https://arxiv.org/abs/2408.11850)). Speculative decoding for offloaded experts: SP-MoE ([2510.10302](https://arxiv.org/abs/2510.10302)), MoE-SpeQ ([2511.14102](https://arxiv.org/abs/2511.14102)), SpecMoEOff ([2508.21706](https://arxiv.org/abs/2508.21706)). Checking only as many drafted tokens as are worth their cost: EVICT ([2605.00342](https://arxiv.org/abs/2605.00342)) uses the same rule, expected accepted tokens divided by the measured cost of each length, and DraftExpert ([2607.24434](https://arxiv.org/abs/2607.24434)) stops when confidence is low and many new experts would be needed. Reading experts during drafting: MoE-SpeQ and SP-MoE do it for experts they *predict*; the head start here requests those the next token is known to need. We found no paper that does exactly this, but did not read all of them in full. Using SSD waits for other GPU work, and keeping the GPU awake with dummy kernels: Bevy ([2611.04794](https://arxiv.org/abs/2611.04794)).
