# A draft model on the Neural Engine

Sprint 4 item 7, postcondition S4.6 · Apple M4 Pro, 24 GB, macOS 27.0.1, AC power, coremltools with public APIs only · code `benchmarks/ane/`

**Answer: it runs there, it is as accurate as on the GPU, and it is not worth integrating for speed.** Drafting is only a few percent of the time per token, drafting on the Neural Engine slowed Flint down, and the energy it could save is too small. **S4.6 is a no-go.**

## a. Is there a small model with Flint's tokenizer? Yes

[Flint-DFlash2](https://huggingface.co/incoai/Flint-DFlash2) (Apache-2.0, revision `39b0a7f`) was trained as a drafter for Flint, so it shares Flint's vocabulary and even its embedding and output matrices. It is a 5-layer transformer of about 400 million parameters. It reads Flint's internal state from 5 of its 49 layers and guesses the next 7 tokens in one pass (DFlash, [2602.06036](https://arxiv.org/abs/2602.06036)).

## b. Does it run on the Neural Engine? Yes, all of it

Converted to Core ML with a fixed context of 512 tokens. `MLComputePlan` assigns all 898 operations to the Neural Engine, at 16 and at 8 bits. The output matrix and the choice among candidates stay on the GPU: the matrix is Flint's own.

One trap: the first conversion returned only zeros. The model's internal state passes 65,504 in its fourth layer, more than the Neural Engine's 16-bit numbers can hold; the 16-bit format used on the GPU has a much larger range. The state is only ever read through a normalization, so dividing it by 16 changes nothing else and fixes it.

## c. Speed, memory and match rate

Match rate on 138 real drafting rounds from 4 reference prompts, compared with Flint's true continuation. "GPU" is the MLX version used by the engine.

| | first token right | first 2 | first 4 | average right, of 7 | same 7 tokens as the GPU |
|---|---|---|---|---|---|
| GPU | 75% | 55% | 29% | 2.51 | |
| Neural Engine, 16 bits | 76% | 55% | 29% | 2.50 | 86% |
| Neural Engine, 8 bits | 76% | 57% | 30% | 2.57 | 75% |

One block of 7 tokens, same Core ML model on each unit, nothing else running:

| | Neural Engine | GPU | CPU | model size |
|---|---|---|---|---|
| 16 bits, median (p95) | 12.7 ms (13.0) | 6.9 ms (8.8) | 9.3 ms (10.3) | 620 MB |
| 8 bits, median (p95) | **6.1 ms** (6.2) | 15.4 ms (16.0) | – | 311 MB |

The 8-bit model is the one to use on the Neural Engine: twice as fast, half the size, no loss in match rate. The size is that of the file. While drafting on the Neural Engine, the process itself occupies 131 MB with either model, less than the weights alone, so macOS does not charge the weights to the process: plan for the file size on top. On the GPU the 8-bit model's process takes 243 MB.

**Does the Neural Engine work next to Flint without slowing it?** That was the point of the idea: it is idle while the GPU computes and the SSD reads. Flint decoded with the look-ahead engine and a 3.3 GB cache while a second process ran one block every 70 ms. Six pairs of windows with and without drafting, in alternating order:

| drafter running on | one block, median | Flint's time per token, change |
|---|---|---|
| Neural Engine, 8 bits | 7.7 ms (6.1 alone) | **+9.9 ± 2.2 ms** (63.1 → 73.0), slower in 6 of 6 pairs |
| GPU, 8 bits | 16.5 ms (15.4 alone) | −0.6 ± 1.5 ms, no measurable change |

The Neural Engine costs Flint more time than the block itself takes. Why is not known. Two suspects, neither tested: both units share the same memory bandwidth, and Core ML's own work on the CPU competes with the threads that read experts.

**Energy.** The GPU's own counter can be read without a password (`common/energy.py`); on this macOS version the counters for the CPU and the Neural Engine cannot. Three golden prompts, 128 tokens, 4 rounds, 3.3 GB:

| | ms per token | GPU energy per token |
|---|---|---|
| best engine, no drafting | 60.5 | **0.228 J** |
| + DFlash-2 on the GPU | 57.3 | 0.277 J |
| + DFlash-2 with a head start | 56.5 | 0.277 J |
| Sprint 2 engine, no drafting | 95.8 | 0.357 J |

One block on the GPU takes 0.12 J when blocks run back to back and 0.04 J with 100 ms between them.

**Not measured: the power of the Neural Engine and the CPU.** That needs `sudo`, so the owner of the machine has to run it: `scripts/h4_power.sh`. The decision below does not wait for it.

## The gate

A prototype needs drafting to be worthwhile in general (S4.2: yes, against the Sprint 2 engine) **and** one of these, against the best configuration without drafting (60.5 ms):

| condition | best case for the Neural Engine | |
|---|---|---|
| at least 15% less time | 54.4 ms, −10%: the drafter takes no time at all and does not slow Flint down | no |
| same time, at least 25% less energy | 0.229 J per token, ±0%: the drafter's GPU energy (at most 0.12 J per pass of 2.55 tokens, so 0.048 J per token) disappears and the Neural Engine uses none | no |

Both cases are better than what was measured. The energy row counts the GPU only. The CPU would have to use far less with drafting to change the answer, although it reads the same amount from the SSD (214 against 215 MB per token).

**What would change this:** a drafter that is much more often right, so that a pass yields more tokens; or a system where the GPU is busy all the time, so that taking 6 ms of work off it matters. Here the GPU mostly waits.

## Prior work

Mirror Speculative Decoding ([2510.13161](https://arxiv.org/abs/2510.13161)) proposes drafting on the NPU and verifying on the GPU. NPUMoE ([2604.18788](https://arxiv.org/abs/2604.18788)) runs whole MoE models on the Neural Engine. [2606.22283](https://arxiv.org/abs/2606.22283), [2611.19101](https://arxiv.org/abs/2611.19101) and Orion ([2603.06728](https://arxiv.org/abs/2603.06728)) measure what it can do.
