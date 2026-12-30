# Do expert-offloading optimisations transfer between MoE models?

Researched 29 Dec 2026. Labels: **[M]** measured by the cited source, **[C]** computed here from cited figures, **[V]** vendor/author claim on their own product. Hit rates come from different prompts, precisions and cache policies, so compare them loosely. Papers were read as arXiv HTML text; figures (plots) were not read, only text and tables.

Naming: MoE-SpeQ (2511.14102) is now titled "Specter"; SP-MoE (2510.10302) is now "SpecMoE"; PreScope (2509.23638) is now "LayerScope".

## 1. Expert usage skew and temporal locality: do cache hit rates carry over?

### Takeaway
Caching transfers to every model tested, but the hit rate does not. At roughly 12-16% of experts cached, published rates are about 53-64% for Qwen3-30B and 58% for Gemma 4 26B-A4B, close to the reader's ~50-53% at 14%. Cache slots relative to top-k matters as much as the percentage cached, and models with large shared experts have shown weaker locality.

### Cited Findings
Hit rates with exact routing (cache fraction is [C] unless the source states it):

| Model (experts/layer, top-k) | Cached | Hit rate | Setup |
|---|---|---|---|
| Gemma 4 26B-A4B (128, 8) | 2000 MiB = 13.8% [C] | 58% [M] | Q4_K_M, 11 GB Android phone, flash streaming, 256-token run |
| Gemma 4 26B-A4B | 4000 MiB = 27.7% [C] | 81.7% [M] | same, but not dependable on that phone |
| Qwen3-30B-A3B (128, 8) | 2000 MiB = 11.9% [C] | 53% [M] | same phone, Q4_K_M |
| Qwen3-30B-A3B | 4000 MiB = 23.8% [C] | 76% [M] | same |
| gpt-oss-120b (128, 4) | 2000 MiB = 3.4% [C] | 27.1% [M] | same phone, MXFP4 |
| Qwen3-30B-A3B, fine-tuned backbone | 20/128 = 15.6% | LRU 56-64%, LFU 58-63% [M, simulator] | GSM8K / MATH / CommonsenseQA |
| gpt-oss (32, 4), fine-tuned backbone | 8/32 = 25% | LRU 65-67%, LFU 65-69% [M, simulator] | same tasks |
| Qwen3.6-35B-A3B (256, 8) | 64/256 = 25% | 83% teacher-forced; 73-74% in generation [C] | FP8, RTX 4090, LRU: 53.5 copies/token; 85.0 (GSM8K) and 82.6 (HumanEval), out of 320 |
| Qwen3.6-35B-A3B | 128/256 = 50% | ~91% in generation [C] | 28.7-30.0 copies/token |
| OLMoE-1B-7B (64, 8) | 25% / 50% | 52% / 76% teacher-forced [C] | bf16, RTX 4090, LRU: 61.4 / 30.5 copies out of 128 |
| Moonlight-16B-A3B (64, 6) | 37.5% | 76% [C] | bf16, RTX 4090, LRU: 36.7 copies out of 156 |

- Sources for the table: phone rows — [BigMoeOnEdge benchmarks](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/benchmarks.md) and its [gpt-oss page](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/benchmarks-gpt-oss.md); fine-tuned rows — [2609.04895](https://arxiv.org/html/2609.04895), Table 1 and main settings; Qwen3.6, OLMoE and Moonlight rows — [2610.34721](https://arxiv.org/html/2610.34721), Tables 2, 7, 8, 10.
- A 20-model study is titled "Not All Models Suit Expert Offloading". It reports an oracle-style hit rate (SCH: evict what is least used in the next m tokens) with cache = 2x top-k. At m=16, 95% intervals include: Qwen3 76.5-77.5%, Mixtral-8x7B 73.9-74.4%, OLMoE 73.4-74.7%, DeepSeek-V2-Lite 57.7-58.5%, Qwen2-MoE 54.8-55.1%, Qwen1.5-MoE 45.8-46.5% [M]. These are not LRU/LFU rates — [2505.16056](https://arxiv.org/html/2505.16056)
- Same study: a cache of about 2x the active experts is the best balance for most models, and shared experts, load balancing and expert combination space are the design factors linked to consistency. SFT, DPO and instruct versions of OLMoE and JetMoE changed the score by under one point — [2505.16056](https://arxiv.org/html/2505.16056)
- Policy ranking is not universal. TurboFieldfare moved Gemma 4 from LRU to LFU: I/O fell from 72.6 to 64.8 ms/token (16 slots/layer = 12.5%) [M]. Belady stayed 8.4-10.8 points above LFU. Going from 16 to 24 slots added 12.6-14.9 points; 32 slots added 20.9-23.7 points — [TurboFieldfare cache experiments](https://raw.githubusercontent.com/drumih/turbo-fieldfare/main/docs/experiments/summaries/03-expert-cache-prediction-and-layout.md)
- In the same project, a per-layer slot allocation and an on-disk expert order, both fitted to traces, lost on held-out text and were rejected — [same](https://raw.githubusercontent.com/drumih/turbo-fieldfare/main/docs/experiments/summaries/03-expert-cache-prediction-and-layout.md)
- FlashMoE's learned eviction network (~113 KB per layer, about 2 hours to prepare for OLMoE) gave ~22% more speed than LRU on OLMoE but only 7% on Qwen3-30B-A3B [M] — [2601.17063](https://arxiv.org/html/2601.17063)
- Workload matters within one model: OLMoE at 50% residency needs 26.4 copies/token on GSM8K, 27.2 on IFEval and 13.5 on HumanEval [M] — [2610.34721](https://arxiv.org/html/2610.34721)

### Inferences
- The reader's cache should work on Gemma 4 and Qwen 35B-class models without retraining. Slots per layer, policy choice and any learned or frequency-prior data must be re-measured per model.
- At equal cache percentage, a larger experts-to-top-k ratio gives more slots per active expert: 14% is 4.5x top-k for Qwen 35B and gpt-oss-120b, 3.0x for Nemotron 3 Nano, 2.2x for Gemma 4 and GLM-4.7-Flash, 1.1x for gpt-oss-20b [C]. gpt-oss-20b therefore needs a larger percentage.
- Expert count alone does not predict locality: Qwen3 and Gemma 4 share 128/top-8 and land close, while DeepSeek-V2-Lite and OLMoE share 64 experts and differ by about 16 points in SCH.

### Gaps
- No published hit rates found for Nemotron 3 Nano, GLM Flash or Qwen4-35B-A3B.
- The phone results are one long-form prompt per model from one project.

## 2. Predicting the next layer's experts from earlier hidden states

### Takeaway
Applying the next router early needs no training and works on several models, but accuracy varies by model and by layer, with first and last layers weakest. Published numbers mix top-1, top-k and wider-guess metrics, so none is directly comparable with "91% in 8 guesses" for a top-6 model.

### Cited Findings
| Model | Method | Result | Source |
|---|---|---|---|
| Qwen3-30B-A3B | next router, no training | ~90% average recall@k after the first two layers [M] | [2603.19289](https://arxiv.org/html/2603.19289) |
| Qwen3-30B-A3B | trained estimator, 17M params, 4M tokens | ~90% average; up to ~25% better in early layers [M] | same |
| gpt-oss-20b | trained estimator, 4M params, 5M tokens | 88% [M] | same |
| gpt-oss-120b | trained estimator, 45M params, 5M tokens | 83% [M] | same |
| Mixtral-8x7B | next gate, no training | 96% for **top-1** only; ~90% two or three layers ahead [M] | [HOBBIT](https://ar5iv.labs.arxiv.org/html/2411.01433) |
| Mixtral-8x7B | one layer ahead | 84.11% average [M] | [DAOP](https://arxiv.org/html/2501.10375) |
| Fate's evaluation | next gate, no training | 78.79% in decode; 97.15% when prefetching a wider confidence-based set [M] | [Fate](https://arxiv.org/html/2502.12224) |
| Qwen and DeepSeek families | history + cross-layer tables, small profiling run | 85% average [M] | [ST-MoE](https://arxiv.org/html/2606.15453) |
| Four-model evaluation | trained, per layer group | never below 80%; loses 4.3-4.7% on other datasets [M] | [LayerScope](https://arxiv.org/html/2509.23638) |
| Qwen1.5-MoE | INT4 copy of the model as predictor | 90.8% top-4 match [M] | [Specter](https://arxiv.org/html/2511.14102) |
| Phi / DeepSeek-V2-Lite / Qwen1.5 | same | 96.5 / 96.3 / 90.8% mean [M] | same |

- For gpt-oss, hidden states drift more between layers. Adding a per-expert "default vector" correction clearly improved prediction; on Qwen3 it made negligible difference — [2603.19289](https://arxiv.org/html/2603.19289)
- Running the predicted experts instead of the router's choice is not safe across models: Qwen3-30B fell from 0.950 to 0.576 on GSM8K, while gpt-oss mostly held — [2603.19289](https://arxiv.org/html/2603.19289)
- Accuracy collapses with longer lookahead: fitted long-range limits for the reused gate are 26.4% (DeepSeek), 33.3% (Qwen1.5) and 29.6% (Qwen2), against 60-65% for a trained predictor — [ExpertFlow](https://arxiv.org/html/2510.26730)
- **Gemma 4, SSD, Apple Silicon:** router-based prefetch sped decode by 11.2-14.3% on an 8 GB M2 but slowed it by 3.4-12.5% on a 24 GB M5 Pro; outputs matched. It is off by default [M] — [TurboFieldfare benchmarks](https://raw.githubusercontent.com/drumih/turbo-fieldfare/main/docs/BENCHMARKS.md)
- Copying one layer's expert IDs to the next predicts only 7% on Gemma 4 — [TurboFieldfare](https://raw.githubusercontent.com/drumih/turbo-fieldfare/main/docs/experiments/summaries/03-expert-cache-prediction-and-layout.md)
- With exact routing kept, prefetch cut latency from 43.6 to 34.6 ms/token on Moonlight but only 30.0 to 27.8 ms on Qwen3.6-35B, where copies are cheap relative to compute [M, RTX 4090] — [2610.34721](https://arxiv.org/html/2610.34721)
- SPICE uses a trained draft model aligned to the target and replaces some misses with approximations, costing 3.0-3.5 points on GSM8K; it is not output-preserving — [SPICE](https://arxiv.org/html/2608.21240)

### Inferences
- The method transfers as code; the guess count, lookahead and per-layer on/off switches need calibration per model. A trained predictor must be retrained per model.
- High recall does not guarantee a speed-up. The M2/M5 Pro split shows the benefit also depends on the SSD, cache size and compute speed.

### Gaps
- No recall figure found for Gemma 4, Qwen 35B-A3B, GLM Flash or Nemotron 3 Nano. For Nemotron, the Mamba layers between MoE layers make transfer an open question.

## 3. Draft models available per candidate

### Takeaway
Every candidate has at least one drafter, but quality and MLX support differ. Qwen 35B and Gemma 4 are best served; Nemotron 3 Nano is weakest (one undocumented community EAGLE-3), though its successor Nemotron 3.5 Lightning has MTP, DFlash and DSpark options.

### Cited Findings
| Target | Drafter (weights size, licence) | Reported acceptance (tokens per verification) |
|---|---|---|
| Qwen3.6-35B-A3B | [z-lab DFlash](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash), 772 MB, Apache-2.0 | block 16: 5.12 (MT-Bench) to 7.63 (MATH500); block 8: 4.33 to 5.74 [V, B200] |
| Qwen3.6-35B-A3B | built-in MTP head ([config](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json)) | 3 steps: 3.14-3.56; 7 steps: 4.37-5.52 (from the DFlash card) |
| Qwen4-35B-A3B | [DFlash 2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2), 790 MB, Apache-2.0; also [built-in MTP](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json) | none found on the card |
| Gemma 4 26B-A4B | [z-lab DFlash](https://huggingface.co/z-lab/gemma-4-26B-A4B-it-DFlash), 859 MB, Apache-2.0 | block 16: 4.33 (MT-Bench) to 8.61 (MATH500) [V, B300] |
| Gemma 4 26B-A4B | [Google MTP assistant](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant), 839 MB bf16, Apache-2.0; [MLX conversions exist](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-assistant-bf16) | none published by Google that I found |
| gpt-oss-20b | [z-lab DFlash](https://huggingface.co/z-lab/gpt-oss-20b-DFlash), 1.57 GB, MIT | block 8: 4.2-5.1 [V, H200] |
| gpt-oss-20b | [Red Hat EAGLE-3](https://huggingface.co/RedHatAI/gpt-oss-20b-speculator.eagle3), 1.71 GB, Apache-2.0 | k=5: 1.93-2.75 [V, A100] |
| gpt-oss-120b | [z-lab DFlash](https://huggingface.co/z-lab/gpt-oss-120b-DFlash), 1.57 GB; [NVIDIA EAGLE-3](https://huggingface.co/nvidia/gpt-oss-120b-Eagle3-v3), 1.57 GB, "other" licence | not checked |
| GLM-4.7-Flash | [EAGLE-3](https://huggingface.co/thoughtworks/GLM-4.7-Flash-Eagle3), 291 MB, Apache-2.0 | 2.88-3.77; 1.66x mean speed-up [V, H200] |
| GLM-4.7-Flash | [community DFlash](https://huggingface.co/Dariusfar/GLM-4.7-Flash-DFlash), 2.2 GB, "other"; [config](https://huggingface.co/zai-org/GLM-4.7-Flash/raw/main/config.json) also lists one MTP layer | ~1.3x throughput; best with draft 8, verify only 3 [V, 4x A100] |
| Nemotron 3 Nano 30B-A3B | [community EAGLE-3](https://huggingface.co/yschoi31/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16-Eagle3), 645 MB, no model card; no MTP entry in the [config](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/raw/main/config.json) | none |
| Nemotron 3.5 Lightning 30B-A3B (successor) | [DSpark](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark), 1.35 GB, OpenMDW-1.1; [report](https://arxiv.org/html/2610.38095) also lists DFlash and MTP | not extracted |

- The official DFlash MLX backend lists Qwen3, 3.5, 3.6, Gemma 4 (DFlash) and Qwen3.8-27B (DFlash 2). It does **not** list gpt-oss, GLM or Nemotron. DFlash 2 checkpoints also cover GLM-5.3-Flash and Flint — [DFlash README](https://github.com/z-lab/dflash)
- Each drafter is tied to one target: it reads that target's hidden states and was trained on that target's outputs (800K regenerated samples for gpt-oss-20b) — [gpt-oss-20b-DFlash](https://huggingface.co/z-lab/gpt-oss-20b-DFlash)
- Small siblings: Qwen3.5-0.8B and Nemotron-3-Nano-4B have the same vocabulary size as their 35B/30B relatives ([Qwen](https://huggingface.co/Qwen/Qwen3.5-0.8B/raw/main/config.json), [Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/raw/main/config.json)). Same size does not prove the same tokenizer.
- Drafter-free option: llama.cpp ships several n-gram modes that look up repeats in the history. Its docs note that MoEs "require long drafts" — [llama.cpp speculative docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
- On Mixtral, fixed-length n-gram drafting caused up to 1.5x slowdown; on/off control capped the loss at about 5% [M] — [Cascade, 2506.20675](https://arxiv.org/html/2506.20675)

### Inferences
- A model-agnostic engine should treat the drafter as a plug-in with n-gram lookup as the universal fallback, always behind a stop/disable rule.
- DFlash is the least-change path for Qwen3.6 and Gemma 4. gpt-oss has checkpoints but would need an MLX port.

### Gaps
- Acceptance with 3-4-bit targets was not found; the figures above are mostly for full-precision targets.

## 4. Does speculative decoding help offloaded MoE models?

### Takeaway
It can, but only with cheap drafting, long accepted runs and a limit on extra experts. With exact verification it usually moves **more** expert bytes per token, so the reader's cost-based stopping rule addresses the right problem and must be recalibrated per model.

### Cited Findings
- Share of distinct experts when verifying 8 consecutive tokens (1.0 = no sharing): OLMoE 0.50, Qwen3-30B 0.43, gpt-oss-20b 0.36, DeepSeek-V2-Lite 0.62 [M] — [2610.34440](https://arxiv.org/html/2610.34440)
- That equals 4.0, 3.4, 2.9 and 5.0 times one token's experts [C]. With no cache, that many tokens must be accepted just to break even on bytes.
- Consecutive-token reuse is 0.363 (OLMoE), 0.480 (Qwen3), 0.492 (gpt-oss) [M] — [2610.34440](https://arxiv.org/html/2610.34440)
- **Qwen3.6-35B-A3B + DFlash, RTX 4090, FP8, offloaded** [M] — [2610.34721](https://arxiv.org/html/2610.34721), Table 10:

| Configuration | GSM8K ms/token | GSM8K expert copies/token | HumanEval ms/token | HumanEval copies/token |
|---|---|---|---|---|
| Plain, exact routing, 50% cached | 27.9 | 28.7 | 28.0 | 30.0 |
| DFlash, exact verification | 23.0 | 105.2 | 15.8 | 76.0 |
| DFlash, restricted expert set (changes outputs) | 11.2 | 27.1 | 8.4 | 26.6 |

- So exact verification moved 3.7x / 2.5x more experts per token than plain decoding [C] and was still 1.2x / 1.8x faster [C], because copies over PCIe were cheap there.
- On OLMoE with a 1B autoregressive drafter the same authors found speculation slower than their best non-speculative setup: drafting alone took more than half a target step per token — [2610.34721](https://arxiv.org/html/2610.34721)
- Google warns that at batch size 1 the Gemma 4 26B-A4B drafter "may not yield speedups on hardware platforms without good parallelism", because drafted tokens can need extra experts — [Gemma MTP docs](https://ai.google.dev/gemma/docs/mtp/overview)
- Cost-aware truncation is established prior art: EVICT verified 74.7% fewer tokens and activated 32.5% fewer experts than EAGLE-3, for 1.21x more speed, losslessly and without training (Qwen3-30B-A3B plus two other MoEs) [M] — [2605.00342](https://arxiv.org/html/2605.00342). DraftExpert also truncates by confidence and expert expansion, cutting DeepSeek-V2-Lite verification cost from 3.10x to 1.70x of one decode step with Flash staging [M] — [2607.24434](https://arxiv.org/html/2607.24434)
- Limiting experts in verification gains 27% (Mixtral), 16% (Qwen3-30B) and 6% (OLMoE) over EAGLE, but is lossy — [MoE-Spec, 2602.16052](https://arxiv.org/html/2602.16052)
- SpecMoEOff claims 2.5x average over other offloading systems — [2508.21706](https://arxiv.org/html/2508.21706)

### Inferences
- An SSD is slower than PCIe, so 2.5-3.7x more experts per token would more likely erase the gain; early stopping matters more for the reader than in the RTX 4090 result.
- To recalibrate per model: accept probability versus drafter confidence, extra misses per added token, and time per miss (bytes per expert / measured SSD speed). The rule itself can stay the same.
- Gemma 4's experts are 1.9x and gpt-oss's 7.5x the size of a Qwen 35B expert at 4-bit [C], so the best draft length should be shorter unless overlap compensates.

### Gaps
- No measurement found of expert union size for Gemma 4, GLM Flash or Nemotron. No published SSD-offloaded DFlash result on Apple Silicon was found.

## 5. Rolling back rejected drafts with recurrent layers

### Takeaway
Attention caches are trimmed; recurrent state cannot be. Systems either snapshot the state at each draft position or keep the inputs and replay. This affects the Qwen3.5/3.6/4 35B models and Nemotron, not Gemma 4, gpt-oss or GLM-4.7-Flash.

### Cited Findings
- Qwen4-35B-A3B has linear attention in three of every four layers ([config](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json)); Qwen3.6-35B has 30 Gated DeltaNet and 10 attention layers ([2610.34721](https://arxiv.org/html/2610.34721)).
- vLLM and SGLang default: one full state snapshot per draft position. For the 35B model at 3 draft tokens that is 120 MiB per sequence — [TreeWY, 2608.20961](https://arxiv.org/pdf/2608.20961)
- ReplaySSM stores inputs and moves a pointer on acceptance; outputs match "up to floating-point differences", so not bit-exact. NVIDIA reports 1.85-2.10x speculative throughput on 120B-class models at batch 512 [V] — [NVIDIA blog](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/)
- llama.cpp restores a full checkpoint every round. An open PR reports ~600 ms of each ~825 ms round lost to host copies on Strix Halo; keeping them on the device raised speed from 6.2 to 41.5 tok/s (no draft: 32.4) [M by PR author] — [PR 28118](https://github.com/ggml-org/llama.cpp/pull/28118)
- mlx-lm rejects speculation on Qwen3.6-35B because `ArraysCache` is "not trimmable" ([issue 1446](https://github.com/ml-explore/mlx-lm/issues/1446)). Open PRs add a snapshot slot ([990](https://github.com/ml-explore/mlx-lm/pull/990)) and a cache that keeps per-token states ([1821](https://github.com/ml-explore/mlx-lm/pull/1821)).

### Inferences
- 120 MiB for 4 states means about 30 MiB per state, so 15 draft tokens would need about 480 MiB [C]. On a 24 GB machine, one snapshot plus re-running the accepted tokens uses less memory but costs extra compute and possibly extra expert reads.
- For bit-exactness, restoring a snapshot is safest; re-running tokens at a different batch shape may change low-order bits.

### Gaps
- Per-state size for Nemotron 3 Nano was not found.

## 6. Bit-exactness

### Takeaway
Exact output is a property of the kernels and shapes, not of the caching idea. Caching and prefetching preserve outputs if routing is unchanged; speculation is at risk because it verifies several tokens per pass. This must be re-tested for every model and quantisation.

### Cited Findings
- Root cause in general: kernels are not batch-invariant. Qwen3-235B at temperature 0 gave 80 different completions in 1,000 runs, and one with batch-invariant kernels; the fix cost about 1.6-2.1x time on Qwen3-8B [M] — [Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- mlx-lm speculative output differs from plain greedy output on dense models: Gemma 4 31B 8-bit ([issue 1423](https://github.com/ml-explore/mlx-lm/issues/1423)) and Qwen3-32B 6-bit, where 1-3 draft tokens matched and 4 diverged at token 91 ([issue 1470](https://github.com/ml-explore/mlx-lm/issues/1470)). Both open; the cause is not established.
- MLX-LM switches expert kernels at a pass size of 4 x experts / top-k tokens; llama.cpp Metal switches at 32 rows — [2610.34440](https://arxiv.org/html/2610.34440)
- MoE routing amplifies rounding: two implementations of exact routing on OLMoE chose different expert sets for 4.75% of token-layer pairs [M] — [2610.34721](https://arxiv.org/html/2610.34721)
- Prefetch and cache changes with exact routing gave identical outputs on Moonlight and Qwen3.6 — [2610.34721](https://arxiv.org/html/2610.34721)

### Inferences
- The MLX expert-kernel threshold is 128 tokens for Qwen 35B and gpt-oss-120b, 64 for Gemma 4 and GLM-4.7-Flash, 32 for gpt-oss-20b and about 85 for Nemotron 3 Nano [C]. Verification blocks stay below all of these, but prompt chunks may not. Other operations have their own thresholds.

### Gaps
- No per-model survey of bit-exact speculative decoding in MLX was found.

## 7. I/O arithmetic (all computed)

### Takeaway
At 4-bit with no cache, the Qwen 35B class reads the least per token (566 MB) and gpt-oss-120b the most (1,906 MB). A 50% hit rate halves each. The same RAM budget also buys very different cache fractions.

### Cited Findings
Formulas:
- Expert bytes `s = total routed-expert bytes / (MoE layers x experts per layer)`
- MB per token `= MoE layers x top-k x s x (1 - hit rate)`; I/O time `= MB per token / SSD bandwidth`
- With speculation: `MB per token = MoE layers x (mean missing distinct experts per layer) x s / accepted tokens per verification`

Expert bytes come from the safetensors headers of the linked checkpoints (metadata only; no weights downloaded).

| Model (checkpoint) | MoE layers x experts, top-k | MB/expert | Experts read/token | MB/token at 0% | MB/token at 50% | Share of experts a 3 GB cache holds |
|---|---|---|---|---|---|---|
| [Qwen3.6-35B-A3B 4-bit](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit) and [Qwen4-35B-A3B 4-bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) | 40 x 256, 8 | 1.77 | 320 | 566 | 283 | 16.6% |
| [Nemotron 3 Nano 4-bit](https://huggingface.co/mlx-community/NVIDIA-Nemotron-3-Nano-30B-A3B-4bit) | 23 x 128, 6 | 5.61 | 138 | 775 | 387 | 18.2% |
| [Gemma 4 26B-A4B 4-bit](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) | 30 x 128, 8 | 3.35 | 240 | 803 | 401 | 23.4% |
| [GLM-4.7-Flash 4-bit](https://huggingface.co/mlx-community/GLM-4.7-Flash-4bit) | 46 x 64, 4 | 5.31 | 184 | 977 | 488 | 19.2% |
| [gpt-oss-20b MXFP4](https://huggingface.co/openai/gpt-oss-20b) | 24 x 32, 4 | 13.24 | 96 | 1,271 | 635 | 29.5% |
| [gpt-oss-120b MXFP4](https://huggingface.co/openai/gpt-oss-120b) | 36 x 128, 4 | 13.24 | 144 | 1,906 | 953 | 4.9% |

- Cross-check: BigMoeOnEdge measured 1,817 MiB/token (1,905 MB) for gpt-oss-120b with no cache, matching the computed 1,906 MB. It measured 904 MiB (948 MB) for Gemma 4, higher than here because Q4_K_M is larger than MLX 4-bit — [gpt-oss](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/benchmarks-gpt-oss.md), [Gemma](https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/benchmarks.md)
- **Qwen4-35B-A3B is not a drop-in for Qwen3.6-35B.** Its MLX 4-bit files total 32.2 GB against 20.4 GB, with the same 18.1 GB of experts. About 11.5 GB of the difference is a new n-gram embedding table — [checkpoint headers](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit), [config](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json)

### Inferences
- Qwen 35B reads the fewest bytes but makes the most reads per token (320), so small-read SSD performance matters more there; gpt-oss makes few, large reads.
- Qwen4's n-gram table would not fit in 24 GB beside a useful cache, so it would also have to be streamed or memory-mapped. It is a lookup table, so only a few rows should be needed per token (not verified in code).

### Gaps
- The 50% column is an assumption, not a prediction; section 1 shows hit rates differ by model.

## 8. Summary: what transfers, and what must be redone

### Takeaway
The mechanisms transfer; the tuned numbers and the drafter do not.

### Cited Findings
- Evidence for each row is cited in the sections named.

| Optimisation | Transfers? | Redo per model | Strongest evidence |
|---|---|---|---|
| RAM expert cache | Yes, hit rate varies | slots per layer, policy, any learned priors | section 1 |
| Next-router prediction | Yes, no training needed | guess count, weak layers, whether to enable at all | section 2 |
| Block-diffusion drafter | Only with a checkpoint trained for that target | the drafter itself; MLX port for gpt-oss, GLM, Nemotron | section 3 |
| Cost-based stopping rule | Yes in form | confidence calibration, miss cost, expert overlap | section 4 |
| Rollback | Trivial for attention-only models | snapshot code for each recurrent layer type | section 5 |
| Bit-exact output | Not automatic | full golden-output tests per model and quantisation | section 6 |

### Inferences
- By ease of transfer, Gemma 4 26B-A4B looks simplest (no recurrent layers, MLX-supported DFlash, measured SSD caching), followed by Qwen3.6-35B-A3B (best drafter data, needs recurrent rollback). gpt-oss-120b looks hardest on 24 GB because a 3 GB cache holds only 4.9% of its experts.

### Gaps
- This ranking is a judgement from published evidence; nothing was run locally.
