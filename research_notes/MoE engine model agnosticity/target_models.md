# Target MoE models: architectures an expert-streaming engine must handle

Checked 2026-12-29. **How values were obtained.** Architecture values come from each repo's `config.json`. Byte values marked *(computed)* were summed from the safetensors **headers** of the MLX repos (range requests, no weights downloaded). GB = 10^9 bytes. "Router/experts see..." comes from reading model source code, not from running models.

## 1. Do the named models exist under those names?

### Takeaway
Yes, both. `Qwen/Qwen4-35B-A3B` is real (HF repo created 2026-12-03) and is much newer in design than its name suggests: hyper-connections, sparse attention, and an extra ~20.5B-parameter n-gram table. `google/gemma-4-26B-A4B-it` is real (Gemma 4, spring 2026).

### Cited Findings
- `Qwen/Qwen4-35B-A3B` and its `-FP8` version are the only open Qwen4 weights listed under the Qwen organisation; before it came `Qwen3.8-Flash-Next` (Aug 2026) and `Qwen3.6-35B-A3B` (Apr 2026) — [HF Qwen model list API](https://huggingface.co/api/models?author=Qwen&sort=createdAt&direction=-1&limit=45)
- Qwen4-35B-A3B has "~35B main parameters and ~3.8B active" plus "~20.5B Per-Layer N-gram Embedding (PLE) parameters", ~56B total. The attention layers are Gated DeltaNet (3 of 4) and Qwen Sparse Attention (1 of 4) — [HF blog](https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md)
- Its MLX support is not merged: mlx-lm PR "Add Qwen4 MoE" is an open draft — [mlx-lm #2140](https://github.com/ml-explore/mlx-lm/pull/2140). mlx-vlm has `qwen4_moe` folders — [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) (the old Blaizzy/mlx-vlm URL now resolves there)
- Gemma 4 26B-A4B: `enable_moe_block: true`, 128 experts, top-8 — [config](https://huggingface.co/google/gemma-4-26B-A4B-it/raw/main/config.json). A separate small drafter exists: [gemma-4-26B-A4B-it-assistant](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant)
- Other new small/mid MoEs found: [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Nov 2026, 26.4B/3.4B active), [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ("Mistral 5 Nano", Dec 2026), [Nemotron 3.5 Lightning 30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) (Aug 2026), [Nemotron 3.5 Bolt 74B-A9B-24GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) (Oct 2026), [LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B)

### Gaps
- Muse Glimmer 1.5 30B is popular but described as dense, so it is out of scope ([review](https://akitaonrails.com/en/2026/12/19/muse-glimmer-1-5-the-new-king-of-local-open-weight-models/)).
- The candidate list comes from org listings and search, not an exhaustive survey.

## 2. Architecture table

### Takeaway
The core "router -> top-k -> identical experts -> weighted sum" holds for every candidate examined. What varies is everything around it: router maths, router input, extra dense paths, expert MLP form, and especially the attention/state type.

### Cited Findings

| Model (config link) | Layers (MoE) | Experts / top-k | Always-on dense part in MoE layer | Sequence mixer | Expert MLP | Other |
|---|---|---|---|---|---|---|
| [Flint (baseline)](https://huggingface.co/mlx-community/flint-mixed-3-4bit/raw/main/config.json) | 49 (47) | 256 / 6 | shared expert 1024 | 35 sliding (513) + 14 full | SwiGLU 2048x512 | untied |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json) | 40 (40) | 256 / 8 | shared expert 512, sigmoid-gated | 30 Gated DeltaNet + 10 sparse (QSA) | SwiGLU 2048x512 | 4 residual streams, PLE n-gram table in one layer, vision, 1 MTP layer, untied |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json) | 40 (40) | 256 / 8 | same as above | 30 Gated DeltaNet + 10 full | SwiGLU 2048x512 | vision, 1 MTP layer, untied |
| [Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next/raw/main/config.json) (Qwen3-Next family) | 48 (48) | 512 / 10 | shared expert 512, gated | 3:1 Gated DeltaNet : full | SwiGLU 2048x512 | text only, untied |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/config.json) | 48 (48) | 512 / 10 | shared expert 640, gated | 36 Gated DeltaNet + 12 sparse | SwiGLU 2560x640 | 4 streams, PLE, vision, MTP |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/raw/main/config.json) | 48 (48) | 128 / 8 | none | full | SwiGLU 2048x768 | simplest case, untied |
| [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it/raw/main/config.json) | 30 (30) | 128 / 8 | full dense MLP 2112 in parallel | 25 sliding (1024) + 5 full | GeGLU 2816x704 | vision, **tied** embeddings |
| [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b/raw/main/config.json) | 24 (24) | 32 / 4 | none | 12 sliding (128) + 12 full | SwiGLU (OpenAI variant) 2880x2880 **with biases** | native MXFP4, untied |
| [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json) | 36 (36) | 128 / 4 | none | 18 sliding + 18 full | same | same |
| [GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash/raw/main/config.json) | 47 (46) | 64 / 4 | shared expert | MLA (latent KV) | SwiGLU 2048x1536 | 1 MTP layer, untied |
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/config.json) | 45 (42) | 288 / 8 | shared expert | 34 linear (KDA) + 11 DeepSeek sparse | SwiGLU 4096x2048, clamp 10 | 4 hyper-connection streams, vision, MTP |
| [Nemotron 3 Nano](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/raw/main/config.json) / [3.5 Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/raw/main/config.json) | 52 blocks (23 MoE, 23 Mamba, 6 attention) | 128 / 6 | shared expert 3712 | Mamba-2 + full | **ReLU^2, 2 matrices** 2688x1856 | 3.5 adds 1 MTP layer; untied |
| [Nemotron 3.5 Bolt 74B-A9B-24GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB/raw/main/config.json) | 88 blocks (40 MoE, 40 Mamba, 8 attention) | **240-496 per layer** / 9 | shared 5376 | Mamba-2 + full | ReLU^2, latent 1024, **width 1536-2560 per layer** | vision; 2-bit experts |
| [Mistral 5 Nano (NemoChonk)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/raw/main/params.json) | 40 mixers (28 MoE, 4 dense, 8 no FFN) | 512 / 10 | shared 4096 | 32 linear + 8 sparse | clamped ReLU^2, latent 768x4096 | 3 residual streams, vision, MTP (MoE) |
| [Inkling-2-Mini](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp/raw/main/config.json) | 24 stored, **48 executed** (all MoE) | 128 / 8 | none | 20 sliding (1024) + 4 full, plus short convolutions | soft-capped GLU 2304x1152 | layers 6-17 run 3 times; attention residuals; vision |
| [LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/raw/main/config.json) | 40 (38) | 64 / 4 | none | 30 short-conv + 10 full | SwiGLU 2048x1536 | **tied** |

Contrast (server class): [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/main/config.json) 40 layers, 384/6, `sqrtsoftplus` scoring, compressed sparse attention, 4 streams, two "engram" n-gram tables of ~384M rows; [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/main/config.json) 93 layers, 896 experts, latent MoE 3584; [MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/main/config.json) 60 layers (57 MoE), 128/4, block-sparse attention; [Ling-3.1-flash](https://huggingface.co/inclusionAI/Ling-3.1-flash-1019/raw/main/config.json) 72 layers, 512/8, **router groups: 8 groups, pick 4**; [Mistral Small 4](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/raw/main/config.json) 36 layers, 128/4, MLA.

**Router details**

| Model | Score -> weights | Selection bias | Router input vs expert input |
|---|---|---|---|
| Flint | sigmoid, divide by top-k sum | none | same tensor ([source](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/flint/layers.py)) |
| Qwen3 / 3.6 / Next / 4 | softmax, renormalised over top-k | none | same tensor ([qwen3_next](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_next/layers.py), [qwen4_moe](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)) |
| Gemma 4 | softmax over the top-k logits, times a learned per-expert scale | none | **different**: the router takes the un-normalised post-attention state and applies its own RMS norm + scale; experts take `pre_feedforward_layernorm_2(h)`; the dense MLP takes a third norm ([source](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/gemma4_text/layers.py)) |
| gpt-oss | softmax over top-k logits | linear bias inside router | same tensor ([source](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/gpt_oss/layers.py)) |
| GLM-4.7-Flash, Nemotron | sigmoid, normalise, times scaling factor; group code path exists | `e_score_correction_bias`: used to **select**, not to weight | same tensor; with latent MoE the experts get a projection of it ([deepseek_v3 helper](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/deepseek_v3/layers.py), [nemotron_h](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/nemotron_h/layers.py)) |
| LFM2.5 | sigmoid, normalise, scale | same idea | same tensor ([source](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/lfm2_moe/layers.py)) |
| Inkling-2-Mini | configurable score, normalise, scale (8.0) | same idea | same tensor, but gated by a message from the previous loop pass ([source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py)) |
| Mistral 5 Nano | sigmoid, normalise, scale 3.16 | yes | **different and earlier**: "The routed branch reads the block input (before the mixer); the shared branch reads the post-mixer streams" ([SGLang source](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/nemotron_shortcut.py)) |

### Inferences
- In Mistral 5 Nano the expert choice is known **before** that layer's attention runs, so SSD reads can overlap the mixer with no prediction. This is the most streaming-friendly design found.
- In Gemma 4 the parallel dense MLP does not depend on the experts, so it can hide some read time, as the shared expert can elsewhere.

### Gaps
- The Mistral 5 behaviour is from SGLang's shared "shortcut" code, which its Mistral file imports; I found no transformers or mlx-lm/mlx-vlm main-branch version to cross-check.
- The router score function for Nemotron 3.5 Bolt and GLM-5.3-Flash was read from config (`sigmoid`), not source.

## 3. Tensor layout, quantisation and bytes

### Takeaway
MLX conversions almost always store experts as stacked tensors with the expert index on axis 0, so a generic byte-range reader works. But names, number of pieces (2-9+), bit widths and quantisation modes differ, sometimes between layers of one model. **Qwen3.6, Qwen4, Qwen3-Next/Coder-Next experts have exactly Flint's shape (2048x512 SwiGLU)**; at 3 bit, a Qwen4 expert is byte-for-byte the same size as a Flint expert (1,376,256 B).

### Cited Findings
Formula for affine quantisation, group size 64: `bytes = params*bits/8 + (params/64)*4` (bf16 scale + bf16 bias per group).
- Qwen3.6/Qwen4, 4 bit: params = 3x2048x512 = 3,145,728 -> 1,572,864 + 196,608 = **1,769,472 B**. At 3 bit: 1,179,648 + 196,608 = **1,376,256 B** = Flint.
- Gemma 4: 3x2816x704 = 5,947,392 -> 2,973,696 + 371,712 = **3,345,408 B**
- Nemotron Nano: 2x2688x1856 = 9,977,856 -> 4,988,928 + 623,616 = **5,612,544 B**
- gpt-oss MXFP4 (group 32, 1-byte scale, no quant bias): 3x(4,147,200 + 259,200 + 5,760 layer bias) = **13,236,480 B**
- Mistral 5 Nano MXFP4: 2x768x4096 = 6,291,456 -> 3,145,728 + 196,608 = **3,342,336 B**

All rows *(computed)* from headers of the linked repo. "Rest in RAM" = everything except routed experts, vision, n-gram tables and MTP. "Cold read/token" = MoE layer executions x top-k x bytes per expert, i.e. the worst case with no cache.

| MLX repo | Total GB | Routed experts GB | Rest in RAM GB | Vision GB | n-gram table GB | Bytes/expert (MB) | Cold read/token GB |
|---|---|---|---|---|---|---|---|
| [flint-mixed-3-4bit](https://huggingface.co/mlx-community/flint-mixed-3-4bit) | 17.84 | 16.56 | 1.28 | - | - | 1.376 | 0.39 |
| [Qwen4-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) | 32.15 | 18.12 | 1.62 | 0.89 | **11.52** | 1.769 | 0.57 |
| [Qwen4-35B-A3B-3bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-3bit) | 25.22 | 14.09 | 1.27 | 0.89 | 8.96 | 1.376 | 0.44 |
| [Qwen3.6-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit) | 20.40 | 18.12 | 1.39 | 0.89 | - | 1.769 | 0.57 |
| [gemma-4-26b-a4b-it-4bit](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) | 15.34 | 12.85 | 1.35 | 1.14 | - | 3.345 | 0.80 |
| [gpt-oss-20b-MXFP4-Q8](https://huggingface.co/mlx-community/gpt-oss-20b-MXFP4-Q8) | 12.08 | 10.17 | 1.91 | - | - | 13.24 | 1.27 |
| [gpt-oss-120b-MXFP4-Q8](https://huggingface.co/mlx-community/gpt-oss-120b-MXFP4-Q8) | 63.39 | 60.99 | 2.39 | - | - | 13.24 | 1.91 |
| [GLM-4.7-Flash-4bit](https://huggingface.co/mlx-community/GLM-4.7-Flash-4bit) | 16.85 | 15.63 | 1.22 | - | - | 5.308 | 0.98 |
| [Nemotron-3.5-Lightning-4bit](https://huggingface.co/mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit) (3 Nano identical) | 17.78 | 16.52 | 1.25 | - | - | 5.613 | 0.77 |
| [Qwen3-30B-A3B-4bit](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit) | 17.17 | 16.31 | 0.87 | - | - | 2.654 | 1.02 |
| [Qwen3-Coder-Next-4bit](https://huggingface.co/mlx-community/Qwen3-Coder-Next-4bit) | 44.84 | 43.49 | 1.36 | - | - | 1.769 | 0.85 |
| [LFM2.5-24B-A2B-OptiQ-4bit](https://huggingface.co/mlx-community/LFM2.5-24B-A2B-OptiQ-4bit) | 16.67 | 15.63 | 1.05 | - | - | 5.308 or 10.03 | 0.98 |
| [Inkling-2-Mini-4bit](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit) | 17.31 | 15.67 | 1.00 | 0.64 | - | 4.479 or 8.211 | 1.84 (48 executions) |
| [NemoChonk-Nano-95B oQ3e-mtp](https://huggingface.co/mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ3e-mtp) | 49.98 | 39.46 (+1.71 MTP experts) | 5.43 | 3.27 | - | 2.753 | 0.77 |
| [Nemotron 3.5 Bolt 74B-24GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) (not MLX) | 24.08 | 17.05 | 7.03 (incl. vision) | - | - | 0.81-1.35, 4 sizes | 0.44 |
| [Qwen3.8-Flash-Next-4bit](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit) | 111.52 | 75.50 | 3.12 | 0.90 | 32.00 | 3.072 | 1.47 |
| [GLM-5.3-Flash-4bit](https://huggingface.co/mlx-community/GLM-5.3-Flash-4bit) | 203.98 | 188.29 (43 layers incl. MTP) | 14.56 | 1.13 | - | 15.20 | 5.11 |
| [DeepSeek-V4.1-Flash oQ2e](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1214-oQ2e-mtp) | 313.27 | 169.87 | 11.32 | 0.82 | 123.21 | 11.06 | 2.65 |

**Names and layout** (from the same headers)
- `...mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}`, shape `[experts, out, packed_in]`: Flint, Qwen, GLM-4.7-Flash. LFM: `feed_forward.switch_mlp`.
- Gemma 4: `experts.switch_glu.*`, a sibling of `mlp` (which is the dense MLP). gpt-oss: `mlp.experts.*` plus a real `bias` per projection. Nemotron: `mixer.switch_mlp.fc1/fc2`. Mistral 5: `mlp.switch_mlp.w1/w2`. Inkling: `mlp.experts.gate_up_proj` (gate and up fused) + `down_proj` + a per-expert `global_scale`.
- GLM-5.3-Flash-4bit is the exception found: separate `mlp.experts.N.gate_proj` tensors on disk (37,152 weight tensors).
- Original (non-MLX) checkpoints are mixed: Qwen4, Gemma 4, gpt-oss store stacked tensors with fused `gate_up_proj`; Nemotron and GLM-4.7-Flash store one tensor per expert ([Qwen4 index](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/model.safetensors.index.json), [GLM index](https://huggingface.co/zai-org/GLM-4.7-Flash/raw/main/model.safetensors.index.json), [Nemotron index](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/raw/main/model.safetensors.index.json)).

**Quantisation available in mlx-community** (by repo names in the [listing](https://huggingface.co/api/models?author=mlx-community&search=Qwen3.6-35B&limit=60))
- Qwen3.6: 4/5/6/8 bit, MXFP4, MXFP8, NVFP4, OptiQ and other mixed. Qwen4: 3/4/6/8 bit, oQ2.5e-oQ8e, OptiQ. Gemma 4: 4/5/6/8 bit, MXFP4/8, NVFP4, QAT versions. gpt-oss: MXFP4 with Q4/Q8 rest, 4 bit. GLM-4.7-Flash: 4/5/6/8 bit, MXFP4/8. Nemotron: 4/5/6/8 bit, MXFP4/8, NVFP4, OptiQ. Qwen3-30B: 3/4/5/6/8 bit, DWQ, mixed-3-4bit.
- Bits can vary **by layer**: LFM2.5 OptiQ has experts at 4 bit in 29 layers and 8 bit in 9 (computed); Inkling-2-Mini-4bit keeps NVFP4 experts in layers 0-19 and MXFP8 in 20-23 ([card](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit)). Bits can vary **within an expert**: GLM-5.3-Flash-4bit uses 5-bit `down_proj` ([config](https://huggingface.co/mlx-community/GLM-5.3-Flash-4bit/raw/main/config.json)).

### Inferences
- A portable expert descriptor needs, per layer: list of (file, offset, stride, length, dtype, quant mode, bits, group size) pieces, plus count and size. No single global "expert size".
- The Qwen4 n-gram table is a second streaming target, and an easy one: 16 rows per token ([HF blog](https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md)), about 72 B per row at 4 bit (computed: 64 B + 8 B scales/biases), addressable from token ids before the layer runs. oMLX already offloads it to SSD (same blog).

### Gaps
- Speeds were not measured. "Cold read/token" is an upper bound; real cost depends on cache hit rate, which differs per model and is unknown here.

## 4. Which models benefit from expert streaming on 24 GB?

### Takeaway
For **every** candidate of 125B total parameters or less, non-expert weights are ~1-7 GB and fit in RAM, so streaming is feasible. It is *necessary* for Qwen4 (4 bit), Qwen3-Coder-Next, gpt-oss-120b and Mistral 5 Nano; *useful* for Qwen3.6 and 6-8 bit versions of the 30B class; *unnecessary* for gpt-oss-20b and Gemma 4 at 4 bit unless RAM is wanted for other things.

### Cited Findings
- Sizes: table above (each row links its repo).
- The Qwen4 4-bit card reports ~33 GB peak memory in a short test — [card](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit)
- Others have run Qwen3.6-35B-A3B-8bit (33.8 GB of experts) with expert offload on a 32 GB Mac at ~8.9 tok/s, and gpt-oss-120b on 32 GB — [mlx-lm issue #1438](https://github.com/ml-explore/mlx-lm/issues/1438); the related mlx-lm offload PR was closed unmerged — [#1588](https://github.com/ml-explore/mlx-lm/pull/1588)

### Inferences (threshold assumption: about 20 GB usable for weights + KV cache + other)

| Group | Models | Why |
|---|---|---|
| Must stream | Qwen4 4-bit (experts **and** n-gram table), Qwen3-Coder-Next, gpt-oss-120b, Mistral 5 Nano | 32-63 GB total, 1.4-5.4 GB non-expert |
| Tight, streaming frees RAM | Qwen3.6 4-bit (20.4 GB), Flint, Nemotron, Qwen3-30B, GLM-4.7-Flash, Inkling-2-Mini, LFM2.5 | 16.7-20.4 GB total |
| Fits | gpt-oss-20b (12.1), Gemma 4 4-bit (15.3; 14.2 without vision) | streaming only for 6-8 bit or low-RAM use |
| Impractical | GLM-5.3-Flash, DeepSeek-V4.1-Flash; Qwen3.8-Flash-Next is borderline | 11-15 GB non-expert and/or multi-GB cold reads per token |

- Expert size changes the I/O pattern: 1.4-1.8 MB (Flint/Qwen) up to 13.2 MB (gpt-oss). gpt-oss has only 32 or 128 experts per layer, so its cache is coarse.
- **Best first ports:** Qwen3.6-35B-A3B (Flint's exact expert shape, model code already in mlx-lm main; new work = Gated DeltaNet state) and Qwen3-30B-A3B (simplest: softmax router, plain KV cache). Then Gemma 4 (router/expert input split, GeGLU, dense parallel MLP). Qwen4 last of the Qwens: it needs n-gram streaming, 4 residual streams and sparse attention, and its mlx-lm support is unmerged.

## 5. What breaks the four assumptions?

### Takeaway
Three assumptions survive almost everywhere. **"KV cache can be rolled back" fails for most newer models** (Qwen3-Next onwards, Nemotron, Mistral 5, GLM-5.3, LFM, Inkling), which directly affects speculative decoding.

### Cited Findings
| Assumption | Broken by | Detail |
|---|---|---|
| One router per layer | Inkling-2-Mini | Layers 6-17 run 3 times with shared weights ([card](https://huggingface.co/thinkingmachines/Inkling-2-Mini)), so one stored layer routes 3 times per token. Expert cache key = stored layer; KV cache key = execution index (`cache_offset` in the [source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py)) |
| | Nemotron, Mistral 5 | Some blocks have no MoE; the layer index is not the MoE index (configs above) |
| Top-k chosen before experts run | none found | Holds in every source read. In Mistral 5 it is chosen even earlier |
| Router and experts share one input | Gemma 4, Mistral 5; latent MoE (Bolt, Nemotron Super, Kimi K3) | see router table |
| Identical-size experts | Nemotron 3.5 Bolt | 240-496 experts and 4 expert sizes across layers, uniform **within** a layer (computed) |
| | Mixed-bit conversions | LFM2.5 OptiQ, Inkling-2-Mini: 2 sizes each |
| | MTP heads with their own experts | Qwen4 oQ4e-mtp (0.45 GB, 256 experts), Mistral 5 (1.71 GB), Nemotron 3.5, DeepSeek (128 experts, top-3) |
| KV cache can be rolled back | Gated DeltaNet (Qwen3-Next, 3.6, 3.8-Flash-Next, 4), Mamba-2 (Nemotron), KDA/GDP linear attention (GLM-5.3, Kimi, Mistral 5), short convolutions (LFM, Inkling) | Fixed-size state overwritten each token |

- In mlx-lm the recurrent state lives in `ArraysCache`, which defines no trim; `KVCache` can trim; `RotatingKVCache` can trim only until the window fills (`offset < max_size`) — [cache.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py)
- Qwen4's sparse-attention index is kept in an ordinary trimmable KV cache; the DeltaNet and n-gram convolution states are not — [qwen4_exp source](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen4_exp/model.py)
- An open draft PR stores recurrent state per token so it can roll back. A tester reported exact rollback in most cases, but decode without speculation fell from 33.5 to 27.8 tok/s and the state cache grew from 154 to 915 MB — [mlx-lm #1821](https://github.com/ml-explore/mlx-lm/pull/1821)
- Speculation on such models is done in practice: Qwen4 with MTP gave +22% on an M5 in llama.cpp — [HF blog](https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md)

### Inferences
- Rollback alternatives for recurrent models: (a) snapshot the fixed-size state before each draft and re-run accepted tokens, (b) keep the per-token states for the short draft only and select the last accepted one. (b) avoids re-running experts, which matters when experts come from SSD.
- Models with normal rollback: Qwen3-30B, GLM-4.7-Flash (MLA), and Gemma 4 / gpt-oss with the same sliding-window caveat that Flint already has.
- Suggested minimum interface per model: (1) expert layout descriptor per stored layer; (2) `route(state) -> indices, weights` with its own input hook; (3) expert kernel type (GLU + activation, or 2-matrix; optional bias, clamp, latent projection); (4) cache object with `snapshot/rollback`; (5) execution schedule mapping steps to stored layers; (6) optional extra streamed tables (n-gram).

### Gaps
- No model code was run; MTP acceptance rates and expert-reuse rates for these models under streaming are unknown.
- Leads for whoever covers prior art: oMLX's README credits a shared "oQh v2 expert offloader" adapted from a Flint expert-offload PR ([oMLX README](https://github.com/jundot/omlx/blob/main/README.md), [#6404](https://github.com/jundot/omlx/pull/6404)). I did not read that PR.
