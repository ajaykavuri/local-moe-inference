# Precedent engines: MoE models larger than fast memory, and how model-agnostic each is

Checked 29 December 2026. Evidence labels:
- **[P]** = read in a primary source (repo README/docs/source, PR, paper abstract or text). Speeds in [P] sources are still the *author's own* measurements; none was reproduced here.
- **[P-summary]** = primary page read through a summarising fetch tool, not line by line.
- **[3P]** = third party or search-snippet only.

No downloaded code was run. Where a feature is marked "none found", it means the README/docs read do not mention it, not that it was proven absent.

## Is there already a model-agnostic, SSD-streaming, Apple Silicon engine? What does it lack?

### Takeaway
Yes, several, and the field moved fast in the last weeks of 2026. The most generic is **llama.cpp's MoE cache** (any GGUF MoE architecture; reads experts from SSD on macOS; disk-backed host tier merged 28 Dec 2026). On MLX the closest are **oMLX** (14 allow-listed model types, *including Flint, Qwen4 and Gemma 4*), **Streamlx** (wraps any mlx-lm model with stacked `switch_mlp` experts) and **mj-mlx** (config-driven general MoE class). Every one lacks part of the reader's feature set; no project was found with all of them together.

### Cited Findings

**llama.cpp MoE cache (GGUF; CUDA, Metal, HIP, Vulkan, SYCL)**
- GPU expert cache merged 7 Oct 2026 (PR #29887): experts stay in host memory, hits run on GPU, misses are uploaded; LRU; flag `--moe-cache-mib`. [P-summary] — [PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887)
- Models larger than RAM: when mmap'd experts exceed 1.2x available memory, the cache reads them with direct I/O. On macOS/iOS this is `F_NOCACHE` with 8 reader threads; reads overlap uploads. [P] — [docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)
- Disk-backed host tier (`GGUF -> host tier -> device cache`, `--moe-cache-host-mib`) created 28 Nov, **merged 28 Dec 2026**. [P] — [PR #33248](https://github.com/ggml-org/llama.cpp/pull/33248)
- Generic by construction: it acts on the shared expert op and tensor layout, not per model ("layers of the same device with the same expert tensor layout share the banks"). [P] — [llama-moe-cache.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-moe-cache.cpp)
- Architectures registered in llama.cpp include `flint`, `qwen35moe`, `qwen4exp`, `gemma4`, `olmoe`, `deepseek4`, `gpt-oss`. [P] — [llama-arch.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-arch.cpp)
- Automatic sizing at load: `--moe-cache-fit` picks cache size, load mode and batch sizes from free memory. [P] — [docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)
- Eviction in current source is one LRU list per frequency class (recency + frequency). A text search of that file found no expert prefetch or routing prediction. [P] — [llama-moe-cache.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-moe-cache.cpp)
- In-graph cache lookup with no host round trip per layer exists only for the CUDA backend with *pinned* host experts, not for mmap'd/SSD experts. [P] — [docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)
- The docs list speculative decoding among the small batches the cache serves. [P] — [docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)
- Exactness: tests compare logits with the CPU; the PR reports identical text with the tier on/off. This is not a bit-exact guarantee against the fully resident GPU model. [P] — [PR #33248](https://github.com/ggml-org/llama.cpp/pull/33248)
- Apple speeds (community tester, M3 Pro 36 GB, Qwen3.8-Flash-Next-Coder IQ1_M 54.4 GiB, direct reads): 11.95 tok/s decode with a 16 GiB cache, 12.40 tok/s with 18.9 GiB; 8.95 tok/s with the automatic default. [P] — [comment, 27 Dec 2026](https://github.com/ggml-org/llama.cpp/pull/33248#issuecomment-8128276552)
- Same tester, Qwen3-30B-A3B Q6_K on that Mac, `pread`: 9.45 tok/s with a 4 GiB cache, 16.1 with 8 GiB, 21.25 with 14 GiB, against 41.0 with no cache (fully mapped). [P] — [PR #33248](https://github.com/ggml-org/llama.cpp/pull/33248)
- Known Mac problems from the same comment: Metal reports itself as a discrete GPU, so auto-fit budgets device and host caches independently; auto-fit hit critical memory pressure until the reserve was raised to 4 GiB. [P] — [comment](https://github.com/ggml-org/llama.cpp/pull/33248#issuecomment-8128276552)
- Open, unmerged (28 Dec 2026): read experts directly into shared Metal slots. Reported on Apple M5: Qwen3.5-35B-A3B Q4_K_M with a 4 GiB cache 9.90 -> 11.70 tok/s decode; gpt-oss-20b with 2.5 GiB 6.45 -> 9.35. [P] — [PR #36132](https://github.com/ggml-org/llama.cpp/pull/36132)
- Earlier proof of concept (19 May 2026), **very close to a "GPU waits for the CPU to supply slots" design**: a Metal kernel publishes routed expert IDs, a CPU thread maps them to slots (LRU, `pread`), and the GPU waits on an `MTLSharedEvent`, then runs unchanged `MUL_MAT_ID`. Qwen3-30B-A3B Q6_K, M3 Pro 36 GB: 38.1 tok/s vanilla; 27.5 at 64 of 128 slots; 15.7 at 16. No prefetch; described as exact; no maintainer reply seen. [P-summary] — [Discussion #23324](https://github.com/ggml-org/llama.cpp/discussions/23324)

**oMLX (MLX server, Apple Silicon; ~26.6k stars)**
- "MoE Expert Offload" (experimental): keeps a set fraction of experts in per-layer slot caches and `pread`s the rest from the checkpoint's own safetensors, with no converted copy. [P] — [MoE_Expert_Offload.md](https://github.com/jundot/omlx/blob/main/docs/experimental/MoE_Expert_Offload.md)
- Model types in the allow-list: `deepseek_v41`, `deepseek_v4`, `qwen4_exp`, `qwen4_moe`, `flint`, `qwen3_5_moe`, `gemma4`, `olmoe`, `glm_moe_dsa`, `glm5_next`, `minicpmv4_7`, `inkling2_loop`, `mistral_large5`, `bailing_hybrid`. Others are refused. [P] — [moe_offload_compat.py](https://github.com/jundot/omlx/blob/main/omlx/patches/moe_offload_compat.py)
- **Flint support merged 14 Dec 2026.** The PR says affine Flint builds use "the existing shared expert cache, the same path Qwen3.5/3.6/4 use. Accepting the model type is all this needs"; only its trellis quantisation needed new code. [P] — [PR #6404](https://github.com/jundot/omlx/pull/6404)
- Mixed genericity: one common adapter for stacked `SwitchGLU` (or OLMoE per-expert) layouts, plus separate adapters for DeepSeek V4/V4.1, GLM-5.x and others. Layout is validated before loading. [P] — [MoE_Expert_Offload.md](https://github.com/jundot/omlx/blob/main/docs/experimental/MoE_Expert_Offload.md)
- Eviction: lowest decayed routing count; 5-7% fewer misses than LRU at 10-25% residency on their traces. [P] — same doc
- **They measured next-layer prediction and rejected it**: it covered 59% of misses at 10% residency, but wrong guesses competed with demand reads and decode was 2-15% slower. [P] — same doc
- GPU kept busy during slow reads by a trivial kernel; output of each route bit-identical. Slots can be released under memory pressure during prefill and restored for decode; the resident fraction itself is a user setting (with a suggested value). [P] — same doc
- Speculative decoding with offload: works with the model's MTP head for some models (measured on Qwen3.8-Flash-Next); not allowed for DeepSeek V4.1. [P] — same doc
- Exactness: "semantically exact", but greedy outputs can fork across residency settings because gather/reduction order changes. At 25% residency, 57 of 60 generations were bit-identical to resident. [P] — same doc
- Speeds, `gemma-4-26b-a4b-it-4bit`: 122.5 tok/s resident (14.2 GB); 59.4 at 50% (7.8 GB); 40.1 at 25% (4.6 GB); 29.3 at 12.5% (3.0 GB). The hardware for this table is not stated in the part read, and page-cache state was not controlled, so these are not pure SSD numbers. [P] — same doc
- Qwen3.8-Flash-Next oQ4e on an *emulated* 24 GB host (M3 Ultra), all experts from SSD, 10% residency, MTP: 7.6-8.2 tok/s on short prompts. [P] — same doc

**Streamlx (MLX, Python; 17 stars; created Aug 2026)**
- Generic path: "MoE models with stacked `switch_mlp` experts run as they are; pipelined decoding needs a small adapter per architecture". Only the expert layer is swapped; checkpoints are read in place. [P] — [README](https://github.com/srcterm/streamlx)
- Source has a `StandardMoEAdapter` that finds attention, norm and MoE blocks by common attribute names, plus dedicated adapters for DeepSeek V4.1, Qwen3.8/Qwen4, Inkling 2, Mistral Large 4 and Mistral 5. It captures routing by running the model's *own* block, because re-typing the router could differ in the last bits. [P] — [pipeline_adapters.py](https://github.com/srcterm/streamlx/blob/main/streamlx/pipeline_adapters.py)
- Has: slot pools, rank-based or LRU eviction, MTP-head drafts staggered so one token's reads hide behind another's compute, a gate that keeps plain decoding where it is faster, lookup drafts, resizing memory limit, small GPU jobs that keep the GPU clocked while waiting. [P] — [README](https://github.com/srcterm/streamlx)
- Exactness: claims token-for-token match with the stock model, with a `streamlx validate` command; exceptions are drafts checked in one forward and attention head size 256. [P] — [README](https://github.com/srcterm/streamlx)
- Speeds, M4 MacBook Air 32 GB, USB4 SSD (~3 GB/s): Qwen3.8-Flash-Next (99 GB) 5.8-7.7 tok/s; DeepSeek-V4.1-Flash (343 GB) 1.7-2.0. [P] — [README](https://github.com/srcterm/streamlx)
- mlxpack (Dec 2026) adds expert packing: 7.46 -> 8.20 tok/s on Qwen3.8-Flash-Next, M4 Max 36 GB with Thunderbolt 5 SSD, identical tokens. [P] — [mlxpack](https://github.com/kevincorvallis/mlxpack)

**mj-mlx (MLX + Rust, beta, one developer; Nov 2026)**
- Best published *design* precedent: one `MoeLM` class driven by `MoeLMConfig.from_hf(config.json)`, with a table of the only things that differ between MoE families (attention, RoPE, router, shared experts, dense layers, weight layout). [P] — [moe-design.md](https://github.com/adityakm24/mj-mlx/blob/main/docs/moe-design.md)
- General class covers Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE, DeepSeek-V2/V3, GLM-4-MoE; gpt-oss and Qwen3.5/3.6 keep tuned classes. Qwen2-MoE, DeepSeek-V3 and GLM-4-MoE were tested only on tiny checkpoints. [P] — [models.md](https://github.com/adityakm24/mj-mlx/blob/main/docs/models.md)
- One streaming core for every model: "a model adds only its per-pair expert math". [P] — [internals.md](https://github.com/adityakm24/mj-mlx/blob/main/docs/internals.md)
- Has: fixed slots per layer, LRU, next-layer prefetch, auto placement (resident / mapped / streamed), MTP and EAGLE-3 speculative decoding claimed token-identical to plain greedy. Each family is tested against Transformers on tiny random checkpoints. [P] — [models.md](https://github.com/adityakm24/mj-mlx/blob/main/docs/models.md), [usage.md](https://github.com/adityakm24/mj-mlx/blob/main/docs/usage.md)
- Speed: Qwen3.6-35B-A3B 4-bit (20.4 GB) at 22.6 tok/s on a 16 GB M4, against 4.2 for llama.cpp on the same Mac (that llama.cpp run was swapping; Nov 2026, before the disk-tier merge). [P] — [README](https://github.com/adityakm24/mj-mlx)

**Hugging Face Transformers `experts_offload` (proof of concept, open PR)**
- PR #50717 opened 13 Nov 2026, still open, last updated 17 Nov; labelled an "AI-written proof of concept, not code meant to be merged as is". [P] — [PR #50717](https://github.com/huggingface/transformers/pull/50717)
- Hooks into Transformers' shared experts interface, not per-model code; supports MPS and CUDA; expert sources are pluggable (`layout`, `read`). It validates a standard gate/up/down expert layout and rejects others. [P] — [experts_offload.py at the PR commit](https://github.com/huggingface/transformers/blob/3a11816051e8c708256e8690b5e8e96dad6fb68d/src/transformers/integrations/experts_offload.py)
- LRU or decaying LFU; `prefetch_depth` default 2 = guesses and reads experts **two layers ahead**; routing-profile warm start. [P] — same file
- With a model-specific add-on package, Qwen3.8-Flash-Next runs at ~13.9 tok/s on a 32 GB M5 with a 12 GiB cache. [P] — [moe-expert-streaming](https://github.com/tarekziade/moe-expert-streaming)

**Other Apple/MLX projects**
- mlx-moe (Feb 2026): claims any MLX model using `SwitchGLU` (Qwen, Mixtral, GLM, DeepSeek, Hunyuan, PhiMoE, Jamba, OLMoE, MiniMax, GraniteMoE), but only one model is benchmarked (46 GB Qwen3-Coder-Next on 32 GB at 6-23 tok/s). **Not exact**: misses use a fallback, and output is garbled below a capacity threshold. [P] — [mlx-moe](https://github.com/mu-hashmi/mlx-moe)
- mlx-moe-stream (Aug 2026): manifest of byte ranges, exact router; tested on Qwen3.6-35B-A3B, Qwen3-30B-A3B and Gemma 4 26B-A4B; auto resident budget. No prefetch or speculation found. [P] — [serve-mlx](https://github.com/IDAH-BITBOX/serve-mlx)
- SwiftLM (`--stream-experts`, Swift): Qwen3.6-35B-A3B 4-bit 14.1 tok/s and Gemma 4 26B 8-bit 9.7 tok/s on a 32 GB M6. Relies on the OS page cache; an application LRU made it slower (4.84 -> 4.01). Previous-token routing used for prefetch (~70% hit). **It caps drafts to 1 token when streaming**, because the verify pass reads the union of all positions' experts; it recommends no draft model. [P] — [SwiftLM](https://github.com/SharpAI/SwiftLM)
- Expert Sniper: Qwen3/3.5 family, Gemma 4 experimental; per-model download/preprocess; early-router prediction with 97% recall@16. It found one of its prefetch methods bandwidth-neutral and withdrew earlier published speeds. [P] — [expert-sniper](https://github.com/walter-grace/expert-sniper)
- mlx-stream (Zig plugin for mlx-serve): per-architecture packs for DeepSeek V4.1, MiMo-V2.6, GLM-5.3 and GLM-5.3-Flash; look-ahead read pool with cancelled/expired records; MLX event gates that order reads and kernels; itemised memory bill. DeepSeek V4.1 at ~37-40 tok/s, but with ~107 GB of memory. [P] — [mlx-stream](https://github.com/davidtai/mlx-stream)
- MLX-Flash advertises any MLX model, 97% prediction and three speculative modes. **Treat with caution**: its own roadmap lists end-to-end SSD speculation and cached LayerSkip as unfinished, its headline 82 tok/s is for a model that nearly fits, and it offers expert skipping and mixed precision (not exact). [P] — [MLX-Flash](https://github.com/szibis/MLX-Flash)

### Inferences
- "Model-agnostic" in practice means *generic over the expert layer*, not over the whole model. The successful generic designs (llama.cpp, Streamlx, oMLX common adapter, Transformers PoC) let an existing model library run attention, norms and routing, and replace only the expert op.
- For Flint, Qwen4-35B-A3B and Gemma 4 26B-A4B specifically, basic SSD offload on a Mac already exists in oMLX and (by architecture registration) llama.cpp. Generality alone would therefore not be novel; the combination of features might be.
- What the generic engines lack, feature by feature: llama.cpp has no routing prediction; oMLX rejected it; Streamlx has no router-lookahead prefetch described; the Transformers PoC has two-layer look-ahead but no speculation-aware logic; mj-mlx has next-layer prefetch but a small tested model list.
- No engine read here describes a Metal kernel that *spins* on a CPU-written flag. The nearest are the shared-event wait (llama.cpp #23324), event gates (mlx-stream) and keep-busy kernels (oMLX, Streamlx).

### Gaps
- No same-machine comparison of these engines on a 24 GB M4 Pro was found. The closest third-party data point is a slotstream user report below.
- Whether Streamlx runs Flint unmodified was not verified.
- llama.cpp's Metal path with Flint larger than RAM was not found measured.
- The generic path in llama.cpp is one day old in its current form; stability is unknown.

## Supported architectures, storage tier, platform, and generic vs per-model code

### Takeaway
Three patterns exist: (a) generic expert-op replacement on top of a model library, (b) a registry/allow-list with a common adapter plus special cases, and (c) hand-written engines per model family. The most popular and fastest streaming engines (colibri, Strata) are type (c).

### Cited Findings

| Engine | Tier | Platform | Models | How a new model is added |
|---|---|---|---|---|
| llama.cpp MoE cache | SSD + RAM + VRAM | CUDA, Metal, HIP, Vulkan, SYCL | Any GGUF MoE arch in llama.cpp | Add the arch to llama.cpp; the cache needs nothing model-specific |
| oMLX offload | SSD | Apple (MLX) | 14 model types | Allow-list entry if layout is standard; otherwise a new adapter |
| Streamlx | SSD | Apple (MLX) | Any mlx-lm model with stacked `switch_mlp` | Nothing for plain decode; small adapter for pipelined drafts |
| mj-mlx | SSD / mmap | Apple (MLX) | 9 families | Config mapping if pieces exist; tuned class otherwise |
| Transformers PoC | SSD (+ host cache) | MPS, CUDA | Models using the shared experts interface with standard layout | Nothing, or a pluggable expert source |
| colibri | SSD + RAM + VRAM | CPU, CUDA, Vulkan, HIP, SYCL, Metal | ~20 families incl. Flint, Qwen4, OLMoE | **One C file per model family** over shared headers |
| Strata | VRAM + RAM + SSD | CUDA, AMD, Intel, Apple | ~9 families | Packs and guides per model |
| Edge0 | SSD | GGML native; CUDA/Metal | Its own 8B/35B/120B/145B models | Needs *trained* prerouter per model |
| MoE-Infinity | SSD + RAM + VRAM | CUDA | 14 table entries (DeepSeek, Mixtral, Qwen3/3.5, GLM-5.x, gpt-oss, DBRX, Jamba, OLMoE, NLLB...) | Register in `constants.py` + runtime adapter |
| SGLang SSD Expert Pack | SSD + VRAM | CUDA | DeepSeek-V4-Flash, Kimi-K3 | Per-model pack builder script |
| KTransformers | CPU RAM + VRAM | CUDA + x86 CPU; Ascend | Many, per-model tutorials | Per-model integration in its SGLang fork |
| FreeToken | CPU RAM + VRAM | CUDA (Windows/Linux) | ~18 families incl. Flint, Gemma 4, Qwen4 | Tuned prebuilt kernels; other checkpoints of same arch work |
| vLLM | CPU RAM + VRAM (disk proposed) | CUDA | RFC only | Hook in shared fused-MoE op |
| AirLLM | Disk | CUDA; Mac limited | Very broad via AutoModel | Generic, layer by layer |
| slotstream | SSD | Apple (Swift) | **One model** | Not supported |
| TurboFieldfare | SSD | Apple (Swift/Metal) | **One model** (Gemma 4 26B-A4B) | Not supported |
| flash-moe | SSD | Apple (C/Metal) | **One model** (Qwen3.5-397B; a fork does 35B) | Not supported |
| Fiddler | CPU RAM + VRAM | CUDA | 16-bit Mixtral-8x7B only | Listed as future work |
| mixtral-offloading | CPU RAM + VRAM | CUDA | Mixtral-8x7B only | None |

Sources for the table (rows not already cited above):
- colibri: "one C file per model family ... over shared headers"; each engine is checked in CI against the reference implementation on a tiny fixture. [P] — [guide.md](https://github.com/JustVugg/colibri/blob/main/docs/guide.md); model list — [README](https://github.com/JustVugg/colibri)
- **colibri runs Flint** on CPU, Vulkan and CUDA, using its Qwen3.6 engine; its Metal graph explicitly excludes Flint ("sigmoid routing, attention sinks, a sliding window or dense layers ... the CPU engine runs them"). [P] — [qwen36.md](https://github.com/JustVugg/colibri/blob/main/docs/qwen36.md#flint), [qwen36-metal.md](https://github.com/JustVugg/colibri/blob/main/docs/qwen36-metal.md)
- Strata: model list and Apple support. [P] — [README](https://github.com/Niko1221/Strata), [MAC.md](https://github.com/Niko1221/Strata/blob/master/docs/MAC.md). "A dedicated engine per architecture" is [3P] — [atomic.chat](https://atomic.chat/blog/guides/strata-llm-inference-engine)
- Edge0: engine and model table. [P] — [Edge0](https://github.com/Edge0-AI/Edge0)
- MoE-Infinity: registry, adapters, and that the open version "differs from the version reported in the paper". DBRX/Jamba/OLMoE/NLLB are only "implemented/experimental". [P] — [README](https://github.com/EfficientMoE/MoE-Infinity), [model-compatibility.md](https://github.com/EfficientMoE/MoE-Infinity/blob/main/docs/model-compatibility.md)
- SGLang. [P-summary] — [LMSYS blog, 29 Aug 2026](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/)
- KTransformers: hot experts on GPU, cold on CPU; continuous per-model release notes. [P] — [README](https://github.com/kvcache-ai/ktransformers)
- FreeToken: list includes Flint checkpoints. [P] — [models.md](https://github.com/FlashML-org/FreeToken/blob/main/docs/models.md)
- vLLM: expert-cache RFC open since 26 Mar 2026; its PR #37190 still open; disk tier planned for a third PR. [P-summary] — [RFC #38256](https://github.com/vllm-project/vllm/issues/38256)
- AirLLM: on macOS only Llama-style models run. [P] — [README](https://github.com/lyogavin/airllm)
- slotstream: "One maintained model ... Other checkpoints are unsupported". [P] — [README](https://github.com/carloslfu/slotstream)
- TurboFieldfare: "model-specific rather than a wrapper". [P] — [README](https://github.com/drumih/turbo-fieldfare)
- flash-moe. [P] — [danveloper/flash-moe](https://github.com/danveloper/flash-moe), [35B fork](https://github.com/tayoun/flash-moe)
- Fiddler. [P] — [README](https://github.com/efeslab/fiddler); mixtral-offloading. [P] — [README](https://github.com/dvmazur/mixtral-offloading)

Other named candidates:
- llama.cpp static placement (`--cpu-moe`, `--n-cpu-moe`, `-ot`) is fully generic but places weights by layer or tensor name, with no per-expert caching. [P] — [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- PowerInfer main repo supports only ReLU-type activations and has no Metal backend for sparse inference. Its SmallThinker framework targets a model *designed* for storage prefetch (router placed before attention). [P] — [PowerInfer](https://github.com/SJTU-IPADS/PowerInfer), [arXiv 2507.20984](https://arxiv.org/abs/2507.20984)
- PowerInfer-2: smartphones, models exceeding memory, neuron-cluster caching. [P] — [arXiv 2406.06282](https://arxiv.org/abs/2406.06282)
- ssd-llm (Mac) refuses MoE models today. [P] — [ssd-llm](https://github.com/quantumnic/ssd-llm)

### Inferences
- What breaks genericity is rarely the cache. It is quantisation format, fused gate/up tensors, custom routers, recurrent/hybrid attention and big lookup tables (n-gram/PLE/Engram). oMLX's extra adapters and mj-mlx's difference table both point this way.
- Flint's unusual parts (sigmoid routing, attention sinks, sliding window) are exactly what colibri's Metal graph refuses, so a Flint-first engine already covers harder routing than some targets.

### Gaps
- Ollama and LM Studio: no primary documentation of expert-level SSD streaming was found; searches returned only third-party descriptions of static layer placement. Not verified either way.
- DeepSpeed was not examined; it appears only as a baseline in the Fiddler and MoE-Infinity sources.
- KTransformers' exact steps for adding a new model were not read.

## Expert caching, prefetch/prediction, speculative decoding with offload, adaptive memory, exactness

### Takeaway
Caching is universal. Router-lookahead prefetch is common but its benefit is disputed. Speculative decoding with SSD offload exists in a handful of engines, mostly using a model's own MTP head. Bit-exactness against the resident model is claimed by few, and the more careful projects explain why it breaks.

### Cited Findings

| Engine | Expert cache | Prediction / prefetch | Speculation with offload | Adaptive memory | Exactness |
|---|---|---|---|---|---|
| llama.cpp | Frequency-class LRU | None found | Yes (small batches) | Sized at load | Logits tested vs CPU |
| oMLX | Decayed count | Tested, rejected | MTP, some models | Releases slots under pressure | Bit-exact in same kernel path; can fork |
| Streamlx | Router-rank / LRU | Read/compute overlap | MTP + lookup, with a gate | Resizes pools | Token-exact, listed exceptions |
| mj-mlx | LRU slots | Next layers | MTP / EAGLE-3 | Placement at load | Token-identical claim |
| Transformers PoC | LRU or LFU | 2 layers ahead | None found | None found | Not claimed |
| slotstream | Slot cache | Expert forecast + decode lookahead | MTP, 2 drafts | **Adjusts as other apps need room** | Byte-identical checks |
| colibri | LRU + learned pins | Next-layer thread | MTP, lookup, DFlash2, **cost gate** | RAM/VRAM budgets | Conditional |
| Strata | GPU pool / arena | None found | MTP, DFlash2, lookup | Decides by size | Same greedy answers on 10/10 prompts |
| MoE-Infinity | Trace-based, selectable policy | Yes | DFlash, experimental | Memory ratio | Not claimed |
| SGLang pack | LFU+LRU blend | None | Not mentioned | Fixed budget | Top-K unchanged |
| Edge0 | Yes | **Trained** prerouter, one token ahead | Not checked | Not checked | **No** (LoRA-recovered quality) |
| TurboFieldfare | Slots | One stage, off by default | None found | User-set | Output bytes compared |
| HOBBIT | Multi-dimensional | 1-3 layers, gate stacking | No | No | **No** (low-precision replacements) |
| SP-MoE | Yes | From draft model | **Yes, core idea** | Cutoff-layer policy | Not stated |
| Specter (ex MoE-SpeQ) | Yes | From quantised draft | **Yes, core idea** | Memory budgets tested | Not stated |

- slotstream: Swift owns a memory planner, slot cache and governor; decode look-ahead gave 1.11x (medians 11.79 -> 13.47 tok/s) with identical output; draft accepted 86% of the time in a one-draft test. [P] — [ENGINEERING.md](https://github.com/carloslfu/slotstream/blob/main/docs/ENGINEERING.md), [README](https://github.com/carloslfu/slotstream)
- colibri speculation: the DeepSeek V4.1 head "drafts as deep as its confidence says, and a gate skips the drafts that cannot pay"; it stays off where it costs more. Its docs also record a 32% *loss* from MTP at about 85% expert hit rate. [P] — [guide.md](https://github.com/JustVugg/colibri/blob/main/docs/guide.md)
- colibri exactness: greedy tokens can change when dynamic CPU/GPU placement changes rounding; identical only with fixed history and placement. [P] — [speculative.md](https://github.com/JustVugg/colibri/blob/main/docs/speculative.md)
- colibri reports GLM-5.2 routing is 71.6% predictable one layer ahead. [P] — [guide.md](https://github.com/JustVugg/colibri/blob/main/docs/guide.md)
- HOBBIT predictor: stacks the gates of the next layers on the current layer's input; ~96% top-1 accuracy for the next layer, ~90% for two or three. Tested on Mixtral and Phi-MoE; built on llama.cpp; experts in CPU memory. [P-summary] — [arXiv 2411.01433](https://arxiv.org/html/2411.01433v2)
- SP-MoE: calls itself the first speculation-aware expert offloading framework; three target/draft pairs (Mixtral/Mistral, Phi-MoE, DeepSeek-Lite); CPU RAM only; generality beyond these "unestablished". [P-summary] — [arXiv 2510.10302](https://arxiv.org/abs/2510.10302)
- MoE-SpeQ (2511.14102) was **renamed "Specter"** (v3, 22 Oct 2026). INT4 copy of the target as draft; fixed draft length picked offline (8 or 16); Phi-3.5-MoE, Qwen1.5-MoE, DeepSeek-V2-Lite; CPU RAM only. [P] title history — [v1](https://arxiv.org/abs/2511.14102v1), [current](https://arxiv.org/abs/2511.14102)
- HybriMoE: built on KTransformers; score-based cache and inter-layer prefetch; 1.70x decode over the baseline hybrid framework on three models. [P] — [arXiv 2504.05897](https://arxiv.org/abs/2504.05897)
- APRO-MoE (10 Dec 2026): SSD-backed, keeps a low-precision base of *every* expert in memory and reads only precision upgrades; 2.1-2.6x decode over the fastest SSD baseline tested on Qwen3.5-122B/397B. Not exact by design. [P] — [arXiv 2612.16084](https://arxiv.org/abs/2612.16084)
- OD-MoE: 99.94% activation prediction with an emulative predictor, distributed nodes, no cache. [P] — [arXiv 2512.03927](https://arxiv.org/abs/2512.03927)
- Expert Streaming Engine (llama.cpp fork, CUDA/Vulkan/Android): three tiers with NVMe, plus self-speculation from experts already in VRAM. Very broad marketing claims; not assessed further. [P] — [ESE](https://github.com/xero00000/expert-streaming-engine)

### Inferences
- **Prefetch evidence conflicts.** Against: oMLX (2-15% slower), Expert Sniper (co-activation prefetch neutral), TurboFieldfare (off by default). For: slotstream (1.11x by its own paired estimate), mj-mlx and the Transformers PoC (on by default). Results probably depend on miss rate, SSD speed and whether wrong reads can be cancelled, so it should be a per-model, per-machine setting.
- A cost-aware stopping rule has partial precedents (colibri's gate, Streamlx's gate, SwiftLM's cap). None found describes a separate small draft model with a rule priced on *expected SSD misses*.
- Bit-exactness is hard to promise across models: gather order and kernel choice change with cache size (oMLX) and some MLX kernels change with batch shape (Streamlx). It would need checking per architecture.

### Gaps
- "None found" cells come from README/docs only; the source of each engine was not audited.
- The papers' exactness against non-speculative output was not stated in the parts read.

## Reported speeds, with hardware and model

### Takeaway
For ~35B-class MoE models streamed on Macs, authors report roughly 10-23 tok/s; for ~100-180 GB-class models, roughly 4-24 tok/s depending on memory. Numbers are not comparable across projects (different quantisation, SSD, cache size and page-cache state).

### Cited Findings

| Engine | Model | Hardware | Decode tok/s |
|---|---|---|---|
| mj-mlx | Qwen3.6-35B-A3B 4-bit (20.4 GB) | M4 16 GB | 22.6 |
| Edge0 (paper) | own 35B, 4-bit | 24 GB machine | ~20, ~3 GiB peak |
| SwiftLM | Qwen3.6-35B-A3B 4-bit | M6 32 GB | 14.1 |
| flash-moe fork | Qwen3.5-35B-A3B 4-bit (K=6 active) | M4 mini 16 GB | 11.5 |
| llama.cpp (open PR) | Qwen3.5-35B-A3B Q4_K_M, 4 GiB cache | M5 | 11.7 |
| Expert Sniper | Qwen3-Coder-30B-A3B 4-bit | M4 16 GB | 4.0 |
| TurboFieldfare | Gemma 4 26B-A4B | M2 8 GB / M5 Pro 24 GB | 5.5-6.8 / 35.3-39.2 |
| slotstream | Qwen3.8-Flash-Next 4-bit (105 GB) | **M4 Pro 24 GB** (user report) | 5.41 |
| slotstream | same | M5 Pro 48 GB, 33 GB budget | 20.9-23.7 |
| Transformers PoC + add-on | Qwen3.8-Flash-Next, GGUF experts | M5 32 GB | ~13.9 |
| Strata | Qwen3.8-Flash-Next, streamed, no MTP | M4 mini 32 GB | ~8.6 |
| flash-moe | Qwen3.5-397B 4-bit (209 GB) | M3 Max 48 GB | 4.36 |
| SGLang pack | DeepSeek-V4-Flash | RTX 5090 + 32 GB RAM | 1.8-2.0 |
| llama.cpp cache (from RAM) | Qwen3.8-Flash-Next Q4_0 | RTX 4090 | 25.0 -> 40.7 |
| Fiddler | Mixtral-8x7B 16-bit | one 24 GB GPU | >3 |

Sources: [mj-mlx](https://github.com/adityakm24/mj-mlx) [P]; [Edge0 paper](https://arxiv.org/abs/2609.18063) [P-summary]; [SwiftLM](https://github.com/SharpAI/SwiftLM) [P]; [flash-moe fork](https://github.com/tayoun/flash-moe) [P]; [PR #36132](https://github.com/ggml-org/llama.cpp/pull/36132) [P]; [expert-sniper](https://github.com/walter-grace/expert-sniper) [P]; [TurboFieldfare](https://github.com/drumih/turbo-fieldfare) [P]; [slotstream HARDWARE.md](https://github.com/carloslfu/slotstream/blob/main/docs/HARDWARE.md) [P]; [moe-expert-streaming](https://github.com/tarekziade/moe-expert-streaming) [P]; [Strata MAC.md](https://github.com/Niko1221/Strata/blob/master/docs/MAC.md) [P]; [flash-moe](https://github.com/danveloper/flash-moe) [P]; [LMSYS](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/) [P-summary]; [PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887) [P-summary]; [Fiddler](https://github.com/efeslab/fiddler) [P].

### Inferences
- The flash-moe fork's 11.5 tok/s uses K=6 active experts as a runtime setting; if that is below the model's own top-k, it is not an exact result.
- TurboFieldfare's M5 Pro result (24 GB RAM, 14.3 GB model) likely benefits from the OS page cache, so it is not a pure SSD figure.

### Gaps
- No Flint SSD-streaming speed on Apple Silicon was found. oMLX's Flint PR validates correctness only. colibri's Flint figures are for CPU, CUDA and Vulkan (for example 9.9-18.8 tok/s for UD-Q4_K_XL on its CPU test machine, [guide.md](https://github.com/JustVugg/colibri/blob/main/docs/guide.md)).
