# How inference frameworks abstract over MoE architectures (abstraction points for a generic expert-streaming engine)

State: 29 Dec 2026. Method: source read directly (shallow clones, nothing executed); PR/issue text read through GitHub.
Versions: mlx-vlm 0.8.2 (installed) and v0.8.6 `aaa362c` (21 Dec 2026; the repo now resolves to Neywa-Labs/mlx-vlm); mlx-lm main `bd0c171` (16 Dec 2026; last release v0.32.2); MLX v0.32.5; llama.cpp `3e9bf4a` (b13808, 29 Dec 2026); KTransformers `ae67a6b`; vLLM `3673536`; SGLang `493fe05`; Transformers 5.25.0 (installed).
Labels: "scan" = my own regex/AST scan of class definitions, not a hand check of every file. Line counts are `wc -l`.
The installed environment has no `mlx_lm` package; mlx-vlm carries its own copy of the switch layers.

**Three headline findings**
1. A generic version of this idea already ships in mlx-vlm: `mlx_vlm/moe_offload.py` (since 28 Aug 2026, also in the installed 0.8.2). It walks any model and swaps the switch layer for an SSD-backed one, with no per-model engine code.
2. llama.cpp merged the same abstraction: a slot-based expert cache hooked once inside `build_moe_ffn` (7 Oct 2026), and a disk-backed host tier on 28 Dec 2026.
3. Swapping only the switch layer is enough for correct *demand* streaming. It is not enough for engine features that need the router output or the next layer early (prefetch from router input, rolling speculation, layer-major prefill). Those need a second, larger per-model interface.

## 1. mlx-lm / mlx-vlm: shared switch layers, block uniformity, and whether swapping SwitchGLU is enough

### Takeaway
Nearly every MoE model in both libraries calls one shared module with `switch(x, indices) -> [..., K, D]`, while everything around that call (attribute names, router, mixing, layer body) varies. The switch module is therefore the one uniform seam; mlx-vlm's own offloader uses exactly it.

### Cited Findings

**The shared module**
- mlx-lm main: `SwitchLinear`, `QuantizedSwitchLinear`, `SwitchGLU`, `SwitchMLP` now live in `mlx_lm/layers/moe.py` (formerly `models/switch_layers.py`). `SwitchGLU.__call__(x, indices)` sorts routes when `indices.size >= 64` and passes `sorted_indices=do_sort` — [mlx-lm layers/moe.py](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/layers/moe.py)
- mlx-lm models are now packages (`config.py`, `model.py`, optional `layers.py`, `checkpoint.py` with `sanitize`, `kernels.py`), and there is a plug-in registry for models outside the repo — [CONTRIBUTING.md](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/CONTRIBUTING.md), [plugins/discovery.py](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/plugins/discovery.py)
- mlx-vlm's `SwitchGLU.__call__(x, indices, weights=None, shared=None, residual=None)` is wider: a caller may hand over router weights, shared-expert output and residual so they can be fused. Its `MoE` base class only uses that form when `isinstance(self.switch_mlp, SwitchGLU)`; otherwise it calls `switch_mlp(x, indices)` and mixes itself — [mlx-vlm switch_layers.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/switch_layers.py)

**Per-model table** (path of the switch module inside a decoder layer, router, mixing). Read in source unless marked "scan".

| Model (package) | Switch module | Router | Shared / extra parts | What differs |
|---|---|---|---|---|
| Qwen3 MoE (`qwen3_moe`) | `mlp.switch_mlp` | `mlp.gate` = `nn.Linear`, inline | none | softmax, top-k, optional renormalisation |
| Qwen3-Next (`qwen3_next`) (scan) | `mlp.switch_mlp` | inline | `shared_expert` | hybrid: `linear_attn` (GatedDeltaNet), `ArraysCache` |
| Qwen3.5/3.6 MoE (`qwen3_5_moe`) | `mlp.switch_mlp` | `nn.Linear`, inline | `shared_expert` x sigmoid(`shared_expert_gate`) | hybrid: every layer not on `full_attention_interval` is linear attention |
| Qwen4 35B-A3B (`qwen4_moe` on `qwen4_exp`) | `mlp.switch_mlp` | FP32 logits, softmax over top-k | gated `shared_expert` | hybrid, plus hyper-connections around attention and MLP, PLE n-gram embedding, sparse-attention indexer |
| Gemma 4 26B-A4B (`gemma4`, `gemma4_text`) | `experts.switch_glu` (no `mlp.` parent) | separate `router` module (norm, scale, `proj`, per-expert scale) | dense `mlp` runs in parallel with the experts | router sees un-normed `h`, experts see `pre_feedforward_layernorm_2(h)`; GeGLU; layer returns `(h, shared_kv, offset)` |
| gpt-oss (`gpt_oss`) | `mlp.experts` | `mlp.router` (with bias) | none | experts have bias; softmax over top-k |
| GLM-4.5 family (`glm4_moe`) (scan), GLM-4.7-Flash type (`glm4_moe_lite`) | `mlp.switch_mlp` | `mlp.gate` = `MoEGate`, returns `(inds, scores)` | `shared_experts` | sigmoid + correction bias style |
| DeepSeek V3 (`deepseek_v3`) | `mlp.switch_mlp` | `MoEGate`, returns `(inds, scores)` | `shared_experts` | grouped top-k; V4/V4.1 use `ffn` instead of `mlp` (scan) |
| Nemotron-H (`nemotron_h`) | `mixer.switch_mlp` = **`SwitchMLP`** (`fc1`,`fc2`, no gate) | `MoEGate`, returns `(inds, scores)` | `shared_experts`; optional latent down/up projections around the experts | MoE is its own block type "E"; attention and Mamba are separate blocks |
| Mixtral (`mixtral`) | `block_sparse_moe.switch_mlp` | `nn.Linear`, inline | none | softmax over top-k |
| MiniMax M2 (`minimax`) | `block_sparse_moe.switch_mlp` | `nn.Linear`, inline | none | sigmoid + `e_score_correction_bias`, FP32 |
| Granite MoE (`granitemoe`) | `block_sparse_moe.switch_mlp` | `router` returns `(ids, gates)` | none | |
| Flint (`flint`) | `mlp.switch_mlp` | mlx-vlm: method `mlp.route(x)` returns `(indices, weights)`; mlx-lm: inline with a fused `expert_routing` kernel | `shared_expert` | FP32 mixing in mlx-vlm |

Sources: [mlx-vlm models v0.8.6](https://github.com/Neywa-Labs/mlx-vlm/tree/v0.8.6/mlx_vlm/models), [mlx-lm models](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models), e.g. [gemma4_text](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/gemma4_text/language.py), [nemotron_h](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/nemotron_h/language.py), [qwen4_exp layers](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/qwen4_exp/layers.py), [flint mlx-lm](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/flint/layers.py)

- Scan: 74 files under `mlx_vlm/models` (v0.8.6) build switch layers. Exceptions to plain `SwitchGLU` seen in 0.8.2: fused `gate_up_proj` variants (Laguna, MiniMax-M3-VL, Hy-V4, DiffusionGemma), subclasses (Inkling, DeepSeek V4.1), ungated `SwitchMLP` (Nemotron-H, Phixtral), own classes (Moondream3, ZAYA1) — [mlx-vlm models](https://github.com/Neywa-Labs/mlx-vlm/tree/v0.8.6/mlx_vlm/models)
- Qwen4-35B-A3B's config confirms the hard parts: `model_type: qwen4_moe`, 40 layers with 3 linear-attention layers per full-attention layer, `hc_count: 4`, `ple_layer_ids`, 256 experts, top-8, one MTP layer — [config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json)
- `qwen4_moe` exists in mlx-vlm v0.8.6 but not in the installed 0.8.2 (local listing has only `qwen4_exp`); in mlx-lm it is an open PR — [v0.8.6 tree](https://github.com/Neywa-Labs/mlx-vlm/tree/v0.8.6/mlx_vlm/models/qwen4_moe), [mlx-lm PR 2140](https://github.com/ml-explore/mlx-lm/pull/2140)

**Existing generic engine: mlx-vlm `moe_offload`** (977 lines in 0.8.2, 1,024 in v0.8.6, plus 1,027 lines of tests)
- `patch_model` walks the module tree and duck-types: a child with `gate_proj/up_proj/down_proj`, or `gate_up_proj` + `down_proj`, and the right expert count is replaced by `OffloadedSwitchGLU(store, layer_id, quant..., activation=child.activation, biases...)`. Layer id comes from the `layers.N.` part of the path — [moe_offload.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/moe_offload.py)
- It refuses to run if a switch layer exposes no `activation`; the docstring says an inline `silu(gate) * x` "measurably diverged from a real checkpoint's compiled activation" — [switch_layers.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/switch_layers.py)
- Weights: `repack` writes one file per layer, one entry per expert. Fast path is a regex on names; if nothing matches, it runs the model's own `sanitize()` one layer at a time. Some `sanitize()` functions only act when layer 0 is present, so layer 0's tensors are passed along each time — [moe_offload.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/moe_offload.py)
- PR claims for 16 GB M4 mini: Qwen3-30B-A3B-4bit 10.6 GB peak and 14.1 tok/s; gpt-oss-20b 9.8 GB, 20.3 tok/s (authors' own numbers) — [PR 1813](https://github.com/Neywa-Labs/mlx-vlm/pull/1813)
- What it does not do, from reading the code: LRU only, no prefetch or prediction, `np.asarray(indices)` sync in every layer, `mx.stack` copies of selected experts instead of an in-place slot buffer. Nemotron-H's `fc1/fc2` is matched by neither the module check nor the tensor regex — [switch_layers.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/switch_layers.py), [moe_offload.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/moe_offload.py)
- Per-model breakages after launch show where the seam leaks: Gemma 4's nested `experts.switch_glu` path was missed ([d2a1434 / #2213](https://github.com/Neywa-Labs/mlx-vlm/pull/2213)); DiffusionGemma failed because it passes router weights into its expert layer ([issue 2426](https://github.com/Neywa-Labs/mlx-vlm/issues/2426)); Inkling 2 lost layerless tensors and native quantisation ([PR 2892](https://github.com/Neywa-Labs/mlx-vlm/pull/2892))

**mlx-lm: the same idea was proposed and not merged**
- PR 1588 added opt-in `enable_offload(resident_slots, fetch_fn)` to `SwitchLinear`/`QuantizedSwitchLinear` (+739 lines, one file). A tester ran it on GPT-OSS-120B (MXFP4) and Qwen3-235B (affine Q4) without changes. Closed 21 Aug 2026 for lack of review capacity, not on technical grounds — [PR 1588](https://github.com/ml-explore/mlx-lm/pull/1588)
- Its author chose a dict instead of a fixed slot array, because a later eviction in the same call can overwrite a slot already assigned; and reports that `mx.array`s must be built on the thread that runs the model — [PR 1588](https://github.com/ml-explore/mlx-lm/pull/1588)
- The streaming feature request is still open — [issue 1438](https://github.com/ml-explore/mlx-lm/issues/1438)

**What breaks when only the switch module is swapped**
- *Kernel choice depends on the weight tensor's leading dimension.* `GatherQMM` takes the sorted `gather_qmm_rhs` kernel only if `M == 1 && B >= 16 && right_sorted && B / E >= 4`, with `E` computed from the weight's shape. A slot buffer with a different `E` can flip the kernel — [MLX v0.32.5 quantized.cpp L2420-2426](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/quantized.cpp#L2420-L2426)
- mlx-vlm's `SwitchGLU` has a guard for this (`gate_proj.num_experts != self.num_experts` -> sorted only if `indices.size >= 4 * num_experts`). mlx-lm's `SwitchGLU` has no such guard — [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/switch_layers.py), [mlx-lm](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/layers/moe.py)
- Real consequence: mlx-vlm's offloader ran prefill unsorted, so a 3,203-token prompt on Qwen3.8-Flash-Next diverged from the resident model at greedy token 42. After the fix all 200 tokens matched. Merged 9 Dec 2026, so it is **not** in the installed 0.8.2 — [PR 2890](https://github.com/Neywa-Labs/mlx-vlm/pull/2890)
- The fix pads small groups with zero rows to reach the sorted kernel, and pads columns to 64 because an incomplete tile "can yield NaNs" in the sorted NAX kernel (code comment) — [switch_layers.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/switch_layers.py)
- Unquantised `gather_mm` takes its sorted kernel whenever `M == 1 && right_sorted`, with no `B/E` test — [MLX v0.32.5 matmul.cpp L2980](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/matmul.cpp#L2980)
- *Short blocks.* For 2 to 8 positions mlx-vlm computes per position ("decode-equivalent") so that draft verification matches one-token decode — [switch_layers.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/switch_layers.py), [linear.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/linear.py)
- *Lazy evaluation.* An unchunked lazy prefill pins every touched expert in one graph until the final eval; mlx-vlm forces chunked prefill for offloaded models — [moe_offload.py docstring](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/moe_offload.py), [generate/common.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/generate/common.py)
- *`mx.compile`.* Scan of mlx-lm: in MoE models it mostly decorates small pure functions (e.g. `group_expert_select`, activations), which do not enclose the switch call. Kimi K3 additionally compiles a decode core (`mx.compile(self._decode_core)`), which I did not trace — [deepseek_v3 L168](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/deepseek_v3/layers.py#L168), [kimi_k3 L147](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/kimi_k3/layers.py#L147)
- *Loading.* Default loading evaluates all parameters, which materialises the whole expert table; a commenter measured an 18.2 GB spike on Qwen3.6-35B-A3B-4bit and needed `lazy=True` plus dropping the stacked tensors — [issue 1438](https://github.com/ml-explore/mlx-lm/issues/1438)

### Inferences
- Swapping the switch module is sufficient for correct demand streaming on all gated models in the table, Gemma 4 and Qwen4 included, because router, mixing, shared experts, hyper-connections and latent projections stay upstream code. Nemotron-H needs a second, two-projection variant.
- Find the module by type/duck-typing, never by path; paths vary (`mlp.`, `experts.`, `block_sparse_moe.`, `mixer.`, `ffn.`).
- Keep the *original* module's `activation`, bias and `num_experts`, and run the upstream `SwitchGLU.__call__` over substituted weights rather than re-implementing it. That inherits upstream's kernel policy, which is where the known exactness bug came from.
- On mlx-lm models the engine must add its own `B/E` rule. The rule already used locally (compute directly from the pool below 4 x num_experts indices, compact copy above) is the right one and is model-independent once 256 becomes a parameter.
- `isinstance(..., SwitchGLU)` in mlx-vlm's `MoE` base (DeepSeek V4, GLM5-Next) means a non-subclass replacement silently takes the separate-mixing path. Whether that is bit-equal to the fused path is unverified; make the replacement a subclass or test it.

### Gaps
- No execution was allowed, so no claim here about bit-exactness of any specific model is tested.
- I did not audit all 74 files by hand; other models may pass extra arguments as DiffusionGemma does.

## 2. How llama.cpp, KTransformers, Transformers v5, vLLM / SGLang and MoE-Infinity do it

### Takeaway
Every framework converges on two things: normalise expert tensors to one canonical stacked layout at load time, and route all models through one experts operator with flags. Expert placement (cache, CPU, EPLB) is then attached to that operator once.

### Cited Findings

**llama.cpp: one graph function, canonical names, slot cache inside**
- One `build_moe_ffn(cur, gate_inp, up_exps, gate_exps, down_exps, exp_probs_b, n_expert, n_expert_used, type_op, norm_w, w_scale, gating_op, il, probs_in, gate_up_exps, selected_experts_in, ...)`; 79 files in `src/models` use it. Four gating functions (softmax, sigmoid, softmax over top-k, sqrt-softplus), grouped top-k, and a few `arch ==` special cases (Llama 4, GroveMoE, DeepSeek 4.1) — [llama-graph.cpp L2514](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/src/llama-graph.cpp#L2514)
- Odd routers use escape hatches: Gemma 4 passes ready-made logits (`probs_in`), Nemotron-H passes `gate_exps = nullptr`, `LLM_FFN_RELU_SQR` and external router logits, and does its latent projection outside — [gemma4.cpp L409](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/src/models/gemma4.cpp#L409), [nemotron-h-moe.cpp L122](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/src/models/nemotron-h-moe.cpp#L122)
- Canonical names `blk.N.ffn_{gate,up,down,gate_up}_exps`, `ffn_*_shexp`, `exp_probs_b`, and metadata keys such as `expert_count`, `expert_used_count`, `expert_gating_func`, `expert_weights_scale`, `expert_weights_norm` — [llama-arch.cpp](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/src/llama-arch.cpp)
- Because names are canonical, one regex `\.ffn_(up|down|gate|gate_up)_(ch|)exps` places all experts of any model (`--cpu-moe`, `--override-tensor`) — [common.h L1351](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/common/common.h#L1351)
- **MoE cache**: `build_moe_ffn` calls `moe_cache->build_lookup(...)` after expert selection, which returns a `slots` tensor. `build_lora_mm_id` then multiplies with `moe_cache->get_experts(w, il)` indexed by slots, while expert *ids* are still used for biases and scales — [llama-graph.cpp L2060-2090](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/src/llama-graph.cpp#L2060-L2090), [llama-moe-cache.h](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/src/llama-moe-cache.h)
- The cache interface is model-free: a layer is described by its expert tensors plus two booleans (`weight_before_ffn`, `biases`). Implementation 3,798 lines + 148-line header — same header link
- History: first merged 7 Oct 2026 ([#29887](https://github.com/ggml-org/llama.cpp/pull/29887)); disk-backed host tier merged 28 Dec 2026 ([#33248](https://github.com/ggml-org/llama.cpp/pull/33248)). On an M3 Pro 36 GB with Qwen3-30B-A3B Q6_K the PR reports 16.1 tok/s at an 8.9 GiB footprint and 41 tok/s without a cache (earlier loader version)
- A separate SSD-streaming PR is still open (+1,450 lines). A tester there retracted a parity claim: short outputs matched, by ~96 tokens only about 1 in 15 did, while each configuration was deterministic in itself — [PR 25294](https://github.com/ggml-org/llama.cpp/pull/25294)

**Transformers v5: data-driven weight conversion + experts interface**
- `conversion_mapping.py` declares per-family rules, e.g. `mlp.experts.*.gate_proj.weight` + `up_proj` -> `mlp.experts.gate_up_proj` through `MergeModulelist(dim=0), Concatenate(dim=1)`. Many families are one-line aliases ("minimax_m2": "mixtral"; "qwen3_moe", "glm4_moe", "deepseek_v3": "qwen2_moe") — [conversion_mapping.py v5.25.0](https://github.com/huggingface/transformers/blob/v5.25.0/src/transformers/conversion_mapping.py)
- `@use_experts_implementation(is_concatenated, is_transposed, has_bias, has_gate, has_post_expert_norm)` turns an experts class into a dispatcher over a registry (`eager`, `batched_mm`, `grouped_mm`, `deepgemm`, `sonicmoe`). Contract: `forward(hidden_states, top_k_index, top_k_weights)`, i.e. mixing is **inside** the experts module — [integrations/moe.py v5.25.0](https://github.com/huggingface/transformers/blob/v5.25.0/src/transformers/integrations/moe.py)

**KTransformers**
- Old design (now under `archive/`): YAML rules match module name regex and/or class and replace it; the Qwen3-MoE rule replaces both the `mlp` block class and `mlp.experts` with KTransformers operators — [Qwen3Moe-serve.yaml](https://github.com/kvcache-ai/ktransformers/blob/ae67a6b0d5b55a13d557dcd6ee5a8af20e8b7876/archive/ktransformers/optimize/optimize_rules/Qwen3Moe-serve.yaml)
- Current design: `kt-kernel` exposes `KTMoEWrapper(layer_idx, num_experts, num_experts_per_tok, hidden_size, moe_intermediate_size, ..., method=...)`; model variety is reduced to a weight loader that tries a few key layouts (DeepSeek `mlp.experts.{id}.gate_proj`, Mixtral/MiniMax `block_sparse_moe.experts.{id}.w1`, Mistral) — [experts.py](https://github.com/kvcache-ai/ktransformers/blob/ae67a6b0d5b55a13d557dcd6ee5a8af20e8b7876/kt-kernel/python/experts.py), [loader.py](https://github.com/kvcache-ai/ktransformers/blob/ae67a6b0d5b55a13d557dcd6ee5a8af20e8b7876/kt-kernel/python/utils/loader.py)
- In SGLang it plugs in as `KTEPWrapperMethod(FusedMoEMethodBase)`, a 408-line wrapper around any quantisation method that masks CPU expert ids to -1; no model file is involved in that seam — [kt_ep_wrapper.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/kt_ep_wrapper.py)

**vLLM / SGLang**
- vLLM: models build `self.experts = FusedMoEFactory(num_experts, top_k, renormalize, scoring_func, routed_scaling_factor, e_score_correction_bias, activation, has_bias, custom_routing_function | router, shared_experts, gate, ...)`; router, runner and kernels are separate packages — [fused_moe/layer.py](https://github.com/vllm-project/vllm/blob/36735366b89758f294b650bb263e6812f3c41a6b/vllm/model_executor/layers/fused_moe/layer.py), [qwen3_moe.py](https://github.com/vllm-project/vllm/blob/36735366b89758f294b650bb263e6812f3c41a6b/vllm/model_executor/models/qwen3_moe.py)
- vLLM EPLB: a model implements the `MixtureOfExperts` protocol (counts, `moe_layers`, `expert_weights`); generic code moves expert rows and updates a logical-to-physical map — [interfaces.py](https://github.com/vllm-project/vllm/blob/36735366b89758f294b650bb263e6812f3c41a6b/vllm/model_executor/models/interfaces.py)
- SGLang EPLB: the model provides `routed_experts_weights_of_layer: dict[int, list[Tensor]]` and a `ModelConfigForExpertLocation` — [expert_location_updater.py](https://github.com/sgl-project/sglang/blob/493fe054b13d73c28676514464d13b9da01ffef5/python/sglang/srt/eplb/expert_location_updater.py)

**MoE-Infinity**
- Counter-example: it swaps in one hand-written MoE block class per family (`SyncMixtralSparseMoeBlock`, `SyncDeepseekV3MoEBlock`, `SyncQwen3_5MoeSparseMoeBlock`, ...) and has architecture-name branches for expert-id parsing — [model_offload.py](https://github.com/EfficientMoE/MoE-Infinity/blob/main/moe_infinity/runtime/model_offload.py)

### Inferences
- llama.cpp's cache is structurally the closest match to the reader's slot buffer: ids -> slots, one bank per tensor role, bias still indexed by id. It is the design to copy, and also prior art that limits novelty claims about "generic slot buffer + SSD".
- EPLB in vLLM/SGLang is the same indirection (logical expert -> physical row) for a different purpose.

### Gaps
- SGLang/vLLM reviewed at interface level only. MoE-Infinity's README names a registry file (`moe_infinity/common/constants.py`) that returned 404, so its current registration path is unconfirmed.

## 3. What each approach needs per new model, and how much code

### Takeaway
With an operator-level seam the *engine* needs zero to a few lines per model; the large cost is the model definition itself, which an MLX engine gets from upstream. Per-model blocks (MoE-Infinity style) scale worst.

### Cited Findings

| Approach | Needed per new model | Size |
|---|---|---|
| mlx-lm model package | config, layers, model, `sanitize`, test | `qwen3_moe` 393 lines, `mixtral` 284, `gpt_oss` 375, `flint` 382, `deepseek_v3` 614, `nemotron_h` 640, `gemma4_text` 762, `qwen4_exp` 1,104 ([tree](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models)) |
| mlx-vlm model package | same | `qwen3_moe` 335, `qwen3_5_moe` 346 (reuses `qwen3_5`), `gpt_oss` 538, `gemma4_text` 781, `nemotron_h` 1,491, `qwen4_exp` 4,112 ([tree](https://github.com/Neywa-Labs/mlx-vlm/tree/v0.8.6/mlx_vlm/models)) |
| mlx-vlm `moe_offload` on top | normally nothing; the switch layer must expose `activation`, tensors must match the regex or have a `sanitize()` | 0 lines; engine ~1,000 lines ([source](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/moe_offload.py)) |
| llama.cpp | arch enum, tensor map, converter class, graph file | `mixtral`-type MoE small: `qwen3moe.cpp` 165, `openai-moe.cpp` 161, `flint.cpp` 197, `glm4-moe.cpp` 413, `gemma4.cpp` 703, `qwen4exp.cpp` 1,930; MoE cache: 0 lines ([models](https://github.com/ggml-org/llama.cpp/tree/3e9bf4a132b462e7400ad94fc9e012d27633d1df/src/models), [HOWTO](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/docs/development/HOWTO-add-model.md)) |
| KTransformers YAML (archived) | one rule file, plus new operator classes if the block is new | `Mixtral.yaml` 58, `Qwen3Moe-serve.yaml` 94, 8-GPU DeepSeek-V3 733 ([rules](https://github.com/kvcache-ai/ktransformers/tree/ae67a6b0d5b55a13d557dcd6ee5a8af20e8b7876/archive/ktransformers/optimize/optimize_rules)) |
| Transformers v5 conversion | alias or ~15 lines of rules | 1 line for a known layout ([mapping](https://github.com/huggingface/transformers/blob/v5.25.0/src/transformers/conversion_mapping.py)) |
| vLLM / SGLang | full model file | `qwen3_moe.py` 660 / 1,247; `gpt_oss.py` 1,452 / 1,466 ([vLLM](https://github.com/vllm-project/vllm/tree/36735366b89758f294b650bb263e6812f3c41a6b/vllm/model_executor/models), [SGLang](https://github.com/sgl-project/sglang/tree/493fe054b13d73c28676514464d13b9da01ffef5/python/sglang/srt/models)) |

### Inferences
- A sensible target for the reader is a declarative spec per family (tens of lines), read from config and the module tree where possible: MoE layer ids, expert count, top-k, module accessor, tensor name patterns, quantisation per role.

### Gaps
- Line counts include licence headers, vision parts and MTP code, so they compare orders of magnitude only.

## 4. Router scoring, shared experts, hybrid recurrent layers, and drafting rollback

### Takeaway
Router and shared-expert differences are avoided by leaving them in model code. Recurrent state is the real obstacle for drafting: mlx-lm refuses it, while mlx-vlm and llama.cpp have solved it with bounded per-token state records.

### Cited Findings
- mlx-lm: `can_trim_prompt_cache` requires every cache to be trimmable; `ArraysCache` inherits `is_trimmable() -> False`; speculative generation raises "Speculative decoding requires a trimmable prompt cache" — [cache.py](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/cache.py), [generate.py L553](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/generate.py#L553)
- Two open mlx-lm PRs address this area: "Trimmable ArraysCache alternative" and "New cache API" (titles only, not reviewed) — [PR 1821](https://github.com/ml-explore/mlx-lm/pull/1821), [PR 2135](https://github.com/ml-explore/mlx-lm/pull/2135)
- mlx-vlm (already in 0.8.2): `start_speculative_cache(caches, length)` returns a transaction with `commit(lengths)` / `abort()`. `ArraysCache.start_speculation` records per-token recurrent states, or views into a causal window; rotating caches record incoming KV and replay the accepted prefix; plain KV caches are trimmed — [cache_state.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/speculative/cache_state.py), [cache.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/models/cache.py)
- This is cooperative: model operators must call `update_recurrent` / `update_window` for states to be recorded (docstring) — same cache.py
- llama.cpp keeps `n_rs_seq` recurrent-state snapshots; `seq_rm` rolls back only within the last micro-batch, is single-use, and returns false otherwise — [llama-memory-recurrent.cpp L207](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/src/llama-memory-recurrent.cpp#L207)
- Shared experts: resident everywhere examined. mlx-vlm's planner keeps any tensor whose name contains `shared_expert` (and `mtp.` since v0.8.3 or later) resident; llama.cpp gives them a different suffix (`_shexp`) — [moe_offload.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/moe_offload.py), [llama-arch.cpp](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/src/llama-arch.cpp)
- Router scoring: llama.cpp uses an enum from GGUF metadata; vLLM uses a `scoring_func` string or a custom router object; mlx-vlm's offloader does not touch the router (links in section 2 and 1)

### Inferences
- For Qwen3.5/3.6/4 (3 of 4 layers recurrent), any "discard and redo a token" feature needs snapshots. For a one-token redo, keeping the previous `ArraysCache` arrays suffices because MLX arrays are replaced, not mutated, in `cache[i] = value`; this is cheap but must be checked per model.
- Reusing mlx-vlm's transaction API is better than writing a separate rollback per cache type.
- Gemma 4's sliding/full mix and KV sharing between layers mean "front" must also carry `shared_kv` and `offset`.

### Gaps
- I did not verify which mlx-vlm hybrid models call the recording hooks correctly.

## 5. How correctness is checked when a model or engine path is added

### Takeaway
Across frameworks, adding a model is checked by tolerance or by reading generated text; bit-exactness is not the norm. mlx-vlm's offloader now tests bit-equality for the switch block, but only after a tolerance test had let a real divergence through.

### Cited Findings
- mlx-lm: PR template asks for a pasted generation, and a Transformers reference output if CUDA is available; unit tests check shapes and cache behaviour, mostly with `allclose` where paths differ — [new_model.md](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/.github/PULL_REQUEST_TEMPLATE/new_model.md), [test_models.py](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/tests/test_models.py)
- mlx-vlm offload tests: general parity allows **2 % relative error**; `test_switch_glu_prefill_is_bit_exact` (added by PR 2890) uses `mx.array_equal` for affine, nvfp4 and dense, and 11 of its 18 cases failed before the fix. PR 1813 had claimed "bit-identical" output — [test_moe_offload.py](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/tests/test_moe_offload.py), [PR 2890](https://github.com/Neywa-Labs/mlx-vlm/pull/2890), [PR 1813](https://github.com/Neywa-Labs/mlx-vlm/pull/1813)
- The same file keeps a registry of every swappable block type, "so a differently shaped one cannot reach the swap without a parity test", using tiny random models
- llama.cpp: `test-llama-archs` builds small random models per architecture and compares logits with the CPU, limit NMSE 1e-4 (5e-4 for one arch), including MoE-cache configurations with eviction and a host tier; model conversion has a logits/NMSE comparison script — [test-llama-archs.cpp L1766](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/tests/test-llama-archs.cpp#L1766), [model-conversion README](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/examples/model-conversion/README.md)
- vLLM: two levels, `check_outputs_equal` (same text as HF) and `check_logprobs_close` (each side's tokens in the other's top-k); optional for merging — [tests.md](https://github.com/vllm-project/vllm/blob/36735366b89758f294b650bb263e6812f3c41a6b/docs/contributing/model/tests.md)
- SGLang: reference and SGLang runs "should give the same text output and very similar prefill logits" — [support_new_models](https://docs.sglang.io/supported_models/extending/support_new_models.html)

### Inferences
- Bit-exactness is feasible here because the reference is the same library with all experts resident, not another framework. The useful pattern is the tiny-random-model test per architecture (cheap, no checkpoint), covering index counts on both sides of 64 and of 4 x num_experts, block lengths 1, 2-8 and 9+, each quantisation mode, eviction, plus one real-checkpoint golden run per supported model.

### Gaps
- No framework publishes a bit-exact guarantee per supported model that I could find.

## 6. Judgement: which pattern fits an MLX expert-streaming engine

### Takeaway
Use two levels: (A) a generic switch-module swap with a canonical expert store, which serves any model; (B) an optional small "split layer" adapter per family for the features that need the router early.

### Cited Findings
- (A) is proven generic in two codebases: [mlx-vlm moe_offload](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/moe_offload.py) and [llama.cpp moe-cache](https://github.com/ggml-org/llama.cpp/blob/3e9bf4a132b462e7400ad94fc9e012d27633d1df/src/llama-moe-cache.h).
- Local code read (read-only): `runtime/mlx/cached.py` already follows (A): `CachedSwitchGLU` replaces `mlp.switch_mlp`, with one slot tensor per weight role shared by all layers. `runtime/mlx/branch.py` hard-codes one model's layer body in `_front` / `_finish` (attribute names, `mlp.route`, FP32 mixing, `shared_expert`). No URL; local files in the reader's repository.

### Inferences
**Level A, needed for every model (little or no per-model code)**
1. Discovery: walk modules, match on switch-layer type/shape, take layer id from the path, read expert count, shapes and quantisation per role from the module and config.
2. Store: map checkpoint tensors to `(layer, expert, role)`. Use the model's own `sanitize()` output names as the canonical form. Roles must be a list from the model (`gate/up/down`, fused `gate_up`, or `fc1/fc2`), each with `weight/scales/biases`.
3. Slot pool: one pool per distinct shape + quantisation signature. A single pool works only if all layers match; mixed per-layer or per-projection bits need several.
4. Compute: call the original switch module's code over pool weights with remapped indices; expert bias stays resident and indexed by expert id.
5. Kernel policy: parameterise the existing `4 x 256` rule by `num_experts`.

**Level B, only for prefetch-from-router-input, rolling speculation, early graph building, layer-major prefill**
- Interface per family: `front(layer, state) -> (indices, carry)` and `finish(layer, carry, routed) -> state`, where `carry` is opaque (Gemma 4: un-normed `h`, dense-branch output, router weights, `shared_kv`, `offset`; Qwen4: hyper-connection state and `inject`; Nemotron-H: residual, and `front` may span several non-MoE blocks).
- About one adapter per family rather than per model: "standard pre-norm + `mlp`" (Qwen3 MoE, GLM, DeepSeek V3, Mixtral, MiniMax, gpt-oss, Flint), Gemma 4, Qwen3.5/3.6 hybrid, Qwen4 hyper-connected, Nemotron-H. My estimate is 30 to 100 lines each; no source for this.
- Risk: an adapter duplicates upstream layer code and can drift on upgrades. Test `finish(front(x))` for bit-equality with the upstream layer on a tiny random model.
- Alternative without duplication: run the unmodified upstream layer and suspend inside the switch call (generator/greenlet/thread). It would give "front" and "finish" for free, but MLX arrays and streams are thread-bound (reported in [PR 1588](https://github.com/ml-explore/mlx-lm/pull/1588)), so threads are risky; I found no framework doing this. Untested idea.

**Not recommended**: YAML class injection (KTransformers has archived it) and hand-written MoE blocks per model (MoE-Infinity), because both grow with every family; and one universal `build_moe_ffn` for MLX, because re-implementing routers would put bit-exactness against upstream at risk.

**Order of difficulty (inference from section 1)**: Qwen3 MoE, Mixtral, GLM-4.x, MiniMax (easy) -> gpt-oss (bias, `experts` path) -> Gemma 4 (own adapter, GeGLU, parallel dense branch) -> Qwen3.5/3.6 (recurrent rollback) -> Nemotron-H (`SwitchMLP`, latent experts, Mamba) -> Qwen4 35B-A3B (all of the hybrid issues plus hyper-connections and PLE, and an mlx-vlm upgrade from 0.8.2).

### Gaps
- Speed of a generic Level A alone versus the full engine is unknown; no published comparison isolates it.
- An mlx-vlm upgrade changes kernels in the short-block path, so existing golden outputs would need to be re-recorded; the effect was not assessed.
