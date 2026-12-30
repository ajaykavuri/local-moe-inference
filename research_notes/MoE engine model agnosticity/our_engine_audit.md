# Audit: how tied is our expert-streaming engine to Flint?

Read-only audit, 2026-12-29, of the working tree on branch `gpu-handoff` (HEAD `b15ca2f`, uncommitted changes included). Nothing was run: no tests, MLX, GPU or checkpoint. All paths are relative to the repo root; `file:line` is the source. `mlx_vlm/...` means the installed library, `.venv/lib/python3.13/site-packages/mlx_vlm/` (version 0.8.2). Line counts are non-blank physical lines, counted with a script over the ranges named; docstrings and comments are included, so they are upper bounds on code.

Classes used below: **(a)** already generic · **(b)** generic after parameterising · **(c)** needs a per-model implementation · **(d)** trained, calibrated or measured artefact that must be redone per model.

## 1. What does the adapter cover, and where does Flint leak out of it?

### Takeaway
There is no adapter interface, only a checkpoint reader (`FlintSpec`). It covers static facts (layer map, expert byte ranges, quantisation). Everything that *runs* the model re-implements Flint's forward pass outside `adapters/`, in five separate places. The cache, I/O and packing layers are clean.

### Cited Findings

**What the adapter has**
- `FlintSpec` holds layer types, dense/MoE layers, expert count, top-k, score function, shared-expert count, routed tensor extents and quantisation — [adapters/flint/spec.py:37-107](adapters/flint/spec.py). It has no forward, router, cache, head or module-access method.
- It is hard-wired to one on-disk layout: roles `gate_proj/up_proj/down_proj` × `weight/scales/biases` (spec.py:18-20); names `model.layers.N.mlp.switch_mlp.*`, `mlp.gate.weight` (21, 81, 138-159); `model_type == "flint"` (120); top-level config keys (123-124, 172-180); exactly one of "dense MLP" or "switch MLP" per layer (139-142).
- 32 Python files import `adapters.flint`; `configs/flint.yaml` appears as a default on 51 lines in 45 files (grep count).
- Model-structure names (attention, norms, router, expert projections, head, `mlx_vlm`) appear on 141 lines of `runtime/`, 10 of `prefetch/`, 3 of `traces/`, 35 of `benchmarks/`, 52 of `tests/`, and **0 of `storage/` and `cache/`** (grep count).

**Component table**

| component | class | what ties it to Flint |
|---|---|---|
| `cache/manager.py`, `cache/policies.py`, `cache/sim.py` core | a | Keys are `layer*E + expert`; layers and E are arguments (manager.py:111-141). Assumes every expert has the same byte size (docstring, 3-4) |
| `storage/io/aio.py` | a | Works through `store.read_into` only |
| `storage/io/store.py` | a | Driven by the manifest's roles, shapes and dtypes (77-90) |
| `storage/safetensors_header.py`, `common/*` | a | – |
| `storage/packer/pack.py` | a, two lines b | Any role list; one uniform layout for all layers (39-55). Output directory is named `flint-<rev>` (237-241) |
| `storage/manifest/build.py` | b | Imports `ROUTED_ROLES`, `FlintSpec` (22, 77, 88, 109). Only stacked `[E, ...]` tensors |
| `runtime/mlx/cached.py`: `SlotPool`, `CacheRuntime`, waiting, resize | a | E, layers, top-k come from the spec. Uniform experts enforced (46-52) |
| `cached.py`: `CachedSwitchGLU`, `apply` | c | Three named projections, always `weight/scales/biases` (588-600); builds mlx-vlm's `SwitchGLU` itself (603-619) |
| `runtime/mlx/budget.py` | a, constants b/d | Logic uses only sizes; min/max/threshold values are for this Mac and Flint (36-49) |
| `runtime/mlx/engine.py` | b + c | `lm.model.layers[l].mlp.switch_mlp` (135-147); the head (237-239); `cache[0].offset` (271) |
| `runtime/mlx/prefill.py`: buffers, reads | a | `StageBuffers` needs only E and the store (62-161) |
| `prefill.py`: `LayerMajorPrefill.run` | c | Re-implements Flint's decoder layer and MoE sum (227, 236-253, 306-319) |
| `runtime/mlx/branch.py` | control a, pieces c | `_front`, `_finish` re-implement the layer (68-92) |
| `runtime/mlx/gated.py`: kernels, `drive`, `_serve` | a, limits b | `drive(front, finish, x)` already takes the model pieces as callables (153-175); only `step`/`undo` borrow Flint's (177-186) |
| `runtime/mlx/speculative.py`: loop, `Stopper`, `CopyDrafter` | a | – |
| `speculative.py`: exact forward, `HeadStart`, `block_forward` | c | Re-implements attention from `q_proj/k_norm/softmax_offset/rope` (101-117) and the block (120-236) |
| `speculative.py`: `SelfDrafter`, `StallDrafter` | c | `_resident_moe` re-implements Flint's router (395-405) |
| `speculative.py`: `DFlashDrafter` | c + d | A model trained for Flint (292-356) |
| `runtime/mlx/routing.py` | c | Wraps a `route()` method on `layer.mlp` (20-46) |
| `runtime/mlx/kv.py` | codecs a, glue c | Patches `mlx_vlm.models.flint.language` (189-205); assumes every layer has `self_attn.window_size` (216-232). All formats were rejected, so this can stay Flint-only |
| `runtime/mlx/layerstream.py` | c, small | Tensor prefix and `self_attn.window_size` (47-71) |
| `prefetch/activation.py` | score c, rest a | `sigmoid(z) + bias` is Flint's ranking (59-61, 96-97, 153-164) |
| `prefetch/ngram.py` | a (code), d (tables) | E ≤ 256 uses one byte per id, larger falls back to two (84) |
| `traces/collect.py`, `golden.py`, `pack.py` paths | b | Directory names contain `flint-` (collect.py:26, golden.py:34, pack.py:241) |
| `traces/schema/validate.py` | b | Requires router weights to sum to 1 ± 1e-3 (60-61) |

**The forward pass exists five times outside the library**: `prefill.py:236-319`, `branch.py:68-92`, `speculative.py:101-145` with `188-236`, `speculative.py:395-405`, and `speculative.py:503-540`. The MoE sum alone (float32 cast, weighted sum, cast back, shared expert) is written at `prefill.py:312-314`, `branch.py:89-91`, `speculative.py:131-132` and `404-405`.

**Traps that would give wrong results rather than a crash**
1. **Activation is not copied from the model.** `CachedSwitchGLU` and `OffloadedSwitchGLU` construct `SwitchGLU(input_dims, hidden_dims, 1)` with the default SiLU gating (cached.py:609, offload.py:122). Gemma 4's experts use `GeGLU` ([mlx_vlm/models/gemma4_text/language.py:97-116](mlx_vlm)). mlx-vlm's own offloader refuses a layer whose activation is not declared, for this reason (mlx_vlm/moe_offload.py, `patch_model`).
2. **The predictor reads the expert input, assuming it equals the router input** (cached.py:468; `Front.x` is "router (and expert) input", branch.py:54). In Gemma 4 they differ: the router sees `h`, the experts see `pre_feedforward_layernorm_2(h)` (gemma4_text/language.py:308-310). It would only hurt prefetch accuracy, not outputs.
3. **The head is applied to a float32 hidden state** (engine.py:239, 367; speculative.py:642). That copies Flint's `LanguageModel.__call__`; another model may not cast, may tie the head to the embeddings, or may cap the logits (Gemma 4 does the last two when configured: gemma4_text/language.py:553-558).
4. **Quantisation is taken from the first MoE layer for all layers** (engine.py:135). Different bit widths would change shapes and be refused by `SlotPool` (cached.py:49-51), so this fails loudly in most cases.

**Smaller hard-coded limits**
- Gates allow at most 8 tokens × top-k = 64 routes, so **top-k ≤ 8**; at most 65,536 slots (gated.py:37-38, 89-90). Prediction memory covers 4 layers ahead (94).
- `engine.py:272` does `set(config["eos_token_id"])`; a plain integer raises `TypeError`, and the line meant to handle it (273) is never reached. `speculative.py:590-591` handles it.
- `1_376_256` (expert bytes) is a default or constant in `cache/tune.py:50`, `cache/sim.py:179`, `cache/lookahead.py:34`, `prefetch/offline_eval.py:219`, `prefetch/savings.py:83`, `prefetch/residency_runs.py:26`, `prefetch/lookahead_savings.py:35`. `256`, `47` and `6` are hard-coded in `cache/lookahead.py:100,128,131,202,208`, `cache/tune.py:17`, `prefetch/cutoff.py:63`, `prefetch/lookahead_savings.py:35`, `prefetch/draft_experts.py:245`, `benchmarks/latency/lookahead_ab.py:23`. These are offline tools, not the engine.
- `prefetch/activation_eval.py:179` asserts that the n-gram result equals the number stored for Flint, so it stops on any other model.
- `capture_tokens = 2047` (prefill.py:191) is the DFlash-2 drafter's window.

**Fast reads depend on alignment that Flint happens to have.** Each of Flint's nine expert pieces is a whole number of 16 KiB pages (weights 24 pages, scales and biases 2 each: `storage/manifest/flint-b1c3058.json`), and the expert is 84 pages (pack.py:6-7). A read into misaligned memory costs about 1.4 ms instead of 0.42 ms per expert (store.py:27-29). The packed format adds no padding (pack.py:51-55, 208).

### Inferences
- The engine is closer to generic than the import count suggests: the hard systems part (cache, pins, I/O, staging, gates, budget) takes model pieces as data or callables. The model-specific part is one thing, repeated: "run layers up to the next router" and "finish the layer after the experts".
- For another model the alignment property must be checked per role. If it fails, either pad the pool rows and packed file, or accept slower reads. No code handles this today.
- Without gates, rolling guesses, drafting, layer-major prefill, KV compression and route recording, the normal decode path already goes through the *native* model with only the expert module swapped (engine.py:302, 321; cached.py:463-486). That is a cheap first target for a new model.

### Gaps
- I did not open every benchmark script in full; `benchmarks/ane/*` and the report generators were only searched. They are Flint experiments, not engine code.
- The spec file `02_moe_local_inference_system.md` named in the README is not in the repo.

## 2. Exactness: what depends on Flint, what must be re-proved, and what do recurrent layers break?

### Takeaway
The exactness *rules* are partly properties of MLX and partly of Flint's layers. Each new model needs its own one-row-versus-many-rows proof on real weights. Recurrent layers (Mamba, Gated DeltaNet) do not break expert streaming or layer-by-layer prefill, but they break everything that takes tokens back.

### Cited Findings

| mechanism | rests on | must be re-proved for a new model |
|---|---|---|
| Slot remapping with `num_experts` kept at the full count (offload.py:7-11, cached.py:11-17) | mlx-vlm's `SwitchGLU` and MLX's `GatherQMM` kernel choice; threshold is `4*E` indices (cached.py:186, 577), already computed from E | Yes, per (hidden, intermediate, E, top-k, bits, mode). Current tests fix 2048/512/256/6/3-bit (tests/test_slot_exactness.py:19, test_pool_exactness.py:17) |
| Layer-major prefill | Each kernel gets the same shapes and inputs; experts stay at row e of `[E, ...]` (prefill.py:18-21) | Mostly by construction, if the layer pieces are the native ones |
| Router called one token at a time (speculative.py:120-127) | Flint's BF16 router rounds differently for several rows, in 0.2% of (token, layer) pairs | Yes. A quantised router behaves differently from a BF16 one |
| `RowLinear` (31-65) | One-row and many-row quantised products use different kernels | Rule is general, coverage is not: it converts only `nn.QuantizedLinear` (57) |
| Attention token by token (101-117, 141-145) | Flint's q/k norms, per-head sink, optional RoPE, sliding window | New code per attention type |
| `Rollback` (73-98), `branch.rollback` (39-44) | Caches with `keys/values/offset/_idx` and `trim` | Holds for `KVCache`/`RotatingKVCache` only |
| Expert sum in float32 (131-132) | Flint's block | New code per block; order and dtype matter for the bits |
| Norms and experts unchanged by batching | Checked on real Flint weights for 2-8 rows, layers 2, 21, 48 (tests/test_speculative.py:194-227) | Yes |

- Layers `RowLinear` would miss in other models: an unquantised `nn.Linear`, such as a BF16 `shared_expert_gate` (Qwen 3.5 MoE has one: mlx_vlm/models/qwen3_5_moe/language.py:30), and a head tied to the embeddings (`embed_tokens.as_linear`).
- mlx-vlm 0.8.2 takes a separate path for 2-8 rows in `SwitchGLU.__call__` that is written to match one-row results (switch_layers.py:347-389, `DECODE_BLOCK_SIZE = 8` in linear.py:12). Our claim that experts are row-exact depends on it, and on the installed version.
- Some mlx-vlm blocks pass router weights and the shared expert *into* the expert module, which can then use fused kernels, but only if the module is a real `SwitchGLU` (switch_layers.py:436-452). Our replacement is not one, so it takes the unfused path.

**What recurrent layers break** (Qwen 3.5/4 use Gated DeltaNet in most layers; Nemotron-H uses Mamba-2)
- `kv.make_kv` reads `layer.self_attn` for every layer (kv.py:220-224): a crash on a recurrent layer. The same assumption is in prefill.py:240, branch.py:75, speculative.py:144, 517, layerstream.py:63.
- `cache[0].offset` as the conversation position (engine.py:271): Qwen's first layer has an `ArraysCache` with no `offset` (mlx_vlm/models/qwen3_5/language.py:2046-2047).
- Undoing a token by `trim(1)` (branch.py:39-44, gated.py:182-186): a recurrent state has absorbed the token and cannot be trimmed. This hits rolling guesses, the gates' fallback after a timeout, and every rejected draft.
- `_snapshot` reads `c.keys[:]` (speculative.py:68-70); `StallDrafter` copies `keys`/`values` (481-484).
- One-row and many-row arithmetic differ by design in Gated DeltaNet: one token uses a separate convolution routine in float32, several tokens use `nn.Conv1d` (qwen3_5/language.py, `Qwen3_5GatedDeltaNet.__call__`, `S == 1` branch).
- Nemotron-H breaks the layer shape too: one block is *either* Mamba, attention, MLP *or* MoE, with one norm; caches exist only for some blocks, so `kv[i]` is not layer i's cache; its experts are a two-matrix `SwitchMLP`, optionally in a smaller latent space (mlx_vlm/models/nemotron_h/language.py:335-480).

**What still works with recurrent layers**
- Expert cache, I/O, packing, n-gram prefetch, gates (as long as none times out).
- Layer-major prefill: chunks pass each layer in order (prefill.py:239), so the state is carried correctly, given the right mask and cache.
- mlx-vlm already has the missing piece: `ArraysCache.start_speculation / commit_speculation` keeps the recurrent state after each token of a block, and `speculative/cache_state.py` combines that with trimming for attention caches.

**Block differences visible in the installed library**

| | Flint | Qwen 3.5 MoE | Qwen 4 (`qwen4_exp`) | Gemma 4 MoE |
|---|---|---|---|---|
| router | sigmoid, normalised, `route()` method | softmax, inline in `__call__` | inherits 3.5 | own module: scaled RMS norm, softmax over the top-k, per-expert scale |
| beside the experts | shared expert added | shared expert × sigmoid gate | same | a full dense MLP in the same layer, extra norms around both |
| expert path | `mlp.switch_mlp` | `mlp.switch_mlp` | `mlp.switch_mlp` | `experts.switch_glu`, GELU gating |
| residual | `h + out` | `h + out` | gated multi-stream residual; some layers also need token ids | `h + norm(out)`, then × layer scalar |
| mixer | attention (sliding/full) | Gated DeltaNet + attention | Gated DeltaNet + sparse attention with its own cache | attention; some layers may reuse another's keys and values |

Sources: mlx_vlm/models/flint/language.py:84-140; qwen3_5_moe/language.py:15-94; qwen4_exp/language.py:1201-1205, 1513-1568; gemma4_text/language.py:67-126, 232-338.

### Inferences
- For recurrent models the safest exact route is the one used for attention today: run the mixer one token at a time and keep the state after each. Rollback then means choosing the state after the last accepted token. This is untested.
- `Front` must become an opaque state, not "one hidden vector plus `h + out`". Qwen 4's residual and token-id inputs, and Gemma 4's shared keys and values, do not fit the current fields (branch.py:47-57).
- Gemma 4's block shape seems the easier port for drafting (no recurrent state); Qwen's block is closer to Flint's but its mixer is not.

### Gaps
- Whether mlx-vlm's multi-row paths for Qwen 3.5/4, Gemma 4 or Nemotron give one-row bits on real weights: needs a run.
- Whether the installed `qwen4_exp` is the architecture of "Qwen 4 35B-A3B", and the real sizes (hidden, E, top-k) of the named checkpoints: none is in the local HF cache, and this audit did no web research.

## 3. Per-model artefacts: work, size and time, according to the documentation

### Takeaway
Nothing trained carries over. On Flint the full set is roughly 20 GB on disk and a few hours of machine time, most of it golden tests and tuning runs. Only three items are needed for correct output: spec, manifest, golden reference. The rest buys speed.

### Cited Findings

| artefact | made by | size for Flint | time documented | needed for |
|---|---|---|---|---|
| Expert manifest | `storage.manifest.build` | 0.4 MB | not documented | running |
| Packed expert files | `storage.packer.pack` | 16.56 GB (L·E·expert bytes); refuses unless 10 GB stay free (pack.py:36) | not documented | speed: 0.45 against 1.59 ms per cold read (reports/sprint2_cache_policies.md, sprint1_baseline.md) |
| Golden reference, 20 prompts | `benchmarks.correctness.golden make` | 9.4 MB (with the 32k case) | sum of generation times in the manifest: 44 s, loading excluded; needs the whole model in RAM with a raised limit | proving exactness |
| Layer-streaming cross-check, 5 prompts | `golden crosscheck` | – | 747 s (tests/golden/flint-b1c3058/crosscheck_e0ref.json) | proving; the fallback if the model does not fit |
| Golden tests | `pytest -m golden` | – | "~85 min" (README.md:59); runs/h3_golden_final.log shows 55 min for 164 tests; there are 284+ now (reports/sprint4_drafting.md) | proving |
| Route traces, 111 requests | `traces.collect` | 58 MB | not documented | all tuning |
| Router inputs | `traces.router_inputs` | 3.4 GB | ~20 min (README.md:32) | look-ahead maps |
| One-layer predictor maps | `prefetch.activation_eval` | 94 MB file, ~49 MB in RAM | ~2 min (README.md:33) | prefetch |
| Look-ahead maps and calibration | `prefetch.lookahead_eval` | 482 MB file (8 layers ahead); ~49 MB in RAM per layer ahead | ~15 min, ~6 GB RAM (lookahead_eval.py:3) | best prefetch |
| Look-ahead cut-offs, prefetch width, reader count | validation runs | constants in `spec_ab.py:34` | part of benchmark sessions; `h3_3_activation_prefetch.sh` ~55 min | best prefetch |
| Prompt popularity table | `traces.popularity` | 24 KB | not documented (from traces, offline) | prefill read order; optional (prefill.py:175) |
| Cache policy parameters | `cache.tune` | 2 KB | not documented (simulator) | speed; TinyLFU has defaults |
| Draft model | someone else's: `incoai/Flint-DFlash2` | 428 MB in RAM (reports/sprint4_drafting.md) | training is outside this project | drafting |
| Stopping rule | `spec_ab` on validation, then `spec_calibrate` | 2 KB; one entry per drafter, cache size and engine setting (configs/spec_stopper.json) | not documented | drafting |
| Budget thresholds | pressure sessions | constants (budget.py:36-49) | ~25 min per session; 8 sessions so far (reports/sprint3_adaptive.md) | mostly per machine, not per model |
| Gate settings (`lead=3`, spin limit) | benchmarks | constants | not documented | per machine; recheck |

- Value of these artefacts on Flint, ms per token: prefetch 94.7 → 71.0 at 3.3 GB (sprint3_predictors.md); gates 43.0 → 35.3 at 8.3 GB; gates with drafting 31.4 (gpu_handoff.md).
- An **untrained** predictor exists: running the next layer's router early finds 85% of the experts in 8 guesses, against 91% for the trained maps and 60% for the best n-gram table (sprint3_predictors.md). It was never measured in the engine.
- mlx-vlm 0.8.2 ships drafter code for other families, among them `qwen3_5_mtp`, `qwen4_exp_mtp`, `gemma4_dflash`, `gemma4_assistant`, `nemotron_h_mtp` (directory listing of mlx_vlm/speculative/drafters).
- The working copy of `reports/gpu_handoff.md` still contains `TESTS_PLACEHOLDER`: golden tests for the gated engine are not documented as passed.

### Inferences
- Size formulas for planning: packed store = L·E·b; prompt buffers = 2·E·b (0.70 GB for Flint); maps = L·E·hidden·2 bytes per layer ahead.
- The untrained lens is the natural default for a new model: no traces, no training, and the router matrices are already in memory. It assumes the router is one matrix product, so Gemma 4's normalised router needs its own feature function.
- Ranking by `sigmoid(z)` can tie when logits are large (float32 reaches exactly 1.0). For softmax routers the raw logits give the right order. The confidence calibration is fitted on sigmoid margins (activation.py:153-164), so it is tied to the score function.

### Gaps
- Packing time, trace-collection time, `cache.tune` time and calibration time are not written down anywhere I found.
- Whether any draft model exists for a given checkpoint: web question, not covered here.

## 4. What do the tests assume?

### Takeaway
The synthetic suite is a good harness for a second model, because it compares the engine with the library's own resident model. It is wired to one builder with friendly dimensions.

### Cited Findings
- `flint-tiny`: 6 layers (1 dense, 5 MoE), 16 experts, top-2, hidden 256, 33-token window, vocabulary 512, 3-bit experts, BF16 router, attention sinks (synthetic/flint_tiny.py:18-53). It uses mlx-vlm's Flint classes directly (69-77).
- Fixtures `tiny_ckpt/tiny_spec/tiny_manifest/tiny_engines` and `real_spec/real_manifest` are hard-wired to Flint (tests/conftest.py:12-60).
- Vocabulary 512 is written into prompt generation in most synthetic tests (e.g. test_correctness_synthetic.py:24, test_kv.py:132, test_layer_prefill.py:21).
- Direct module access: `.mlp.gate`, `.mlp.expert_bias`, `.mlp.switch_mlp._inner`, `.self_attn.window_size` (test_activation.py:39-41, test_lookahead.py:24-26, test_router_inputs.py:18-30, test_memory_leaks.py:55-56, test_cached_engine.py:86, test_layer_prefill.py:236, test_kv.py:105).
- Real-weight tests name Flint's layers and shapes: test_spec.py:15-29, test_layer_slice.py, test_speculative.py:194-254 (layers 2/21/48, hidden 2048, a recorded trace path).
- Model-independent already: `tests/cache/*`, `tests/io/*`, `tests/storage/*`, `test_ngram.py`, `test_savings.py`, `test_pressure_workload.py`, apart from the shared fixtures.
- Several tests are negative controls that fail if MLX's kernel choice changes (test_slot_exactness.py, test_pool_exactness.py, test_speculative.py:216, 254).

### Inferences
- Parameterising the fixtures over `[flint-tiny, <model>-tiny]` would reuse most synthetic tests. A new tiny model must keep: multi-chunk prompts, a filled sliding window, partial caches, and top-k × chunk crossing the `4*E` threshold.
- 16 experts are easy to cache fully and hide capacity bugs; top-8 models need a tiny config with more experts.

### Gaps
- None of this was executed, so I cannot say which tests pass on the working tree today.

## 5. Effort by component, in lines

### Takeaway
About 790 non-blank lines carry Flint knowledge in the non-test code, 637 of them in `runtime/` (23% of its 2,799). Drafting accounts for half of the runtime share.

### Cited Findings

| place | lines | action |
|---|---|---|
| `adapters/flint/spec.py` (18-21, 80-85, 110-114, 117-184, 191-198) | 86 | split into generic spec + Flint loader |
| `offload.py` construct and bind (117-134, 153-165) | 30 | one shared expert-kernel object |
| `cached.py` construct and bind (588-600, 603-626) | 34 | same |
| `cached.py` pool typing, predictor glue (46-63, 440-443, 570-573) | 26 | parameterise |
| `engine.py` module swap, names, head, offsets | 32 | call the adapter |
| `prefill.py` layer body (227-228, 236-253, 306-319, 322) | 36 | call the adapter |
| `branch.py` pieces (39-44, 68-92, 124, 167, 175-177) | 34 | move to the adapter |
| `gated.py` step/undo (177-186) | 9 | call the adapter |
| `routing.py` hook (20-46) | 21 | record from the front step instead of patching |
| `layerstream.py` (31-33, 47-71) | 24 | call the adapter |
| `kv.py` attention patch and cache construction | 66 | cache construction to the adapter; compression stays Flint-only |
| `speculative.py` exact forward (31-236) | 169 | adapter; of these `RowLinear` 26 and `Rollback` 26 stay shared after generalising |
| `speculative.py` self and stall drafters | 96 | leave Flint-only (both lost to DFlash-2) |
| `speculative.py` `DFlashDrafter` | 55 | drafter plug-in |
| `speculative.py` loop | 5 | call the adapter |
| `prefetch/` gates and score function | 32 | adapter |
| `traces/router_inputs.py` tap (22-30, 43-62) | 25 | adapter |
| three path functions | 10 | use the adapter's name |
| **total** | **790** | |

- For scale, non-blank lines per directory: runtime 2,799; storage 731; cache 1,101; prefetch 1,707; traces 791; common 360; tests 3,394; benchmarks 4,423.
- Tests: 52 lines touch model internals; the tiny builder is 80 lines.

### Inferences
- A second model needs roughly a spec loader (~90 lines), a forward adapter (~70-170, depending on whether drafting is wanted), and a tiny builder (~80). These are extrapolated from Flint's counts, not measured. Recurrent state adds to that.
- Leaving compression and the two losing drafters on Flint removes about 160 lines from the job.

### Gaps
- Benchmark scripts were not broken down; most only need the config default and constants changed.

## 6. Proposed minimal adapter interface and migration path

### Takeaway
One seam covers almost everything: `front` (run up to the next router) and `finish` (complete the layer once experts are available), over an opaque state. `GatedDecode.drive` already uses exactly this shape. Move Flint behind it first, one caller at a time, with bit-exact tests after each move.

### Cited Findings
- `GatedDecode.drive(front, finish, x, first)` takes the model as two callables (gated.py:153-175); `RollingDecode._front/_finish` (branch.py:68-92) and `block_forward`'s inner functions (speculative.py:198-220) are two implementations of it.
- The synthetic, layer-slice and golden tiers already define "bit-exact" for Flint, with documented times of ~2 min, ~1 min and ~85 min (README.md:55-59).
- The project plan expects a second adapter, Nemotron 3 Nano, in Sprint 5, and lists Qwen3.6-35B-A3B as out of scope (SPRINTS.md, header and Sprint 5).

### Inferences

**Interface (proposal, not existing code)**

```python
@dataclass
class State:              # opaque to the engine
    x: mx.array           # residual stream(s)
    extra: Any = None     # token ids, positions, masks, shared keys/values

@dataclass
class Front:
    first: int            # first layer whose cache this call updated
    layer: int
    state: Any            # whatever finish() needs
    expert_x: mx.array    # input of the experts
    router_x: mx.array    # input of the predictor (may differ)
    indices: mx.array
    weights: mx.array

class ModelAdapter(Protocol):
    name: str                                                     # used in all paths
    supports: frozenset[str]   # "layer_prefill", "gates", "rolling", "draft"

    # checkpoint
    def load_spec(self, path, model_id, revision) -> ModelSpec: ...    # layers, E, top_k, eos, expert layout, tensor-name map
    def load_model(self, spec, lazy=True) -> Any: ...
    def build_tiny(self, out: Path, seed: int) -> Path: ...            # tests

    # experts
    def get_experts(self, lm, layer) -> nn.Module: ...
    def set_experts(self, lm, layer, module) -> None: ...
    def make_kernel(self, spec, layer) -> nn.Module: ...               # native class, activation and bits; no weights
    def run_experts(self, kernel, weights: dict[str, mx.array], x, idx) -> mx.array: ...

    # forward
    def begin(self, lm, tokens, kv) -> State: ...
    def front(self, lm, kv, first: int, s: State, *, exact_rows=False, saved=None) -> Front | State: ...
    def finish(self, lm, f: Front, routed: mx.array) -> State: ...
    def hidden(self, lm, s: State) -> mx.array: ...                    # final norm
    def logits(self, lm, h) -> mx.array: ...                           # head, tying, dtype, soft cap

    # conversation state
    def make_caches(self, lm, kv_cfg=None) -> list: ...
    def position(self, caches) -> int: ...
    def snapshot(self, caches, tokens: int) -> Any: ...
    def rollback(self, caches, snap, keep: int, of: int) -> None: ...

    # prediction
    def router_matrices(self, lm) -> tuple[np.ndarray, np.ndarray]: ...  # [L,E,d], [L,E]
    def router_features(self, lm, layer, router_x) -> mx.array: ...      # what the matrix multiplies
    def rank_scores(self, logits: np.ndarray, bias: np.ndarray) -> np.ndarray: ...
```

What each method replaces:

| methods | replaces |
|---|---|
| `load_spec`, `load_model`, `name` | spec.py; engine.py:96-97, 166-168, 272; layerstream.py:31, 49-55; pack.py:241; collect.py:26; golden.py:34 |
| `get/set_experts`, `make_kernel`, `run_experts` | engine.py:135-147; offload.py:117-165; cached.py:588-626 |
| `begin`, `front`, `finish`, `hidden` | prefill.py:227-322; branch.py:68-92, 124, 167; gated.py:177-180; speculative.py:101-236; layerstream.py:59-67; routing.py:20-46 |
| `logits` | engine.py:239, 367; speculative.py:613, 642, 650; layerstream.py:69-71 |
| `make_caches`, `position`, `snapshot`, `rollback` | kv.py:216-232; engine.py:271; branch.py:39-44, 175-177; gated.py:182-186; speculative.py:68-98, 606 |
| `router_*`, `rank_scores` | cached.py:440-443; activation.py:59-61, 96-97, 153-164; activation_eval.py:30-45; router_inputs.py:22-62 |

Prefill also needs layer-by-layer stepping over several chunks. `front` with `first = l` advances past dense layers, so either call it per chunk between two routers (chunks still go in order, layer group by layer group) or add a `stop` argument. The layer-to-layer order changes slightly; the inputs of every kernel do not.

**Migration path.** Flint must stay bit-exact after every step. "Fast" = synthetic + layer-slice tests; "golden" = a heavy session.

| step | change | proof |
|---|---|---|
| 0 | Finish and commit the gated engine; record its golden result (currently a placeholder) | golden |
| 1 | Names and constants: adapter name in paths, expert bytes/E/L/top-k from the dataset or spec, fix `eos_token_id` as integer | fast; paths for Flint unchanged |
| 2 | Generic `ModelSpec` + layout record; `FlintAdapter.load_spec` fills it. Manifest must be byte-identical apart from its timestamp | fast + manifest diff |
| 3 | One expert kernel (`make_kernel`, `run_experts`) used by both modules, copying activation and bits from the native module | fast, incl. slot and pool exactness |
| 4 | `logits`, `make_caches`, `position` | fast |
| 5 | `begin/front/finish/hidden` for Flint, moved from `branch.py`. Switch callers one at a time: rolling, gates, prefill, layer streaming | fast after each caller; golden once at the end |
| 6 | Route recording from `front`; keep the old hook for native runs as an independent check | fast |
| 7 | `front(exact_rows=True)`, `snapshot/rollback`; `block_forward` and `HeadStart` use them. `RowLinear` also covers `nn.Linear` and tied heads | fast + golden with drafting |
| 8 | Prediction methods; add the untrained lens as an engine option | fast; accuracy equal on stored inputs |
| 9 | Test fixtures parameterised over adapters | fast |
| 10 | Second model, in tiers (below) | its own tiny, slice and golden tests |

**Tiers for a new model**, each usable on its own:
- **T1:** native forward with the experts swapped. Needs only spec, kernel, `logits`, `make_caches`, `position`. Gives cache, packing, async I/O, adaptive budget (without the KV fallback), n-gram prefetch, chunk-by-chunk prefill. The expert module sees the routes but not the router weights, so golden checks compare tokens, logits and expert choices only, unless a hook is written.
- **T2:** `front/finish`. Adds layer-major prefill, gates and activation prefetch.
- **T3:** `exact_rows` and `rollback`. Adds drafting. The costly tier for recurrent models.

Order of the first port: a T1 port tests steps 1-4 on a different layout early, before the larger step 5. For T2, a model with attention only is easier than one with recurrent layers; the gates' fallback already needs `rollback`, so recurrent models need a one-token snapshot even in T2 (cheap in principle: MLX arrays are immutable and `ArraysCache` replaces them).

### Gaps
- The interface is a design read off the code, not tried. The likeliest weak spots are `State` for models that share keys and values between layers, and Nemotron-H's blocks, where a "layer" is only half of Flint's.
- Whether moving code behind the adapter costs time per token (extra Python calls in a loop of 47 layers): measure at step 5.
- mlx-vlm 0.8.2 contains its own SSD offloader (`mlx_vlm/moe_offload.py`, 977 lines) that finds expert modules by structure across model families. I read only parts of it; it is worth a closer look for step 2 (tensor naming, fused projections, per-path quantisation).
