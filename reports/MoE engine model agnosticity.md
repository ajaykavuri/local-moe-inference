# The engine can generalise; Gemma 4 first

**Yes, the engine can be made general, and most of the hard part already is.** The cache, SSD reads, packing and memory budget contain almost no knowledge of Flint. What ties the engine to Flint is one thing written five times: running the model up to the next router, and finishing the layer once the experts are there. General expert streaming is not new, though. llama.cpp, oMLX and mlx-vlm already stream experts from SSD for many models on a Mac, and oMLX's list includes Flint, Qwen 4 and Gemma 4. What none of the surveyed engines was found to have is this engine's combination: reading ahead, drafting with a cost rule, a GPU that waits inside a kernel, and bit-exact checks on every run. **The recommendation:** finish the terminal chat first. If the aim is only to run another model, use an existing engine. If the aim is to learn whether these techniques work beyond Flint, generalise this engine, with Gemma 4 26B-A4B as the second model and the Qwen 35B models after it. Qwen3.5, 3.6 and 4 have recurrent layers that cause the same main problem for which Nemotron was postponed. The first step is a tiny random Gemma 4 test that needs no download and ends in a clear go or no-go.

*State: 29 December 2026. Nothing was run for this report. Speeds of other engines are their authors' own and cannot be compared with each other or with ours. "None found" means that the documents read do not mention it, not that it does not exist.*

## General expert streaming already exists on the Mac

The successful general engines share one idea: leave attention, norms and routing to an existing model library, and replace only the module that computes the experts. That module looks nearly the same in every model, while everything around it differs.

| Engine | How general | What a new model needs |
|---|---|---|
| llama.cpp | Any MoE architecture it supports, including Flint, Qwen 4 and Gemma 4. The disk-backed RAM tier was merged on 28 December 2026 ([PR](https://github.com/ggml-org/llama.cpp/pull/33248), [architectures](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-arch.cpp)) | Nothing in the cache |
| oMLX | 14 allowed model types, including `flint`, `qwen3_5_moe` (also Qwen 3.6), `qwen4_moe` and `gemma4` ([list](https://github.com/jundot/omlx/blob/main/omlx/patches/moe_offload_compat.py)). Reads the original checkpoint, no second copy ([docs](https://github.com/jundot/omlx/blob/main/docs/experimental/MoE_Expert_Offload.md)) | A list entry if the layout is standard, otherwise an adapter |
| mlx-vlm `moe_offload` | Finds expert modules by their structure. Already in the version installed here ([source](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/moe_offload.py)) | Normally nothing |
| Streamlx | MLX models with stacked `switch_mlp` experts ([README](https://github.com/srcterm/streamlx)) | Nothing for plain decoding, a small adapter for its overlapped drafting |
| mj-mlx | One MoE class driven by the model's config, 9 families ([design](https://github.com/adityakm24/mj-mlx/blob/main/docs/moe-design.md)) | A config mapping if the parts exist |

Other engines went the opposite way: colibri writes one C file per model family ([guide](https://github.com/JustVugg/colibri/blob/main/docs/guide.md)), and slotstream and TurboFieldfare each support a single model ([slotstream](https://github.com/carloslfu/slotstream), [TurboFieldfare](https://github.com/drumih/turbo-fieldfare)).

So **"streams experts from SSD for any MoE model" cannot be claimed as new**. The precedents also show where generality leaks. mlx-vlm first missed Gemma 4 because its experts sit under a different path ([fix](https://github.com/Neywa-Labs/mlx-vlm/pull/2213)). Its long prompts later gave different text from the fully loaded model, because a different GPU kernel was chosen ([fix](https://github.com/Neywa-Labs/mlx-vlm/pull/2890)). That second fix is newer than the 0.8.2 installed here.

## The precedents lack the combination, not each part

Most of this engine's features exist somewhere. The differences are narrower than they look:

| Our feature | Closest precedent | What remains different |
|---|---|---|
| Reading ahead from router inputs | Transformers prototype reads two layers ahead ([code](https://github.com/huggingface/transformers/blob/3a11816051e8c708256e8690b5e8e96dad6fb68d/src/transformers/integrations/experts_offload.py)); mj-mlx reads the next layer ahead | Not the idea. None found in llama.cpp; oMLX tried it and dropped it because decoding got 2–15% slower ([docs](https://github.com/jundot/omlx/blob/main/docs/experimental/MoE_Expert_Offload.md)) |
| Drafting that stops when a token would cost too much | EVICT ([paper](https://arxiv.org/html/2605.00342)) and DraftExpert ([paper](https://arxiv.org/html/2607.24434)) cut drafts by expert cost; colibri has a gate | None found that prices a separate draft model by expected SSD misses |
| GPU waits inside a kernel at every expert layer | llama.cpp prototype waits on a shared event ([discussion](https://github.com/ggml-org/llama.cpp/discussions/23324)); the spinning gate comes from [nanoattention](https://github.com/justrach/nanoattention), used once per token there | None found that does it per expert layer |
| Adaptive memory | slotstream, Streamlx and oMLX also resize | Nothing new |
| Same tokens, logits and expert choices as the fully loaded model | Streamlx checks tokens, with listed exceptions. oMLX had 57 of 60 answers identical at 25% of experts in RAM ([docs](https://github.com/jundot/omlx/blob/main/docs/experimental/MoE_Expert_Offload.md)) | Stricter checking; no published bit-exact guarantee per model was found |

**The extra features are worth roughly a factor of two on Flint.** Basic streaming, which is what a general engine gives, took 94.7 ms per token with 3.3 GB for experts and 60.1 ms with 8.3 GB ([measurements](sprint3_predictors.md)). The full engine takes **57.2 and 31.4 ms** ([measurements](gpu_handoff.md)). The two pairs come from different benchmark sets, so the ratio is approximate. All 1,200 runs of the newest benchmark, with and without the gates, matched the reference, but its complete golden test suite is still running, so **its test status is pending**.

This factor will not carry over automatically. TurboFieldfare's reading ahead made Gemma 4 11–14% faster on an 8 GB M2, but 3–13% slower on a 24 GB M5 Pro ([benchmarks](https://github.com/drumih/turbo-fieldfare/blob/main/docs/BENCHMARKS.md)). Google also warns that drafting for this Gemma model may bring no gain for a single user, because the extra tokens need extra experts ([docs](https://ai.google.dev/gemma/docs/mtp/overview)).

## Flint is tied in at one seam, repeated five times

The [code audit](../research_notes/MoE%20engine%20model%20agnosticity/our_engine_audit.md) counted about **790 non-blank lines with Flint knowledge outside the tests**. Of these, 637 are in `runtime/`, or 23% of that directory. `storage/` and `cache/` contain no names of model parts; only the builder of the expert index still imports the Flint adapter. The adapter today only reads the checkpoint; the forward pass is copied in prompt processing, rolling decode and three places in drafting.

The clean solution has two levels. The first replaces only the expert module, as the precedents do. The second adds a small adapter per model family with two main functions: `front` runs up to the next router and returns the chosen experts, and `finish` completes the layer. The gated decoder already takes exactly these two functions as arguments ([code](../runtime/mlx/gated.py)). Features can then be added to a new model in three stages:

| Stage | Adds | Needs per model |
|---|---|---|
| 1. Basic streaming | Cache, fast reads, adaptive memory | Checkpoint description, expert module, output layer, conversation state |
| 2. Early routing | Reading ahead, GPU gates, layer-by-layer prompts | `front` and `finish` |
| 3. Drafting | Draft model and stopping rule | Exact multi-token pass, undoing rejected tokens, a draft model for this target |

**Estimated size, not measured:** about 240–340 lines for a second model without recurrent layers, extrapolated from Flint's line counts (90 for the checkpoint, 70–170 for the forward pass, 80 for a tiny test model). Moving Flint behind the seam comes first and touches most of the 790 lines. About 160 of them can stay Flint-only, because they belong to compressed KV and two drafters that lost.

Three details would fail quietly or slow things down:

**Wrong formula, no error.** Our expert module always uses the SiLU activation ([code](../runtime/mlx/cached.py)), while Gemma 4 uses GELU. The result would be wrong without a crash. The activation must be copied from the original module.

**Slower reads.** Reads are fast when each piece lands on a 16 KB memory page: about 0.42 ms per Flint expert, against 1.4 ms when misaligned ([code](../storage/io/store.py)). Flint and 4-bit Qwen 3.6 fit exactly. A 4-bit Gemma 4 weight piece is 60.5 pages (computed), so it needs padding or a copy step. The cost of that is unmeasured.

**Rounding.** One token and several tokens can use different kernels. Bit-exactness must be proved again for each model and each quantisation.

Nothing trained or tuned carries over: predictor maps, cut-offs, stopping rule and draft model must all be redone. For Flint these artefacts take roughly 20 GB of disk and a few hours of machine time. There is a cheaper start: applying the next layer's router early needs no training and finds 85% of Flint's experts in 8 guesses, against 91% for the trained version ([measurements](sprint3_predictors.md)). It has not been tried inside the engine.

## Gemma 4 goes first, and Qwen shares Nemotron's problem

**The Qwen 35B models are not the "standard" case.** In Qwen 3.6 and Qwen 4, three of every four layers are recurrent (Gated DeltaNet) ([Qwen 3.6 config](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json), [Qwen 4 config](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json)). Such a layer keeps a running state that has already absorbed each token. A rejected draft cannot simply be cut off, as it can with attention. This is the reason Nemotron was postponed ([plan](../SPRINTS.md)). Postponing Nemotron and then choosing Qwen would bring the same problem back under another name.

The two notes files disagreed on the order, because they answered different questions. [One](../research_notes/MoE%20engine%20model%20agnosticity/target_models.md) put Qwen 3.6 first, since its experts have Flint's exact shape. [The other](../research_notes/MoE%20engine%20model%20agnosticity/optimization_transfer.md) put Gemma 4 first, since it has no recurrent layers. Both facts are right:

| | Gemma 4 26B-A4B | Qwen 3.6 35B-A3B | Qwen 4 35B-A3B |
|---|---|---|---|
| Undo rejected drafts | As with Flint: sliding and full attention | New code for recurrent state | New code for recurrent state |
| Expert module | New path, GELU, misaligned pieces | Same shape and names as Flint | Same shape and names as Flint |
| Layer around the experts | Separate router input, extra norms, parallel dense network | Close to Flint | Four residual streams, sparse attention |
| 4-bit size (MLX) | [15.3 GB](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit) | [20.4 GB](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit) | [32.2 GB](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit), of which 11.5 GB is an n-gram table that must also be streamed |
| Draft model | [DFlash](https://huggingface.co/z-lab/gemma-4-26B-A4B-it-DFlash), with MLX support | [DFlash](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash), with MLX support | [DFlash 2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) |

**Gemma 4 wins because its differences are small, local and testable, while Qwen's difference sits under the features that make this engine fast.** Qwen 3.6 would be easier only at stage 1. From stage 2 on, even the fallback of the GPU gates has to undo a token.

The best argument for Qwen is that the problem is solvable. mlx-vlm 0.8.2 already contains code that records recurrent state per token and restores it ([source](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/speculative/cache_state.py)). It is not free: a tester of a similar mlx-lm draft saw normal decoding fall from 33.5 to 27.8 tokens per second ([PR](https://github.com/ml-explore/mlx-lm/pull/1821)). That makes Qwen 3.6 a good third model. Qwen 4 comes last; it also needs a newer mlx-vlm, which would mean checking or re-recording Flint's golden outputs.

Qwen3-30B-A3B is simpler than all three: plain attention, Flint-like names and whole-page pieces (computed). It is the fallback if Gemma 4 fails for a reason specific to Gemma. It is not first because it is an older model outside the ones asked about, and because its simplicity would test the adapter less.

### Does a 4-bit Gemma 4 need streaming on 24 GB?

**No.** It has been run fully loaded on a 24 GB M5 Pro, with 14.7–15.3 GB of GPU memory. There it reached 76–82 tokens per second, against 35–39 for streaming with a footprint of about 2.2 GB on the same Mac ([benchmarks](https://github.com/drumih/turbo-fieldfare/blob/main/docs/BENCHMARKS.md)). The authors call this context rather than a controlled comparison, but the direction is clear: if the memory is free, load it fully.

Streaming the 4-bit model is useful in two cases. It frees memory for other applications: oMLX reports 14.2 GB fully loaded and 4.6 GB with a quarter of the experts in RAM ([docs](https://github.com/jundot/omlx/blob/main/docs/experimental/MoE_Expert_Offload.md)). It is also a good test object: the fully loaded reference should fit here, as it did on that other 24 GB Mac.

Streaming becomes necessary at higher precision. The experts alone would take about 18.6 GB at 6 bits and 24.3 GB at 8 bits (computed). The price is high: without a cache, the 8-bit version reads 1.5 GB per token, about four times Flint's 0.39 GB (computed). Whether 8-bit Gemma 4 would be pleasant to use here is unknown.

## Use other engines to run models, and keep this one to learn

**To run Gemma 4 or Qwen now, use what exists.** For 4-bit Gemma 4, that is ordinary mlx-vlm or mlx-lm, fully loaded. For Qwen 3.6 or Qwen 4 on this Mac, try oMLX: it supports both, needs no second copy on disk, and can also stream Qwen 4's n-gram table ([source](https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md)). No measurement of it on a 24 GB M4 Pro was found.

**Do not move this project into another engine.** Moving would not avoid the main work, because early routing, gates and exact drafting need the same `front` and `finish` seam there. oMLX also accepts small differences in output, which conflicts with the rule this project was built on. Its experiment with reading ahead ended in a "no", while ours saved 13–24 ms per token. llama.cpp would mean a rewrite in C++. Borrowing ideas is sensible, above all mlx-vlm's way of finding expert modules and its rollback for recurrent layers. Licences were not checked and must be before any code is copied.

**Do not add this to Sprint 5.** The planned chat session already avoids importing the Flint adapter ([plan](../SPRINTS.md)), so building it now creates no obstacle later.

### The first step costs no download

After the running golden tests have passed and the chat is done, build `gemma4-tiny`: a small Gemma 4 with random weights, made from mlx-vlm's own classes, as `flint-tiny` is today. Swap in our cached expert module and compare it with the same model fully loaded. The test needs a filled sliding window, a cache too small for all experts, prompts on both sides of the kernel switch, expert pieces that do not fill whole pages, and a control with the wrong activation that must fail.

| Result | Condition (proposed) |
|---|---|
| **Go** | Tokens, logits and expert choices are bit-identical; the control fails; Flint's fast tests still pass; `cache/` and `storage/` need no Gemma special cases; at most about 200 new lines, tests excluded |
| **No-go** | A difference remains whose cause cannot be found, or the shared parts need Gemma-specific branches. Then try Qwen3-30B-A3B once, or stop and use oMLX |

A go proves correctness, not usefulness, so a second check should come before stages 2 and 3. Run the real 4-bit model with basic streaming, record its expert choices, and calculate what reading ahead would save. Continue only if the projection is at least 15% faster than basic streaming, the threshold used in Sprint 4, and also faster than oMLX at equal memory on this Mac. This is a heavy session and needs the user's agreement. It also needs disk space: the model is 15.3 GB, a packed copy adds 12.8 GB, and only about 12 GB were free when this report was written.

## Conclusion

The question is less "can it be general?" than "general for what?". A general engine that only streams would arrive months after others and offer little beyond them. The open and more interesting question is whether look-ahead, gates and cost-aware drafting still pay when experts are 2.4 times larger, as in 4-bit Gemma 4 against our Flint. The published evidence points both ways, so either answer is worth writing up.

"MoE" also turned out to be the wrong dividing line. Experts look alike almost everywhere; what separates easy from hard models is whether the conversation state can be shortened. Most newer models examined here fail that test, so rollback for recurrent layers is the piece that will eventually decide how general this engine can be. It should be a deliberate later project, serving Qwen and Nemotron together, and not a surprise inside the first port.
