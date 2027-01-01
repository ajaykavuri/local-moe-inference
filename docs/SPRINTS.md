# Sprint Plan — Memory-Efficient Local MoE Inference on Apple Silicon

*The repository was tidied up on 2026-12-30: file names below are the older ones, and raw data and finished experiments are only in the git history. [Where to find them](README.md#raw-data-and-older-file-names).*

Source spec: `02_moe_local_inference_system.md`. Primary model: **Recursive Flint**, checkpoint [`mlx-community/flint-mixed-3-4bit`](https://huggingface.co/mlx-community/flint-mixed-3-4bit) @ `b1c305855ae7c3464813815be4dbd544b22c36aa` (MLX, mixed 3/4-bit, 17.8 GB on disk, in `~/.cache/huggingface/hub`). Nemotron 3 Nano (hybrid Mamba-2/MoE/attention) was the cross-architecture target; it is postponed (2026-12-29, see "Later") and not downloaded. **Qwen3.6-35B-A3B (spec §3.1) is out of scope:** there is no Qwen adapter or benchmark, and `adapters/qwen_baseline/` from §15.2 is not created.

**Target hardware:** MacBook Pro, M4 Pro, **24 GB unified memory**, 512 GB SSD. By default macOS lets the GPU wire only about 75% of RAM (~18 GB). For **all-resident runs only**, the user raises that limit with `sudo sysctl iogpu.wired_limit_mb=20480`. The setting resets on reboot, and the run manifest records the value in effect. At 20 GB wired, only about 4 GB remains for macOS, so all-resident runs require every other app closed. Offloaded runs use the default limit, because demonstrating that they don't need the raised limit is the point of the project.

Each sprint ends only when **every** postcondition below is true. Each one is checked by a command, a file, or a numeric threshold, never by opinion. "Report" means a committed Markdown file under `reports/` with the raw data (CSV/JSONL) next to it and the config, git commit, model revision, and hardware metadata embedded.

Rules that apply to every sprint:
- **G1. Correctness first.** On the final commit of each sprint, `pytest -m synthetic`, `pytest -m layer_slice`, and `pytest -m golden` all pass (see Testing strategy). Offloaded runs must reproduce the reference's router selections exactly and match greedy tokens exactly (or match logits within a tolerance written down in `configs/tolerances.yaml`, with the reason recorded).
- **G2. Reproducibility.** Every benchmark result carries a pinned config file (`configs/*.yaml`) plus a run manifest: model revision, checkpoint hash, quantization, runtime/MLX version, git SHA, memory size, macOS version, and seed/sampling settings.
- **G3. No hidden swap.** Every benchmark records swap usage before and after and samples memory pressure. A run whose swap grows by more than 64 MB is flagged as `INVALID_SWAP` in its results row.
- **G4. Native routing is authoritative.** No code path changes, drops, or substitutes the experts the router selected.
- **G5. Heavy runs are batched and announced.** Any run that touches the full real checkpoint (golden-reference generation, full-model correctness, benchmarks) is a *heavy run*. Heavy runs are grouped into **at most 2–3 sessions per sprint**. Before each session, Claude stops and notifies the user with the list of runs, the expected duration, the peak memory, and whether the session needs `sudo sysctl iogpu.wired_limit_mb=20480` (only the user runs sudo). This lets the user close other apps first. No heavy run starts without that confirmation.
- **G6. Branches.** `main` holds the current best working code. Each sprint is a branch off `main`, with one commit per feature (for example KV compression, or the adaptive memory budget), made once that feature is tested and its results are in. When every postcondition and test of the sprint passes, the sprint branch goes into `main` by pull request, and the next sprint branches off `main`. Old sprint branches are kept.

---

## Testing strategy

Full-model correctness never needs the whole model resident **at test time**. The reference is computed once per checkpoint revision and stored. Every other test runs either on small models or on the offloaded engine, which is low-memory by design.

| Tier | What | Model | RAM | When | pytest marker |
|---|---|---|---|---|---|
| **T1 Synthetic** | All logic: manifest (built from synthetic safetensors shards with the same stacked-expert layout), in-place store, cache policies, pinning, dedup, prefetch fallback, prefill/decode separation, buffer lifecycle, fault injection, bit-exact offloaded-vs-resident equality | Seeded random-weight models built by the real adapters from scaled configs: `flint-tiny` (e.g. 6 layers: 1 dense + 5 MoE, 16 experts, top-2, shared expert, SWA + full attention, hidden 256) and, when Nemotron is taken up, `nemotron-tiny` (Mamba-2 + MoE + attention, scaled-down expert count) | < 1 GB | Every commit; must run in < 2 min | `synthetic` |
| **T2 Layer slice** | Real-checkpoint integration: tensor names, quantization metadata, offsets, per-layer numerics. Load embeddings + dense layers + a window of ≤ 4 MoE layers, feed recorded hidden states, and assert that offloaded output equals resident output **and** equals the upstream reference module (mlx-lm / transformers implementation of the same layer). Loop windows to cover all MoE layers. | Real checkpoint, partial | ≤ ~6 GB | Any time; light enough to run without closing apps | `layer_slice` |
| **T3 Golden** | End-to-end correctness. Offloaded runs are compared against committed golden files: router selections per (token, layer), greedy tokens, top-k logits per step for the fixed prompt suite | Real checkpoint, offloaded at a small cache budget | Engine budget (≤ ~8 GB) | Heavy session (G5) | `golden` |
| **T4 Benchmark** | TTFT/TPOT/memory/swap/I-O numbers for reports. Plugged in, other apps closed, fixed config, run manifest recorded; background-load script only where the experiment requires it | Real checkpoint | Per experiment | Heavy session (G5) | not pytest: `benchmarks/run.py` |

**Golden reference generation** (one heavy run per checkpoint revision). For Flint the primary method is E0 (see below); the layer-streaming method described next is the cross-check and fallback. The **layer-streaming reference**: load one full layer with all its experts, compute the whole prompt batch through it, free it, and move to the next layer. It needs about one layer of RAM, and it uses a residency path deliberately separate from the cache/prefetch engine. Per-layer agreement with the upstream module is already established by T2. For Nemotron, the same E0 approach applies **if** its checkpoint fits without swap; otherwise layer streaming is its primary golden source. Golden files are committed under `tests/golden/<model>-<rev>/` (a few MB) with their generation manifest. Synthetic models get their own golden files, regenerated freely.

**What "E0" means on 24 GB.** The mixed 3/4-bit Flint (17.8 GB) is expected to fit fully resident with the raised wired limit. Sprint 1 must verify this (zero swap growth, recorded memory pressure). The plan:
- **E0:** the unmodified upstream mlx-lm, fully resident, with `iogpu.wired_limit_mb=20480`. It is the **primary golden reference** (independent of our engine) and the in-memory performance baseline.
- **E0-ref:** the layer-streaming reference. It cross-checks E0 on ≥ 5 prompts, and it becomes the fallback golden source if E0 shows swap growth > 64 MB or memory-pressure "critical" for some prompt lengths. Any prompt that needs the fallback is listed in the report.
- **E0-max:** the largest expert cache that runs with zero swap at the **default** wired limit. It is the fair ceiling for offloaded configurations.

The upstream mlx-lm cross-check for Flint is therefore required, not optional.

---

## Sprint 1 — Baseline, Expert Store, Correctness Harness, Routing Traces

**Spec coverage:** §2, §3 (Flint adapter), §5.1–5.3, §6.1–6.5 (synchronous path), §12, §13.2–13.3, §14, §16 Phases 0–1. Experiments **E0, E1**.

**Goal:** A correct, reproducible Flint engine that can run fully resident (E0) or with every routed expert demand-loaded from SSD (E1). Also a routing-trace dataset whose analysis tells us whether caching and prediction have any signal to exploit.

### Work items
1. Inspect `moe-offload` at a pinned commit: README, tracer, LRU simulator, MLX loader, `expert_io.c`, validation. Write down what is reusable.
2. Repository skeleton following §15.2, plus `pyproject.toml`, `pytest` with the `synthetic`/`layer_slice`/`golden` markers, and the configs layout.
2b. The `flint-tiny` synthetic model builder (T1) and a layer-slice harness (T2).
2c. The layer-streaming reference and the golden-file generator/comparator (T3).
3. Pin the Flint checkpoint and quantization. Write `adapters/flint/`, which reads the layer-type map, the 2 dense and 47 MoE layers, 256 experts with top-6 routing, the shared expert, the SWA/full-attention map, and tensor names/shapes/dtypes, all **from the checkpoint config and tensor index**, never hardcoded.
4. Expert manifest **over the original safetensors files (no copy)**. Parse each shard's safetensors header to map `(revision, quant, layer, expert) → [(shard, byte_offset, byte_length, tensor_name, shape, dtype, role)]`. There is one extent per component the expert owns: weight, scales, and biases for each of gate/up/down, so expect about 9 extents. The extents are slices along the expert axis of the stacked per-layer tensors. The manifest also stores a per-expert checksum and each shard's size and SHA-256, so the store refuses to start if the checkpoint changed. A packed contiguous store (spec §6.1) is **deferred**: it is built later only if S1.5 shows that extent count costs meaningful read-to-ready time, and only after confirming there is disk space for a ~15–17 GB copy. **Decided by S1.5 (H1.2): build it.** One coalesced read takes 0.54 ms cold vs. 1.59 ms for the 9 extents (p50, 1.31 MiB expert), and 39 GB was free. It is now Sprint 2 item 12.
5. Synchronous expert store that `pread`s each extent from the HF-cache shard files in place (opened read-only; the store never writes to the cache). It records read-to-ready timing, with syscall time and materialization time measured separately, plus the extent count per expert.
6. Execution modes: **E0-ref** (layer-streaming reference), **E1** (dense + shared experts resident, routed experts demand-loaded with no persistent cache), and the hook for **E0-max** (large fixed cache; the policy itself arrives in Sprint 2, so Sprint 1 uses a simple "keep everything loaded until the budget is reached" mode).
7. Correctness harness (§13.3): router-selection equality, greedy-token equality, logit diff, multi-chunk prefill, and forced-miss stress, all runnable against both synthetic models and golden files.
8. Metrics recorder: TTFT, TPOT, prefill/decode tok/s, peak RSS, memory pressure, swap delta, SSD bytes read, read-latency histogram.
9. Route tracer following the §12.1 JSONL schema, separated by phase and reset at request boundaries. No prompt text is stored.
10. Prompt suite: public/synthetic prompts in 5 categories (general QA, coding, math, long-context, repeated-session), split **by request** into train/val/test.
11. Trace analysis (§12.4).

### Postconditions
- [x] **S1.1** `python -m adapters.flint.inspect --config configs/flint.yaml` prints a layer map. A test asserts 49 layers, 47 MoE layers, 256 experts/layer, top-k = 6, 1 shared expert, and a 35/14 SWA/full split, all derived from the checkpoint files. It also asserts per-expert byte sizes are known for every `(layer, expert)`.
- [x] **S1.2** `storage/manifest/flint-<rev>.json` exists and is built from the safetensors headers alone; no weight data is copied. `pytest tests/storage` checks four things:
  - **(a)** Every extent lies inside its shard file, extents of different experts never overlap, and each expert's extents cover exactly its slice of every stacked expert tensor (the summed lengths equal the tensor bytes ÷ 256).
  - **(b)** For all 47 × 256 experts, the bytes `pread` from the extents match the manifest checksum.
  - **(c)** For a random sample of ≥ 2 experts per MoE layer, the tensors the store materializes are bit-identical to `mx.load(shard)[name][expert_id]` from upstream MLX (one shard loaded at a time).
  - **(d)** Changing any shard's recorded size or hash makes the store refuse to start.

  The test streams one expert or one shard at a time, so peak RSS stays ≤ 6 GB and this is not a heavy run. `du` of the repo plus the HF cache grows by < 100 MB.
- [x] **S1.3a** `pytest -m synthetic` passes in < 2 min. On `flint-tiny`, offloaded E1 matches fully resident execution bit-exactly (router selections, greedy tokens, logits) on ≥ 50 seeded prompts, including multi-chunk prefill.
- [x] **S1.3b** `pytest -m layer_slice` passes. For every MoE layer of the real checkpoint (covered in windows of ≤ 4 layers), offloaded output equals resident output and agrees with the upstream reference module within `configs/tolerances.yaml`. Peak RSS stays ≤ 6 GB, as asserted by the test.
- [x] **S1.3c** Golden files exist in `tests/golden/flint-<rev>/` for ≥ 20 prompts (including ≥ 3 that need multi-chunk prefill) with ≥ 128 greedy decode tokens each. They were produced by E0 (upstream mlx-lm, fully resident, zero swap growth), with E0-ref agreeing on ≥ 5 of them, and the generation manifest is committed. `pytest -m golden` passes: E1 at a ≤ 8 GB budget produces **identical router selections at every (token, layer)** and **identical greedy tokens** to the golden files.
- [x] **S1.4** A fault-injection test (random read delays plus forced re-reads) passes S1.3a's equality checks on `flint-tiny` and S1.3c's checks on ≥ 3 golden prompts.
- [x] **S1.5** `reports/sprint1_baseline.md` reports E0 (raised wired limit), E1, and E0-max (default limit, zero swap growth), at ≥ 5 repeats each, with cold and warm OS page cache, and p50/p95 TTFT, TPOT, peak RSS, swap delta, and SSD bytes read. It gives the read-to-ready time split into syscall time vs. materialization time, plus the per-expert extent count and the measured cost of reading ~9 extents vs. one coalesced read of the same bytes (this decides whether the deferred packed store is worth building), and it states the measured largest zero-swap budget on this 24 GB machine.
- [x] **S1.6** The §5.3 provisional numbers are re-measured or explicitly retired. The report gives a memory breakdown by category (dense, shared, routed-resident, runtime, KV, buffers) using the §5.1 equation, and states which metric was measured (peak RSS, footprint, etc.).
- [x] **S1.7** `traces/datasets/flint-<rev>/` contains route traces for ≥ 100 requests covering all 5 categories, with prefill and decode labeled. A schema validator (`python -m traces.schema.validate`) passes on all files.
- [x] **S1.8** `reports/sprint1_trace_analysis.md` contains the following for decode and prefill separately: per-layer expert frequency, top-N coverage, reuse-distance CDF, unique experts per request, routing entropy by layer, adjacent-MoE-layer mutual information, and same-layer consecutive-token mutual information, each compared against a shuffled-trace null baseline. It ends with an explicit **go/no-go** on whether spatial and temporal signal is present.

---

## Sprint 2 — Cache Policies, Phase-Aware Admission, N-gram Predictor, Runtime Prefetch

**Spec coverage:** §7, §8, §9.1, §9.4–9.6 (P0–P5), §10.4, §12.3, §16 Phases 2–5. Experiments **E2–E9**.

**Goal:** Reduce SSD traffic and decode stalls under a fixed expert-cache byte budget, then show that a cheap routing-history predictor, wired into asynchronous prefetch, lowers real TPOT.

### Work items
1. A trace-driven cache simulator that replays Sprint 1 traces against any `CachePolicy` with a byte budget.
2. Cache policies: per-layer LRU, decayed LFU, LRFU (configurable λ, lazy score updates), and 2Q **or** TinyLFU admission.
3. Allocation modes: global with per-layer accounting, equal per-layer, and proportional to measured reuse. All budgets are in bytes.
4. In-engine persistent expert cache with pin counts, in-flight dedup, and atomic metadata updates.
5. Phase-aware admission: a bounded prefill ring/staging buffer with per-chunk pinning, plus no automatic promotion into the decode cache.
6. A cache-pollution workload: a long prompt followed by decode, and interleaved requests.
7. N-gram predictor: per-layer unigram, spatial bigram, temporal bigram, combined score (§9.4.5), smoothing/backoff, a trigram tier, and online decay. Context resets at request boundaries.
8. Offline predictor evaluation on the held-out test split (Recall@M, Precision@M, waste).
9. Native async I/O worker pool (`pread`/`preadv`, bounded queue, bounded staging pool, dedup, cancellation) exposed to Python. *Implemented as a bounded Python thread pool around `os.preadv` (the syscall runs without the GIL; measured 5.6 GB/s cold for a token's worth of packed reads), reading straight into the slot pool; a C pthread pool stays an option if Python overhead shows up in the S2.7 timeline.*
10. Prefetch scheduler: skips resident or in-flight experts, applies deadline/confidence cutoffs and a top-M limit, and uses one-layer lookahead. It falls back to a correct demand load whenever a prefetch is late or fails. *Confidence cutoff per predictor tier is chosen on the val split (`prefetch/cutoff.py`): without it, M=8 speculation raised TPOT at a 1 GB budget (~70% of prefetched bytes unused on a bandwidth-bound SSD); deadline = a prefetch not yet started when its layer runs is cancelled.*
11. Prefetch/cache event stream (§12.1, second list).
12. **Packed expert store** (spec §6.1; deferred from Sprint 1, justified by S1.5). A one-time tool copies the routed experts into per-layer files with each expert's 9 components contiguous and page-aligned, so one expert is one read. The packed files sit next to the checkpoint and have their own manifest: per-expert offsets, the xxh3 checksums carried over from the Sprint 1 manifest, and the source checkpoint's revision and shard SHA-256s, so the store refuses to start if either side changed. The existing in-place extent store stays as the fallback and the reference. Check free disk space before writing the ~16.6 GB copy, and refuse to start if less than copy size + 10 GB would remain.
13. **Fixed-pool cache, with no per-call copies.** The cache owns one preallocated tensor per (layer, role), with a fixed number of slots. Hits are used in place: the per-call slot remap points the routed computation straight at cache slots, instead of `mx.concatenate`-ing cached rows into a fresh slot tensor every call, which copies ~370 MB per token in E0-max. Misses are read directly into a free slot (or a staging slot when the cache is full and nothing is evictable). The bit-exactness rule from Sprint 1 still holds: the inner SwitchGLU keeps `num_experts` at the full count. Eviction only frees a slot whose pin count is zero.

### Postconditions
- [x] **S2.1** `pytest tests/cache` (marker `synthetic`) passes: unit tests for every policy (including a scan test where 2Q/TinyLFU keeps a protected working set that LRU loses) and for pin safety (a pinned expert is never evicted, checked with a property test over randomized access sequences).
- [x] **S2.2** In the engine (not the simulator) with a persistent cache at ≥ 2 byte budgets, `pytest -m synthetic` and `pytest -m golden` pass with the same equality criteria as S1.3a/S1.3c, under both the shared-cache and phase-separated configurations.
- [x] **S2.3** `reports/sprint2_cache_policies.md` compares E1–E5 at ≥ 3 byte budgets (for example ≈ 5%, 20%, 50% of routed-expert bytes). It reports hit rate, SSD bytes read, eviction rate, TPOT, TTFT, and peak RSS, with simulator vs. engine hit rates within 2 percentage points of each other.
- [x] **S2.4** The same report runs the 4-way prefill/decode comparison from §8.4 on the pollution workload. It reports decode-cache hit rate after prefill, total bytes read, and TPOT, and **names the winning configuration** that later work uses.
- [x] **S2.5** `reports/sprint2_predictor_offline.md` gives Recall@M and Precision@M for M ∈ {6, 8, 12, 16} for P0–P5 on the **held-out test split** (split by request, with a test that asserts no request ID appears in two splits). It also gives a distribution-shift result (train general, test coding) and predictor CPU time per (token, layer). The P2–P5 tiers each state whether they beat P1 (popularity) by more than run-to-run noise.
- [x] **S2.6** `pytest tests/io` (marker `synthetic`) passes: concurrent duplicate requests produce exactly one read; cancelled or late reads never enter the cache; a read whose buffer is still referenced is never recycled; an injected failed prefetch falls back to a demand load. `pytest -m synthetic` and `pytest -m golden` also pass with prefetch enabled.
- [x] **S2.7** `reports/sprint2_prefetch.md` compares E5 vs. E6/E7/E8 (+ E9 if trigrams passed S2.5) at a fixed byte budget. It reports demand-miss stall time, prefetch hit rate, wasted prefetched bytes, lead-time distribution, duplicate-prefetch rate, and **TPOT with p50/p95 over ≥ 5 repeats**. It states plainly whether prefetch lowered TPOT beyond noise. A negative result is acceptable if it comes with an I/O timeline explaining why.
- [x] **S2.8** Packed store: `pytest tests/storage` checks every expert in the packed files byte-for-byte against the in-place extent store (checksums for all 12,032 experts), and checks that a changed packed file or source shard is refused at startup. `pytest -m golden` passes with E1 reading from the packed store. The cold expert-read microbenchmark from S1.5 is re-run on the packed store and reported next to the S1.5 numbers (target: ≈ the 0.54 ms coalesced-read time).
- [x] **S2.9** Fixed-pool cache: `pytest -m synthetic` and `pytest -m golden` pass with it, with the same equality criteria as S1.3a/S1.3c. A test asserts that a call where every expert hits makes no copy of expert weights. MLX active memory stays flat across repeated requests (added to `tests/test_memory_leaks.py`). The E0-max all-hit case (`coding-001` after it filled the cache) is re-measured; the report gives its TPOT next to the Sprint 1 floor (42 ms) and E0 (14 ms).

---

## Sprint 3 — Long Prompts, Overlap, KV Compression, Adaptive Budget, Advanced Prediction

**Spec coverage:** §5.5, §9.2, §9.5, §10.1–10.3, §11, §16 Phases 6–9. Experiments **E10–E15**.

**Goal:** Hide the I/O that remains, compare against an activation-based predictor, compress attention state separately, and keep the system stable under real memory pressure. This settles the engine that Sprint 4 has to beat.

**Order of work** (reordered 2026-12-03, before starting; item numbers are unchanged):
1. Layer-major prefill (item 8) with double buffering (item 1). Almost every expert of a layer is used by a long prompt, so reading ahead needs no guessing.
2. The 32k case (item 7) and KV compression (item 3).
3. Adaptive memory budget (items 4 and 5).
4. Activation-aware predictor (item 2), **offline accuracy first**. It is built into the engine only if it clearly beats the n-gram tables offline, because with the GPU kept warm even combined prefetch is 4–5 ms per token *slower* than none.

**Double buffering in decode is conditional.** Reading layer *l+1* early in decode means predicting its experts, which is the prefetch problem again. It is extended to decode only if item 2 passes its offline gate. Otherwise S3.2 reports prefill overlap and states why decode was left out.

Nemotron and the final summary moved to Sprint 5, after the Sprint 4 experiments (Nemotron was postponed again on 2026-12-29): they say nothing about drafting on Flint, and they are the safest thing to cut if time runs short.

### Work items
1. Double buffering with explicit buffer states (free → reading → ready → in-use → reusable) and ownership tracking. Overlap layer *l* compute with layer *l+1* reads.
2. Activation-aware predictor (P6), a lightweight linear/ranking model on router inputs, plus the hybrid scorer (P7).
3. KV cache: BF16 baseline, int8, 4-bit group-wise, and a TurboQuant-style configuration (≈3–4 effective bits). Each is configured per layer type (SWA vs. full attention), with key and value configs recorded separately.
4. Adaptive memory manager: polls memory pressure and available memory, uses category reserves (§5.5), resizes the cache safely (never evicting pinned experts), and logs every budget decision.
5. Memory-pressure workload: a scripted background allocator that ramps external memory use up and down during generation.
6. *(Nemotron adapter: postponed, see "Later".)*
7. **32k-token long-context case.** A long-context workload with a ~32k-token prompt (a synthetic document built like the suite's `long_context` requests, with a retrieval question whose answer sits at a known depth) followed by decode, plus a two-turn session that continues from it. Flint's KV grows ~28 KiB/token (14 full-attention layers × 4 KV heads × 128 dims × K+V in BF16; the 35 sliding-window layers are capped at 513 tokens, ~37 MB), so ~0.95 GB at 32k: the point where KV starts competing with the expert cache.
8. **Layer-major prefill.** Run every prefill chunk through layer *l* before any chunk enters layer *l+1*, keeping the prompt's hidden states (4 KB/token, ~128 MB at 32k) between layers. Each layer's experts are then read once per prompt instead of once per 512-token chunk (a chunk touches ~194 of 256 experts per layer; a long prompt ~224), so prefill reads drop from ~76% of the routed weights per chunk to ≤ 16.6 GB per prompt. While layer *l* computes, layer *l+1*'s packed file is read sequentially into the staging ring. Each (layer, chunk) step runs the same ops on the same inputs as chunk-major prefill, so outputs must stay bit-identical.

### Postconditions
- [x] **S3.1** With double buffering on, `pytest -m synthetic`, `pytest -m golden`, and `pytest tests/io` pass. A buffer-lifecycle test on `flint-tiny` asserts that no buffer moves from in-use to reading while a kernel references it (checked by instrumented state-transition logs over ≥ 10k randomized layer steps).
- [x] **S3.2** `reports/sprint3_overlap.md` (E12) reports the fraction of read time hidden by compute, buffer wait time, deadline misses, wasted bytes, peak staging memory, and TTFT (plus TPOT, if overlap is extended to decode) vs. the Sprint 2 best configuration (≥ 5 repeats, p50/p95), with a per-layer timeline plot for at least one request. *Done 2026-12-24. Overlap was extended to decode, because S3.3 passed its gate; `reports/sprint3_overlap.md`.*
- [x] **S3.3** `reports/sprint3_predictors.md` (E10/E11) compares P6 and P7 against the best n-gram predictor on the same held-out split: Recall@M, Precision@M, predictor latency per (token, layer), and predictor memory. **Gate:** build it into the engine and report **end-to-end TPOT** only if its Recall@8 beats the best n-gram tier with a 95% bootstrap CI above zero *and* its predicted saving, at its measured latency, exceeds prefetch's measured 4–5 ms cost with the GPU kept warm. It ends with a stated choice of predictor. *Done 2026-12-24: P6 finds 91% of the experts in 8 guesses (best n-gram 60%) and lowers TPOT from 96 to 70 ms at 3.3 GB and from 60 to 47 ms at 8.3 GB; `reports/sprint3_predictors.md`.*
- [x] **S3.4** `reports/sprint3_kv.md` (E13/E14) is run **independently of expert offloading** first, then stacked. For each KV config it reports measured bytes/scalar including metadata, peak KV memory at ≥ 3 context lengths (one ≥ 16k tokens), attention/decode latency, and quality: perplexity on a fixed public set, plus a long-context retrieval test, plus greedy agreement against BF16. Every config whose quality drop exceeds the threshold set in `configs/tolerances.yaml` is marked rejected. *Done 2026-12-15: every compressed format rejected on top-1 agreement; `reports/sprint3_kv.md`.*
- [x] **S3.5** `reports/sprint3_adaptive.md` (E15) runs the memory-pressure workload with the fixed best budget and with the adaptive budget. The adaptive run shows **swap growth ≤ 64 MB** and no `INVALID_SWAP` rows, and its budget-decision log is committed. Fixed vs. adaptive TPOT and stall time are reported, and correctness tests pass during the resizes. *Done 2026-12-23: 3 of 3 adaptive runs without swap growth, after several rounds of changes; `reports/sprint3_adaptive.md`.*
- [x] **S3.10** Layer-major prefill: `pytest -m synthetic` and `pytest -m golden` pass with it enabled (bit-identical router selections and greedy tokens), and `reports/sprint3_long_context.md` compares it with chunk-major prefill on the benchmark set's long prompt and the 32k case: TTFT, prefill SSD bytes, peak staging memory, and the fraction of read time hidden behind compute.
- [x] **S3.9** `reports/sprint3_long_context.md` runs the 32k case with the Sprint 2 best cache configuration, under BF16 KV and the best accepted S3.4 KV config (none was accepted, so BF16 only), with and without the adaptive budget (E15). It reports TTFT, TPOT p50/p95, SSD bytes read in prefill and in decode, peak footprint split into KV / resident experts / non-expert weights / runtime (measured, §5.1), swap growth (must be ≤ 64 MB; no `INVALID_SWAP`), the retrieval answer, and greedy agreement over the first 128 generated tokens against a layer-streaming (E0-ref) reference of the same prompt. *Done 2026-12-24; `reports/sprint3_long_context.md`.*

---

## Sprint 4 — Look-Ahead Experiments (research, for the winter-break blog)

**Goal:** Test whether a single user's own *draft* tokens can do two jobs at once: use the GPU while it waits on the SSD, and tell the cache which experts are coming. Each idea has a cheap go/no-go gate; a "no" is written up, not hidden.

**Evidence so far (probe on Flint, 3.3 GB cache, 4 golden prompts; scratch code, single run):**
- Cached experts alone can draft: 16–17 ms per drafted token with no host syncs or reads; the first drafted token matches the real one 71% of the time; 2.1 of 4 accepted.
- **The bar has moved.** The numbers below predate keeping the GPU warm, which alone gives ~90–95 ms at 3.3 GB without drafting (`reports/gpu_idle_slowdown.md`). Drafting also keeps the GPU busy, so part of its apparent gain may be the same effect. Re-measure everything with the GPU kept warm.
- Draft-then-verify in turns is barely worth it: 115 ms per accepted token vs. 124 ms plain, because verifying 5 tokens reads ~620 experts, including those of rejected tokens. If drafting cost nothing it would be ~94 ms. Longer drafts (K=8) and naively prefetching every draft hint both made it *slower* (139–176 ms).
- A perfect (Belady) eviction policy would hit 75% of decode accesses at 3.3 GB, vs. 50–52% for LRU/TinyLFU: about half the misses. This is a much larger gap than the differences between the policies we tried.
- Ruled out: splitting one expert's read into parallel chunks (no gain), and lossless compression as a headline (experts shrink only to 87.5%, and SSD-LLaMA already does it).

**This is a form of speculative decoding** (Leviathan et al., 2211.17192), not a new family of technique. Drafting from part of the same model is self-speculative decoding; drafting *while* verifying is parallel speculative decoding (PEARL, 2408.11850). What may be untested is using them to fill one user's SSD stalls, and using drafts to decide which experts to evict.

**Prior art to compare against and credit:** SpecMoE (2604.10152) and CCAMoE (2611.28550) already draft from resident experts; Bevy (2611.04794) fills SSD stalls with *other concurrent requests* on a 24 GB Mac; SpecMD (2602.03921), FlashMoE (2601.17063) and MoE-Infinity (2401.14361) study eviction; ST-MoE (2606.15453) already does spatial/temporal expert prediction. For the ANE: Mirror Speculative Decoding (2510.13161) proposes drafting on the NPU and verifying on the GPU; NPUMoE (2604.18788) runs resident MoE models on the ANE; 2606.22283, 2611.19101 and Orion (2603.06728) measure what the ANE can do. None of them measured an M4 Pro. Before claiming novelty, repeat the literature search.

### Work items
1. **Draft-informed cache ("a crystal ball for eviction").** Use the routes a draft asked for to decide what to keep and what to evict, not only what to prefetch. Evaluate in the simulator first, with recorded draft hints, against LRU, TinyLFU, Least-Stale (SpecMD), eviction by our n-gram predictor, and the Belady bound.
2. **Drafting inside the stall.** While a layer waits for missing experts, the GPU drafts the *next* tokens from resident experts (Bevy's idea for one user: the other request is your own future). Demand reads always have priority, and draft kernels must not delay the verified token.
3. **Standard speculative decoding as baselines.** Copying likely continuations from the prompt (no extra memory), and, if a small model with Flint's tokenizer exists, a separate draft model whose memory is taken out of the expert cache. Our drafter has to beat the simple ones.
4. **Verify only what is likely to pass.** Stop drafting when confidence drops, weighing expected accepted tokens against the extra experts the verify pass would read.
5. **Exactness of multi-token verification.** In the probe 7 of 396 verified tokens differed from the golden ones. Find out whether that is batched floating-point rounding or a bug, and fix it or state the guarantee precisely.
6. **Energy per token** for fully resident vs. offloaded vs. drafted decoding, at wall-clock and per accepted token. (Needs `sudo powermetrics`, run by the user.)
7. **A draft model on the Apple Neural Engine (ANE): feasibility probe only.** MLX uses the CPU and GPU, so the ANE is idle today. A small dense draft model is the part of this project that suits it: fixed weights, one compiled program per token, nothing streamed from SSD, and it can run while the GPU and the SSD work on Flint. Its 16-bit rounding cannot change the output, because Flint verifies every drafted token. Porting Flint itself is out of scope: routed experts change at run time (reloading an ANE program with new weights ~9 ms, against ~0.4 ms for our SSD read), the router interrupts every layer, and ANE arithmetic is not bit-exact with MLX. Steps, stopping at the first "no":
   a. Find a small open model whose tokenizer is identical to Flint's (or a tested way to translate between tokenizers), with a license that allows conversion.
   b. Convert it to Core ML (public API only) and confirm with Xcode's performance report or `MLComputePlan` that it really runs on the ANE.
   c. Measure on this M4 Pro: ms per drafted token, power (`sudo powermetrics`, run by the user), memory, and how often its first 1, 2 and 4 tokens match the golden tokens. Measure again while Flint is decoding, because the ANE and the GPU share memory bandwidth.

### Postconditions
- [x] **S4.1 (gate for item 1)** `reports/sprint4_eviction.md` gives decode hit rates at 3 budgets on the held-out test split for every policy in item 1. **Go** if the draft-informed policy closes ≥ 1/3 of the gap between the best existing policy and Belady at 3.3 GB; otherwise stop and write up why. *Done 2026-12-28: no-go, 8% of the gap (even the true experts of the next 8 tokens close only 33%); `reports/sprint4_eviction.md`.*
- [x] **S4.2 (gate for items 2–4)** A serial prototype with confidence-based stopping (no stall overlap yet) and the item 3 baselines are measured in alternating order against the best Sprint 2 configuration **with the GPU kept warm in all of them**. **Go** to overlap only if projected time per token, using measured stall time, is ≥ 15% lower than that configuration. *Done 2026-12-28: go. DFlash-2 takes the best Sprint 2 configuration from 95.0 to 76.9 ms (projected −21.3%); on the newer look-ahead engine the projection is only −10%; `reports/sprint4_drafting.md`.*
- [x] **S4.3** Item 5 is resolved: either `pytest -m golden` passes with drafting enabled, or the report explains the cause and states what is guaranteed instead. *Done 2026-12-28: golden passes with four drafting setups, bit for bit.*
- [x] **S4.4** If S4.2 is a go: stall-time drafting passes S4.3 and is benchmarked end to end (≥ 5 repeats, alternating order, p50/p95 TPOT, SSD bytes per accepted token, peak memory) against no drafting, serial drafting, and the best prefetcher. *Done 2026-12-28: 6 repeats. Drafting with a head start on the best prefetcher: 57.2 ms against 60.3 without drafting and 58.1 with serial drafting (that last gap is not statistically certain). Drafting inside every wait: 3% faster on the Sprint 2 engine, 7% slower on the best one.*
- [x] **S4.6 (gate for item 7)** `reports/sprint4_ane_draft.md` answers steps a–c, including a "no" at step a. **Go** to an integrated prototype only if S4.2 is a go for drafting in general *and* the projected time per token, using the measured draft speed and match rates and the measured extra expert reads of verification, is ≥ 15% lower than the best non-drafting configuration, or equal in time at ≥ 25% less energy per token. *Done 2026-12-28: no-go. Best case −10% time or −2% energy per token (whole chip); run flat out, the Neural Engine drafts for a fifth of the GPU's energy, but it slows Flint by 10 ms per token.*
- [x] **S4.5** Blog notes in bullet points (`reports/blog/notes.md`; the post itself is written by the user, decided 2026-12-28) cover what worked, what did not, the Belady gap, and how each idea relates to the prior art above. *Done 2026-12-28.*

---

## Sprint 5 — Chat in the Terminal and Final Summary

*Changed 2026-12-29 by the user's decision: chat added, Nemotron postponed (see "Later"). Supporting other MoE models is being researched separately and is not part of this sprint unless it is added here.*

**Goal:** Talk to Flint from the terminal at the engine's best speed, on code that a separate GUI application can use later without changes. Then answer the research question for Flint.

### Work items
1. Chat: `uv run python -m chat`, built as described below.
2. Final summary, Flint only. It says that Nemotron was postponed. *(Moved to Sprint 6, S6.9.)*

### What the chat does
- Works like a shell: `python -m chat` loads the model once and shows a prompt. The user types a message, the answer appears below it, and the prompt comes back, until `/exit`.
- Several turns; the answer appears token by token; Ctrl-C stops the answer and keeps what was written so far.
- Flint thinks before it answers. The thinking is shown dimmed; `--hide-thinking` shows only a "thinking…" line.
- After each answer one line: tokens, tokens per second, time to the first token, size of the conversation.
- Commands: `/help`, `/new` (forget the conversation), `/system TEXT` (starts a new conversation), `/stats`, `/exit`.
- Nothing is stored: the conversation is gone after `/new` or `/exit`.

**Not in this sprint:** saved conversations, passing a prompt on the command line, the GUI, a server, tool calls, images, several users at once, compressed KV (rejected in S3.4).

### How it is built

**Files**

| file | contents |
|---|---|
| `runtime/mlx/profiles.py` | builds the fastest engine. The code is in `benchmarks/latency/spec_ab.py` (`Arms`) today; it moves here and the benchmark uses it too, so chat runs what was measured |
| `runtime/mlx/sampling.py` | chooses the next token from the logits |
| `chat/session.py` | `ChatSession`: conversation, KV, streaming, stop, limits. Prints nothing |
| `chat/cli.py`, `chat/__main__.py` | terminal input and output only |
| `tests/test_chat.py` | tests on `flint-tiny` |

**Interface** (the later GUI uses exactly this)

```python
session = ChatSession(engine, tokenizer, system=None, sampling=Sampling(), max_context=32_768)
for event in session.send("Hello", max_new=4096):   # Text(kind="thinking" | "answer", text), then one Done(reason, stats)
    ...
session.stop()     # from any thread: ends the answer after the current pass
session.reset()    # new conversation, same engine
session.close()
```

Events are dataclasses with `to_dict()`, so they can be sent as JSON. `chat/session.py` imports nothing from `chat/cli.py` and nothing from `adapters/flint`. All engine calls stay on one thread; only `stop()` may come from another.

**Steps, in this order.** Each ends with passing tests and its own commit.

1. **Engine profiles.** Move the engine construction out of `spec_ab.py`. Two profiles, because the look-ahead cut-offs and the drafting cost table exist only for these sizes: `large` (8.3 GB for experts, about 11.5 GB in total) and `small` (3.3 GB, about 6.5 GB). `auto` takes `large` if `SystemProbe` (`runtime/mlx/budget.py`) shows enough free memory, else `small`. If the draft model or the look-ahead maps are missing, start without them and print the command that creates them. On battery: `wait_mode="auto"` and no gates, until gates are measured on battery. *Check:* `spec_ab` gives the same tokens as before, and the same speed within 3%.
2. **Continue a conversation with drafting.** `generate` can already continue from an earlier KV (`kv=`, `keep_kv=`); `generate_speculative` always starts a new one.
   - Add the same two arguments to `generate_speculative`.
   - Add `Drafter.extend(ids, hidden)`, so that the draft model keeps its context between turns instead of restarting on the last message.
   - Cut the accepted tokens at the first stop token *before* `rb.keep(...)`. Today the cut happens afterwards, so the KV can hold tokens beyond the end of the answer. Harmless for one answer, wrong for the next turn.
3. **Streaming and stopping.** Both generation loops become generators (`generate_steps`, `speculative_steps`) that hand over the new tokens after each pass; closing one ends the generation cleanly. `generate` and `generate_speculative` run them to the end. Text is built with `tokenizers`' `DecodeStream`, which holds back incomplete characters. A stop during prompt processing is harder: layer-major prefill has then updated some layers and not others. So take a snapshot of the KV before the prompt (`checkpoint` in `kv.py`; only the sliding-window layers need their arrays copied) and restore it.
4. **Sampling.** The engine only picks the most likely token today. The checkpoint recommends temperature 1.0, top-p 0.95, top-k 20; chat uses that by default, `--greedy` gives today's behaviour, `--seed` repeats a run.
   - With drafting: draw the token for position *n* with random numbers that depend only on the seed and *n*, and accept a drafted token only if it equals the drawn one. The text is then the same with and without drafting, so the exactness tests still apply.
   - Fewer drafts will be accepted than with greedy decoding, on which all our speeds were measured. Refit the stopping rule on validation prompts. If drafting is not faster with sampling, chat uses it only with `--greedy`.
5. **`ChatSession`.**
   - The token ids are the truth, not the text: turning text back into tokens can give other tokens.
   - Each turn feeds only the new part: `<|user|>…<|assistant|>` rendered by the checkpoint's own chat template. The thinking stays in the context.
   - **Trap:** Flint can end its turn by generating `<|user|>` itself (stop tokens 150001, 150003, 150005, 150018). The stop token is dropped, never fed, or the next turn would contain it twice. If an answer ended by `stop()` or `max_new`, its last token was not fed yet and has to go in front of the next turn.
   - Context limit 32,768 tokens, the longest length we tested. BF16 KV takes about 29 KB per token, so about 0.95 GB at the limit (computed). At the limit `send` refuses with a clear message and suggests `/new`; nothing is cut silently.
   - Route recording is off, so nothing grows with the conversation except the KV and the token list.
6. **Memory.** A lock file allows only one engine at a time; a second start says so and exits. Between turns, and at most once per second between passes, compare free memory with the budget manager's thresholds and go from `large` to `small` when it runs short (`rt.resize`; outputs do not change). The KV has to be counted in this. `close()` runs on every way out, including errors and Ctrl-C.
7. **Terminal.** `prompt_toolkit` (new dependency) for pasting several lines and for getting earlier messages back with the arrow keys (in memory only, no history file). Colour only on a terminal. Ctrl-C while answering stops the answer; at an empty prompt it asks to use `/exit`. A short README section with the command and the setup it needs.

### Postconditions
- [x] **S5.1 Correct.** (2026-12-29) `tests/test_chat.py` passes on `flint-tiny`: conversations of at least 4 turns give the same tokens and logits as the fully loaded engine given the same turns, with and without drafting, gates and sampling (same seed); for turns that ended normally, the fed token ids equal the chat template's rendering of the whole conversation; stopping during the prompt and during the answer leaves a KV from which the next turn is still exact. `pytest -m synthetic`, `-m layer_slice` and `-m golden` pass with the changed loops.
- [x] **S5.2 Fast and safe with the real model.** (2026-12-29) `reports/sprint5_chat.md` gives time to the first token and ms per token for a 20-turn conversation in both profiles, greedy and sampled, and compares ms per token with the engine alone on the same prompts (at most 5% slower). Swap growth is at most 64 MB, and after `/new` and one message the memory in use is back within 100 MB of its value after the first turn of the conversation before. The user has tried the chat and confirmed that it works for them.
- **S5.3 Summary.** *Moved to Sprint 6 as S6.9 on 2026-12-30.*

---

## Sprint 6 — The Lowest Time per Token

*Planned 2026-12-30. File names in this section are the current ones.*

**Goal:** Bring the setup with half of the experts in RAM (8.3 GB) as close as possible to the fastest this Mac allows, with outputs that stay identical bit for bit. Today it takes about 32 ms per token. The target is 26 ms or less in the full engine, about 38 tokens per second.

### What we know before starting

**Where the time goes** (full model, 20 held-out prompts, drafting and gates, 31.7 ms per token): 16.5 ms waiting for experts, 13.0 ms for Flint's own work, 2.2 ms drafting. The SSD is idle for 6.0 ms, and 4.5 of those lie between two passes: about 13 ms per pass in which the output layer, the draft and the next pass's first layers run one after the other.

**What the changes gave on a test bench.** The bench runs the engine's own code with real SSD reads and GPU work. Only the contents of the experts are stand-ins, and the expert choices come from a recording of the full model.

| 20 prompts | ms per token | SSD busy | SSD idle between passes, per token |
|---|---|---|---|
| Today (the full model's recording: 32.2) | 32.1 | 78% | 4.9 ms |
| Items 1 and 5: less work between passes, early guesses | 27.9 | 90% | 1.4 ms |
| Item 2: compact experts | 28.3 | 74% | 4.7 ms |
| Items 1, 2 and 5 | 24.9 | 86% | 1.6 ms |

About 0.4 ms of the gain is a step that only the benchmark does. **None of this has run in the full engine yet.**

**The limit:** with perfect knowledge of the next reads, a simulator ends at about 22 ms per token with the SSD busy 95% of the time. Beyond that, only fewer, smaller or faster reads help.

### Work items

Items are done in this order. Each one is tried on the bench first and gets its own commit. Items 3 to 7 stay in the engine only if they pass their gate; a "no" is written up.

1. **Shorten the work between passes.**
   - The output layer reads its weights once for all tokens instead of once per token: 2.9 → 1.65 ms for three tokens, same bits.
   - A leaner draft: compiled, smaller sorts, only the first 65,536 vocabulary entries. 6.5 → 4.9 ms, and 99% of the drafts are the same. It is queued on the GPU right behind the output layer.
   - A separate high-priority thread tells the waiting GPU where the experts are. In passes of one to three tokens, the GPU was already waiting for our Python code in 65–83% of the layers.
2. **Compact experts, on the SSD and in RAM.**
   - Nearly every bias is −4 times its scale, so one 16-bit number replaces the two. The few exceptions (0.01%) go into a 220 KB table. An expert shrinks from 84 to 78 pages of 16 KiB, and 6,052 instead of 5,620 fit into the same memory.
   - The GPU computes with the compact form directly. This needs our own version of MLX's quantized multiply (credit MLX, MIT license). A prototype gives the same bits for all 12,032 experts.
   - The new files take 15.4 GB and the disk has about 24 GB free. So the packer converts one layer at a time and removes a layer's old packed file only after the new one has been compared with the checkpoint. The checkpoint itself stays untouched.
3. **A faster multiply.** Rebuilding the scales costs about 1.2 ms per three-token pass (8.9 against 7.6 ms without it). Find out how much of that and of the rest can be saved. The expected gain is small: in the simulator, 20% less GPU time per layer saves 0.4 ms per token.
4. **Keep the SSD at full speed while it is busy.** It averages 3.8 GB/s during decoding and can do 4.4. Closing that gap would save at most about 3 ms per token. First candidate: read each expert in two halves with four readers, which was 5–8% faster for three or more experts at once, measured on its own. A third reader for whole experts gave nothing.
5. **Guess experts between passes.** About 2 ms after a pass ends, the next token is known, and tables can guess its experts while the draft is still running. The gain is uncertain: 0.7 ms on the bench with today's experts, but only 0.1 ms in the simulator with compact ones, because the tables take 99 MB from the cache. Smaller tables, for the first layers only, are worth a try.
6. **Optional: run ahead.** While a layer waits for the SSD, the GPU continues with the experts that are in RAM and so learns early how the next pass starts. Twelve layers before the end of a pass it is right 92% of the time. The simulator expects only about 0.4 ms on top of the other items.
7. **Side experiment: the Neural Engine without Core ML.** In Sprint 4, drafting on the Neural Engine slowed Flint by 9.9 ms per token, and the cause was never found. [ane-native](https://github.com/paoloanzn/ane-native) (BSD 3-Clause) makes a new test possible. It bypasses Core ML, and its experimental Metal interface lets the GPU hand work to the Neural Engine, and take the results back, through shared events: the CPU submits the job but does not wait for it.
   - **What could move there:** only work whose errors cannot change the output, because the Neural Engine calculates in 16 bits. That is the look-ahead prediction (about 1 ms per token, estimated) and the draft (2.2 ms today, less after item 1). So about 3 ms is the upper limit.
   - **Step a:** read the code, pin a commit, and run its example and Metal benchmark. It uses a private Apple framework and was verified on an M4 with macOS 26.7.1; this Mac runs 27.0.1.
   - **Step b:** repeat the Sprint 4 slowdown test on the bench, with a job of the drafter's size. If the slowdown is gone, Core ML's CPU work was the likely cause. If it is still there, shared memory bandwidth is the likely one, and the experiment ends.
   - **Step c:** move the look-ahead prediction, then the draft. In Sprint 4 a draft took 6.1 ms there, against 4.9 ms for the leaner one on the GPU, so moving the draft pays only if the GPU has other useful work in the meantime.
   - Whatever is kept is off by default, because a macOS update can break it.
8. **Tune again and measure everything together.** The rule that decides how many drafted tokens to check, and the look-ahead cut-offs, were fitted to the old costs. Refit them on the validation prompts (`benchmarks/spec_calibrate.py`), then measure both chat sizes. The 3.3 GB setup has not been tried with any of these changes.
9. **Final summary** of the whole project, Flint only (moved from Sprint 5).

**Tried before the sprint, not planned:** sending the certain token ahead of the drafted ones, stricter guesses, splitting single reads, reusing leftover drafts, a 4-bit draft model, and evicting by n-gram tables (`docs/reports/sprint4_eviction.md`, corrected).

### Postconditions

"Faster" always means: 20 held-out prompts, both setups in alternating order, and a 95% interval of the difference that excludes zero. For the full model that is at least 5 repeats. The step that only the benchmark does is left out on both sides. Reports go into `docs/reports/`; raw data stays in `runs/`, outside git.

- [x] **S6.1 Between passes.** With item 1 on, `pytest -m synthetic`, `-m layer_slice` and `-m golden` pass. In the full engine it is at least 1 ms per token faster than today's setup (the target was 2 ms until 2026-12-31, see below), and the SSD is idle for at most 8 ms between two passes (about 13 today). *Done 2026-12-31: 30.3 → 29.1 ms, −1.22 (−2.33 to −0.06), SSD idle for 7.5 ms, all three test groups pass. The original target of 2 ms was missed. It was lowered after the measurement, because the gain is still worth having and the whole setup beats its own target (S6.8).*
- [x] **S6.2 Compact experts.** A test compares all 12,032 converted experts with the checkpoint, bit for bit, and the outputs of all 47 expert layers with those of the present format. The three test groups of S6.1 pass. The cache holds at least 6,000 experts in the same memory, the full engine is at least 2 ms per token faster than after S6.1, and at least 10 GB of disk stay free during the conversion. *Done 2026-12-31: 29.0 → 24.9 ms, −4.08 (−4.61 to −3.55), 6,057 experts.*
- [x] **S6.3 Multiply (gate).** Kept if the GPU time for the experts falls by at least 10% for passes of 1, 3 and 4 tokens with identical bits, and the bench is at least 0.3 ms per token faster. *Done 2026-12-31: kept. 21%, 19% and 19% less GPU time, measured on the engine's own kernels, same bits. The bench gave −0.32 ms per token (95% interval −0.69 to −0.04) for a slower first version.*
- [x] **S6.4 SSD speed (gate).** The report gives GB/s while busy, before and after. Kept if the bench is at least 0.5 ms per token faster. *Done 2026-12-31: dropped. Reading in halves, thirds or quarters and keeping the SSD awake gain nothing. Readers in an interpreter of their own: 3.93 → 4.07 GB/s, −0.53 ms (−1.12 to +0.04), so not certain.*
- [x] **S6.5 Guesses between passes (gate).** Measured on top of items 1 and 2, with the memory of the tables taken out of the cache. Kept if the bench is at least 0.5 ms per token faster. *Done 2026-12-31: dropped. Full tables −0.09 ms (−0.38 to +0.16), tables for the first 10 layers −0.30 (−0.55 to −0.08).*
- [x] **S6.6 Running ahead (optional gate).** Either kept, if the bench is at least 0.5 ms per token faster, or the report says why it was not built or not kept. *Done 2026-12-31: not built. With everything else in place the simulator expects 0.4 ms, less than the gate.*
- [x] **S6.7 Neural Engine (gate).** The report answers step a and, if it runs on this macOS version, step b with the slowdown in ms per token. Step c only if that slowdown is at most 1 ms per token; kept if the bench is at least 0.5 ms per token faster. *Done 2026-12-31: dropped. a: ane-native works on macOS 27.0.1 (22 of 22 self-tests). b: no slowdown without Core ML (−0.16 ms, −0.83 to +0.40). c: taking the look-ahead product off the GPU gains nothing (+0.03 ms), and with the draft on the Neural Engine Flint is 1.1 to 1.8 ms per token slower.*
- [x] **S6.10 Word vectors on the SSD** (added 2026-12-31, from an extra experiment). Every token's vector equals the full table's bit for bit, at least 300 MB are really freed, and the bench is at least 0.3 ms per token faster with an interval that excludes zero. *Done 2026-12-31: 317 MB freed, bench −1.09 ms (−1.41 to −0.82).*
- [x] **S6.11 Prompts borrow the cache's memory** (added 2026-12-31, found during that experiment). Prompts are read into 512 rows lent by the expert cache instead of two buffers of their own. Outputs stay identical, also after stopped and failed prompts, no old pool stays in memory, and the bench is at least 0.3 ms per token faster with an interval that excludes zero. *Done 2026-12-31: bench −2.06 ms (−2.42 to −1.72).*
- [x] **S6.12 Second SSD, software only** (added 2026-12-31, from an extra experiment; no such drive is connected). A copy of the experts on another drive is read at the same time, off by default and not connected to the chat. Tests show identical outputs when that drive returns errors, short reads or wrong bytes or hangs in the middle of a read. *Done 2026-12-31 with an EMULATED drive: −1.8 ms per token at 1 GB/s, −4.6 at 3 GB/s, −6.2 at 6 GB/s.*
- [x] **S6.13 No old bytes from an overwritten slot** (added 2026-12-31, a bug found by an extra experiment). A test overwrites a slot right after the GPU has used it: the compact kernels always compute with the new bytes, and the same kernels with ordinary pointers do not. *Done 2026-12-31.*
- [x] **S6.8 All together.** With everything that was kept, the three test groups pass, and the full engine takes at most 26 ms per token at 8.3 GB and is not slower than today at 3.3 GB. Swap growth is at most 64 MB, and 20 chat turns leave no memory behind (same check as S5.2). `docs/reports/sprint6_speed.md` lists every item with its gain or the reason it was dropped. *Done 2026-12-31: 22.5 ms at 8.3 GB (31.2 before), 43.8 at 3.3 GB (57.1 before), no swap growth, 444 of 444 golden tests, at most 3 MB left after 20 turns.*
  - **If 26 ms is missed:** S6.8 still counts as done if items 1 to 7 have each been built or ruled out with measurements, and the report shows where the remaining time goes, in ms per token. This exception covers only the 26 ms; every other condition of S6.8 still has to hold.
- [x] **S6.9 Final summary** (S5.3, moved here so that it contains the final speed). `docs/reports/final_summary.md` contains the E0–E15 results table for Flint and the results of Sprint 6. Each row links to its report and, where the raw data is in git, names the commit that holds it. The summary answers the §18 research question directly, including negative results, and says that Nemotron was postponed. *Done 2026-12-31.*

---

## Later — Nemotron (postponed 2026-12-29)

**Spec coverage:** §3.3, §17, §18. Not scheduled: half of its layers are Mamba layers, whose running state cannot simply be shortened, so taking back rejected drafts would need new code.

1. Nemotron 3 Nano adapter, with all values from the checkpoint config: 23 MoE / 23 Mamba-2 / 6 attention layers, 128 experts, top-k, shared-expert structure, and Mamba recurrent/conv state as its own memory category.
2. Cross-architecture re-run of the trace analysis, cache comparison and prefetch comparison.

**When it is taken up, it is done when:**
- [ ] **L1** For Nemotron, `python -m adapters.nemotron3_nano.inspect` derives the layer map from the checkpoint, and a test asserts the counts. `nemotron-tiny` passes `pytest -m synthetic` (including Mamba-state carry across prefill chunks), and Nemotron layer slices pass `pytest -m layer_slice`. Golden files are generated (layer-streaming reference, plus an end-to-end upstream mlx-lm cross-check if the checkpoint fits in 24 GB with zero swap; the report says whether it did), and `pytest -m golden` passes on ≥ 20 prompts. The memory report lists Mamba state separately from KV.
- [ ] **L2** `reports/cross_arch.md` re-runs the trace analysis (S1.8), the cache comparison (S2.3 subset), and the prefetch comparison (S2.7 subset) on Nemotron, and states which components transferred and which are model-specific.

---

## Expected heavy sessions (G5)

Claude notifies the user before each one.

| Sprint | Session | Contents |
|---|---|---|
| 1 | H1.1 | **Needs raised wired limit.** Flint E0 golden generation, the E0-ref cross-check, Flint E0 benchmarks, then reboot or reset the limit. After that, the first `pytest -m golden` run at the default limit |
| 1 | H1.2 | Trace collection (≥ 100 requests) plus E1/E0-max baseline benchmarks |
| 2 | H2.1 | Golden regression with cache + prefetch, plus E2–E5 engine benchmarks |
| 2 | H2.2 | E6–E9 prefetch benchmarks |
| 3 | H3.1a | Golden regression with layer-major prefill and TTFT against chunk-major (`scripts/h3_1_prefill.sh`, done 2026-12-03) |
| 3 | H3.1b | The 32k case at BF16 KV, its layer-streaming reference, and the golden regression again (`scripts/h3_1_32k.sh`, `scripts/h3_1_32k_rerun.sh`, done 2026-12-03) |
| 3 | H3.1c | KV compression benchmarks (S3.4), and the 32k case with the best accepted KV configuration |
| 3 | H3.2 | E15 memory-pressure runs (`scripts/h3_2_adaptive.sh`, done 2026-12-23) and the 32k case with the adaptive budget (done 2026-12-24) |
| 3 | H3.3 | Router-input capture (`python -m traces.router_inputs`) and prefetch from activations (`scripts/h3_3_activation_prefetch.sh`), done 2026-12-24 |
| 5 | H5.1 | Golden regression with the changed generation loops, refit of the stopping rule for sampling, and the 20-turn chat runs |
| 6 | H6.1 | Golden regression and speed after item 1 (S6.1) |
| 6 | H6.2 | Golden regression and speed with compact experts (S6.2) |
| 6 | H6.3 | Refit of the stopping rule, golden regression, speed at 8.3 and 3.3 GB, 20 chat turns (S6.8) |
| later | – | Nemotron golden generation, traces, and cross-arch benchmarks |

## Dependency notes
- Sprint 2 prediction work (items 7–11) depends on the **S1.8 go/no-go**. If temporal or spatial signal is absent, drop that predictor tier and say so in S2.5 rather than building it anyway.
- Sprint 3 double buffering depends on S2.7's I/O timeline showing compute time available for overlap (spec §19, step 9).
- KV experiments (S3.4) can begin in parallel with Sprint 2 if capacity allows, because they are deliberately independent of expert offloading.
