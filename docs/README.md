# Reports

[Plan and status](SPRINTS.md) · [notes for the blog](blog_notes.md)

**[Final summary](reports/final_summary.md)** (Sprint 6 on the full model is still open)

## Speed

- [Sprint 6: the lowest time per token](reports/sprint6_speed.md)
- [The GPU waits for experts inside a kernel: the fastest setup](reports/gpu_handoff.md)
- [Drafting with a small model, look-ahead reads, cheaper waits](reports/sprint4_drafting.md)
- [Why the GPU has to be kept warm](reports/gpu_idle_slowdown.md)
- [GPU lockups on long prompts and the fix](reports/gpu_lockup.md)

## Chat

- [Speed, memory and correctness of the chat](reports/sprint5_chat.md)

## Memory and long prompts

- [Fully loaded against streamed from the SSD](reports/sprint1_baseline.md)
- [Which experts to keep](reports/sprint2_cache_policies.md)
- [A cache that gives memory back](reports/sprint3_adaptive.md)
- [Prompts of 32,000 tokens](reports/sprint3_long_context.md)
- [Reading the next layer during the current one](reports/sprint3_overlap.md)
- [Compressed attention memory: rejected](reports/sprint3_kv.md)

## Predicting experts

- [Are expert choices predictable?](reports/sprint1_trace_analysis.md)
- [Prediction from history](reports/sprint2_predictor_offline.md)
- [Prefetch from history](reports/sprint2_prefetch.md)
- [Prediction from activations](reports/sprint3_predictors.md)

## Tried and rejected in Sprint 4

- [Eviction informed by drafts](reports/sprint4_eviction.md)
- [Expert prediction from the draft model](reports/sprint4_draft_experts.md)
- [Drafting on the Neural Engine](reports/sprint4_ane_draft.md)

## Next

- [What other MoE models would need](reports/model_agnosticism.md)

## Raw data and older file names

The raw measurements, the scripts of finished experiments and the research notes were removed from the current version on 2026-12-30. They are in git at commit `7df5630`: for example, `git show 7df5630:reports/data/handoff/engine_8.3.json`.

File names in the plan, the reports and the blog notes are those of that commit. Since then:

| then | now |
|---|---|
| `runtime/mlx/` | `engine/runtime/` |
| `cache/`, `prefetch/`, `storage/`, `traces/`, `common/`, `adapters/` | the same names inside `engine/` |
| `benchmarks/correctness/golden.py`, `benchmarks/latency/spec_ab.py` | `benchmarks/golden.py`, `benchmarks/spec_ab.py` |
| `synthetic/flint_tiny.py` | `tests/flint_tiny.py` |
| `reports/`, `reports/blog/notes.md`, `SPRINTS.md` | `docs/reports/`, `docs/blog_notes.md`, `docs/SPRINTS.md` |
