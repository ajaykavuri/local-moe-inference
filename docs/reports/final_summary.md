# Final summary: Flint on a 24 GB Mac

**Draft, 2026-12-31. Still open: Sprint 6 on the full model.** Everything else is final.

Recursive Flint, `mlx-community/flint-mixed-3-4bit` @ `b1c3058` (17.8 GB) · MacBook Pro, Apple M4 Pro, 24 GB, macOS 27.0.1, MLX 0.32.5

## In short

- Flint runs with about a third or two thirds of the memory it needs fully loaded, and gives **the same output bit for bit**.
- With 3.3 GB for experts (about 6.5 GB for the whole process), a token takes 57 ms. With 8.3 GB (about 11.5 GB), it takes 31 ms. Fully loaded, it takes 14 ms and 18.7 GB. The first version that read every expert from the SSD took 567 ms.
- Sprint 6 brings the 8.3 GB setup from 29.7 to 20.6 ms on a test bench. *Full model: not measured yet.*

## The research question

> Can spatiotemporal routing-history predictors reduce SSD expert-loading stalls in memory-constrained local MoE inference, and how do they compare with activation-based prediction under a fixed unified-memory budget?

**Routing history helps only while the engine is slow; prediction from activations helps in every setup we tried.**

- **History is predictable, but not enough.** The best table over past expert choices finds 60% of the next layer's six experts in eight guesses. A small linear map on the activations finds 91%, with a quarter of the memory.
- **History sped the engine up by 8 to 9 ms per token at first (121 → 109 ms). That gain turned into a loss of 4 to 5 ms** once the GPU was kept awake during reads. Much of the early gain had come from keeping the machine busy.
- **Activations save 24 ms per token at 3.3 GB and 13 ms at 8.3 GB,** measured on that faster engine.
- **When a read is sent matters as much as the guess.** The same accurate predictor made decoding 2 to 7 ms *slower* when its reads were sent after the layer's own reads had finished, not right behind them.
- **Combining both adds nothing:** 0.1 points of recall for 366 MB more.
- **A better replacement rule for the cache hardly matters.** All common rules are within a few points of each other. Perfect knowledge of the future would do far better, but neither history nor drafts came close to it.

So the hypothesis behind the project, that simple statistics of past routes would be enough, did not hold. The work that paid off was elsewhere: reading an expert in one piece, using activations, drafting, not stopping the GPU 47 times per token, and wasting no memory.

## Experiments E0 to E15

ms per token are medians unless noted. Rows from different sprints ran on different versions of the engine, so compare a result with the baseline in its own row.

| | question | result | report | raw data |
|---|---|---|---|---|
| E0 | everything in memory | 14 ms, 18.7 GB; needs a raised GPU memory limit and all other apps closed | [baseline](sprint1_baseline.md) | `sprint1/` |
| E1 | every expert from the SSD, no cache | 567 ms, 2.1 GB | [baseline](sprint1_baseline.md) | `sprint1/` |
| E2 | LRU cache | 3.3 GB: 123 ms, 49% of experts found in RAM; 8.3 GB: 88 ms, 80% | [cache rules](sprint2_cache_policies.md) | `sprint2/` |
| E3 | LRFU | 123 ms, 49% (3.3 GB): no difference beyond noise | [cache rules](sprint2_cache_policies.md) | `sprint2/` |
| E4 | 2Q, TinyLFU | 120 and 119 ms, 50% and 52% (3.3 GB): within the drift between sessions | [cache rules](sprint2_cache_policies.md) | `sprint2/` |
| E5 | prompts kept out of the decode cache | 13% less read from the SSD on mixed sessions, long prompts start sooner; time per token unchanged beyond noise | [cache rules](sprint2_cache_policies.md) | `sprint2/` |
| E6 | reading ahead from the layer before | −8.1 ms, **later a loss** | [prefetch](sprint2_prefetch.md) | `sprint2/` |
| E7 | ... from the token before | −0.6 ms: noise | [prefetch](sprint2_prefetch.md) | `sprint2/` |
| E8 | ... from both | −8.7 ms, **later a loss of 4 to 5 ms** | [prefetch](sprint2_prefetch.md), [why](gpu_idle_slowdown.md) | `sprint2/` |
| E9 | ... with trigrams | −8.4 ms: no better than E8 for more memory | [prefetch](sprint2_prefetch.md) | `sprint2/` |
| E10 | ... from activations | 96 → 70 ms at 3.3 GB, 60 → 47 ms at 8.3 GB | [predictors](sprint3_predictors.md) | `sprint3/` |
| E11 | activations and history together | 91.0% against 90.9% found in eight guesses: not built into the engine | [predictors](sprint3_predictors.md) | `sprint3/` |
| E12 | reading the next layer while computing this one | first token of a 1,123-token prompt: 9.7 → 2.8 s | [overlap](sprint3_overlap.md) | `sprint3/` |
| E13 | attention memory in 8 or 4 bits | **rejected**: the likeliest next token changes in 4 to 7% of cases, 3% was the limit | [attention memory](sprint3_kv.md) | `sprint3/` |
| E14 | ... with TurboQuant | **rejected**: 8 to 10% | [attention memory](sprint3_kv.md) | `sprint3/` |
| E15 | a cache that gives memory back | no swapping in 3 of 3 runs under memory pressure; the fixed cache swapped 2.8 to 3.5 GB | [adaptive budget](sprint3_adaptive.md) | `sprint3/` |

The raw data are in git at commit `7df5630`, under `reports/data/`. For example: `git show 7df5630:reports/data/sprint2_predictor_offline.json`.

## After the planned experiments

| what | result | report |
|---|---|---|
| Keeping the GPU awake during reads | 119 → 100 ms | [idle GPU](gpu_idle_slowdown.md) |
| Drafting with a small model, looking two layers ahead | 3.3 GB: 95 → 57 ms; 8.3 GB: 36 ms | [drafting](sprint4_drafting.md) |
| The GPU waits for experts inside a kernel | 8.3 GB: 36.4 → 31.4 ms | [gates](gpu_handoff.md) |
| Chat in the terminal | as fast as the engine alone | [chat](sprint5_chat.md) |
| Sprint 6: shorter pauses, smaller experts, no idle memory | test bench: 29.7 → 20.6 ms; **full model open** | [Sprint 6](sprint6_speed.md) |

**Did not work:** evicting by what drafts will need ([report](sprint4_eviction.md)), drafting inside the SSD waits ([report](sprint4_drafting.md)), predicting experts from the draft model ([report](sprint4_draft_experts.md)), drafting on the Neural Engine ([Sprint 4](sprint4_ane_draft.md), [Sprint 6](sprint6_speed.md)).

## Limits

- One machine, one model, one user. Whether the results carry over to other models was only researched, not tested ([report](model_agnosticism.md)).
- **Nemotron 3 Nano was postponed.** It was meant to show whether the findings hold for a model with Mamba layers. That question is open.
- Speeds were measured plugged in and with the most likely token. Drawn tokens gain less from drafting.
- The fastest setups rely on Metal features that Apple does not document.
- Most of the ideas are known from papers. The reports name them.
