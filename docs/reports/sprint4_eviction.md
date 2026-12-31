# Can drafts tell the cache what to throw out?

Sprint 4 item 1, postcondition S4.1 · simulator, decode steps of the 20 held-out prompts, the cache persists from prompt to prompt · code `cache/lookahead.py`, `prefetch/draft_hints.py` · data `reports/data/sprint4/eviction.json`

**No-go.** At 3.3 GB, eviction guided by drafts closes 8% of the gap between the best policy without drafts and a perfect one; the plan asked for 33%. It was not built into the engine.

## The idea

A cache should evict what will be needed last. Nobody knows that, so policies guess from the past. A draft of the next few tokens is a guess about the future: run it, note which experts it asks for, keep those, and evict something it did not mention.

## Hit rates

Share of expert accesses in decode that find the expert in RAM. A miss may leave the cache unchanged when everything in it looks more useful.

| policy | 0.83 GB | 3.3 GB | 8.3 GB | gap closed at 3.3 GB |
|---|---|---|---|---|
| LRU | 22.8% | 52.0% | 81.0% | |
| 2Q | 22.9% | 53.1% | 80.7% | |
| LRFU | 24.1% | 52.1% | 82.1% | |
| TinyLFU (what the engine uses) | 22.6% | 50.2% | 79.9% | |
| Least-Stale (SpecMD) | 14.3% | 29.5% | 59.0% | |
| **n-gram** (what usually follows the last token's experts) | **27.1%** | **55.9%** | **82.6%** | 0% = best without drafts |
| drafts from Flint with only the cached experts | 29.0% | 57.3% | 82.8% | 7% |
| drafts from DFlash-2, routes from Flint with only the cached experts | 30.4% | 57.5% | 82.6% | **8%** |
| experts read directly off DFlash-2's vectors | 28.8% | 54.7% | 81.3% | −6% |
| *true* experts of the next 2 tokens | 31.9% | 56.0% | 81.8% | 1% |
| 4 tokens | 37.4% | 58.6% | 82.6% | 14% |
| 8 tokens | 44.6% | 62.3% | 83.6% | 33% |
| 16 tokens | 47.9% | 67.0% | 85.0% | 57% |
| perfect (Belady) | 48.4% | 75.3% | 92.2% | 100% |

DFlash-2 closes 16% of the gap at 0.83 GB and nothing at 8.3 GB. The choice of baseline does not decide the result: counted from the best policy that uses only history (2Q) it closes 20% at 3.3 GB, and from the engine's TinyLFU 29% (too much, because this simulator underrates TinyLFU, see below), both still under a third.

## Why not

- **Look-ahead has to be long.** At 3.3 GB the cache holds about 8 tokens' worth of experts. Which one to evict depends on what happens many tokens from now. Even the *true* experts of the next 8 tokens close only 33%, right at the bar, and at 8.3 GB they close 10%.
- **Drafts get worse with distance.** The routes a draft asks for contain 67% of the true experts for the current token, 47% two tokens later, and 23% seven tokens later.
- **The simulation is kind to drafting.** It does not charge the memory of the draft model (about 310 fewer cached experts at 3.3 GB) or the GPU time of 8 drafted tokens before every real one.

## What is worth keeping

**Nothing for the engine.** *Corrected 2026-12-30: this section used to recommend n-gram eviction, with "about 11% fewer misses" than the engine's TinyLFU. That was wrong.* The simulator behind the table above underrates TinyLFU. The Sprint 2 simulator, whose hit rates matched the real engine exactly, gives:

| found in RAM during decode | 0.83 GB | 3.3 GB | 8.3 GB |
|---|---|---|---|
| TinyLFU as the engine uses it (Sprint 2 simulator) | 30.3% | 55.2% | 82.8% |
| n-gram (table above) | 27.1% | 55.9% | 82.6% |

So n-gram eviction is no better than what the engine already does, apart from 0.7 points at 3.3 GB, too little to trust across two different simulators. The decision against drafts stands: next to the higher TinyLFU values, their lead is smaller still.

## Method and limits

- Settings were chosen on the 20 validation prompts at 3.3 GB and used for all three sizes. The draft policies chose 8 tokens and full trust in the draft, the largest values offered, so a longer draft might add a little. The 16-token row limits how much.
- LRU, 2Q, LRFU and TinyLFU use the settings tuned per cache size in Sprint 2.
- Hints were recorded in the real engine at each cache size, with TinyLFU deciding what was in RAM. With another policy the drafts would have been slightly different.
- Least-Stale was built for prefetch-heavy use, from its paper's description. Of two readings of its layer order the better one on validation is shown. The result says that it does not suit these accesses, not that the paper is wrong.
- **None of this is a new idea.** MoE-SpeQ ([2511.14102](https://arxiv.org/abs/2511.14102)) and MoE-SpAc ([2603.09983](https://arxiv.org/abs/2603.09983)) already use drafts to manage which experts stay in GPU memory. Two recent papers also measure eviction against perfect knowledge: SeqMoE ([2609.12978](https://arxiv.org/abs/2609.12978)) with 8 steps of it and with predictions, and [2611.15842](https://arxiv.org/abs/2611.15842), where 16 tokens of true look-ahead recover 96% of the possible saving. Here 16 tokens close 98% of the gap at 0.83 GB but only 57% at 3.3 GB: the larger the cache, the further ahead one has to see. This report adds one more setting: Flint, one user, an SSD.
