# Can the draft model say which experts come next?

Sprint 4, extra experiment · offline, on recorded runs of all 111 benchmark prompts · Apple M4 Pro, 24 GB · code `prefetch/draft_experts.py` · data `reports/data/sprint4/draft_experts.json`, `draft_experts_savings.json`

**Answer: yes, better than anything else we have for tokens that do not exist yet, and it still does not make Flint faster.** Reading experts earlier no longer helps much, because the SSD is already busy most of the time it could be used; and the draft model and its maps take 0.5 GB from the expert cache.

## The idea

The draft model (DFlash-2) guesses Flint's next 7 *tokens* in one pass. On the way it builds one vector per guessed token. If those vectors also say which *experts* Flint will use for that token, the engine could start reading them before Flint has begun the token.

For each of Flint's 47 expert layers we fitted a linear map from the draft model's vector to that layer's router scores: ridge regression on 71 prompts, its one setting chosen on 20 others, results on the 20 held-out prompts.

## Accuracy

Share of the 6 experts really used that are among 8 guesses, averaged over all layers (95% interval over prompts):

| for the token | draft model | Flint's own last state | both | same experts as the token before |
|---|---|---|---|---|
| being computed now | **60%** (58–61) | 43% (42–45) | 61% (59–62) | 20% |
| one later | **44%** (43–46) | 27% (25–29) | 44% (42–45) | 16% |
| two later | **37%** (35–38) | 21% (19–23) | 36% (34–37) | 15% |

"Flint's own last state" is the same kind of map, fitted on the last thing Flint computed for the previous token. It is the fair comparison: it needs no second model. The draft model beats it by 16 to 18 points, so it knows something about the coming experts that Flint has not worked out yet.

It cannot replace the predictor the engine has, which looks from layer to layer inside a token: 92% one layer ahead, 87% two, 71% eight. The draft model is ahead only where that one has nothing to look at, in the first layers of a token (69% against 41%).

## Would it save time?

Replay of the held-out prompts through a timing model of the engine (cache, SSD queue, compute). "Engine" is the current best, looking two layers ahead. The others add predictions across the token boundary to it.

| time per token, change against the engine | 3.3 GB | 8.3 GB |
|---|---|---|
| engine | 61.1 ms | 44.7 ms |
| + draft model's predictions | +3.5 ms (3.2 to 4.0) | +2.7 ms (2.3 to 2.9) |
| the same, if the draft model used no memory | +0.5 (0.2 to 0.7) | +1.7 (1.5 to 1.9) |
| + **perfect** predictions, draft model's memory paid | −1.2 (−1.7 to −0.7) | −2.8 (−3.3 to −2.4) |
| + perfect predictions, no memory used | −4.8 (−5.1 to −4.5) | −3.6 (−4.0 to −3.2) |

The model charges nothing for running the draft model itself (about 6 ms per pass), so reality would be worse.

- **The ceiling is low.** Knowing the next token's experts perfectly, for free, would save 8% at both sizes.
- **Its memory costs more than its guesses bring.** The weights and the prediction maps together (0.53 GB) take the place of about 380 cached experts at 3.3 GB. That alone costs around 3 ms.
- **A wrong guess is not free.** It uses SSD time that a needed expert was waiting for, and pushes something out of the cache.

Not built into the engine. The same predictions were also tried for deciding what to *evict*, see [sprint4_eviction.md](sprint4_eviction.md).

## Limits

The timing model is a simulation, checked against the real engine but not equal to it. Only linear maps were tried; a map trained together with the draft model could be more accurate, but the row for perfect predictions limits what that could bring here. A slower computer with a faster SSD would shift the balance.
