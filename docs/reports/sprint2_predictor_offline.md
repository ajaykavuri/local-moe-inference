# Sprint 2 — Offline routing-history predictor evaluation

Traces: `traces/datasets/flint-b1c3058` · decode phase · top-6 of 256 experts · 47 MoE layers · trained on 71 train requests, hyperparameters chosen on the val split, **all numbers below on the 20 held-out test requests** (split by whole request/session; no request id appears in two splits, asserted by `tests/test_traces.py`).

Recall@M = fraction of the router's 6 experts that are among the M predicted; Precision@M = fraction of the M predicted that the router selects. Each prediction is for one (token, MoE layer); the spatial context is the same token's previous MoE layer, the temporal context the previous token's same layer.

## Ladder (test split)

| Predictor | Recall@6 | Recall@8 | Recall@12 | Recall@16 | Prec@6 | Prec@8 | Prec@12 | Prec@16 | wasted MB/token @8 | CPU µs / prediction |
|---|---|---|---|---|---|---|---|---|---|---|
| P0 none | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | – |
| P1 popularity | 0.104 | 0.128 | 0.170 | 0.206 | 0.104 | 0.096 | 0.085 | 0.077 | 468 | 3 |
| P2 spatial bigram | 0.389 | 0.446 | 0.525 | 0.580 | 0.389 | 0.335 | 0.262 | 0.217 | 344 | 12 |
| P3 temporal bigram | 0.239 | 0.285 | 0.356 | 0.411 | 0.239 | 0.213 | 0.178 | 0.154 | 407 | 13 |
| P4 spatial+temporal | 0.392 | 0.450 | 0.531 | 0.586 | 0.392 | 0.337 | 0.265 | 0.220 | 343 | 23 |
| P5 + trigram backoff | 0.534 | 0.598 | 0.672 | 0.717 | 0.534 | 0.448 | 0.336 | 0.269 | 286 | 203 |

*Wasted MB/token @8*: bytes of the 8 predicted experts per layer that the router did not pick, summed over the 47 MoE layers, before any cache effect (an already-resident prediction costs no read; S2.7 measures the real waste).

*CPU note*: P5's time was measured before its tables were compacted (2.1 GB to 0.34 GB, identical top-8 picks on 10,716 val predictions); the compact version takes ~80 µs per prediction on the same machine.

## Do P2–P5 beat P1 by more than noise?

The predictors are deterministic, so run-to-run noise is request-sampling noise: 95% bootstrap CI of the recall difference vs P1, resampling whole test requests (2000 resamples).

| Predictor | ΔRecall@6 vs P1 [95% CI] | ΔRecall@8 vs P1 [95% CI] | ΔRecall@12 vs P1 [95% CI] | ΔRecall@16 vs P1 [95% CI] | beats P1? |
|---|---|---|---|---|---|
| P2 spatial bigram | +0.285 [+0.279, +0.292] | +0.318 [+0.311, +0.326] | +0.355 [+0.347, +0.362] | +0.374 [+0.365, +0.383] | **yes** |
| P3 temporal bigram | +0.135 [+0.131, +0.140] | +0.157 [+0.152, +0.162] | +0.186 [+0.180, +0.191] | +0.205 [+0.199, +0.211] | **yes** |
| P4 spatial+temporal | +0.288 [+0.282, +0.295] | +0.322 [+0.315, +0.329] | +0.361 [+0.353, +0.368] | +0.380 [+0.371, +0.389] | **yes** |
| P5 + trigram backoff | +0.430 [+0.416, +0.443] | +0.470 [+0.455, +0.485] | +0.502 [+0.486, +0.518] | +0.511 [+0.495, +0.528] | **yes** |

P5 vs P4 (does trigram context add anything?): ΔRecall@6/8/12/16 = +0.141 / +0.148 / +0.141 / +0.131.

## Online session adaptation (P4)

| Variant | Recall@6 | Recall@8 | Recall@12 | Recall@16 | CPU µs / prediction |
|---|---|---|---|---|---|
| static offline counts | 0.392 | 0.450 | 0.531 | 0.586 | 22 |
| online, no decay | 0.393 | 0.451 | 0.532 | 0.588 | 28 |
| online, exponential decay | 0.398 | 0.457 | 0.539 | 0.596 | 27 |

## Distribution shift

Train on general-QA requests only (14 train requests), test on coding test requests (4); in-domain reference: train on coding (14), same test set.

| Predictor | train general → test coding Recall@8 | train coding → test coding Recall@8 | gap |
|---|---|---|---|
| P1 popularity | 0.063 | 0.156 | -0.093 |
| P4 spatial+temporal | 0.247 | 0.480 | -0.233 |

## Chosen hyperparameters (val split)

```json
{
 "spatial": {
  "alpha": 0.05
 },
 "temporal": {
  "alpha": 0.05
 },
 "combined": {
  "w_spatial": 0.8,
  "w_temporal": 0.2,
  "w_unigram": 0.0,
  "alpha": 0.05
 },
 "trigram": {
  "w_spatial": 0.8,
  "w_temporal": 0.2,
  "w_unigram": 0.0,
  "alpha": 0.05,
  "tri_min_count": 1,
  "alpha_tri": 0.25
 },
 "online": {
  "nodecay": {
   "w_spatial": 0.8,
   "w_temporal": 0.2,
   "w_unigram": 0.0,
   "alpha": 0.05,
   "online": "nodecay",
   "online_gamma": 1.0,
   "online_weight": 1.0
  },
  "decay": {
   "w_spatial": 0.8,
   "w_temporal": 0.2,
   "w_unigram": 0.0,
   "alpha": 0.05,
   "online": "decay",
   "online_gamma": 0.97,
   "online_weight": 16.0
  }
 }
}
```
