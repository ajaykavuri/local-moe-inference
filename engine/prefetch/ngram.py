"""Routing-history n-gram predictor (spec §9.4, Sprint 2 item 7).

Predicts expert-membership scores for one MoE layer of one token from routing history:

    P1  unigram      P_g(e | l)                          per-layer popularity
    P2  spatial      P_s(e | R_{t,l-1})                  previous MoE layer, same token
    P3  temporal     P_t(e | R_{t-1,l})                  same layer, previous token
    P4  combined     ls*P_s + lt*P_t + lg*P_g            (§9.4.5)
    P5  trigram      P4 with P_s, P_t backed off from trigram contexts
                     (R_{t,l-2}, R_{t,l-1}) and (R_{t-2,l}, R_{t-1,l})  (§9.4.7)

Set contexts are factorized (§9.4.6): P(e | R) = mean_{p in R} P(e | p), each smoothed toward the
lower-order estimate: P(e | p) = (N(p, e) + a * P_lower(e)) / (N(p) + a). Tables are dense
[E, E] per layer for bigrams and sorted sparse int64 keys for trigrams.

Context never crosses request boundaries (§9.4.8): `fit` counts within requests only, and the
runtime resets session state at each request. Optional online adaptation (§9.4.9) adds
exponentially decayed session counts to the offline ones.

Layer indices here are positions in the MoE-layer list (0..n_moe-1), not transformer block ids.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TIERS = ("unigram", "spatial", "temporal", "combined", "trigram")


@dataclass
class NgramConfig:
    tier: str = "combined"
    alpha: float = 4.0              # smoothing pseudo-count toward the lower-order estimate
    alpha_tri: float = 4.0
    tri_min_count: int = 3          # trigram contexts seen fewer times back off entirely
    w_spatial: float = 0.5
    w_temporal: float = 0.4
    w_unigram: float = 0.1
    online: str = "off"             # "off" | "nodecay" | "decay"
    online_gamma: float = 0.97      # per-token decay of session counts
    online_weight: float = 1.0      # session count weight relative to offline counts

    def __post_init__(self):
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}")
        if self.online not in ("off", "nodecay", "decay"):
            raise ValueError("online must be off|nodecay|decay")


def _pairs(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All (x in a[i], y in b[i]) pairs over rows: a [T, k], b [T, k2] -> flat arrays."""
    k, k2 = a.shape[1], b.shape[1]
    return np.repeat(a, k2, axis=1).ravel(), np.tile(b, (1, k)).ravel()


class _Trigrams:
    """Counts N(c1, c2, e) and N(c1, c2) for one layer, stored compactly: a direct index over the E*E
    contexts plus (expert id, count) entries, 3 bytes each for E <= 256. An earlier layout with sorted
    int64 keys took 2.1 GB over Flint's 94 tables, i.e. as much RAM as ~1,500 cached experts."""

    def __init__(self, E: int):
        self.E = E
        self.start = None                                  # [E*E + 1] first entry of each context
        self.n = None                                      # [E*E] tokens in which the context occurred
        self.e_of = np.zeros(0, np.uint8)
        self.cnt = np.zeros(0, np.uint16)

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.start, self.n, self.e_of, self.cnt) if a is not None)

    def fit(self, c1: np.ndarray, c2: np.ndarray, tgt: np.ndarray) -> None:
        """c1, c2, tgt: [T, k] rows aligned in time (one context pair set per target row)."""
        E = self.E
        if len(tgt) == 0:
            return
        a, b = _pairs(c1, c2)
        T, k = tgt.shape
        ctx_rows = (a.astype(np.int64) * E + b).reshape(T, -1)   # [T, k*k] context ids
        trip = (np.repeat(ctx_rows, k, axis=1) * E + np.tile(tgt, (1, ctx_rows.shape[1]))).ravel()
        keys, cnt = np.unique(trip, return_counts=True)           # sorted by (context, e)
        self.e_of = (keys % E).astype(np.uint8 if E <= 256 else np.uint16)
        self.cnt = cnt.astype(np.uint16 if cnt.max() < 65536 else np.uint32)
        per_ctx = np.bincount(keys // E, minlength=E * E)
        self.start = np.concatenate([[0], np.cumsum(per_ctx)]).astype(np.uint32)
        # a context "occurrence" = one token where the pair co-occurred (dedupe within the row)
        cr = np.sort(ctx_rows, axis=1)
        keep = np.ones_like(cr, bool)
        keep[:, 1:] = cr[:, 1:] != cr[:, :-1]
        self.n = np.bincount(cr[keep], minlength=E * E).astype(np.uint32)

    def smoothed_mean(self, c1: np.ndarray, c2: np.ndarray, lower: np.ndarray, alpha: float,
                      min_count: int) -> np.ndarray | None:
        """mean over the context pairs (c1 x c2) seen >= max(min_count, 1) times of
        (N(ctx, e) + alpha * lower(e)) / (N(ctx) + alpha); None if no pair qualifies."""
        if self.start is None:
            return None
        E = self.E
        a, b = _pairs(c1[None, :], c2[None, :])
        ctx = np.unique(a.astype(np.int64) * E + b)
        n = self.n[ctx]
        ok = n >= max(min_count, 1)
        if not ok.any():
            return None
        ctx, n = ctx[ok], n[ok].astype(np.float64)
        lo = self.start[ctx].astype(np.int64)
        lens = self.start[ctx + 1].astype(np.int64) - lo
        inv = 1.0 / (n + alpha)
        idx = np.repeat(lo - (np.cumsum(lens) - lens), lens) + np.arange(int(lens.sum()))
        acc = np.bincount(self.e_of[idx], weights=self.cnt[idx] * np.repeat(inv, lens), minlength=E)
        return acc / len(ctx) + lower * float(np.mean(alpha * inv))


@dataclass
class NgramPredictor:
    num_experts: int
    n_layers: int
    cfg: NgramConfig = field(default_factory=NgramConfig)

    def __post_init__(self):
        E, L = self.num_experts, self.n_layers
        self.uni = np.zeros((L, E), np.float64)
        self.sp = np.zeros((L, E, E), np.float32)      # sp[l, p, e]: p in layer l-1, e in layer l
        self.sp_n = np.zeros((L, E), np.float32)
        self.tm = np.zeros((L, E, E), np.float32)      # tm[l, p, e]: p at token t-1, e at token t
        self.tm_n = np.zeros((L, E), np.float32)
        self.sp3 = [_Trigrams(E) for _ in range(L)]
        self.tm3 = [_Trigrams(E) for _ in range(L)]
        self.reset_session()

    # ------------------------------------------------------------------ offline fit
    def fit(self, sequences: list[np.ndarray]) -> "NgramPredictor":
        """sequences: per request, decode routing [T, L, k] (int). Counts never cross requests."""
        E, L = self.num_experts, self.n_layers
        tri = self.cfg.tier == "trigram"
        sp3 = {l: ([], [], []) for l in range(2, L)} if tri else {}
        tm3 = {l: ([], [], []) for l in range(L)} if tri else {}
        for seq in sequences:
            seq = np.asarray(seq)
            T = seq.shape[0]
            if T == 0:
                continue
            for l in range(L):
                np.add.at(self.uni[l], seq[:, l].ravel(), 1)
                if l >= 1:
                    p, e = _pairs(seq[:, l - 1], seq[:, l])
                    np.add.at(self.sp[l], (p, e), 1)
                    np.add.at(self.sp_n[l], seq[:, l - 1].ravel(), 1)
                if T >= 2:
                    p, e = _pairs(seq[:-1, l], seq[1:, l])
                    np.add.at(self.tm[l], (p, e), 1)
                    np.add.at(self.tm_n[l], seq[:-1, l].ravel(), 1)
                if tri:
                    if l >= 2:
                        for lst, arr in zip(sp3[l], (seq[:, l - 2], seq[:, l - 1], seq[:, l])):
                            lst.append(arr)
                    if T >= 3:
                        for lst, arr in zip(tm3[l], (seq[:-2, l], seq[1:-1, l], seq[2:, l])):
                            lst.append(arr)
        if tri:
            for l, (a, b, c) in sp3.items():
                if a:
                    self.sp3[l].fit(np.concatenate(a), np.concatenate(b), np.concatenate(c))
            for l, (a, b, c) in tm3.items():
                if a:
                    self.tm3[l].fit(np.concatenate(a), np.concatenate(b), np.concatenate(c))
        self._prior = (self.uni + 1.0) / (self.uni.sum(axis=1, keepdims=True) + E)   # Laplace
        return self

    # ------------------------------------------------------------------ session (online) state
    def reset_session(self) -> None:
        """Called at every request boundary: session counts never leak across requests."""
        E, L = self.num_experts, self.n_layers
        self._s_tm = np.zeros((L, E, E), np.float32) if self.cfg.online != "off" else None
        self._s_tm_n = np.zeros((L, E), np.float32) if self.cfg.online != "off" else None
        self._s_scale = 1.0   # lazy decay: stored counts are true counts / scale

    def observe_token(self, prev: np.ndarray, cur: np.ndarray) -> None:
        """Online update after a decode token: prev/cur are [L, k] routings of tokens t-1, t."""
        if self.cfg.online == "off" or prev is None:
            return
        if self.cfg.online == "decay":
            self._s_scale *= self.cfg.online_gamma
            if self._s_scale < 1e-20:        # renormalize before float32 overflow
                self._s_tm *= self._s_scale
                self._s_tm_n *= self._s_scale
                self._s_scale = 1.0
        inc = 1.0 / self._s_scale
        for l in range(self.n_layers):
            p, e = _pairs(prev[l][None, :], cur[l][None, :])
            np.add.at(self._s_tm[l], (p, e), inc)
            np.add.at(self._s_tm_n[l], prev[l], inc)

    # ------------------------------------------------------------------ scoring
    def _bigram(self, tab, tab_n, l, ctx, lower, sess=None, sess_n=None) -> np.ndarray:
        a = self.cfg.alpha
        num = tab[l][ctx].astype(np.float64)             # [k, E]
        den = tab_n[l][ctx].astype(np.float64)            # [k]
        if sess is not None:
            w = self.cfg.online_weight * self._s_scale
            num = num + w * sess[l][ctx]
            den = den + w * sess_n[l][ctx]
        return ((num + a * lower) / (den[:, None] + a)).mean(axis=0)

    def _trigram(self, tri: _Trigrams, c1, c2, lower) -> np.ndarray:
        p = tri.smoothed_mean(np.asarray(c1), np.asarray(c2), lower, self.cfg.alpha_tri, self.cfg.tri_min_count)
        return lower if p is None else p

    def score(self, l: int, sp_ctx: tuple = (None, None), tm_ctx: tuple = (None, None)) -> np.ndarray:
        """Membership scores for MoE layer position l.
        sp_ctx = (R_{t,l-2}, R_{t,l-1}); tm_ctx = (R_{t-2,l}, R_{t-1,l}); None where unavailable."""
        tier = self.cfg.tier
        prior = self._prior[l]
        if tier == "unigram":
            return prior
        sp1, tm1 = sp_ctx[1], tm_ctx[1]
        ps = pt = prior
        if tier in ("spatial", "combined", "trigram") and sp1 is not None and l >= 1:
            ps = self._bigram(self.sp, self.sp_n, l, np.asarray(sp1), prior)
            if tier == "trigram" and sp_ctx[0] is not None and l >= 2:
                ps = self._trigram(self.sp3[l], sp_ctx[0], sp1, ps)
        if tier in ("temporal", "combined", "trigram") and tm1 is not None:
            ps_t = (self._s_tm, self._s_tm_n) if self.cfg.online != "off" else (None, None)
            pt = self._bigram(self.tm, self.tm_n, l, np.asarray(tm1), prior, *ps_t)
            if tier == "trigram" and tm_ctx[0] is not None:
                pt = self._trigram(self.tm3[l], tm_ctx[0], tm1, pt)
        if tier == "spatial":
            return ps
        if tier == "temporal":
            return pt
        c = self.cfg
        return c.w_spatial * ps + c.w_temporal * pt + c.w_unigram * prior

    @staticmethod
    def top(scores: np.ndarray, m: int) -> np.ndarray:
        idx = np.argpartition(-scores, m - 1)[:m]
        return idx[np.argsort(-scores[idx], kind="stable")]
