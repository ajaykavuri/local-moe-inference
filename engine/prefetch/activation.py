"""Activation-aware expert predictor (P6) and its hybrid with the n-gram tables (P7) (spec §9.5, Sprint 3 item 2).

When MoE layer l-1 of a token has routed, its router input x_{l-1} (the normed hidden state) is already computed. Layer l adds one
attention and one MoE output to the same residual stream, so most of what layer l's router will see is already there:

    lens    z_l ~ G_l x_{l-1}                    layer l's own router applied one layer early; no training
    P6      z_l ~ G_l x_{l-1} + W_l x_{l-1} + b  W_l by ridge regression on the lens's error

G_l is layer l's router matrix, z its logits. Candidates are ranked exactly like the router does: sigmoid(z) + expert_bias.
The first MoE layer has no earlier layer in the same token; it is predicted from the LAST MoE layer of the previous token.

    P7      zscore(P6 score) + w * zscore(log n-gram score)

Layer indices are positions in the MoE-layer list. `maps[l]` is the single matrix G_l + W_l, so a prediction costs one
hidden x experts product.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def ridge(X: np.ndarray, Y: np.ndarray, lams) -> list[tuple[np.ndarray, np.ndarray]]:
    """[(W [E, d], b [E])] per lambda, minimizing |Y - XW' - b|^2 + lam * mean feature variance * n * |W|^2."""
    mx_, my = X.mean(0), Y.mean(0)
    A, B = X - mx_, Y - my
    g = (A.T @ A).astype(np.float64)
    c = (A.T @ B).astype(np.float64)
    ev, U = np.linalg.eigh(g)
    uc = U.T @ c
    scale = np.trace(g) / len(g)
    out = []
    for lam in lams:
        W = (U @ (uc / (np.maximum(ev, 0) + lam * scale)[:, None])).T.astype(np.float32)
        out.append((W, (my - W @ mx_).astype(np.float32)))
    return out


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def zscore(s):
    return (s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-12)


@dataclass
class ActivationPredictor:
    maps: np.ndarray        # [L, E, d] float32
    offset: np.ndarray      # [L, E]
    bias: np.ndarray        # [L, E] the routers' expert_bias

    @property
    def nbytes(self) -> int:
        return self.maps.nbytes + self.offset.nbytes + self.bias.nbytes

    def score(self, l: int, x: np.ndarray) -> np.ndarray:
        """x: router input(s) of the previous MoE layer, [d] or [n, d] float32 -> selection scores of layer position l."""
        return sigmoid(x @ self.maps[l].T + self.offset[l]) + self.bias[l]


class EnginePredictor:
    """P6 inside the engine. The scores for the next layer are one extra 256 x 2048 product on the GPU, evaluated together with the router
    the engine waits for anyway (about 11 us per layer); the maps are BF16 (48 MB for Flint), which costs no recall."""

    from_activations = True

    def __init__(self, maps, offset, bias):
        import mlx.core as mx

        self.maps = [mx.array(m).astype(mx.bfloat16) for m in maps]
        self.offset = [mx.array(o).astype(mx.float32) for o in offset]
        self.bias = np.asarray(bias, np.float32)
        mx.eval(self.maps, self.offset)

    @classmethod
    def load(cls, path) -> "EnginePredictor":
        with np.load(path) as z:
            return cls(z["maps"], z["offset"], z["bias"])

    @property
    def nbytes(self) -> int:
        return sum(m.nbytes for m in self.maps) + sum(o.nbytes for o in self.offset) + self.bias.nbytes

    def logits(self, target: int, x):
        """Lazy GPU array [E] for MoE layer position `target`, from the router input x [..., d] of the MoE layer before it; [T, E] for T > 1 tokens."""
        import mlx.core as mx

        x = x.reshape(-1, x.shape[-1]).astype(mx.bfloat16)
        if len(x) > 1:
            return (x @ self.maps[target].T).astype(mx.float32) + self.offset[target]
        return (self.maps[target] @ x[0]).astype(mx.float32) + self.offset[target]

    def score(self, target: int, logits: np.ndarray) -> np.ndarray:
        return sigmoid(logits) + self.bias[target]

    @staticmethod
    def top(scores: np.ndarray, m: int) -> np.ndarray:
        c = np.argpartition(-scores, m - 1)[:m]
        return c[np.argsort(-scores[c], kind="stable")]

    def reset_session(self) -> None:
        pass


class LookaheadPredictor:
    """P6 for the next `len(cuts)` MoE layers at once, with calibrated confidence (engine.prefetch.lookahead_eval).

    For source layer position s the maps of targets s+1, s+2, ... (past the last layer: the next token's first layers) are stacked, so the
    prediction stays one matrix product on the GPU, evaluated with the router. BF16 maps: 48 MB per horizon."""

    from_activations = True

    def __init__(self, maps_bf16, offset, bias, calibration, *, cuts, m: int, top_k: int):
        """maps_bf16 [H, L, E, d] bits, offset [H, L, E], bias [L, E], calibration [H, L, 2]: by horizon - 1 and TARGET layer position.
        cuts: least probability of being needed, per horizon; at most m candidates per layer."""
        import mlx.core as mx

        self.cuts, self.m, self.k = tuple(cuts), m, top_k
        H, (L, E) = len(self.cuts), np.shape(bias)
        if not 1 <= H <= min(L - 1, len(maps_bf16)):
            raise ValueError("one cutoff per horizon, at least one, at most as many as there are maps and other layers")
        self.H = H
        self.targets = [[(s + h) % L for h in range(1, H + 1)] for s in range(L)]
        hs = np.arange(H)
        self.maps = [mx.array(np.concatenate([maps_bf16[h, t[h]] for h in hs])).view(mx.bfloat16) for t in self.targets]
        self.offset = [mx.array(np.concatenate([offset[h, t[h]] for h in hs]).astype(np.float32)) for t in self.targets]
        self.bias = np.stack([np.stack([bias[x] for x in t]) for t in self.targets]).astype(np.float32)               # [L source, H, E]
        self.cal = np.stack([np.stack([calibration[h, t[h]] for h in hs]) for t in self.targets]).astype(np.float32)  # [L source, H, 2]
        mx.eval(self.maps, self.offset)

    @classmethod
    def load(cls, path, **kw) -> "LookaheadPredictor":
        H = len(kw["cuts"])
        with np.load(path) as z:
            return cls(z["maps_bf16"][:H], z["offset"][:H], z["bias"], z["calibration"][:H], **kw)

    @property
    def nbytes(self) -> int:
        return sum(m.nbytes for m in self.maps) + sum(o.nbytes for o in self.offset) + self.bias.nbytes

    def logits(self, source: int, x):
        """Lazy GPU array [H * E] from the router input x [..., d] of MoE layer position `source`; [T, H * E] for T > 1 tokens."""
        import mlx.core as mx

        x = x.reshape(-1, x.shape[-1]).astype(mx.bfloat16)
        if len(x) > 1:
            return (x @ self.maps[source].T).astype(mx.float32) + self.offset[source]
        return (self.maps[source] @ x[0]).astype(mx.float32) + self.offset[source]

    def candidates(self, source: int, logits: np.ndarray) -> list[tuple[int, list[tuple[int, float]]]]:
        """[(target layer position, [(expert, probability), ...] best first)] for horizon 1, 2, ..."""
        sc = sigmoid(logits.reshape(self.H, -1)) + self.bias[source]
        n = max(self.m, self.k + 1)
        top = np.argpartition(-sc, n - 1, axis=1)[:, :n]
        v = np.take_along_axis(sc, top, 1)
        o = np.argsort(-v, axis=1, kind="stable")
        top, v = np.take_along_axis(top, o, 1), np.take_along_axis(v, o, 1)
        c = self.cal[source]
        p = sigmoid(c[:, :1] * (v - (v[:, self.k - 1 : self.k] + v[:, self.k : self.k + 1]) / 2) + c[:, 1:])
        return [(t, [(e, q) for e, q in zip(top[h, : self.m].tolist(), p[h, : self.m].tolist()) if q >= self.cuts[h]])
                for h, t in enumerate(self.targets[source])]

    def reset_session(self) -> None:
        pass


def hits_at(scores: np.ndarray, truth: np.ndarray, ms) -> np.ndarray:
    """[n, len(ms)] how many of truth's experts are among the M best-scored."""
    mm = max(ms)
    top = np.argpartition(-scores, mm - 1, axis=1)[:, :mm]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(scores, top, 1), axis=1, kind="stable"), 1)
    inter = (top[:, :, None] == truth[:, None, :]).any(-1)
    return np.stack([inter[:, :m].sum(1) for m in ms], axis=1)
