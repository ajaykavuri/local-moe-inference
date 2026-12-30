"""Choosing the next token from the logits: the most likely one, or drawn with temperature, top-k and top-p.

The random number for a token depends only on the seed and the token's position, not on how many passes or drafts came before it. So a run can be
repeated, and a drafted token can be checked by drawing the real one and comparing."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np


@dataclass(frozen=True)
class Sampling:
    temperature: float = 1.0        # 0: always the most likely token
    top_p: float = 0.95
    top_k: int = 20                 # 0: no limit
    seed: tuple[int, ...] = (0,)

    def __post_init__(self):
        if self.temperature < 0 or not 0 < self.top_p <= 1 or self.top_k < 0:
            raise ValueError(f"bad sampling settings {self}")

    def pick(self, logits, position: int) -> int:
        """logits: one row [vocabulary]. The kept tokens are the top_k most likely, then as few of those as reach top_p together."""
        x = np.array(logits.astype(mx.float32) if isinstance(logits, mx.array) else logits, dtype=np.float64)
        if self.temperature == 0:
            return int(np.argmax(x))
        n = min(self.top_k or len(x), len(x))
        ids = np.argpartition(-x, n - 1)[:n] if n < len(x) else np.arange(n)
        ids = ids[np.lexsort((ids, -x[ids]))]                       # most likely first; equal logits by id
        p = np.exp((x[ids] - x[ids[0]]) / self.temperature)
        p /= p.sum()
        keep = int(np.searchsorted(np.cumsum(p), self.top_p)) + 1   # the token that crosses top_p stays
        c = np.cumsum(p[:keep])
        u = np.random.default_rng([*self.seed, position]).random() * c[-1]
        return int(ids[min(int(np.searchsorted(c, u, side="right")), len(c) - 1)])
