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

    @property
    def width(self) -> int:
        """How many of the best logits `pick_from` needs to see; 0: all of them. A few more than top_k, to notice ties at the edge."""
        return 0 if self.temperature == 0 or not self.top_k else self.top_k + 12

    def number(self, position: int) -> float:
        """The random number in [0, 1) that belongs to `position`."""
        return float(np.random.default_rng([*self.seed, position]).random())

    def pick(self, logits, position: int) -> int:
        """logits: one row [vocabulary]. The kept tokens are the top_k most likely, then as few of those as reach top_p together."""
        x = np.array(logits.astype(mx.float32) if isinstance(logits, mx.array) else logits, dtype=np.float32)
        if self.temperature == 0:
            return int(np.argmax(x))
        n = min(self.width or len(x), len(x))
        ids = np.argpartition(-x, n - 1)[:n] if n < len(x) else np.arange(n)
        t = self.pick_from(ids, x[ids], position, len(x))
        return self._draw(np.arange(len(x)), x, position) if t is None else t

    def pick_from(self, ids, best, position: int, vocabulary: int) -> int | None:
        """`pick`, given only the `width` best logits (any order) and their tokens. None if a tie reaches beyond them: then `pick` has to look at all."""
        if len(ids) < vocabulary and np.count_nonzero(best > best.min()) < self.top_k:
            return None
        return self._draw(ids, best, position)

    def _draw(self, ids, x, position: int) -> int:
        ids, x = np.asarray(ids), np.asarray(x, np.float64)
        o = np.lexsort((ids, -x))[: self.top_k or len(x)]           # most likely first; equal logits by id
        ids, x = ids[o], x[o]
        p = np.exp((x - x[0]) / self.temperature)
        p /= p.sum()
        keep = int(np.searchsorted(np.cumsum(p), self.top_p)) + 1   # the token that crosses top_p stays
        c = np.cumsum(p[:keep])
        return int(ids[min(int(np.searchsorted(c, self.number(position) * c[-1], side="right")), len(c) - 1)])

    def guess(self, ids, best, numbers):
        """`pick_from` for several rows on the GPU, in single precision: right except when a random number falls on a boundary. ids, best [T, n]."""
        o = mx.argsort(-best, axis=-1)[:, : self.top_k]
        ids, x = mx.take_along_axis(ids, o, -1), mx.take_along_axis(best, o, -1)
        p = mx.softmax(x / self.temperature, axis=-1)
        c = mx.cumsum(p, axis=-1)
        kept = (c - p) < self.top_p
        total = mx.where(kept, p, 0).sum(axis=-1, keepdims=True)
        at = mx.minimum((c <= numbers[:, None] * total).sum(axis=-1), kept.sum(axis=-1) - 1)
        return mx.take_along_axis(ids, at[:, None], -1)[:, 0]
