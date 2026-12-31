"""The input word vectors on the SSD, with only a few thousand of them in RAM (off by default).

Flint's input embedding is 327 MB (150,144 rows of 2,176 bytes: 8-bit weights, scales, biases), and a pass looks up one row per token. This module
takes the place of `lm.model.embed_tokens`. It keeps `rows` rows in RAM and reads the others from the checkpoint when they are asked for:
three small reads, a fraction of a millisecond. The memory goes to the expert cache.

Which rows: the pinned ones (special tokens), then those used last. The table starts with the most common tokens (configs/common_tokens.json).

Exactness: the rows are the bytes of the checkpoint, and they go through the same `mx.dequantize` call with the same shapes as in
`nn.QuantizedEmbedding`. Rows for the verified passes and for prompts are copied out of the table on the host, so later changes to the table
cannot reach them.

Drafts queued on the GPU before the host knows their first token cannot wait for the host. `lazy` looks the row up on the GPU, in the table as it is
then, and gives a zero vector for a token that is not there. A draft made from it is worthless but harmless: the output comes from the verified passes.
The host finds out with `resident(token)` as soon as it knows the token, and makes the draft again. Between queueing and asking, do not
look other tokens up: that changes the table.
"""

from __future__ import annotations

import fcntl
import json
import os
import weakref
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from engine.common.sysinfo import REPO_ROOT

COMMON = REPO_ROOT / "configs/common_tokens.json"        # {"tokens": [most common first]}
F_RDAHEAD = getattr(fcntl, "F_RDAHEAD", 45)
_NP = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16, "F32": np.float32}
_MX = {"BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32}
THREADS, MANY = 8, 16           # a prompt with more than MANY missing rows reads them with THREADS threads


def _close(fds: dict) -> None:
    for fd in fds.values():
        os.close(fd)
    fds.clear()


class WordVectors(nn.Module):
    def __init__(self, path, tensors, quant: dict, *, rows: int = 4096, start=(), pinned=()):
        """tensors: TensorInfo of weight, scales and biases. start: tokens to begin with, most important first (then by token number)."""
        super().__init__()
        self.info, self.quant = tuple(tensors), {"group_size": quant["group_size"], "bits": quant["bits"], "mode": quant.get("mode", "affine")}
        self.vocab = self.info[0].shape[0]
        pinned = list(dict.fromkeys(int(t) for t in pinned))
        rows = min(rows, self.vocab)
        if not len(pinned) < rows < 1 << 16 or any(t.shape[0] != self.vocab or t.nbytes % self.vocab for t in self.info):
            raise ValueError(f"cannot keep {rows} rows of {[t.shape for t in self.info]} with {len(pinned)} of them pinned")
        self.fds = {t.shard: os.open(path / t.shard, os.O_RDONLY) for t in {t.shard: t for t in self.info}.values()}
        weakref.finalize(self, _close, self.fds)
        for fd in self.fds.values():
            fcntl.fcntl(fd, F_RDAHEAD, 0)
        # slot 0 stays zero: what `lazy` finds for a token that is not in RAM
        self._table = [mx.zeros((rows + 1, *t.shape[1:]), dtype=mx.uint32 if t.dtype == "U32" else mx.uint16 if t.dtype == "BF16" else _MX[t.dtype]) for t in self.info]
        self._slot = mx.zeros((self.vocab,), dtype=mx.uint16)
        mx.eval(self._table, self._slot)
        self.host, self.slot = tuple(np.asarray(a) for a in self._table), np.asarray(self._slot)
        for h, a in zip((*self.host, self.slot), (*self._table, self._slot)):
            if not h.flags.writeable or h.flags.owndata:
                raise RuntimeError("the table of word vectors is not exposed as a writable zero-copy view")
        self.token, self.used, self.clock = np.full(rows + 1, -1, np.int64), np.zeros(rows + 1, np.int64), 0
        self.reads = 0                                       # rows read from the SSD since the start
        order = np.fromiter(dict.fromkeys([*pinned, *(int(t) for t in start), *range(self.vocab)]), np.int64)[:rows]
        self._fill(order)
        self.used[1:] = np.arange(rows, 0, -1)               # the least common go first
        self.clock = rows
        self.pinned = np.arange(rows + 1) <= len(pinned)     # slot 0 too

    def pin(self, tokens) -> None:
        """Keep these in RAM for good, for example the draft model's mask token."""
        t = np.unique(np.asarray(tokens))
        self.rows(t)
        self.pinned[self.slot[t]] = True

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self._table) + self._slot.nbytes

    @property
    def full_nbytes(self) -> int:
        """What the whole table takes."""
        return sum(t.nbytes for t in self.info)

    @property
    def saved(self) -> int:
        """Bytes the expert cache can have instead."""
        return self.full_nbytes - self.nbytes

    # ------------------------------------------------------------------ reading
    def _fill(self, tokens: np.ndarray) -> None:
        """The first contents: one pass over the file, 16 MB at a time, is faster than thousands of small reads."""
        slots = np.arange(1, len(tokens) + 1)
        by = np.argsort(tokens)
        toks, slots_by = tokens[by], slots[by]
        for t, dst in zip(self.info, self.host):
            width = t.nbytes // self.vocab
            step = max(1, (16 << 20) // width)
            for lo in range(0, self.vocab, step):
                a, b = np.searchsorted(toks, (lo, lo + step))
                if a < b:
                    n = min(step, self.vocab - lo)
                    buf = np.empty((n, *t.shape[1:]), _NP[t.dtype])
                    self._pread(t, buf, lo)
                    dst[slots_by[a:b]] = buf[toks[a:b] - lo]
        self.token[slots], self.slot[tokens] = tokens, slots

    def _pread(self, t, dst: np.ndarray, token: int) -> None:
        view = memoryview(dst).cast("B")
        got = os.preadv(self.fds[t.shard], [view], t.start + token * (t.nbytes // self.vocab))
        if got != len(view):
            raise IOError(f"short read of word vector {token}: {got}/{len(view)} bytes")

    def _load(self, tokens: np.ndarray, out: list[np.ndarray], at: np.ndarray) -> None:
        def one(j):
            for t, o in zip(self.info, out):
                self._pread(t, o[at[j]], int(tokens[j]))

        if len(tokens) > MANY:
            with ThreadPoolExecutor(THREADS) as ex:
                list(ex.map(one, range(len(tokens)), chunksize=8))
        else:
            for j in range(len(tokens)):
                one(j)
        self.reads += len(tokens)

    def rows(self, tokens: np.ndarray) -> list[np.ndarray]:
        """Copies of the rows of `tokens` [n]: weights, scales, biases. Reads the missing ones and keeps them in place of the longest unused."""
        tokens = tokens.astype(np.uint32)                    # a negative number becomes a huge one, and numpy refuses both
        slots = self.slot[tokens]
        self.clock += 1
        self.used[slots] = self.clock
        out = [h[slots] for h in self.host]
        if slots.all():
            return out
        new, first, back = np.unique(tokens[slots == 0], return_index=True, return_inverse=True)
        at = np.flatnonzero(slots == 0)
        self._load(new, out, at[first])
        for o in out:
            o[at] = o[at[first]][back]                       # a missing token that occurs several times is read once
        free = np.flatnonzero(~self.pinned & (self.used < self.clock))
        free = free[np.argsort(self.used[free], kind="stable")][: len(new)]
        keep = len(free)
        self.slot[self.token[free]] = 0
        for h, o in zip(self.host, out):
            h[free] = o[at[first[:keep]]]
        self.token[free], self.used[free], self.slot[new[:keep]] = new[:keep], self.clock, free
        return out

    # ------------------------------------------------------------------ look-up
    def _dequantize(self, w, s, b) -> mx.array:
        return mx.dequantize(w, scales=s, biases=b, **self.quant)

    def _real(self, i: int, a: mx.array) -> mx.array:
        return a.view(mx.bfloat16) if self.info[i].dtype == "BF16" else a

    def __call__(self, x) -> mx.array:
        """What nn.QuantizedEmbedding gives, bit for bit. Needs the token numbers on the host: waits for them if they are still being computed."""
        ids = np.array(x)
        parts = [self._real(i, mx.array(r.reshape(*ids.shape, -1))) for i, r in enumerate(self.rows(ids.reshape(-1)))]
        return self._dequantize(*parts)

    def lazy(self, x: mx.array) -> mx.array:
        """For drafts only: the same without the host. Zero vectors for tokens that are not in RAM when the GPU gets there."""
        s = self._slot[x]
        return self._dequantize(*(self._real(i, a[s]) for i, a in enumerate(self._table)))

    def resident(self, token: int) -> bool:
        return bool(self.slot[int(token)])


def common_tokens() -> list[int]:
    return json.loads(COMMON.read_text())["tokens"] if COMMON.exists() else []


def install(lm, spec, *, rows: int = 4096, pinned=()) -> WordVectors:
    """Replace the input embedding of a lazily loaded model, before its parameters are evaluated: the full table is then never read.
    pinned: tokens to keep in RAM besides the stop tokens, e.g. the draft model's mask token."""
    name = "model.embed_tokens"
    tensors = [spec.tensors[f"{name}.{k}"] for k in ("weight", "scales", "biases")]
    eos = spec.config.get("eos_token_id")
    eos = list(eos) if isinstance(eos, (list, tuple)) else [] if eos is None else [eos]
    vectors = WordVectors(spec.path, tensors, spec.quant.get(name) or spec.quant, rows=rows, start=[t for t in common_tokens() if t < tensors[0].shape[0]], pinned=[*eos, *pinned])
    lm.model.embed_tokens = vectors
    return vectors
