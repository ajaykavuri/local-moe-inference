"""Rolling speculation over expert residency for one-token decode steps (Sprint 4 experiment; off by default).

The normal loop stops at every MoE layer: the host waits for the router's choice, looks the experts up, and only then sends the expert
kernels, while the GPU idles (~0.22 ms per layer). Here the host guesses that all chosen experts are resident and sends layer l's expert
kernels plus layer l+1's attention and router BEFORE it reads layer l's choice. The GPU picks the slots itself, from a table of layer l's
resident experts made at that moment. Then the host reads the choice and does its normal bookkeeping:

    all chosen experts were in the table    the kernels used the right slots: keep the result, go on with layer l+1
    otherwise                               drop it, take layer l+1's token out of its KV cache again, read the experts, recompute

At most one layer is ever unconfirmed, so the cache sees exactly the accesses of the normal loop, in the same order, and predictions and
prefetches only ever start from confirmed layers. `gate` decides when to guess:

    "predicted"   when the experts last predicted for the layer are all resident (always, if nothing predicts)
    "always"

For layers that are not guessed, or guessed wrong, the graphs of the rest of the layer and of the next router are built while the reads run
(`build_early`), instead of after them.

Exactness: the kernels are the same ones with the same shapes and inputs; only the origin of the slot numbers differs. A discarded guess may
have used any bytes, and its output is unreachable afterwards. Two things outlive it:
  * slots: a discarded kernel may still read a slot that is being overwritten. Nothing uses what it computes. A kept one read only slots
    that `SlotCache.access` pinned before any read or prefetch could be given them.
  * KV: `rollback` steps the cache back by one token and keeps the arrays. The redone token goes to the same row, and that write depends on
    the discarded one, so it lands after it. The row's previous content is not needed: in a full window it is the token that leaves.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

GATES = ("predicted", "always")


def rollback(cache) -> None:
    """Undo the last one-token update of an attention cache (KVCache, RotatingKVCache, or their compressed forms)."""
    # RotatingKVCache.trim refuses nothing, but is only right when the same row is written again next, which is the case here.
    for c in (cache, getattr(cache, "_meta", None)):
        if c is not None and c.trim(1) != 1:
            raise RuntimeError("nothing to roll back")


@dataclass
class Front:
    """Everything up to and including the router of MoE layer `layer`, not read back yet."""

    first: int              # first model layer whose KV this front updated
    layer: int
    h: mx.array             # residual stream after attention
    x: mx.array             # router (and expert) input
    indices: mx.array
    weights: mx.array
    logits: mx.array | None  # prediction for the next MoE layer


class RollingDecode:
    def __init__(self, rt, *, gate: str | None = "predicted", build_early: bool = True):
        """gate None: never guess (only build_early)."""
        if gate is not None and gate not in GATES:
            raise ValueError(f"gate must be None or one of {GATES}")
        self.rt, self.gate, self.build_early = rt, gate, build_early

    # ------------------------------------------------------------------ graph pieces (the upstream DecoderLayer / SparseMoeBlock)
    def _front(self, model, kv, first: int, x):
        """Layers from `first` to the next router. Returns a Front, or the hidden state if no MoE layer is left."""
        from mlx_vlm.models.base import create_attention_mask

        rt = self.rt
        for i in range(first, len(model.layers)):
            layer = model.layers[i]
            mask = create_attention_mask(x, kv[i], window_size=layer.self_attn.window_size)
            h = x + layer.self_attn(layer.input_layernorm(x), mask, kv[i])
            z = layer.post_attention_layernorm(h)
            if i not in rt.pos:
                x = h + layer.mlp(z)
                continue
            indices, weights = layer.mlp.route(z)
            logits = rt.predict(i, z) if rt.prefetch_on and rt.from_x else None
            return Front(first, i, h, z, indices, weights, logits)
        return x

    def _finish(self, model, f: Front, slots):
        m, rt = model.layers[f.layer].mlp, self.rt
        routed = rt.apply(m.switch_mlp, {r: rt.pool.tensor(r) for r in rt.pool.roles}, f.x, slots)
        out = (routed.astype(mx.float32) * f.weights[..., None]).sum(axis=-2).astype(f.x.dtype)
        if m.shared_expert is not None:
            out = out + m.shared_expert(f.x)
        return f.h + out

    @staticmethod
    def _send(nxt) -> None:
        if isinstance(nxt, Front):
            mx.async_eval(*(a for a in (nxt.indices, nxt.logits) if a is not None))
        else:
            mx.async_eval(nxt)

    # ------------------------------------------------------------------ guessing
    def _table(self, layer: int) -> np.ndarray:
        """[E] slot of every expert of `layer` whose bytes are in the pool now, -1 for the others."""
        c, base = self.rt.cache, layer * self.rt.E
        where, inflight = c.where, c.inflight
        return np.array([where[k][1] if k in where and k not in inflight else -1 for k in range(base, base + self.rt.E)], np.int32)

    def _guess(self, layer: int) -> np.ndarray | None:
        if self.gate is None:
            return None
        rt = self.rt
        rt._reap()                                    # reads that landed count as resident
        if self.gate == "predicted" and rt.M:
            want, c, base = rt.guess.get(rt.pos[layer]), rt.cache, layer * rt.E
            if want is None or any(base + e not in c.where or base + e in c.inflight for e in want):
                return None
        return self._table(layer)

    # ------------------------------------------------------------------ one token
    def step(self, lm, token: int, kv: list):
        """Same result as lm.model([[token]], cache=kv): the final-norm hidden state."""
        rt, model = self.rt, lm.model
        ahead = rt.prefetch_on
        cur = self._front(model, kv, 0, model.embed_tokens(mx.array([[token]])))
        self._send(cur)
        while isinstance(cur, Front):
            layer, nxt = cur.layer, None
            table = self._guess(layer)
            if table is not None:
                x = self._finish(model, cur, mx.array(np.maximum(table, 0).astype(np.uint32))[cur.indices])
                nxt = self._front(model, kv, layer + 1, x)
                self._send(nxt)
                rt.stats.spec_layers += 1

            t0 = time.perf_counter_ns()
            if cur.logits is not None:
                mx.eval(cur.indices, cur.logits)
            ids = np.array(cur.indices)               # sync: the GPU finished every confirmed layer before this router
            rt.stats.pool_calls += 1
            sent = True

            def planned(plan):
                nonlocal nxt, sent
                if nxt is not None:
                    if not plan.reads and not plan.waits and np.array_equal(table[plan.experts], plan.slots):
                        rt.stats.spec_hits += 1
                        return
                    self._undo(kv, nxt, len(model.layers), layer + 1)
                    nxt = None
                if self.build_early and (plan.reads or plan.waits):
                    x = self._finish(model, cur, self._slots(plan, ids))
                    nxt, sent = (x, self._front(model, kv, layer + 1, x)), False

            plan = rt.fetch(layer, ids, cur.logits, "decode", ahead, t0, planned)
            if nxt is None:
                x = self._finish(model, cur, self._slots(plan, ids))
                mx.async_eval(x)                      # two submissions: the experts run while the next router is encoded
                nxt = self._front(model, kv, layer + 1, x)
                self._send(nxt)
            elif not sent:
                x, nxt = nxt
                mx.async_eval(x)
                self._send(nxt)
            if ahead and not rt.early:
                rt._predict_next(rt.pos[layer], ids.reshape(-1).astype(np.int64), cur.logits)
            cur = nxt
        return model.norm(cur)

    def _slots(self, plan, ids: np.ndarray) -> mx.array:
        lut = np.zeros(self.rt.E, ids.dtype)
        lut[plan.experts] = plan.slots
        return mx.array(lut[ids])

    @staticmethod
    def _undo(kv: list, nxt, n_layers: int, first: int) -> None:
        for i in range(first, nxt.layer + 1 if isinstance(nxt, Front) else n_layers):
            rollback(kv[i])
