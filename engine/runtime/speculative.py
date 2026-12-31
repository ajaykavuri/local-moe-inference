"""Speculative decoding on the offloaded engine (Sprint 4): draft a few tokens, check them in one pass, keep the ones the model agrees with.

Why it can pay here: a pass over T tokens asks each layer for the UNION of T tokens' experts, in one deep batch of reads. Neighbouring tokens
share experts, and the SSD is faster per expert with many reads queued.

Exactness (S4.3). The output has to be what one-token decoding gives, bit for bit, not merely "close". Batching changes bits in two places.
MLX multiplies a matrix of T rows with a quantized weight by another kernel than a single row (4-bit projections, shared expert, dense layers,
output head). `RowLinear` sends T rows as T one-row problems in one call, which uses the one-row arithmetic. The router's product
is the second place, rarer (`_moe`). Experts, norms and the expert sum give the same bits either way (tests/test_speculative.py checks each of them
on real weights). Attention runs one token at a time
over exactly the key/value buffer that one-token decoding would have at that point, including the rotation of the sliding-window layers.

So a verified token's hidden state, routes, logits and cache entries are those of plain decoding, and a rejected token leaves nothing behind:
`Rollback` undoes its cache entries.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from engine.runtime.branch import Front


# ---------------------------------------------------------------------------------- exact block forward
class RowLinear(nn.QuantizedLinear):
    """A quantized linear layer whose multi-row calls give the bits of one-row calls while `on` is set (prompts keep the normal kernel)."""

    on = False

    def __call__(self, x):
        T = x.shape[-2]
        if not RowLinear.on or T == 1:
            return super().__call__(x)
        b = lambda a: None if a is None else mx.broadcast_to(a[None], (T, *a.shape))
        y = mx.quantized_matmul(x.reshape(T, 1, x.shape[-1]), b(self["weight"]), b(self["scales"]), b(self.get("biases")), transpose=True,
                                group_size=self.group_size, bits=self.bits, mode=self.mode)
        y = y.reshape(*x.shape[:-1], -1)
        return y + self["bias"] if "bias" in self else y


class exact_rows:
    def __enter__(self):
        self._was, RowLinear.on = RowLinear.on, True

    def __exit__(self, *exc):
        RowLinear.on = self._was


def install_row_linears(lm) -> list:
    """Turn every quantized linear layer outside the routed experts into a RowLinear, in place. Returns them, for `uninstall_row_linears`."""
    mods = [m for name, m in lm.named_modules() if type(m) is nn.QuantizedLinear and "switch_mlp" not in name]
    for m in mods:
        m.__class__ = RowLinear
    return mods


def uninstall_row_linears(mods) -> None:
    for m in mods:
        m.__class__ = nn.QuantizedLinear


def _snapshot(c) -> tuple:
    """The cache's state now. `keys[a:b] = ...` changes the Python array object itself, so keep new objects for the same (immutable) data."""
    return c.keys[:], c.values[:], c.offset, getattr(c, "_idx", None)


class Rollback:
    """Undo the last `r` of the T tokens a pass appended to the attention caches."""

    def __init__(self, kv, first: int | None = None):
        self.kv = kv
        self.old = [_snapshot(c) for c in kv[:first]]    # `first`: only so many layers now, the others by `rest`
        self.rows: list = [None] * len(kv)          # (keys, values) of the appended tokens, per layer

    def rest(self) -> "Rollback":
        self.old += [_snapshot(c) for c in self.kv[len(self.old) :]]
        return self

    def keep(self, n: int, T: int) -> None:
        for c, old, row in zip(self.kv, self.old, self.rows):
            if n == T:
                continue
            if old[3] is None:                      # KVCache: later entries are beyond `offset` and get overwritten
                c.offset -= T - n
            elif c.offset <= c.max_size:            # sliding window not full yet: the same
                c.offset -= T - n
                c._idx -= T - n
            else:                                   # rejected tokens overwrote the oldest entries: start again from the old buffer
                c.keys, c.values, c.offset, c._idx = old
                for j in range(n):
                    c.update_and_fetch(row[0][:, :, j : j + 1], row[1][:, :, j : j + 1])
        self.old = self.rows = None


def _attend(attn, x, cache, mask_of, saved: list | None):
    B, T, _ = x.shape
    q = attn.q_norm(attn.q_proj(x).reshape(B, T, attn.n_heads, attn.head_dim)).transpose(0, 2, 1, 3)
    k = attn.k_norm(attn.k_proj(x).reshape(B, T, attn.n_kv_heads, attn.head_dim)).transpose(0, 2, 1, 3)
    v = attn.v_proj(x).reshape(B, T, attn.n_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
    sinks, o0, out = attn.softmax_offset.astype(q.dtype), cache.offset, []
    if attn.rope is not None:
        q = mx.concatenate([attn.rope(q[:, :, j : j + 1], offset=o0 + j) for j in range(T)], axis=2)
        k = mx.concatenate([attn.rope(k[:, :, j : j + 1], offset=o0 + j) for j in range(T)], axis=2)
    if saved is not None:
        saved[:] = [k, v]
    for j in range(T):
        mask = mask_of(cache)
        kj, vj = cache.update_and_fetch(k[:, :, j : j + 1], v[:, :, j : j + 1])
        out.append(mx.fast.scaled_dot_product_attention(q[:, :, j : j + 1], kj, vj, scale=attn.scale, mask=mask, sinks=sinks))
    out = mx.concatenate(out, axis=2)
    return attn.o_proj(out.transpose(0, 2, 1, 3).reshape(B, T, -1))


def _route(m, x, on_route=None, layer: int = -1):
    """The native router called one token at a time: its (unquantized) matrix product also rounds differently for several rows, in 0.2% of
    (token, layer) pairs; 0.04% end up with another router weight in the last bit."""
    idx, w = zip(*(m.route(x[:, j : j + 1]) for j in range(x.shape[1])))
    idx, w = mx.concatenate(idx, axis=1), mx.concatenate(w, axis=1)
    if on_route is not None:
        on_route(layer, idx, w)
    return idx, w


def _mix(m, x, routed, w):
    y = (routed.astype(mx.float32) * w[..., None]).sum(axis=-2).astype(x.dtype)
    return y + m.shared_expert(x) if m.shared_expert is not None else y


def _moe(m, x, on_route=None, layer: int = -1):
    """SparseMoeBlock.__call__, exact for several rows."""
    idx, w = _route(m, x, on_route, layer)
    return _mix(m, x, m.switch_mlp(x, idx), w)


def _attention(layer, x, cache, saved):
    from mlx_vlm.models.base import create_attention_mask

    w = layer.self_attn.window_size
    return x + _attend(layer.self_attn, layer.input_layernorm(x), cache, lambda c: create_attention_mask(x[:, :1], c, window_size=w), saved)


class HeadStart:
    """Drafting while the SSD already works on the next pass (S4.4). The pending token is known before the draft: it goes ahead alone up to the
    router of the first expert layer, its missing experts (and the look-ahead behind them) are requested, and the draft is computed while they are
    read. The drafted tokens then pass the same layers and join it there. Nothing is guessed, and as every token attends by itself (`_attend`)
    the bits are those of an undivided pass."""

    def __init__(self, eng, token: int, kv):
        rt, self.layers = eng.runtime, eng.lm.model.layers
        self.n = rt.moe[0]                                       # layers done, except the last one's expert half
        self.rb, self.saved, self.x = Rollback(kv, self.n + 1), [], []
        x = eng.lm.model.embed_tokens(mx.array([[int(token)]]))
        x = self._through(x, kv)
        layer = self.layers[self.n]
        h = layer.post_attention_layernorm(x)
        ids, _ = layer.mlp.route(h)
        logits = rt.predict(self.n, h) if rt.prefetch_on and rt.from_x else None
        mx.eval(ids, *([] if logits is None else [logits]))
        rt.head_start(self.n, np.array(ids), logits)

    def _through(self, x, kv):
        for i in range(self.n + 1):
            layer, saved = self.layers[i], []
            x = _attention(layer, x, kv[i], saved)
            self.saved.append(saved)
            if i < self.n:
                x = x + layer.mlp(layer.post_attention_layernorm(x))
        self.x.append(x)
        return x

    def join(self, lm, drafts, kv):
        """The state of all tokens before the expert half of layer n, and the Rollback of the pass (None if nothing was drafted)."""
        if not drafts:
            return self.x[0], None
        first, self.saved = self.saved, []
        self._through(lm.model.embed_tokens(mx.array([list(drafts)])), kv)
        for i, (a, b) in enumerate(zip(first, self.saved)):
            self.rb.rows[i] = [mx.concatenate(p, axis=2) for p in zip(a, b)]
        return mx.concatenate(self.x, axis=1), self.rb.rest()


def block_forward(lm, tokens, kv, capture=(), rb: Rollback | None = None, on_route=None, ahead=None, gates=None):
    """Hidden states after the final norm, [1, T, d], of T tokens appended to `kv`, and the outputs of the layers in `capture`.
    on_route(layer, experts [1, T, k], weights) sees every routing decision. ahead: (state, n) from a HeadStart: these tokens have already been
    through everything before the expert half of layer n. gates: a GatedDecode to run the pass with; the caller checks `gates.failed()`."""
    model = lm.model
    x, n = (model.embed_tokens(mx.array([list(tokens)])), -1) if ahead is None else ahead
    sink = {}
    if gates is not None:
        rt = gates.rt

        def front(i, x):
            for i in range(i, len(model.layers)):
                layer = model.layers[i]
                if i > n:
                    saved = [] if rb is not None else None
                    x = _attention(layer, x, kv[i], saved)
                    if rb is not None:
                        rb.rows[i] = saved
                h = layer.post_attention_layernorm(x)
                if hasattr(layer.mlp, "switch_mlp"):
                    idx, w = _route(layer.mlp, h, on_route, i)
                    return Front(i, i, x, h, idx, w, rt.predict(i, h) if rt.prefetch_on and rt.from_x else None)
                x = x + layer.mlp(h)
                if i in capture:
                    sink[i] = x
            return x

        def finish(f, slots):
            m = model.layers[f.layer].mlp
            x = f.h + _mix(m, f.x, rt.apply(m.switch_mlp, {r: rt.pool.tensor(r) for r in rt.pool.roles}, f.x, slots), f.weights)
            if f.layer in capture:
                sink[f.layer] = x
            return x

        x = gates.drive(front, finish, x, max(n, 0))
        return model.norm(x), [sink[i] for i in capture]
    for i, layer in enumerate(model.layers):
        if i < n:
            continue
        if i > n:
            saved = [] if rb is not None else None
            x = _attention(layer, x, kv[i], saved)
            if rb is not None:
                rb.rows[i] = saved
        h = layer.post_attention_layernorm(x)
        x = x + (_moe(layer.mlp, h, on_route, i) if hasattr(layer.mlp, "switch_mlp") else layer.mlp(h))
        if i in capture:
            sink[i] = x
    return model.norm(x), [sink[i] for i in capture]


# ---------------------------------------------------------------------------------- drafters
class Drafter:
    """propose() returns up to k tokens after `last`, and for each the drafter's own probability that it is right given those before it."""

    name = "none"
    capture: tuple = ()          # layers whose outputs it needs
    nbytes = 0                   # memory it takes, to be taken out of the expert cache
    fed = 0                      # how many tokens of the conversation it has seen (kept up to date by `speculative_steps`)

    def start(self, prompt_ids, hidden, before: int = 0) -> None: ...
    """A new conversation, or one it knows nothing of: `before` tokens came earlier."""
    def extend(self, prompt_ids, hidden, before: int) -> None:
        """The next message of the conversation it has followed so far (`before` tokens)."""
        self.start(prompt_ids, hidden, before)
    def propose(self, last: int, k: int) -> tuple[list[int], list[float]]:
        return [], []
    def committed(self, tokens, hidden) -> None: ...
    """tokens: the input tokens of the last pass that were right (the pending one first); hidden: their captured layer outputs [1, n, d * layers]."""
    def queue(self, chosen, drafts, hidden) -> None: ...
    """Before the host knows the tokens of a pass: chosen, lazy, is the token after each of its T tokens, hidden their captured states. A drafter may
    send its next draft now (lean.LeanDrafter). `unqueue`: that pass has failed."""
    def unqueue(self) -> None: ...
    def stop(self) -> None: ...
    """The generation is over, or has failed."""
    def forget(self) -> None:
        """The conversation is over: drop what was kept of it."""
        self.fed = 0
    def close(self) -> None: ...


class CopyDrafter(Drafter):
    """Prompt lookup: find the most recent earlier place where the last n tokens occurred and copy what followed. No memory, no GPU."""

    name = "copy"

    def __init__(self, nmax: int = 4, nmin: int = 2, conf=(0.0, 0.2, 0.45, 0.6, 0.75)):
        self.nmax, self.nmin, self.conf = nmax, nmin, conf

    def start(self, prompt_ids, hidden, before=0):
        self.ctx, self.at = [], {}
        self._push(prompt_ids)

    def extend(self, prompt_ids, hidden, before):
        self._push(prompt_ids)

    def _push(self, toks):
        for t in toks:
            self.ctx.append(int(t))
            i = len(self.ctx)
            for n in range(self.nmin, self.nmax + 1):
                if i >= n:                              # key -> (latest end position, the one before it)
                    key = tuple(self.ctx[i - n : i])
                    self.at[key] = (i, self.at.get(key, (None,))[0])

    def committed(self, tokens, hidden):
        self._push(tokens)

    def propose(self, last, k):
        ctx = self.ctx + [int(last)]
        for n in range(self.nmax, self.nmin - 1, -1):
            hit = self.at.get(tuple(ctx[-n:])) if len(ctx) >= n else None
            if hit:
                out = ctx[hit[0] : hit[0] + k]
                if out:
                    return out, [self.conf[n]] + [max(self.conf[n], 0.8)] * (len(out) - 1)
        return [], []


class DFlashDrafter(Drafter):
    """incoai/Flint-DFlash2: 5 layers that turn Flint's own hidden states into a block of up to 7 tokens in one pass (block diffusion, not
    token by token), then pick one path through the 16 best candidates per position. Trained for the full-precision Flint; ours is 3/4-bit."""

    name = "dflash"

    def __init__(self, lm, path, bits: int | None = 8):
        import json
        from pathlib import Path

        from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
        from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

        path = Path(path)
        self.cfg = DFlash2Config.from_dict(json.loads((path / "config.json").read_text()))
        self.m = DFlash2DraftModel(self.cfg)
        w = self.m.sanitize(mx.load(str(path / "model.safetensors")))
        self.m.load_weights(list(w.items()), strict=True)
        if bits:
            nn.quantize(self.m, group_size=64, bits=bits, class_predicate=lambda p, mod: isinstance(mod, (nn.Linear, nn.Embedding)))
        self.m.embed_tokens, self.m.lm_head = lm.model.embed_tokens, lm.lm_head        # shared with Flint
        from mlx.utils import tree_flatten

        own = {k: v for k, v in tree_flatten(self.m.parameters()) if not k.startswith(("embed_tokens", "lm_head"))}
        mx.eval(list(own.values()))
        self.nbytes = sum(v.nbytes for v in own.values())
        self.capture = tuple(self.cfg.target_layer_ids)
        self.kmax = self.cfg.block_size - 1

    def start(self, prompt_ids, hidden, before=0):
        self.kv = self.m.make_cache()
        self.pending = hidden
        for c in self.kv:                               # hidden holds the end of the prompt only (the drafter's window)
            c.offset = before + len(prompt_ids) - hidden.shape[1]

    def extend(self, prompt_ids, hidden, before):
        if hidden.shape[1] < len(prompt_ids):           # longer than the window: nothing older is visible to it any more
            self.start(prompt_ids, hidden, before)
        else:
            self.committed(prompt_ids, hidden)

    def committed(self, tokens, hidden):
        self.pending = hidden if self.pending is None else mx.concatenate([self.pending, hidden], axis=1)

    def propose(self, last, k):
        k = min(k, self.kmax)
        # always the trained block of 8: the positions see each other, so a shorter block would be a different (worse) model
        ids = mx.array([[int(last)] + [self.cfg.mask_token_id] * self.kmax], mx.int32)
        h = self.m._hidden(ids, self.pending, self.kv)[:, 1:]
        self.pending = None
        return self.choose(h, last, k, [c.state for c in self.kv])

    def choose(self, h, last: int, k: int, also=()):
        """From the block's hidden states to the first k tokens and their probabilities (DFlash 2's candidate selector, greedy)."""
        m, sel = self.m, self.m.candidate_selector
        lg = m._logits(h).astype(mx.float32)
        cand = mx.argpartition(lg, -sel.top_k, axis=-1)[..., -sel.top_k :]
        una, hp = mx.take_along_axis(lg, cand, axis=-1), sel.hidden_projection(h)
        prev, toks, ps = mx.array([int(last)]), [], []
        for j in range(k):
            s = una[:, j] + mx.sum(sel.predecessor_codebook(prev)[:, None] * hp[:, j, None] * sel.successor_codebook(cand[:, j]), axis=-1)
            i = mx.argmax(s, axis=-1)
            ps.append(mx.softmax(s.astype(mx.float32), axis=-1)[0, i[0]])
            prev = mx.take_along_axis(cand[:, j], i[:, None], axis=-1)[:, 0]
            toks.append(prev[0])
        toks, ps = mx.stack(toks), mx.stack(ps)
        mx.eval(toks, ps, *also)
        return np.array(toks).tolist(), np.array(ps).tolist()

    def forget(self):
        self.fed, self.kv, self.pending = 0, None, None

    def close(self):
        self.m = self.kv = self.pending = None


class SelfDrafter(Drafter):
    """Flint itself with only the experts that are in RAM: no reads, no host syncs. A missing expert is replaced by the best-scored resident
    one. After SpecMoE (2604.10152) and CCAMoE (2611.28550). `routes` keeps the experts the draft WANTED, per step: [steps, L, k]."""

    name = "self"

    def __init__(self, eng):
        self.eng, self.routes = eng, None

    def start(self, prompt_ids, hidden, before=0):
        self.kv = None

    def propose(self, last, k):
        eng, rt, lm = self.eng, self.eng.runtime, self.eng.lm
        rb = [_snapshot(c) for c in self.target_kv]
        toks, ps, wants = [], [], []
        with _ResidentOnly(eng, wants):
            x = mx.array([[int(last)]])
            for _ in range(k):
                h = lm.model(x, cache=self.target_kv)
                p = mx.softmax(lm.lm_head(h[:, -1:].astype(mx.float32))[0, -1])
                t = mx.argmax(p)
                toks.append(t)
                ps.append(p[t])
                x = t.reshape(1, 1)
                mx.async_eval(t)
            toks, ps, want = mx.stack(toks), mx.stack(ps), mx.stack([w.reshape(-1) for w in wants])
            mx.eval(toks, ps, want)                     # done before any slot can change hands
        for c, o in zip(self.target_kv, rb):
            c.keys, c.values, c.offset = o[:3]
            if o[3] is not None:
                c._idx = o[3]
        self.routes = np.array(want).reshape(k, len(rt.moe), -1).astype(np.int16)
        return np.array(toks).tolist(), np.array(ps).tolist()


def _resident_moe(rt, b, x, R, T, w):
    """One MoE block on resident experts only: R [E] resident?, T [E] slot, w the pool's tensors. Returns the output and the experts it wanted."""
    s = mx.sigmoid(b.gate(x).astype(mx.float32))
    ch = s + b.expert_bias.astype(mx.float32)
    want = mx.argpartition(ch, kth=-b.top_k, axis=-1)[..., -b.top_k :]
    idx = mx.argpartition(mx.where(R, ch, -1e9), kth=-b.top_k, axis=-1)[..., -b.top_k :]
    wt = mx.take_along_axis(s, idx, axis=-1) * R[idx]
    wt = wt / (wt.sum(axis=-1, keepdims=True) + 1e-20)
    y = rt.apply(b.switch_mlp, w, x, T[idx])
    y = (y.astype(mx.float32) * wt[..., None]).sum(axis=-2).astype(x.dtype)
    return (y + b.shared_expert(x) if b.shared_expert is not None else y), want


class _ResidentOnly:
    """Temporarily route every MoE block to resident experts, on the GPU."""

    def __init__(self, eng, wants):
        self.eng, self.wants = eng, wants

    def __enter__(self):
        eng, rt, E = self.eng, self.eng.runtime, self.eng.spec.num_experts
        n = eng.spec.num_layers
        res, lut = np.zeros((n, E), bool), np.zeros((n, E), np.uint32)
        for key, (_, slot) in rt.cache.where.items():
            if key not in rt.cache.inflight:
                res[key // E, key % E], lut[key // E, key % E] = True, slot
        w = {r: rt.pool.tensor(r) for r in rt.pool.roles}
        self.saved = []
        for l in rt.moe:
            b = eng.lm.model.layers[l].mlp
            R, T = mx.array(res[l]), mx.array(lut[l])

            def call(x, b=b, R=R, T=T):
                y, want = _resident_moe(rt, b, x, R, T, w)
                self.wants.append(want)
                return y

            self.saved.append((eng.lm.model.layers[l], b))
            eng.lm.model.layers[l].mlp = call
        return self

    def __exit__(self, *exc):
        for layer, b in self.saved:
            if "mlp" in layer.__dict__:                 # a plain function lands in the instance dict, not in the module tree
                del layer.__dict__["mlp"]
            layer.mlp = b


class StallDrafter(Drafter):
    """Drafting INSIDE the SSD waits (Sprint 4 item 2). While a layer of the verified pass waits for its experts, the GPU computes the next piece
    of a draft made from the experts in RAM, instead of the throwaway kernels that keep it warm. So drafting has no phase of its own.

    The draft is one chain that runs ahead of the verified text on its own copy of the attention caches. After each pass it is compared with the
    truth: if everything it has said since its start was right, whatever it holds beyond that is the next block to verify; otherwise (or when the
    truth has overtaken it) the chain starts again from the verified state, and the next pass checks the pending token alone.

    A piece is half a layer, ~0.15 ms, because the verified pass has to wait for a piece that has started. Drafts read pool slots WITHOUT pinning
    them: a slot may be overwritten under a running draft kernel. That can spoil a draft, never the output, which comes from the verified pass."""

    name = "stall"

    def __init__(self, eng, ahead: int = 4, floor: float = 0.4, piece_s: float = 1.6e-4):
        self.eng, self.ahead, self.floor, self.piece_s = eng, ahead, floor, piece_s
        self.pieces = self.kept = self.restarts = 0

    def start(self, prompt_ids, hidden, before=0):
        self.gen, self.eng.runtime.filler = None, self.fill

    def stop(self):
        self.eng.runtime.filler = self.gen = self.kv = None

    def committed(self, tokens, hidden):
        self.true += [int(t) for t in tokens[1:]]                # the first one was `last` of propose()

    def propose(self, last, k):
        if self.gen is not None:
            self.true.append(int(last))
            self._read(len(self.lazy))
            n = len(self.true)
            if len(self.said) >= n and [t for t, _ in self.said[:n]] == self.true:
                self.kept += 1
                new = self.said[n : n + k]
                return [t for t, _ in new], [p for _, p in new]
        self.restarts += 1
        self.true, self.said, self.lazy = [], [], []
        self.kv = []
        for c in self.target_kv:
            o = copy.copy(c)
            o.keys, o.values = c.keys[:], c.values[:]            # own array objects: writes do not reach the verified caches
            self.kv.append(o)
        self.gen = self._chain(int(last))
        return [], []

    def _read(self, n: int) -> None:
        """Bring the first n tokens of the chain to the host."""
        new = self.lazy[len(self.said) : n]
        if new:
            mx.eval(new)
            self.said += [(t.item(), p.item()) for t, p in new]

    def _enough(self) -> bool:
        """Far enough ahead, or no longer likely to be right."""
        new = self.said[len(self.true) :]
        return len(self.lazy) - len(self.true) >= self.ahead + 1 or float(np.prod([p for _, p in new])) < self.floor

    def fill(self):
        return next(self.gen) if self.gen is not None else None

    def _chain(self, last: int):
        from mlx_vlm.models.base import create_attention_mask

        lm, t, mid = self.eng.lm, mx.array([last]), self.eng.spec.num_layers // 2
        while True:
            while self._enough():
                yield None
            x = lm.model.embed_tokens(t[None])
            for i, (layer, c) in enumerate(zip(lm.model.layers, self.kv)):
                if i == mid:                                     # the previous token is long finished: reading it does not wait
                    self._read(len(self.lazy))
                    while self._enough():
                        yield None
                h = layer.input_layernorm(x)
                x = x + layer.self_attn(h, create_attention_mask(h, c, window_size=layer.self_attn.window_size), c)
                yield self._go(x)
                h = layer.post_attention_layernorm(x)
                x = x + (self._moe(i, layer.mlp, h) if hasattr(layer.mlp, "switch_mlp") else layer.mlp(h))
                yield self._go(x)
            p = mx.softmax(lm.lm_head(lm.model.norm(x).astype(mx.float32))[0, -1])
            t = mx.argmax(p, keepdims=True)
            self.lazy.append((t, p[t]))
            yield self._go(*self.lazy[-1])

    def _go(self, *arrays) -> float:
        self.pieces += 1
        mx.async_eval(*arrays)
        return self.piece_s

    def _moe(self, layer: int, b, x):
        rt, E = self.eng.runtime, self.eng.spec.num_experts
        where, inflight, base = rt.cache.where, rt.cache.inflight, layer * E
        res, lut = np.zeros(E, bool), np.zeros(E, np.uint32)
        for e in range(E):
            hit = where.get(base + e)
            if hit is not None and base + e not in inflight:
                res[e], lut[e] = True, hit[1]
        return _resident_moe(rt, b, x, mx.array(res), mx.array(lut), {r: rt.pool.tensor(r) for r in rt.pool.roles})[0]


# ---------------------------------------------------------------------------------- the loop
@dataclass
class SpecStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    draft_ns: int = 0              # before the verifying pass over all tokens; with head_start this includes the pending token's first layers
    propose_ns: int = 0            # ... in the drafter alone
    verify_ns: int = 0
    log: list = field(default_factory=list)       # per round: (drafted, accepted, own probabilities, draft ns, verify ns, unique experts read)


class Stopper:
    """How many drafted tokens to verify: the prefix whose expected benefit is positive.

    cost[T] = measured ms of a pass over T tokens (cost[0] unused). Verifying the first k drafts takes cost[k+1] and yields 1 + p1 + p1 p2 + ...
    tokens; pick the k with the fewest ms per token. `calib` maps the drafter's own probability to the observed one: p = a * p_own ** b."""

    def __init__(self, cost, calib=(1.0, 1.0), kmax: int = 7, draft_ms: float = 0.0):
        self.cost, self.calib, self.kmax, self.draft_ms = cost, calib, kmax, draft_ms

    def pick(self, ps) -> int:
        a, b = self.calib
        best, k_best, run, gain = self.cost[1] + self.draft_ms, 0, 1.0, 1.0
        for k, p in enumerate(ps[: self.kmax], 1):
            run *= min(1.0, a * p**b)
            gain += run
            ms = (self.cost[min(k + 1, len(self.cost) - 1)] + self.draft_ms) / gain
            if ms < best:
                best, k_best = ms, k
        return k_best


def generate_speculative(eng, prompt_ids, max_new_tokens: int, drafter: Drafter, **kw):
    """`speculative_steps` from beginning to end."""
    from engine.runtime.engine import run_to_end

    return run_to_end(speculative_steps(eng, prompt_ids, max_new_tokens, drafter, **kw))


def speculative_steps(eng, prompt_ids, max_new_tokens: int, drafter: Drafter, *, stopper: Stopper | None = None, k: int = 7,
                      prefill_chunk: int = 512, topk: int = 8, record_routes: bool = True, stop_on_eos: bool = False, head_start: bool = False,
                      kv: list | None = None, keep_kv: bool = False, sampling=None, lean: bool = False):
    """Generator like `engine.generate_steps`, with the same meaning of `kv`, `keep_kv`, `sampling` and `topk`; one list of tokens per pass.
    head_start: draft while the pending token's first reads are under way (HeadStart).
    lean: less time between two passes. The output layer's weights are read once for all tokens of a pass, and the drafter may draft before the
    host has seen the tokens (`Drafter.queue`).
    Tokens, logits, routes and router weights equal those of `engine.generate` (same GenResult), also when tokens are drawn: the draw at a
    position does not depend on the pass it happens in, and a drafted token counts only if it is the drawn one. The `spec` attribute
    holds the SpecStats. decode_step_s has one entry per GENERATED token: a pass's time is shared equally by the tokens it produced."""
    from engine.runtime.engine import BestLogits, GenResult, _decode_settings, _logits_last, eos_ids
    from engine.runtime.kernels import rows_once, same_bits, top_k
    from engine.runtime.kv import kv_nbytes, resolve
    from engine.runtime.routing import RouteRecorder

    if eng.prefiller is None or eng.kv != resolve(None):
        raise ValueError("speculative decoding needs layer-major prefill and uncompressed attention KV")
    if eng.gates is not None and isinstance(drafter, StallDrafter):
        raise ValueError("drafting inside the waits needs a GPU that is free during them: not with gates")
    lm, rt, st = eng.lm, eng.runtime, SpecStats()
    eos = eos_ids(eng)
    mods = install_row_linears(lm)
    rec = RouteRecorder(eng.spec.moe_layers) if record_routes else None         # fed by block_forward and the prefiller, no hooks
    toks, best, steps, t_ns = [], BestLogits(topk), [], []
    width = 0 if sampling is None else sampling.width
    if lean and eng.rows_once is None:
        eng.rows_once = same_bits(lm.lm_head)

    def look(h) -> tuple:
        """Lazy: the logits [T, vocabulary] after each row of h, and what the host needs to choose the tokens."""
        x = h.astype(mx.float32)
        lg = rows_once(lm.lm_head, x[0]) if lean and eng.rows_once and x.shape[1] > 1 else lm.lm_head(x)[0]
        if sampling is None:
            return lg, mx.argmax(lg, axis=-1)
        if not width:
            return lg, None
        ids = top_k(lg, width)
        return lg, ids, mx.take_along_axis(lg, ids, axis=-1)

    def choose(seen, d, at) -> list:
        """The token after each row, of drawn ones only up to the first that differs from the draft `d`. at: the first one's position."""
        lg, *few = seen
        if sampling is None:
            return np.array(few[0]).tolist()
        few, out = [np.array(a) for a in few if a is not None], []
        for j in range(len(lg)):
            t = sampling.pick_from(few[0][j], few[1][j], at + j, lg.shape[1]) if few else None
            out.append(sampling.pick(lg[j], at + j) if t is None else t)
            if j < len(d) and out[-1] != d[j]:
                break
        return out

    def expected(seen, at):
        """Lazy: what `choose` will most likely say, for a drafter that does not wait for it."""
        if sampling is None:
            return seen[1]
        return sampling.guess(seen[1], seen[2], mx.array([sampling.number(at + j) for j in range(len(seen[1]))], mx.float32))

    rt.on_request_start()
    try:
        kv = lm.make_cache() if kv is None else kv
        start = int(kv[0].offset)
        drafter.target_kv = kv
        eng.phase["phase"] = "prefill"
        eng.prefiller.capture = drafter.capture
        t0 = time.perf_counter()
        h = eng.prefiller.run(lm, list(prompt_ids), kv, prefill_chunk, rec, start=start)
        hid, eng.prefiller.captured = eng.prefiller.captured, None
        pos = start + len(prompt_ids)
        seen = look(h[:, -1:])
        nxt = choose(seen, (), pos)
        if not start:
            drafter.start(list(prompt_ids), hid)
        else:                                            # after a turn that was taken back it has seen other tokens than the model
            (drafter.extend if drafter.fed == start else drafter.start)(list(prompt_ids), hid, start)
        drafter.fed, hid = pos, None
        ttft = time.perf_counter() - t0
        toks.append(nxt[0])
        best.add(seen[0])
        eng.phase["phase"] = "decode"
        yield toks[-1:]
        while len(toks) < max_new_tokens and not (stop_on_eos and toks[-1] in eos):
            t1 = time.perf_counter_ns()
            room = min(k, max_new_tokens - len(toks) - 1)
            ahead = None
            if head_start and room > 0:
                with exact_rows(), _decode_settings(eng):
                    ahead = HeadStart(eng, toks[-1], kv)
            tp = time.perf_counter_ns()
            d, p = drafter.propose(toks[-1], room) if room > 0 else ([], [])
            st.propose_ns += time.perf_counter_ns() - tp
            d, p = d[:room], p[:room]
            own = len(d)
            n_try = stopper.pick(p) if stopper is not None else own
            d = d[:n_try]
            t2 = time.perf_counter_ns()
            r0, T = rt.stats.demand_reads + rt.cache.prefetch["used"], 1 + len(d)
            rb = Rollback(kv) if T > 1 and ahead is None else None
            with exact_rows(), _decode_settings(eng):
                if ahead is not None:
                    x, rb = ahead.join(lm, d, kv)
                    ahead = (x, ahead.n)
                h, cap = block_forward(lm, [toks[-1], *d], kv, drafter.capture, rb, rec._on_route if rec else None, ahead, eng.gates)
                seen = look(h)
                if lean and cap and len(toks) + T + 1 < max_new_tokens and (sampling is None or width):       # there will be another pass
                    mx.async_eval(*(a for a in seen if a is not None))
                    drafter.queue(expected(seen, pos + 1), d, mx.concatenate(cap, axis=-1))
                mx.eval(*(a for a in seen if a is not None))              # nothing is drawn from the logits of a failed pass
                if eng.gates is not None and eng.gates.failed():      # take the pass back and repeat it in the normal way
                    if rb is None:
                        eng.gates.undo(kv)
                    else:
                        rb.keep(0, T)
                        rb = Rollback(kv)
                    h, cap = block_forward(lm, [toks[-1], *d], kv, drafter.capture, rb, rec._on_route if rec else None)
                    seen = look(h)
                    drafter.unqueue()
                nxt = choose(seen, d, pos + 1)
            n = 0
            while n < len(d) and d[n] == nxt[n] and not (stop_on_eos and d[n] in eos):     # nothing after a stop token stays in `kv`
                n += 1
            if rb is not None:
                rb.keep(n + 1, T)
            if rec is not None:
                rec.flush("decode", pos, n + 1)
            drafter.committed([toks[-1], *d[:n]], mx.concatenate(cap, axis=-1)[:, : n + 1] if cap else None)
            toks += nxt[: n + 1]
            t3 = time.perf_counter_ns()
            steps += [(t3 - t1) / 1e9 / (n + 1)] * (n + 1)
            t_ns += [t3] * (n + 1)
            best.add(seen[0][: n + 1])
            pos += n + 1
            drafter.fed = pos
            st.rounds += 1
            st.drafted += len(d)
            st.accepted += n
            st.draft_ns += t2 - t1
            st.verify_ns += t3 - t2
            st.log.append((len(d), n, [round(float(x), 4) for x in p], t2 - t1, t3 - t2, rt.stats.demand_reads + rt.cache.prefetch["used"] - r0))
            yield toks[-n - 1 :]
        routes = {ph: rec.stacked(ph) for ph in ("prefill", "decode")} if rec else {}
        topk_ids, topk_logits = best.rows()
        g = GenResult(prompt_ids=list(prompt_ids), tokens=toks, topk_ids=topk_ids, topk_logits=topk_logits, routes=routes, ttft_s=ttft,
                      decode_step_s=steps, prefill_chunks=-(-len(prompt_ids) // prefill_chunk), hit_eos=any(t in eos for t in toks), kv_bytes=kv_nbytes(kv),
                      decode_t_ns=t_ns, kv=kv if keep_kv else None)
        g.spec = st
        return g
    finally:
        if eng.gates is not None:
            eng.gates.settle()
        mx.synchronize()
        eng.prefiller.reset()
        eng.prefiller.capture, eng.prefiller.captured = (), None
        drafter.stop()
        drafter.target_kv = None
        rt.on_request_end()
        uninstall_row_linears(mods)
