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

import time
from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn
import numpy as np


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

    def __init__(self, kv):
        self.kv = kv
        self.old = [_snapshot(c) for c in kv]
        self.rows: list = [None] * len(kv)          # (keys, values) of the appended tokens, per layer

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


def _moe(m, x, on_route=None, layer: int = -1):
    """SparseMoeBlock.__call__ with the native router called one token at a time: its (unquantized) matrix product also rounds differently for
    several rows, in 0.2% of (token, layer) pairs; 0.04% end up with another router weight in the last bit."""
    idx, w = zip(*(m.route(x[:, j : j + 1]) for j in range(x.shape[1])))
    idx, w = mx.concatenate(idx, axis=1), mx.concatenate(w, axis=1)
    if on_route is not None:
        on_route(layer, idx, w)
    y = (m.switch_mlp(x, idx).astype(mx.float32) * w[..., None]).sum(axis=-2).astype(x.dtype)
    return y + m.shared_expert(x) if m.shared_expert is not None else y


def block_forward(lm, tokens, kv, capture=(), rb: Rollback | None = None, on_route=None):
    """Hidden states after the final norm, [1, T, d], of T tokens appended to `kv`, and the outputs of the layers in `capture`.
    on_route(layer, experts [1, T, k], weights) sees every routing decision."""
    from mlx_vlm.models.base import create_attention_mask

    model = lm.model
    x = model.embed_tokens(mx.array([list(tokens)]))
    sink = {}
    for i, layer in enumerate(model.layers):
        w = layer.self_attn.window_size
        saved = [] if rb is not None else None
        x = x + _attend(layer.self_attn, layer.input_layernorm(x), kv[i], lambda c, w=w: create_attention_mask(x[:, :1], c, window_size=w), saved)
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

    def start(self, prompt_ids, hidden) -> None: ...
    def propose(self, last: int, k: int) -> tuple[list[int], list[float]]:
        return [], []
    def committed(self, tokens, hidden) -> None: ...
    """tokens: the input tokens of the last pass that were right (the pending one first); hidden: their captured layer outputs [1, n, d * layers]."""
    def close(self) -> None: ...


class CopyDrafter(Drafter):
    """Prompt lookup: find the most recent earlier place where the last n tokens occurred and copy what followed. No memory, no GPU."""

    name = "copy"

    def __init__(self, nmax: int = 4, nmin: int = 2, conf=(0.0, 0.2, 0.45, 0.6, 0.75)):
        self.nmax, self.nmin, self.conf = nmax, nmin, conf

    def start(self, prompt_ids, hidden):
        self.ctx, self.at = [], {}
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

    def start(self, prompt_ids, hidden):
        self.kv = self.m.make_cache()
        self.pending = hidden
        for c in self.kv:                               # hidden holds the end of the prompt only (the drafter's window)
            c.offset = len(prompt_ids) - hidden.shape[1]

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

    def close(self):
        self.m = self.kv = self.pending = None


class SelfDrafter(Drafter):
    """Flint itself with only the experts that are in RAM: no reads, no host syncs. A missing expert is replaced by the best-scored resident
    one. After SpecMoE (2604.10152) and CCAMoE (2611.28550). `routes` keeps the experts the draft WANTED, per step: [steps, L, k]."""

    name = "self"

    def __init__(self, eng):
        self.eng, self.routes = eng, None

    def start(self, prompt_ids, hidden):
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

            def call(x, b=b, R=R, T=T, mod=b.switch_mlp):
                s = mx.sigmoid(b.gate(x).astype(mx.float32))
                ch = s + b.expert_bias.astype(mx.float32)
                self.wants.append(mx.argpartition(ch, kth=-b.top_k, axis=-1)[..., -b.top_k :])
                idx = mx.argpartition(mx.where(R, ch, -1e9), kth=-b.top_k, axis=-1)[..., -b.top_k :]
                wt = mx.take_along_axis(s, idx, axis=-1) * R[idx]
                wt = wt / (wt.sum(axis=-1, keepdims=True) + 1e-20)
                y = rt.apply(mod, w, x, T[idx])
                y = (y.astype(mx.float32) * wt[..., None]).sum(axis=-2).astype(x.dtype)
                return y + b.shared_expert(x) if b.shared_expert is not None else y

            self.saved.append((eng.lm.model.layers[l], b))
            eng.lm.model.layers[l].mlp = call
        return self

    def __exit__(self, *exc):
        for layer, b in self.saved:
            if "mlp" in layer.__dict__:                 # a plain function lands in the instance dict, not in the module tree
                del layer.__dict__["mlp"]
            layer.mlp = b


# ---------------------------------------------------------------------------------- the loop
@dataclass
class SpecStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    draft_ns: int = 0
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


def generate_speculative(eng, prompt_ids, max_new_tokens: int, drafter: Drafter, *, stopper: Stopper | None = None, k: int = 7,
                         prefill_chunk: int = 512, topk: int = 8, record_routes: bool = True, stop_on_eos: bool = False):
    """Greedy generation; tokens, logits, routes and router weights equal those of `engine.generate` (same GenResult). Its `spec` attribute
    holds the SpecStats. decode_step_s has one entry per GENERATED token: a pass's time is shared equally by the tokens it produced."""
    from runtime.mlx.engine import GenResult, _decode_settings, _logits_last
    from runtime.mlx.kv import kv_nbytes, resolve
    from runtime.mlx.routing import RouteRecorder

    if eng.prefiller is None or eng.kv != resolve(None):
        raise ValueError("speculative decoding needs layer-major prefill and uncompressed attention KV")
    lm, rt, st = eng.lm, eng.runtime, SpecStats()
    eos = eng.spec.config.get("eos_token_id") or []
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    mods = install_row_linears(lm)
    rec = RouteRecorder(eng.spec.moe_layers) if record_routes else None         # fed by block_forward and the prefiller, no hooks
    toks, tk_ids, tk_vals, steps, t_ns = [], [], [], [], []

    def emit(logits):                                    # [T, vocabulary] float32 -> top-k rows and the most likely token of each
        part = mx.argpartition(-logits, kth=topk - 1, axis=-1)[:, :topk]
        vals = mx.take_along_axis(logits, part, axis=-1)
        order = mx.argsort(-vals, axis=-1)
        out = (mx.argmax(logits, axis=-1), mx.take_along_axis(part, order, axis=-1), mx.take_along_axis(vals, order, axis=-1))
        mx.eval(out)
        return [np.array(a) for a in out]

    rt.on_request_start()
    try:
        kv = lm.make_cache()
        drafter.target_kv = kv
        eng.phase["phase"] = "prefill"
        eng.prefiller.capture = drafter.capture
        t0 = time.perf_counter()
        h = eng.prefiller.run(lm, list(prompt_ids), kv, prefill_chunk, rec)
        hid = eng.prefiller.captured
        nxt, ids, vals = emit(_logits_last(lm, h)[None].astype(mx.float32))
        drafter.start(list(prompt_ids), hid)
        ttft = time.perf_counter() - t0
        toks.append(int(nxt[0]))
        tk_ids.append(ids[0])
        tk_vals.append(vals[0])
        pos, eng.phase["phase"] = len(prompt_ids), "decode"
        while len(toks) < max_new_tokens and not (stop_on_eos and toks[-1] in eos):
            t1 = time.perf_counter_ns()
            room = min(k, max_new_tokens - len(toks) - 1)
            d, p = drafter.propose(toks[-1], room) if room > 0 else ([], [])
            d, p = d[:room], p[:room]
            own = len(d)
            n_try = stopper.pick(p) if stopper is not None else own
            d = d[:n_try]
            t2 = time.perf_counter_ns()
            r0, T = rt.stats.demand_reads + rt.cache.prefetch["used"], 1 + len(d)
            rb = Rollback(kv) if T > 1 else None
            with exact_rows(), _decode_settings(eng):
                h, cap = block_forward(lm, [toks[-1], *d], kv, drafter.capture, rb, rec._on_route if rec else None)
                nxt, ids, vals = emit(lm.lm_head(h.astype(mx.float32))[0])
            n = 0
            while n < len(d) and d[n] == int(nxt[n]):
                n += 1
            if rb is not None:
                rb.keep(n + 1, T)
            if rec is not None:
                rec.flush("decode", pos, n + 1)
            drafter.committed([toks[-1], *d[:n]], mx.concatenate(cap, axis=-1)[:, : n + 1] if cap else None)
            for j in range(n + 1):
                toks.append(int(nxt[j]))
                tk_ids.append(ids[j])
                tk_vals.append(vals[j])
            t3 = time.perf_counter_ns()
            steps += [(t3 - t1) / 1e9 / (n + 1)] * (n + 1)
            t_ns += [t3] * (n + 1)
            pos += n + 1
            st.rounds += 1
            st.drafted += len(d)
            st.accepted += n
            st.draft_ns += t2 - t1
            st.verify_ns += t3 - t2
            st.log.append((len(d), n, [round(float(x), 4) for x in p], t2 - t1, t3 - t2, rt.stats.demand_reads + rt.cache.prefetch["used"] - r0))
            if stop_on_eos and any(t in eos for t in toks[-n - 1 :]):
                cut = next(i for i, t in enumerate(toks) if t in eos) + 1
                del toks[cut:], tk_ids[cut:], tk_vals[cut:]
                break
        routes = {ph: rec.stacked(ph) for ph in ("prefill", "decode")} if rec else {}
        g = GenResult(prompt_ids=list(prompt_ids), tokens=toks, topk_ids=np.stack(tk_ids), topk_logits=np.stack(tk_vals), routes=routes, ttft_s=ttft,
                      decode_step_s=steps, prefill_chunks=-(-len(prompt_ids) // prefill_chunk), hit_eos=any(t in eos for t in toks), kv_bytes=kv_nbytes(kv),
                      decode_t_ns=t_ns)
        g.spec = st
        return g
    finally:
        mx.synchronize()
        eng.prefiller.reset()
        eng.prefiller.capture, eng.prefiller.captured = (), None
        drafter.target_kv = None
        rt.on_request_end()
        uninstall_row_linears(mods)
