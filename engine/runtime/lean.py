"""The draft model with less work between two passes. Drafts only: nothing here can change the output.

Against `speculative.DFlashDrafter`, whose weights it uses:
  * The next draft is queued on the GPU right behind the output layer (`queue`), before the host knows which tokens were right. The GPU finds that
    out itself: it compares its choice with the drafted tokens, and hides the rows of wrong ones from the draft with a mask. So a queued draft is
    always about the right text. With drawn tokens it repeats the host's draw; if the two ever differ, the draft is simply made again.
  * What the drafter remembers of the conversation lies in one ring per layer that is written in place, together with the block being drafted.
    Nothing is concatenated or copied, however long the conversation is.
  * With the word vectors on the SSD (word_vectors.py), a queued draft whose first word was not in RAM is worthless and made again: about one in ten.
  * It chooses among the first 65,536 entries of the vocabulary, which hold 97% of what Flint writes, and sorts them in small pieces. 99% of its
    drafts are the same."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from engine.runtime.kernels import top_k
from engine.runtime.speculative import DFlashDrafter

VOCAB = 65_536


class LeanDrafter(DFlashDrafter):
    name = "lean"

    def __init__(self, base: DFlashDrafter, vocab: int | None = VOCAB):
        self.m, self.cfg, self.nbytes, self.capture, self.kmax = base.m, base.cfg, base.nbytes, base.capture, base.kmax
        m, h = self.m, self.m.lm_head
        if any(l.self_attn.is_causal or l.self_attn.attention_sink_bias is not None or not l.self_attn.is_sliding for l in m.layers):
            raise ValueError("this draft model needs another attention than LeanDrafter has")
        self.window = m.layers[0].self_attn.sliding_window - 1               # tokens of the conversation it can see
        self.block = self.kmax + 1
        self.ring = self.window + self.block                                 # up to 8 tokens too many may be written before it is known how many count
        self.head = [a[:vocab] for a in (h["weight"], h["scales"], h["biases"])]           # views, not copies
        self.head_bits, self.masks = h.bits, mx.array([[self.cfg.mask_token_id] * self.kmax], mx.int32)
        mx.eval(self.masks)
        self.before = [mx.compile(lambda x, l=l: l.attention_conv.prepare(l.input_layernorm(x))) for l in m.layers]
        self.after = [mx.compile(lambda x, a, k, l=l: self._after(l, x, a, k)) for l in m.layers]
        self.path = mx.compile(self._path)
        self.queued = None
        self._empty()

    # ------------------------------------------------------------------ what it remembers
    def _empty(self) -> None:
        self.K = self.V = self.pending = self.queued = None
        self.n = self.first = 0                         # tokens seen; the position of the first one in the ring

    def start(self, prompt_ids, hidden, before=0):
        self._empty()
        self.n = self.first = before + len(prompt_ids) - hidden.shape[1]
        self.at = np.zeros(0, np.int64)                 # the position each row of the ring holds
        self.pending = hidden

    def _rows(self, need: int) -> None:
        """Room for the conversation up to `need` tokens after `first`: grows by doubling until the window is full."""
        have, want = len(self.at), min(self.ring, need)
        if have >= want:
            return
        rows = min(self.ring, max(256, 2 * have, want))
        a = self.m.layers[0].self_attn
        shape = (1, a.n_kv_heads, rows - have + (0 if have else self.block), a.head_dim)
        more = lambda: mx.zeros(shape, mx.bfloat16)
        self.K, self.V = ([more() if have == 0 else mx.concatenate([x, more()], axis=2) for x in (old or [None] * len(self.m.layers))] for old in (self.K, self.V))
        self.at = np.concatenate([self.at, np.full(rows - have, -1)])

    def committed(self, tokens, hidden):
        if self.queued is not None:                     # its rows are in the ring already
            self.n += len(tokens)
        else:
            super().committed(tokens, hidden)

    def unqueue(self) -> None:
        """The pass behind the queued draft failed: forget the draft, `committed` will bring the right states."""
        self.queued = None

    def forget(self):
        self.fed = 0
        self._empty()

    def stop(self):
        self.queued = None

    # ------------------------------------------------------------------ drafting
    @staticmethod
    def _after(l, x, a, k):
        x = x + l.attention_conv.finish(a, k)
        y, k2 = l.mlp_conv.prepare(l.post_attention_layernorm(x))
        return x + l.mlp_conv.finish(l.mlp(y), k2)

    def _path(self, una, hp, cand, prev):
        sel, toks, ps = self.m.candidate_selector, [], []
        for j in range(una.shape[0]):
            s = una[j] + mx.sum(sel.predecessor_codebook(prev)[:, None] * hp[j, None] * sel.successor_codebook(cand[j]), axis=-1)[0]
            i = mx.argmax(s)
            ps.append(mx.softmax(s.astype(mx.float32))[i])
            prev = cand[j][i][None]
            toks.append(prev[0])
        return mx.stack(toks), mx.stack(ps)

    def _attend(self, i: int, x, ctx, offset, start, writes, mask):
        """Layer i: the block sees the ring and itself. ctx: new states of the conversation, at positions `offset`, ...; the block starts at `start`."""
        a, rope, B = self.m.layers[i].self_attn, self.m.rope if self.m.layers[i].use_rope else (lambda v, offset=0: v), self.block
        heads = lambda v, n: v.reshape(1, v.shape[1], n, -1)
        q = rope(a.q_norm(heads(a.q_proj(x), a.n_heads)).transpose(0, 2, 1, 3), offset=start)

        def store(ring, new_ctx, new):
            ring[:, :, :B] = new
            for lo, at, n in writes:
                ring[:, :, B + at : B + at + n] = new_ctx[:, :, lo : lo + n]
            return ring

        k, v = a._project_kv(x)
        k, v = rope(a.k_norm(heads(k, a.n_kv_heads)).transpose(0, 2, 1, 3), offset=start), heads(v, a.n_kv_heads).transpose(0, 2, 1, 3)
        ck = cv = None
        if ctx is not None:
            ck, cv = a._project_kv(ctx)
            ck, cv = rope(a.k_norm(heads(ck, a.n_kv_heads)).transpose(0, 2, 1, 3), offset=offset), heads(cv, a.n_kv_heads).transpose(0, 2, 1, 3)
        self.K[i], self.V[i] = store(self.K[i], ck, k), store(self.V[i], cv, v)
        n = mask.shape[-1]
        o = mx.fast.scaled_dot_product_attention(q, self.K[i][:, :, :n], self.V[i][:, :, :n], scale=a.scale, mask=mask)
        return a.o_proj(o.transpose(0, 2, 1, 3).reshape(1, B, -1))

    def _embed(self, last, lazy: bool):
        """The block's word vectors: `last`, then the mask token."""
        m = self.m
        table, ids = m.embed_tokens, mx.concatenate([last.reshape(1, 1).astype(mx.int32), self.masks], axis=1)
        x = table.lazy(ids) if lazy and hasattr(table, "lazy") else table(ids)      # word_vectors.py: most rows are on the SSD
        return x * m.embed_scale * m.config.input_embedding_scale

    def _graph(self, last, hidden, count, lazy: bool = False):
        """Lazy tokens and probabilities after `last`. hidden: new states (or None), of which only the first `count` belong to the conversation.
        lazy: the host does not know `last` yet."""
        m, S = self.m, 0 if hidden is None else hidden.shape[1]
        base, ctx, writes = self.n, None, []
        if S:
            self._rows(base - self.first + S)
            ctx, lo = m.hidden_norm(m.fc(hidden)), 0
            while lo < S:                               # in at most two pieces around the end of the ring
                at = (base + lo - self.first) % self.ring
                n = min(S - lo, len(self.at) - at)
                writes.append((lo, at, n))
                self.at[at : at + n] = np.arange(base + lo, base + lo + n)
                lo += n
        end = count + base                              # the block's first position; lazy if `count` is
        used = min(len(self.at), base + S - self.first)
        at = mx.array(self.at[:used].astype(np.int32))
        mask = mx.concatenate([mx.ones((self.block,), mx.bool_), (at >= end - self.window) & (at < end)])[None, None, None]
        x = self._embed(last, lazy)
        for i in range(len(m.layers)):
            y, k = self.before[i](x)
            x = self.after[i](x, self._attend(i, y, ctx, base, end, writes, mask), k)
        h = m.norm(x)[0, 1:]
        lg = mx.quantized_matmul(h, *self.head, transpose=True, group_size=64, bits=self.head_bits).astype(mx.float32) * m.config.output_multiplier
        if m.config.final_logit_softcapping is not None:
            lg = mx.tanh(lg / m.config.final_logit_softcapping) * m.config.final_logit_softcapping
        cand = top_k(lg, m.candidate_selector.top_k)
        return self.path(mx.take_along_axis(lg, cand, -1), m.candidate_selector.hidden_projection(h), cand, last.reshape(1))

    def queue(self, chosen, drafts, hidden) -> None:
        """Send the next draft now. chosen: lazy, Flint's token after each of the pass's T tokens; hidden: their captured states [1, T, ...].
        `committed` has to follow with the tokens that were right."""
        if self.pending is not None:
            return                                      # the last pass was not drafted for: its states come first
        right = mx.cumprod((chosen[:-1].astype(mx.int32) == mx.array(list(drafts), mx.int32)).astype(mx.int32)).sum() if len(drafts) else mx.array(0)
        last = chosen[right]
        out = (last, *self._graph(last, hidden, right + 1, lazy=True))
        mx.async_eval(*out, *self.K, *self.V)
        self.queued = out

    def propose(self, last, k):
        out, self.queued = self.queued, None
        table = self.m.embed_tokens
        if out is not None:
            mx.eval(out)                                # before anything changes the table of word vectors it may still read
        if out is None or int(out[0]) != int(last) or (hasattr(table, "resident") and not table.resident(last)):
            hidden, self.pending = self.pending, None
            skip = max(0, (0 if hidden is None else hidden.shape[1]) - self.window)
            if skip:                                    # older than anything it can see
                hidden, self.n = hidden[:, skip:], self.n + skip
                self.first = self.first if self.K else self.n
            S = 0 if hidden is None else hidden.shape[1]
            out = (None, *self._graph(mx.array(int(last)), hidden, S))
            mx.eval(*out[1:], *self.K, *self.V)
            self.n += S
        k = min(k, self.kmax)
        return np.array(out[1]).tolist()[:k], np.array(out[2]).tolist()[:k]

    def close(self):
        self.before = self.after = self.path = self.head = None
        self._empty()
        super().close()
