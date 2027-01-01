"""Layer-major prefill with double-buffered expert reads (Sprint 3 items 1 and 8).

Chunk-major prefill (engine.runtime.engine) pushes one 512-token chunk through all layers, then the next
chunk, and re-reads most of every layer's experts for every chunk. Here ALL chunks go through layer l
before any enters layer l+1, so a prompt reads each expert at most once.

Per MoE layer:
  1. attention and router for every chunk, in order (the KV cache sees the same updates as before);
  2. the router readback gives the exact set of experts this prompt needs from the layer;
     queued reads of other experts are cancelled, missing ones are submitted;
  3. reads of layer l+1 start filling the OTHER buffer, behind layer l's remaining reads;
  4. experts run for every chunk from the first buffer, while the SSD works on layer l+1.

Read-ahead is therefore a guess only about WHICH experts of a known layer will be needed, and a long
prompt needs ~224 of 256. `hot` orders the guesses, so that what has landed before the router speaks
is likely to be useful.

Exactness: a buffer holds one whole layer with expert e at row e, [256, ...], the layout of the
unmodified model. Every kernel gets the same shapes, indices and inputs as fully resident execution,
so nothing is remapped or gathered; rows the router did not select are never touched. The order of
(layer, chunk) steps changes, their inputs do not.

The decode cache is read (an expert it holds is copied from RAM, not from SSD) and never modified.

Buffer life cycle: free -> reading -> ready -> in_use -> free. `in_use -> free` happens only after a
router readback that depends on every kernel that used the buffer, i.e. the GPU is done with it. Reads
are submitted only while a buffer is in `reading`, and it leaves that state only when none is running.
"""

from __future__ import annotations

import time

import mlx.core as mx
import numpy as np

from engine.storage.io.aio import IOPool
from engine.storage.io.store import ReadStats

_NEXT = {("free", "reading"), ("reading", "ready"), ("ready", "in_use"), ("in_use", "free"),
         ("reading", "free"), ("ready", "free")}      # the last two: abort only


class Cancelled(Exception):
    """The prompt was stopped by `LayerMajorPrefill.cancel`. Some layers of the attention caches have seen it, others not."""


class _Source:
    """IOPool reads through this: RAM copy for experts the decode cache holds, SSD for the rest."""

    def __init__(self, store, cache_host: dict):
        self.store = store
        self.cache_host = cache_host
        self.resident: dict[int, int] = {}     # layer * E + expert -> cache slot; fixed during a prefill
        self.E = store.num_experts

    def read_into(self, layer: int, expert: int, bufs: dict, row: int) -> ReadStats:
        slot = self.resident.get(layer * self.E + expert)
        if slot is None:
            return self.store.read_into(layer, expert, bufs, row)
        for role, dst in bufs.items():
            dst[row] = self.cache_host[role][slot]
        return ReadStats()


class StageBuffers:
    """Two whole-layer expert buffers with explicit states. Main thread only (reads run in the IOPool)."""

    def __init__(self, store, cache_host: dict, *, workers: int = 16, pool=None):
        """pool: 2 * E rows to use instead of memory of their own (cached.PoolWindow)."""
        from engine.runtime.cached import make_pool

        self.E = store.num_experts
        self.pool = make_pool(store, 2 * self.E) if pool is None else pool
        self.src = _Source(store, cache_host)
        self.io = IOPool(self.src, self.pool.host, workers=workers, queue_limit=4 * self.E)
        self.state = ["free", "free"]
        self.owner: list[int | None] = [None, None]
        self.futs: list[dict] = [{}, {}]
        self.log: list | None = None        # set to [] to record (t_ns, buffer, from, to, layer)

    def _to(self, b: int, new: str) -> None:
        old = self.state[b]
        if (old, new) not in _NEXT:
            raise RuntimeError(f"stage buffer {b} (layer {self.owner[b]}): illegal transition {old} -> {new}")
        self.state[b] = new
        if self.log is not None:
            self.log.append((time.perf_counter_ns(), b, old, new, self.owner[b]))

    def begin(self, b: int, layer: int, experts=()) -> None:
        """Claim a free buffer for `layer` and queue reads of `experts`, most likely first."""
        if self.state[b] == "free":
            self.owner[b] = layer
        self._to(b, "reading")
        self.futs[b] = {}
        for e in experts:
            self._submit(b, int(e), "prefetch")

    def _submit(self, b: int, e: int, kind: str) -> None:
        fut = self.io.submit(self.owner[b], e, b * self.E + e, kind)
        if fut is not None:                 # None: queue full; require() asks for it again if needed
            self.futs[b][e] = fut

    def require(self, b: int, needed) -> bool:
        """The router has chosen: drop queued reads of other experts, submit what is missing.
        Returns whether everything needed had already landed."""
        assert self.state[b] == "reading"
        need = {int(e) for e in needed}
        for e in [e for e in self.futs[b] if e not in need]:
            if self.io.cancel(self.futs[b][e]):
                del self.futs[b][e]
        ready = all(e in self.futs[b] and self.futs[b][e].done() for e in need)
        for e in sorted(need - self.futs[b].keys()):
            self._submit(b, e, "demand")
        return ready

    def finish(self, b: int, needed) -> list:
        """Wait for every read of the buffer (also unneeded ones already running), retrying a failed
        needed read once. Returns the ReadResults; afterwards the buffer is `ready`."""
        need, out = {int(e) for e in needed}, []
        failed = []
        for e, f in self.futs[b].items():
            try:
                out.append(f.result())
            except Exception:
                failed.append(e)
        for e in failed:                    # nothing else is running in this buffer now
            if e in need:
                out.append(self.io.submit(self.owner[b], e, b * self.E + e, "demand").result())
        self.futs[b] = {}
        self._to(b, "ready")
        return out

    def use(self, b: int) -> dict:
        """role -> [E, ...] weights of the layer: views of the buffer, but for compact experts scales and biases are written out."""
        self._to(b, "in_use")
        return self.pool.stack(b * self.E, (b + 1) * self.E)

    def release(self, b: int) -> None:
        """Only after the GPU finished every kernel that reads the buffer."""
        self._to(b, "free")
        self.owner[b] = None

    def reset(self) -> None:
        """Make both buffers free, whatever happened. The caller has synchronized the GPU."""
        for b in (0, 1):
            for f in self.futs[b].values():
                self.io.cancel(f)
            for f in self.futs[b].values():
                if not f.cancelled():
                    f.exception()           # waits; an error no longer matters
            self.futs[b] = {}
            if self.state[b] != "free":
                self.release(b)
        self.src.resident = {}

    def unload(self) -> int:
        """Between prompts: free the buffers' memory (0.70 GB for Flint). The next prompt allocates them again. Returns the bytes freed."""
        if self.state != ["free", "free"] or any(self.futs):
            raise RuntimeError(f"stage buffers are in use: {self.state}")
        return self.pool.unload()

    def close(self) -> None:
        self.reset()
        self.io.close()


def busy_ns(results) -> int:
    """Length of the union of the reads' [start, end] intervals."""
    total, hi = 0, 0
    for s, e in sorted((r.start_ns, r.end_ns) for r in results if r.nbytes):
        total += max(0, e - max(s, hi))
        hi = max(hi, e)
    return total


class LayerMajorPrefill:
    def __init__(self, rt, *, hot: np.ndarray | None = None, ahead_min_tokens: int = 129, max_queued: int = 0):
        """hot: [n_moe, E] popularity counts ordering the read-ahead (None: expert-number order).
        ahead_min_tokens: shorter prompts use too few experts per layer to read ahead blindly.
        max_queued: chunks handed to the GPU ahead of the one it is working on. 0: wait for each chunk. With 2, prompts of 1,100-2,000
        tokens locked up the GPU ("firmware-detected lockup", macOS 27.0.1, MLX 0.32.5), about once per 28 of them in a row; waiting
        costs no measurable time (docs/reports/gpu_lockup.md). It also limits the working memory that queued chunks hold."""
        self.rt = rt
        self.stage = self.own = StageBuffers(rt.store, rt.pool.host, workers=rt.io_workers)
        self.window = None      # the same in rows that the expert cache lends for the time of a prompt, see `borrow`
        L, E = len(rt.moe), rt.E
        hot = np.zeros((L, E)) if hot is None else np.asarray(hot)
        if hot.shape != (L, E):
            raise ValueError(f"hot must have shape {(L, E)}, not {hot.shape}")
        self.order = np.argsort(-hot, axis=1, kind="stable")
        self.ahead_min_tokens = ahead_min_tokens
        self.max_queued = max_queued
        self.capture: tuple = ()        # layers whose outputs a drafter wants; `run` leaves them in `captured`, [1, n, d * layers],
        self.captured = None            # for the last `capture_tokens` prompt tokens (the drafter's attention window)
        self.capture_tokens = 2047
        self.cancel = None      # function without arguments, asked before every layer: True stops the prompt with `Cancelled`
        self.lean = False       # one buffer instead of two: half the memory, no overlap of reads with compute, same outputs

    def borrow(self, on: bool) -> None:
        """on: read prompts into rows lent by the expert cache, and free the buffers of our own. The cache may be 2 * E experts larger for the same
        memory; every prompt costs it that many of its least useful ones. Between two requests."""
        from engine.runtime.cached import PoolWindow

        if on and self.window is None:
            self.window = StageBuffers(self.rt.store, self.rt.pool.host, workers=self.rt.io_workers, pool=PoolWindow(self.rt, 2 * self.rt.E))
        self.stage = self.window if on else self.own
        if on:
            self.own.unload()

    def _give_back(self) -> None:
        if self.rt.lent:
            self.window.pool.unload()               # its views would keep the memory of a pool that is replaced later
            self.rt.take_back()

    def reset(self) -> None:
        self.stage.reset()
        self._give_back()

    def close(self) -> None:
        self.reset()
        self.own.close()
        if self.window is not None:
            self.window.close()

    def _grab(self, got: dict, i: int, xs: list) -> None:
        if i in self.capture:
            parts, need = [], self.capture_tokens
            for x in reversed(xs):
                if need > 0:
                    parts.append(x[:, -need:])
                    need -= x.shape[1]
            got[i] = mx.concatenate(parts[::-1], axis=1)
            mx.async_eval(got[i])                   # a copy: the chunks themselves can be freed

    def run(self, lm, prompt_ids: list[int], kv: list, chunk: int, rec=None, start: int = 0,
            all_hidden: bool = False):
        """Final-norm hidden states of the last chunk, like lm.model(last_chunk, cache=kv) after all others.
        start: tokens already in `kv` (a continued conversation); only labels the recorded positions.
        all_hidden: return the list of every chunk's hidden states instead (for scoring a text)."""
        from mlx_vlm.models.base import create_attention_mask

        rt, stage, model = self.rt, self.stage, lm.model
        lean = self.lean
        if stage is self.window:
            rt.lend(2 * rt.E)
        stage.pool.load((1 if lean else 2) * rt.E)    # no-op unless the memory manager took the idle buffers or changed `lean`
        st = rt.stats
        ph = st.per_phase.setdefault("prefill", {"calls": 0, "experts": 0, "reads": 0, "sync_ns": 0, "io_wait_ns": 0,
                                                 "prefetch_wait_ns": 0})
        cst = rt.cache.stats["prefill"]
        stage.src.resident = {k: slot for k, (_, slot) in rt.cache.where.items() if k not in rt.cache.inflight}
        ahead = len(prompt_ids) >= self.ahead_min_tokens and not lean
        starts = list(range(0, len(prompt_ids), chunk))
        xs = [model.embed_tokens(mx.array([prompt_ids[s : s + chunk]])) for s in starts]
        C, n_layers = len(xs), len(model.layers)
        routes: list[dict] = [{} for _ in xs]         # per chunk, for the recorder
        results = []
        got = {}
        b, used = 0, None                             # buffer of the next MoE layer / buffer the GPU may still read
        if ahead:
            stage.begin(b, rt.moe[0], self.order[0])

        for i, layer in enumerate(model.layers):
            if self.cancel is not None and self.cancel():
                raise Cancelled
            pos = rt.pos.get(i)
            idx = []
            for c in range(C):
                mask = create_attention_mask(xs[c], kv[i], window_size=layer.self_attn.window_size)
                xs[c] = xs[c] + layer.self_attn(layer.input_layernorm(xs[c]), mask, kv[i])
                if pos is None:
                    xs[c] = xs[c] + layer.mlp(layer.post_attention_layernorm(xs[c]))
                    mx.async_eval(xs[c], kv[i].state)
                else:
                    r = layer.mlp.route(layer.post_attention_layernorm(xs[c]))
                    idx.append(r)
                    mx.async_eval(xs[c], *r, kv[i].state)
                if c >= self.max_queued:
                    mx.eval(xs[c - self.max_queued])
            if pos is None:
                self._grab(got, i, xs)
                continue

            t0 = time.perf_counter_ns()
            ids = [np.array(r[0]) for r in idx]       # sync: every kernel of the previous layers is finished
            t1 = time.perf_counter_ns()
            if used is not None:
                stage.release(used)
                used = None
            rt.note_prompt_routes(pos, ids[-1])
            if rec is not None:
                for c in range(C):
                    # the host copy: the MLX indices are a slice that keeps the router's full [tokens, E] output alive
                    routes[c][i] = (ids[c], idx[c][1])
            # Only the last chunk's output leaves the last layer, so only it needs that layer's experts.
            todo = range(C) if all_hidden or i < n_layers - 1 else (C - 1,)
            need = np.unique(np.concatenate([ids[c].reshape(-1) for c in todo]))

            if stage.state[b] == "free":
                stage.begin(b, i)
            was_ready = stage.require(b, need)
            if ahead and pos + 1 < len(rt.moe):
                stage.begin(1 - b, rt.moe[pos + 1], self.order[pos + 1])
            t2 = time.perf_counter_ns()
            res = stage.finish(b, need)
            t3 = time.perf_counter_ns()

            needed = set(need.tolist())
            from_ram = sum(1 for e in needed if i * rt.E + e in stage.src.resident)
            results += res
            read = sum(r.nbytes for r in res)
            reads = len(needed) - from_ram
            st.calls += 1
            st.experts_requested += len(needed)
            st.demand_reads += reads
            st.bytes_read += read
            st.stage_wasted_bytes += sum(r.nbytes for r in res if r.expert not in needed)
            st.stage_layers += 1
            st.stage_layers_waited += not was_ready
            st.sync_ns += t1 - t0
            st.io_wait_ns += t3 - t2
            ph["calls"] += 1
            ph["experts"] += len(needed)
            ph["reads"] += reads
            ph["sync_ns"] += t1 - t0
            ph["io_wait_ns"] += t3 - t2
            cst.accesses += len(needed)
            cst.hits += from_ram
            cst.misses += reads
            if rt.read_log is not None:
                rt.read_log.extend(res)
            if rt.events is not None:
                rt.events.append((t0, -1, "call", i * rt.E, "prefill", t1, t3, len(needed), reads, 0))

            w = stage.use(b)
            for c in todo:
                m = layer.mlp
                x = layer.post_attention_layernorm(xs[c])
                routed = rt.apply(m.switch_mlp, w, x, idx[c][0])
                # the rest of upstream SparseMoeBlock.__call__
                out = (routed.astype(mx.float32) * idx[c][1][..., None]).sum(axis=-2).astype(x.dtype)
                if m.shared_expert is not None:
                    out = out + m.shared_expert(x)
                xs[c] = xs[c] + out
                mx.async_eval(xs[c])
                if c >= self.max_queued and c - self.max_queued in todo:
                    mx.eval(xs[c - self.max_queued])
            self._grab(got, i, xs)
            used, b = b, b if lean else 1 - b         # lean: free again after the next layer's router readback, just above

        h = [model.norm(x) for x in xs] if all_hidden else model.norm(xs[-1])
        self.captured = mx.concatenate([got[i] for i in self.capture], axis=-1) if self.capture else None
        mx.eval(h, [c.state for c in kv], *([self.captured] if self.capture else []))
        if used is not None:
            stage.release(used)
        st.stage_busy_ns += busy_ns(results)
        if rec is not None:
            for s, r in zip(starts, routes):
                rec.add_step(r, "prefill", start + s)
            rec.discard_pending()
        self._give_back()
        return h
