"""Decode passes in which the GPU waits for the host inside a kernel, instead of stopping at every MoE layer (off by default).

The normal loop ends the GPU's work at each router, waits for it, looks the experts up and sends the next piece; restarting the GPU 47 times per
pass costs ~9 ms. Here `lead` layers are always queued. In front of each layer's expert kernels stands a GATE, a one-thread kernel that publishes
the route in memory the host sees, spins until the host has answered with the slots, and hands them on:

    GPU    ... attention l, router l, publish, [gate l: spin ........] experts l, attention l+1, router l+1, publish, [gate l+1 ...
    host                                  read the route, bookkeeping, reads, open gate l; queue layer l+3

With `threaded`, a thread of its own serves the gates while the calling thread builds the next layers. In passes over one to three tokens the GPU
was otherwise waiting for Python in most layers. The caller gets the pass back before its last gates are served; `failed()` waits for them.

The idea is nanoattention's (github.com/justrach/nanoattention, docs/MEGAKERNEL.md 4a, one gate per token). Measurements: docs/reports/gpu_handoff.md.

Exactness: the kernels are those of the normal loop with the same shapes and inputs; only where the slot numbers come from differs. The cache
sees the same accesses in the same order. Pins: gate l's route is published only after every kernel of layer l-1 has finished, so releasing the
earlier calls' slots at that point is as safe as after the router readback of the normal loop.

Memory: the host sees a running kernel's writes, and the kernel the host's, only through system-coherent memory with a system-scope fence, as in
MLX's own fence kernels. Metal does not document this. An expert's bytes are written by a reader thread and handed over through its Future (a
lock), so they are visible before the gate's flag; the slot words carry the pass number, so a gate cannot take an old one for a new one.

Nothing may wait forever:
  * A gate gives up after `spins` tries (2,000,000: about half a second) and marks the pass as failed. Its slots are then 0 and the pass is
    garbage: the caller checks `failed()` after evaluating, takes the tokens back out of the KV caches and repeats the pass in the normal way.
  * If the host fails (a read error, an interrupt), `_abort` lets every gate through at once. An error of the serving thread is raised by
    `failed()`; `settle()` ends a pass that nobody will ask about any more.
  * MLX refuses new work while more than 10 command buffers are pending, which behind a closed gate would never end. It counts only the ones it
    splits off by size, so the limits on size are lifted here."""

from __future__ import annotations

import queue as queues
import threading
import time
from collections import deque

import mlx.core as mx
import numpy as np

from engine.runtime.branch import Front, RollingDecode, rollback
from engine.storage.io.aio import urgent_thread

ROWS, WORDS = 8, 256                      # tokens per pass at most; control words per layer
FLAG, SPINS, GAVE_UP, OPEN, ABORT, IDS, SLOTS = 0, 16, 17, 32, 48, 64, 128
TIMEOUT_S = 20.0

_HEADER = """
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
#define SYSTEM_FENCE() metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, static_cast<metal::thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__))
#define SHARED(x) ((volatile coherent(system) device uint*)(x))
"""


def _publisher(predict: bool):
    copy = """
        if (i < p[1]) SHARED(ctl)[p[0] + i] = ids[i];
    """ + ("else SHARED(pred)[p[2] + i - p[1]] = as_type<uint>(logits[i - p[1]]);" if predict else "")
    return mx.fast.metal_kernel(name="gate_publish" + "_predict" * predict, input_names=["ids", "ctl", "p"] + ["logits", "pred"] * predict, output_names=["done"],
                                header=_HEADER, source="uint i = thread_position_in_grid.x;" + copy + "SYSTEM_FENCE(); if (i == 0) done[0] = 1;")


_PUBLISH = {b: _publisher(b) for b in (False, True)}
_GATE = mx.fast.metal_kernel(
    name="gate_wait", input_names=["done", "ctl", "p"], output_names=["slots"], header=_HEADER,
    source=f"""
        volatile coherent(system) device uint* b = SHARED(ctl) + p[0];
        uint gen = p[1], n = p[2], it = 0;
        bool ok = false;
        SYSTEM_FENCE();
        b[{FLAG}] = gen;
        for (; it < p[3] && !ok; ++it) {{
            SYSTEM_FENCE();
            if (b[{ABORT}] == gen) break;
            if (b[{OPEN}] != gen) continue;
            ok = true;
            for (uint i = 0; i < n; ++i) ok = ok && (b[{SLOTS} + i] >> 16) == (gen & 0xffff);
        }}
        SYSTEM_FENCE();
        for (uint i = 0; i < n; ++i) slots[i] = ok ? b[{SLOTS} + i] & 0xffff : 0;
        b[{SPINS}] = it;
        if (!ok) b[{GAVE_UP}] = gen;
        SYSTEM_FENCE();
    """)


class Abandoned(Exception):
    """The pass was given up by the calling thread."""


class GatedDecode:
    def __init__(self, rt, *, lead: int = 3, spins: int = 2_000_000, threaded: bool = False):
        """lead: layers queued on the GPU before a gate is served. Queueing more of them while the host waits for reads was tried and gained
        nothing: a pass takes the GPU's time plus the waits for the SSD either way.
        threaded: see above. The thread ends with `close()`."""
        if lead < 1:
            raise ValueError("lead must be >= 1")
        if rt.cfg.total_slots > 1 << 16 or ROWS * rt.spec.top_k > SLOTS - IDS:
            raise ValueError("too many slots or experts per token for the gates' memory")
        self.rt, self.lead, self.spins = rt, lead, spins
        self.gen = self.passes = self.failures = 0
        self.pieces = RollingDecode(rt, gate=None)
        L, self.npred = len(rt.moe), ROWS * 4 * rt.E             # predictions: up to 4 layers ahead
        self.ctl, self.pred = mx.zeros((L * WORDS,), dtype=mx.uint32), mx.zeros((L * self.npred,), dtype=mx.float32)
        mx.eval(self.ctl, self.pred)
        self.c, self.f = np.asarray(self.ctl).reshape(L, WORDS), np.asarray(self.pred).reshape(L, self.npred)
        self.log: list | None = None                             # benchmarks: (pass, layer position, route seen, gate opened) in ns
        self.threaded, self.error, self._thread = threaded, None, None
        self._jobs, self._idle, self._room = queues.SimpleQueue(), threading.Event(), None
        self._idle.set()
        for h in (self.c, self.f):
            if not h.flags.writeable or not np.shares_memory(h, np.asarray(self.ctl if h is self.c else self.pred)):
                raise RuntimeError("the gates' memory is not exposed as a writable zero-copy view")

    # ------------------------------------------------------------------ GPU side
    def _gate(self, f: Front) -> mx.array:
        """Lazy slots, same shape as f.indices."""
        at, n = self.rt.pos[f.layer], f.indices.size
        m = 0 if f.logits is None else f.logits.size
        if m > self.npred:
            raise ValueError("prediction too large for the gates' memory")
        p = mx.array([at * WORDS + IDS, n, at * self.npred], dtype=mx.uint32)
        inputs = [f.indices.reshape(-1).astype(mx.uint32), self.ctl, p] + ([f.logits.reshape(-1).astype(mx.float32), self.pred] if m else [])
        done = _PUBLISH[m > 0](inputs=inputs, grid=(n + m, 1, 1), threadgroup=(min(n + m, 256), 1, 1), output_shapes=[(1,)], output_dtypes=[mx.uint32])[0]
        p = mx.array([at * WORDS, self.gen, n, self.spins], dtype=mx.uint32)
        slots = _GATE(inputs=[done, self.ctl, p], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.uint32])[0]
        return slots.reshape(f.indices.shape).astype(f.indices.dtype)

    # ------------------------------------------------------------------ host side
    def _read(self, at: int, shape: tuple, pred_shape: tuple | None):
        """What the GPU has published for layer position `at`: the route, and the predictions made there."""
        ids = self.c[at, IDS : IDS + int(np.prod(shape))].reshape(shape).copy()
        return ids, None if pred_shape is None else self.f[at, : int(np.prod(pred_shape))].reshape(pred_shape).copy()

    def _serve(self, layer: int, shape: tuple, pred_shape: tuple | None, ahead: bool) -> None:
        rt, at, t0 = self.rt, self.rt.pos[layer], time.perf_counter_ns()
        c, gen, opened = self.c[at], self.gen, False
        while c[FLAG] != gen:
            time.sleep(0)                                 # lets the reader threads have the GIL
            if time.perf_counter_ns() - t0 > TIMEOUT_S * 1e9:
                raise TimeoutError(f"the GPU did not reach the router of layer {layer}")
        n = int(np.prod(shape))
        ids, logits = self._read(at, shape, pred_shape)

        def ready(plan):
            nonlocal opened
            lut = np.zeros(rt.E, np.uint32)
            lut[plan.experts] = plan.slots
            c[SLOTS : SLOTS + n] = lut[ids.reshape(-1)] | np.uint32((gen & 0xFFFF) << 16)
            c[OPEN] = gen
            opened = True
            if self.log is not None:
                self.log.append((self.passes, at, seen, time.perf_counter_ns()))

        seen = time.perf_counter_ns()
        rt.stats.pool_calls += 1
        plan = rt.fetch(layer, ids, logits, "decode", ahead, t0, ready=ready)
        if not opened:
            ready(plan)
        if ahead and not rt.early:
            rt._predict_next(at, ids.reshape(-1).astype(np.int64), logits)

    def _abort(self) -> None:
        self.c[:, ABORT] = self.gen

    def failed(self) -> bool:
        """Did a gate of the last pass give up? Only valid once the pass's results are evaluated. Raises what went wrong in the serving thread."""
        self._idle.wait()
        if self.error is not None:
            e, self.error = self.error, None
            raise e
        bad = bool((self.c[:, GAVE_UP] == self.gen).any())
        self.failures += bad
        return bad

    # ------------------------------------------------------------------ the serving thread
    def _work(self) -> None:
        urgent_thread()
        while (job := self._jobs.get()) is not None:
            if job == "end":
                self.rt.gated = False
                self._idle.set()
                continue
            try:
                if self.error is None:
                    self._serve(*job)
            except BaseException as e:
                self.error = e
                self._abort()
            self._room.release()

    def settle(self) -> None:
        """No pass is under way afterwards, whatever happened to the last one. Its results are garbage if it was."""
        if not self._idle.is_set():
            self.error = self.error or Abandoned()
            self._abort()
            self._idle.wait()
        self.error = None

    def close(self) -> None:
        self.settle()
        if self._thread is not None:
            self._jobs.put(None)
            self._thread.join()
            self._thread = None

    # ------------------------------------------------------------------ one pass
    def drive(self, front, finish, x, first: int = 0):
        """front(i, x): layers from i up to the next router, as a Front, or the hidden state if no MoE layer is left.
        finish(f, slots): the rest of f's layer. Returns the hidden state after the last layer (lazy)."""
        rt, queue = self.rt, deque()
        if not self._idle.is_set():
            raise RuntimeError("the pass before is not finished: ask `failed()` first")
        self.gen = self.gen % 0xFFFFFFFF + 1                     # never 0, which is what the memory starts with
        self.passes += 1
        ahead, rt.gated = rt.prefetch_on, True
        try:
            with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=1 << 20, MLX_MAX_OPS_PER_BUFFER=1 << 20):
                cur = front(first, x)
                if self.threaded:
                    return self._drive(front, finish, cur, ahead)
                while queue or isinstance(cur, Front):
                    while len(queue) < self.lead and isinstance(cur, Front):
                        x = finish(cur, self._gate(cur))
                        mx.async_eval(x)
                        queue.append((cur.layer, cur.indices.shape, None if cur.logits is None else cur.logits.shape))
                        cur = front(cur.layer + 1, x)
                    self._serve(*queue.popleft(), ahead)
        except BaseException:
            self._abort()
            raise
        finally:
            if self._idle.is_set():
                rt.gated = False
        return cur

    def _drive(self, front, finish, cur, ahead: bool):
        if self._thread is None:
            self._thread = threading.Thread(target=self._work, name="gates", daemon=True)
            self._thread.start()
        self._room = threading.Semaphore(self.lead)
        self._idle.clear()
        try:
            while isinstance(cur, Front):
                self._room.acquire()
                x = finish(cur, self._gate(cur))
                mx.async_eval(x)
                self._jobs.put((cur.layer, cur.indices.shape, None if cur.logits is None else cur.logits.shape, ahead))
                cur = front(cur.layer + 1, x)
        except BaseException:
            self.error = self.error or Abandoned()
            raise
        finally:
            self._jobs.put("end")
        return cur

    def step(self, lm, token: int, kv: list):
        """Same result as lm.model([[token]], cache=kv), if not `failed()`."""
        m, p = lm.model, self.pieces
        return m.norm(self.drive(lambda i, x: p._front(m, kv, i, x), lambda f, s: p._finish(m, f, s), m.embed_tokens(mx.array([[token]]))))

    @staticmethod
    def undo(kv: list) -> None:
        """Take the token of a failed one-token pass back out of the attention caches."""
        for c in kv:
            rollback(c)
