"""Asynchronous expert reads (Sprint 2 item 9).

A bounded pool of worker threads that run `store.read_into` (os.preadv) straight into slot rows of
the engine's pool tensors. The syscalls run without the GIL, so reads proceed in parallel with each
other and with the main thread's MLX work. This is the spec §6.4 design (pread workers, bounded
queue, bounded staging = the slot pool, cancellation, completion notification); the pool is Python
threads around native preadv rather than a C pthread pool, and `per_read_overhead_us` below is how
we check that the Python part stays negligible.

Threading contract: worker threads ONLY read bytes into the destination row they were given and
record timings. All cache metadata (engine.cache.manager.SlotCache) is mutated on the main thread, which
reaps completed futures at sync points. A slot is never reassigned while its read is in flight
(SlotCache keeps in-flight prefetch slots out of every eviction path), so a late or cancelled read
can never scribble over another expert.
"""

from __future__ import annotations

import ctypes
import heapq
import itertools
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass


def urgent_thread() -> None:
    """Tell macOS that the GPU waits for what the calling thread does, so it is woken up first and runs on a fast core. No effect elsewhere."""
    try:
        ctypes.CDLL(None).pthread_set_qos_class_self_np(0x21, 0)            # QOS_CLASS_USER_INTERACTIVE
    except AttributeError:
        pass


@dataclass
class ReadResult:
    layer: int
    expert: int
    slot: int
    kind: str          # "demand" | "prefetch"
    submit_ns: int
    start_ns: int
    end_ns: int
    nbytes: int

    @property
    def queue_ns(self) -> int:
        return self.start_ns - self.submit_ns

    @property
    def read_ns(self) -> int:
        return self.end_ns - self.start_ns


class IOPool:
    def __init__(self, store, dest: dict, *, workers: int = 16, queue_limit: int = 256):
        """dest: role -> writable numpy array [n_slots, ...] (zero-copy views of the pool tensors)."""
        self.store = store
        self.dest = dest
        self.workers = workers
        self._ex = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="expert-io")
        self._sem = threading.BoundedSemaphore(queue_limit)
        self._closed = False
        self.submitted = {"demand": 0, "prefetch": 0}
        self.dropped_full = 0
        self.cancelled = 0

    def _run(self, layer, expert, slot, kind, submit_ns) -> ReadResult:
        t0 = time.perf_counter_ns()
        st = self.store.read_into(layer, expert, self.dest, slot)
        return ReadResult(layer, expert, slot, kind, submit_ns, t0, time.perf_counter_ns(), st.bytes)

    def submit(self, layer: int, expert: int, slot: int, kind: str = "demand") -> Future | None:
        """Demand reads wait for queue space; prefetches are dropped (None) when the queue is full,
        so speculation never delays a demand read."""
        if self._closed:
            raise RuntimeError("IOPool is closed")
        if kind == "demand":
            self._sem.acquire()
        elif not self._sem.acquire(blocking=False):
            self.dropped_full += 1
            return None
        try:
            fut = self._ex.submit(self._run, layer, expert, slot, kind, time.perf_counter_ns())
        except BaseException:
            self._sem.release()
            raise
        fut.add_done_callback(lambda _f: self._sem.release())
        self.submitted[kind] += 1
        return fut

    def read_now(self, items, kind: str = "demand", wait=None) -> list[ReadResult]:
        """Submit (layer, expert, slot) reads in parallel and wait for all of them. Re-raises the
        first read error after every read has finished (no read is left writing into a slot)."""
        return self.gather([self.submit(l, e, s, kind) for l, e, s in items], wait)

    @staticmethod
    def gather(futs, wait=None) -> list[ReadResult]:
        """Second half of read_now: wait for reads that were submitted earlier."""
        if wait is not None:        # e.g. CacheRuntime.wait: keep the GPU busy until the reads land
            wait(futs)
        out, err = [], None
        for f in futs:
            try:
                out.append(f.result())
            except BaseException as ex:  # wait for the rest before raising
                err = err or ex
        if err is not None:
            raise err
        return out

    def cancel(self, fut: Future) -> bool:
        """Cancel a queued read. Returns False if it already started (it will complete normally and
        the caller drops it on reap)."""
        ok = fut.cancel()
        if ok:
            self.cancelled += 1
        return ok

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._ex.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class PriorityIOPool(IOPool):
    """Few readers and a sorted queue: demand reads first, then prefetches by their `prio` (smaller = sooner).

    The SSD serves reads in the order it gets them and is at its full rate with about three outstanding, so
    handing it more only takes away the chance to put a demand read in front. Same contract as IOPool otherwise."""

    DEMAND = (0,)

    def __init__(self, store, dest: dict, *, workers: int = 3, queue_limit: int = 256, urgent: bool = False):
        """urgent: the readers get the highest scheduling class, see `urgent_thread`."""
        super().__init__(store, dest, workers=1, queue_limit=queue_limit)
        self.urgent = urgent
        self._ex.shutdown(wait=True)            # replaced by the threads below
        self.workers = workers
        self._heap: list = []                   # (prio, sequence number, future, read arguments)
        self._prio: dict = {}                   # queued future -> its current priority; older heap entries of it are skipped
        self._seq = itertools.count()
        self._cv = threading.Condition()
        self._threads = [threading.Thread(target=self._work, name=f"expert-prio-io-{i}", daemon=True) for i in range(workers)]
        for t in self._threads:
            t.start()

    def _work(self) -> None:
        if self.urgent:
            urgent_thread()
        while True:
            with self._cv:
                while not self._heap:
                    if self._closed:
                        return
                    self._cv.wait()
                prio, _, fut, args = heapq.heappop(self._heap)
                if self._prio.get(fut) != prio:
                    continue
                del self._prio[fut]
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                r = self._run(*args)
            except BaseException as ex:
                fut.set_exception(ex)
            else:
                fut.set_result(r)
            del fut, args

    def submit(self, layer: int, expert: int, slot: int, kind: str = "demand", prio: tuple = (1,)) -> Future | None:
        if self._closed:
            raise RuntimeError("IOPool is closed")
        if kind == "demand":
            self._sem.acquire()
            prio = self.DEMAND
        elif not self._sem.acquire(blocking=False):
            self.dropped_full += 1
            return None
        fut = Future()
        fut.add_done_callback(lambda _f: self._sem.release())
        with self._cv:
            self._prio[fut] = prio
            heapq.heappush(self._heap, (prio, next(self._seq), fut, (layer, expert, slot, kind, time.perf_counter_ns())))
            self._cv.notify()
        self.submitted[kind] += 1
        return fut

    def reprioritize(self, fut: Future, prio: tuple) -> None:
        """Move a queued read; no effect once it started."""
        with self._cv:
            old = self._prio.get(fut)
            if old is None or old == prio:
                return
            args = next(e[3] for e in self._heap if e[2] is fut)
            self._prio[fut] = prio
            heapq.heappush(self._heap, (prio, next(self._seq), fut, args))
            self._cv.notify()

    def cancel(self, fut: Future) -> bool:
        with self._cv:
            self._prio.pop(fut, None)
            return super().cancel(fut)

    def close(self) -> None:
        if not self._closed:
            with self._cv:
                self._closed = True
                queued = list(self._prio)
                self._prio.clear()
                self._heap.clear()
                self._cv.notify_all()
            for f in queued:
                f.cancel()
            for t in self._threads:
                t.join()
