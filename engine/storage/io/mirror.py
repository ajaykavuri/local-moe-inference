"""A second copy of the packed experts on another drive, read at the same time as the first (Sprint 6 idea; off by default).

    python -m engine.storage.io.mirror make DIR      # copy the packed experts to DIR on the other drive, then read them back and compare
    python -m engine.storage.io.mirror verify DIR    # read a copy completely and compare it with the checksums

    use_copy(arms, DIR)                              # an engine built by profiles.Arms; or, for a CacheRuntime alone:
    copy = open_copy(rt.store, DIR)                  # StoreIntegrityError if it is not a complete copy of exactly these experts
    if copy: attach(rt, copy)                        # rt.io is now a MirrorPool

Which drive reads what: there is one sorted queue. For every drive the pool knows how long a read takes to begin (`lat`) and how often one
finishes (`per`), and it keeps correcting both. A read goes to the drive that would finish it first. So a fast second drive takes the next read
in line, and a slow one only takes a read that has so many others in front of it that the first drive would come to it even later.

The answers cannot change because of the second drive:
  * It never writes into the expert pool. A read lands in a buffer of the reader thread, its checksum is compared with the one taken when the copy was made, and
    only then it is copied into the slot.
  * The first error, wrong checksum or read that takes longer than `stall_s` (a drive pulled out does not always give an error) ends the use of
    the drive for good. Every read it had begun goes back to the front of the queue and is read from the first drive. A late read of a drive that
    was given up ends in the thread's own buffer and is thrown away there.
So whoever waits for a read notices nothing but the time."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import shutil
import threading
import time
from collections import deque
from concurrent.futures import Future
from pathlib import Path

import numpy as np

from engine.storage.io.aio import PriorityIOPool, ReadResult
from engine.storage.io.store import F_NOCACHE, StoreIntegrityError, aligned_empty
from engine.storage.manifest.build import expert_checksum

RECORD = "mirror.json"
CHUNK = 1 << 24


# ---------------------------------------------------------------------------------- the copy on the other drive
def _sha256(path: Path) -> str:
    """Of what is on the drive, not of what is still in memory."""
    import fcntl

    from engine.common.pagecache import evict_file

    evict_file(path)
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.fcntl(fd, F_NOCACHE, 1)
        while b := os.read(fd, CHUNK):
            h.update(b)
    finally:
        os.close(fd)
    return h.hexdigest()


def make_copy(src: str | Path, dst: str | Path, *, spare: int = 10**9, progress=print) -> None:
    """Copy the expert files of a packed store. Files that are already there and right are kept, so an interrupted copy can be continued.
    The record that makes it a valid copy is written last."""
    import fcntl

    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("a copy needs a directory of its own")
    raw = (src / "manifest.json").read_bytes()
    man = json.loads(raw)
    layers = list(man["layers"].values())
    more = [{"file": f.name, "size": f.stat().st_size, "sha256": _sha256(f)} for f in sorted(src.iterdir())        # e.g. the tables of the compact form
            if f.is_file() and not f.name.startswith(".") and f.suffix != ".tmp" and f.name not in {"manifest.json", RECORD, *(i["file"] for i in layers)}]
    dst.mkdir(parents=True, exist_ok=True)
    (dst / RECORD).unlink(missing_ok=True)
    todo = [i for i in layers + more if not ((dst / i["file"]).exists() and (dst / i["file"]).stat().st_size == i["size"] and _sha256(dst / i["file"]) == i["sha256"])]
    need, free = sum(i["size"] for i in todo), shutil.disk_usage(dst).free + sum((dst / i["file"]).stat().st_size for i in todo if (dst / i["file"]).exists())
    if free - need < spare:
        raise RuntimeError(f"not enough space in {dst}: {need / 1e9:.1f} GB to copy, {free / 1e9:.1f} GB free")
    for n, i in enumerate(todo, 1):
        out, tmp = dst / i["file"], dst / (i["file"] + ".tmp")
        out.unlink(missing_ok=True)
        with open(src / i["file"], "rb") as f, open(tmp, "wb", buffering=0) as g:
            for x in (f, g):
                fcntl.fcntl(x, F_NOCACHE, 1)
            while b := f.read(CHUNK):
                b = memoryview(b)
                while b:
                    b = b[g.write(b):]
            os.fsync(g.fileno())
        if _sha256(tmp) != i["sha256"]:
            raise StoreIntegrityError(f"{out}: what was read back differs from the manifest")
        os.replace(tmp, out)
        if progress:
            progress(f"{i['file']}: copied and compared ({n}/{len(todo)})")
    (dst / "manifest.json").write_bytes(raw)
    files = {i["file"]: {"size": (s := (dst / i["file"]).stat()).st_size, "mtime_ns": s.st_mtime_ns, "sha256": i["sha256"]} for i in layers + more}
    sums = {l: _sums(dst / i["file"], man["expert_nbytes"], i["sha256"]) for l, i in man["layers"].items()}
    (dst / RECORD).write_text(json.dumps({"manifest_sha256": hashlib.sha256(raw).hexdigest(), "files": files, "sums": sums}))


def _sums(path: Path, nbytes: int, sha256: str) -> list[str]:
    """The checksum of every expert in a layer's file, whose bytes are compared with the manifest once more on the way."""
    import fcntl

    h, out = hashlib.sha256(), []
    with open(path, "rb", buffering=0) as f:
        fcntl.fcntl(f, F_NOCACHE, 1)
        while b := f.read(nbytes):
            h.update(b)
            out.append(expert_checksum([b]))
    if h.hexdigest() != sha256:
        raise StoreIntegrityError(f"{path}: differs from the manifest")
    return out


def verify_copy(dst: str | Path) -> None:
    """Read every file of a copy and compare it with the manifest; StoreIntegrityError if one differs."""
    dst = Path(dst)
    for name, i in json.loads((dst / RECORD).read_text())["files"].items():
        if _sha256(dst / name) != i["sha256"]:
            raise StoreIntegrityError(f"{dst / name}: differs from the manifest")


def open_copy(store, dst: str | Path | None):
    """The copy in `dst` as a store of the same class as `store` (PackedStore, CompactStore), with the checksum of every expert in `.sums`.
    None if there is nothing to use: no directory given, or the drive is not connected. StoreIntegrityError if the copy is there but
    unfinished, changed, or of other experts."""
    if dst is None or not Path(dst).is_dir():
        return None
    dst = Path(dst)
    if not (dst / RECORD).exists():
        raise StoreIntegrityError(f"{dst}: no finished copy (python -m engine.storage.io.mirror make {dst})")
    rec, raw = json.loads((dst / RECORD).read_text()), (Path(store.path) / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != rec["manifest_sha256"] or (dst / "manifest.json").read_bytes() != raw:
        raise StoreIntegrityError(f"{dst}: a copy of other experts than {store.path}")
    for name, i in rec["files"].items():
        s = (dst / name).stat() if (dst / name).exists() else None
        if s is None or s.st_size != i["size"] or s.st_mtime_ns != i["mtime_ns"]:
            raise StoreIntegrityError(f"{dst / name}: missing or changed since it was copied")
    copy = type(store)(dst, verify="size")
    copy.sums = {int(l): v for l, v in rec["sums"].items()}
    return copy


# ---------------------------------------------------------------------------------- reading from both
class _Drive:
    """What the pool knows about one drive. Times in seconds."""

    def __init__(self, name: str, readers: int, lat: float, per: float, lock):
        self.name, self.free, self.lat, self.per = name, 0, lat, per
        self.readers = readers
        self.running = 0
        self.end = self.last = 0.0            # when the reads it was given should be done; when one was done last
        self.ready: deque = deque()           # reads given to it that none of its threads has picked up yet
        self.cv = threading.Condition(lock)
        self.reads = 0

    def finish(self, now: float) -> float:
        """When a read given to it now would be done."""
        return max(now + self.lat, self.end) + self.per


class _Read:
    """A read that the second drive has begun."""

    def __init__(self, fut, args, began: float):
        self.fut, self.args, self.began, self.given_up = fut, args, began, False


class MirrorPool(PriorityIOPool):
    def __init__(self, store, dest: dict, copy, *, workers: int = 2, copy_workers: int = 2, queue_limit: int = 256, stall_s: float = 0.25,
                 speed: tuple | None = None, copy_speed: tuple | None = None, on_start=None, on_loss=None):
        """copy: the store on the second drive, owned by the pool from now on. speed, copy_speed: (lat, per) in seconds, measured if not given.
        on_start(): called by every reader thread first. on_loss(reason): called once if the second drive is given up."""
        lock = threading.Lock()
        self.copy, self.stall_s, self.on_start, self.on_loss = copy, stall_s, on_start, on_loss
        self.lost: str | None = None                                       # why the second drive is no longer used
        self._begun: dict[int, _Read] = {}                                 # by thread
        self._stop = threading.Event()
        self.first = _Drive("first", workers, *(speed or measure(store)), lock)
        self.second = _Drive("second", copy_workers, *(copy_speed or measure(copy, check=True)), lock)
        super().__init__(store, dest, workers=0, queue_limit=queue_limit)     # its queue, but not its threads
        self.workers, self._cv = workers, threading.Condition(lock)
        self._threads = [threading.Thread(target=self._read_first, name=f"expert-prio-io-{i}", daemon=True) for i in range(workers)]
        self._copy_threads = [threading.Thread(target=self._read_second, args=(i,), name=f"expert-copy-io-{i}", daemon=True) for i in range(copy_workers)]
        self._watch = threading.Thread(target=self._watchdog, name="expert-copy-watch", daemon=True)
        for t in (*self._threads, *self._copy_threads, self._watch):
            t.start()

    # ------------------------------------------------------------------ who reads what; all of this under the lock
    def _pop(self, rank: int = 0):
        """Take the queued read that has `rank` others in front of it."""
        front = []
        while True:
            prio, n, fut, args = heapq.heappop(self._heap)
            if self._prio.get(fut) != prio:
                continue
            if len(front) == rank:
                break
            front.append((prio, n, fut, args))
        for x in front:
            heapq.heappush(self._heap, x)
        del self._prio[fut]
        return fut, args

    def _dispatch(self, caller: _Drive | None = None) -> None:
        """Hand queued reads to drives with an idle thread. A read stays queued only while the first drive is busy, and then the end of one of
        its reads leads back here, so nothing is left behind. caller: the drive whose thread is asking, which needs no waking up."""
        a, b = self.first, self.second
        while self._prio and (a.free or (b.free and self.lost is None)):
            now, rank = time.perf_counter(), len(self._prio)
            if b.free and self.lost is None:                               # the first drive would be done with the read behind r others at x + r * per
                x, y = a.finish(now), b.finish(now)
                rank = int((y - x) / a.per) + 1 if y >= x else 0
            if a.free and rank:
                d, rank = a, 0
            elif rank < len(self._prio):
                d = b
            else:
                return
            d.end = d.finish(now)
            d.free -= 1
            d.running += 1
            d.reads += 1
            d.ready.append(self._pop(rank))
            if d is caller:
                caller = None
            else:
                d.cv.notify()

    def _done(self, d: _Drive, began: float | None) -> None:
        """A read of drive d ended: learn from how long it took. None: it was cancelled before it began."""
        now = time.perf_counter()
        if began is not None:
            if d.last > began:                                             # it came in behind another one
                d.per += (min(now - d.last, 4 * d.per) - d.per) / 32
            else:
                d.lat += (min(max(now - began - d.per, 0.0), 4 * (d.lat + d.per)) - d.lat) / 32
            d.last = now
        d.running -= 1
        d.end = now + d.running * d.per

    def _next(self, d: _Drive):
        d.free += 1
        self._dispatch(d)
        while not d.ready:
            if self._closed or (d is self.second and self.lost):
                return None
            d.cv.wait()
        return d.ready.popleft()

    # ------------------------------------------------------------------ the threads
    def _read_first(self) -> None:
        if self.on_start is not None:
            self.on_start()
        d, job, began = self.first, None, None
        while True:
            with self._cv:
                if job is not None:
                    self._done(d, began)
                job = fut = args = None
                job = self._next(d)
            if job is None:
                return
            fut, args = job
            began = None
            if fut.running() or fut.set_running_or_notify_cancel():       # running already: the second drive gave it back
                began = time.perf_counter()
                try:
                    r = self._run(*args)
                except BaseException as ex:
                    fut.set_exception(ex)
                else:
                    fut.set_result(r)
                    del r

    def _read_second(self, i: int) -> None:
        if self.on_start is not None:
            self.on_start()
        d, job, read = self.second, None, None
        whole, buf = staging(self.copy)
        parts = [(r, memoryview(b[0]).cast("B")) for r, b in buf.items() if b.ndim > 1]
        single = [r for r, b in buf.items() if b.ndim == 1]                    # one number per expert, not in the file (compact form)
        while True:
            with self._cv:
                if job is not None:
                    self._done(d, read and read.began)
                job = fut = read = res = None
                job = self._next(d)
                if job is None:
                    return
                fut, (layer, expert, slot, kind, submitted) = job
                if not (fut.running() or fut.set_running_or_notify_cancel()):
                    continue
                read = self._begun[i] = _Read(fut, job[1], time.perf_counter())
            t0, wrong = time.perf_counter_ns(), None
            try:
                n = self.copy.read_into(layer, expert, buf, 0).bytes
                if expert_checksum([whole]) != self.copy.sums[layer][expert]:
                    wrong = f"wrong checksum of expert {expert} in layer {layer}"
            except Exception as ex:
                wrong = f"{type(ex).__name__}: {ex}"
            with self._cv:
                if read.given_up:                                          # too late: the first drive reads it
                    return
                if wrong is None:
                    del self._begun[i]                                     # from here on only this thread writes the slot
            if wrong is not None:
                return self._lose(wrong)
            try:
                for r, b in parts:                                          # ~20 us with the GIL held: giving it up for every part takes longer
                    memoryview(self.dest[r][slot]).cast("B")[:] = b
                for r in single:
                    self.dest[r][slot] = buf[r][0]
                res = ReadResult(layer, expert, slot, kind, submitted, t0, time.perf_counter_ns(), n)
            except BaseException as ex:
                fut.set_exception(ex)
            else:
                fut.set_result(res)

    def _lose(self, reason: str) -> None:
        """Stop using the second drive. What it had begun, or was about to begin, goes to the front of the queue."""
        with self._cv:
            if self.lost is not None:
                return
            self.lost = reason
            back = [(r.fut, r.args) for r in self._begun.values()]
            for r in self._begun.values():
                r.given_up = True
            back += self.second.ready
            self._begun.clear()
            self.second.ready.clear()
            for fut, args in back:
                self._prio[fut] = self.DEMAND
                heapq.heappush(self._heap, (self.DEMAND, next(self._seq), fut, args))
            self._dispatch()
            self.second.cv.notify_all()
        if self.on_loss is not None:
            self.on_loss(reason)

    def _watchdog(self) -> None:
        while not self._stop.wait(self.stall_s / 4) and self.lost is None:
            with self._cv:
                late = any(time.perf_counter() - r.began > self.stall_s for r in self._begun.values())
            if late:
                self._lose(f"a read took longer than {self.stall_s} s")

    # ------------------------------------------------------------------ PriorityIOPool's interface
    def submit(self, layer: int, expert: int, slot: int, kind: str = "demand", prio: tuple = (1,)):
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
            if self.first.free or self.second.free:
                self._dispatch()
        self.submitted[kind] += 1
        return fut

    def cancel(self, fut) -> bool:
        return False if fut.running() else super().cancel(fut)            # a read that was given back is queued although it is running

    def close(self) -> None:
        if self._closed:
            return
        with self._cv:
            self._closed = True
            queued = [*self._prio, *(f for d in (self.first, self.second) for f, _ in d.ready)]
            self._prio.clear()
            self._heap.clear()
            for d in (self.first, self.second):
                d.ready.clear()
                d.cv.notify_all()
        self._stop.set()
        for f in queued:
            if not f.cancel():
                f.set_exception(RuntimeError("IOPool is closed"))
        for t in (*self._threads, self._watch):
            t.join()
        for t in self._copy_threads:
            t.join(self.stall_s)
        if not any(t.is_alive() for t in self._copy_threads):             # a thread that hangs in a read keeps the files open
            self.copy.close()


def staging(store) -> tuple[np.ndarray, dict]:
    """Room for one expert: its bytes as they lie in the file, which is what is checked, and role -> [1, ...] for the store to read into."""
    whole, in_file = aligned_empty((store.nbytes,), np.uint8), {r["role"] for r in store.manifest["roles"]}
    return whole, {t.role: whole[t.base : t.base + t.stride].view(t.dtype).reshape(1, *t.shape) if t.role in in_file else np.zeros((1, *t.shape), t.dtype)
                   for t in next(iter(store.layers.values()))}


def measure(store, reads: int = 8, check: bool = False) -> tuple[float, float]:
    """(lat, per) in seconds: what a read takes on top of its share of the bandwidth, and how often one finishes when there is always another
    one waiting. From a few reads alone and a few in pairs. check: with the checksum, as for the second drive."""
    layers, E = list(store.layers), store.num_experts
    bufs = [staging(store) for _ in range(2)]
    where = [(layers[(i * 7919) % len(layers)], (i * 104729 + 13) % E) for i in range(3 * reads)]

    def run(items, buf):
        for l, e in items:
            store.read_into(l, e, buf[1], 0)
            if check:
                expert_checksum([buf[0]])

    run(where[:2], bufs[0])                                               # a drive that was idle takes a moment
    each = []
    for w in where[:reads]:
        t0 = time.perf_counter()
        run([w], bufs[0])
        each.append(time.perf_counter() - t0)
    alone = sorted(each)[reads // 2]
    pair = [threading.Thread(target=run, args=(where[reads + i :: 2], bufs[i])) for i in range(2)]
    t0 = time.perf_counter()
    for t in pair:
        t.start()
    for t in pair:
        t.join()
    per = min(alone, (time.perf_counter() - t0) / (2 * reads))
    return max(alone - per, 1e-5), max(per, 1e-5)


def attach(rt, copy, *, io=None, **kw) -> MirrorPool:
    """Give a CacheRuntime with look-ahead a pool that reads from both drives instead of `io` (default: the one in use). Between two answers only."""
    io = rt.io if io is None else io
    if not isinstance(io, PriorityIOPool):
        raise ValueError("reading from two drives needs the sorted queue (lookahead=...)")
    rt._drain()
    pool = MirrorPool(rt.store, rt.pool.host, copy, workers=io.workers, **kw)
    if rt.io is io:
        rt.io = pool
    io.close()
    return pool


def use_copy(arms, dst: str | Path | None, **kw) -> bool:
    """Read from the copy in `dst` as well, in every setup of an `Arms` (engine/runtime/profiles.py) that has the sorted queue. False: no such drive."""
    rt, used = arms.eng.runtime, False
    for key, io in list(arms.ios.items()):
        if isinstance(io, PriorityIOPool) and (copy := open_copy(rt.store, dst)) is not None:
            arms.ios[key], used = attach(rt, copy, io=io, **kw), True
    return used


def main() -> None:
    from engine.storage.packer.pack import default_out

    ap = argparse.ArgumentParser(description="A second copy of the packed experts on another drive")
    ap.add_argument("what", choices=("make", "verify"))
    ap.add_argument("dir", type=Path)
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--src", type=Path, help="the experts to copy (default: the compact files if there are any, else the packed ones)")
    a = ap.parse_args()
    if a.what == "make":
        old = default_out(a.config)
        new = old.with_name(old.name + "-compact")
        src = a.src or (new if (new / "manifest.json").exists() else old)
        make_copy(src, a.dir)
        if os.stat(src).st_dev == os.stat(a.dir).st_dev:
            print("note: this is the same drive as the original, so reading from both will not be faster")
    else:
        verify_copy(a.dir)
    print(f"{a.dir}: complete and equal to the manifest's checksums")


if __name__ == "__main__":
    main()
