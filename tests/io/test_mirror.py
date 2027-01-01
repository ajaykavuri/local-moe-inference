"""Reading from a second copy of the experts: right bytes from both, and whatever goes wrong with the second drive, the same answer (flint-tiny)."""

import json
import threading
import time

import numpy as np
import pytest

from engine.cache.manager import CacheConfig
from engine.runtime.engine import build_engine, close_engine, generate
from engine.storage.io.mirror import MirrorPool, attach, make_copy, measure, open_copy, use_copy, verify_copy
from engine.storage.io.store import StoreIntegrityError
from engine.storage.packer.pack import PackedStore, build_packed
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same
from tests.test_lookahead import look  # noqa: F401  (fixture)

pytestmark = pytest.mark.synthetic
FAST, SLOW = (1e-5, 1e-5), (1e-3, 1e-3)


@pytest.fixture(scope="module")
def packed(tiny_spec, tiny_manifest, tmp_path_factory):
    out = tmp_path_factory.mktemp("first")
    build_packed(tiny_manifest, tiny_spec.path, out, progress=None)
    return out


@pytest.fixture(scope="module")
def second(packed, tmp_path_factory):
    out = tmp_path_factory.mktemp("second") / "experts"
    make_copy(packed, out, spare=0, progress=None)
    return out


class Broken(PackedStore):
    """Works for `good` reads, then fails in the way `how` says."""

    good, how, release = 10**9, None, None

    def read_into(self, layer, expert, bufs, row):
        if self.how != "delay":
            type(self).good -= 1
        if self.how is None or self.good >= 0:
            return super().read_into(layer, expert, bufs, row)
        if self.how == "garbage, then an error":
            for r in self.roles:
                bufs[r][row].view(np.uint8)[...] = 0xAB
            raise OSError(6, "Device not configured")
        if self.how == "short read":
            raise IOError("short packed read")
        if self.how == "wrong bytes":
            st = super().read_into(layer, expert, bufs, row)
            bufs[self.roles[0]][row].view(np.uint8).reshape(-1)[0] ^= 1
            return st
        assert self.how == "hangs"
        self.release.wait(20)                       # much later: garbage arrives after all
        for r in self.roles:
            bufs[r][row].view(np.uint8)[...] = 0xCD
        return super().read_into(layer, expert, bufs, row)


def _broken(second, how, good):
    cls = type("B", (Broken,), {"how": how, "good": good, "release": threading.Event()})
    with cls(second, verify="size") as like:                       # open_copy gives a store of this class
        return open_copy(like, second)


# ------------------------------------------------------------------ the copy
def test_copy_is_checked_when_opened(packed, second, tmp_path):
    with PackedStore(packed) as st:
        c = open_copy(st, second)
        for l in st.layers:
            a, b = st.read_experts(l, range(st.num_experts))[0], c.read_experts(l, range(st.num_experts))[0]
            assert all(np.array_equal(a[r], b[r]) for r in st.roles)
        c.close()
        assert open_copy(st, None) is None and open_copy(st, tmp_path / "not connected") is None
        bad = tmp_path / "x"
        make_copy(packed, bad, spare=0, progress=None)
        verify_copy(bad)
        f = sorted(bad.glob("layer-*.bin"))[0]
        b = bytearray(f.read_bytes())
        b[5] ^= 1
        f.write_bytes(b)
        with pytest.raises(StoreIntegrityError, match="changed"):
            open_copy(st, bad)
        with pytest.raises(StoreIntegrityError, match="differs"):
            verify_copy(bad)
        make_copy(packed, bad, spare=0, progress=None)             # repairs it
        open_copy(st, bad).close()
        (bad / "mirror.json").unlink()                              # a copy that was interrupted
        with pytest.raises(StoreIntegrityError, match="no finished copy"):
            open_copy(st, bad)
        make_copy(packed, bad, spare=0, progress=None)
        m = json.loads((bad / "manifest.json").read_text())
        (bad / "manifest.json").write_text(json.dumps(m | {"revision": "other"}))
        with pytest.raises(StoreIntegrityError, match="other experts"):
            open_copy(st, bad)
        with pytest.raises(RuntimeError, match="not enough space"):
            make_copy(packed, tmp_path / "y", spare=10**18, progress=None)


# ------------------------------------------------------------------ the pool
def _pool(packed, copy, n=8, **kw):
    st = PackedStore(packed)
    dest = st.alloc(next(iter(st.layers)), n)
    return st, dest, MirrorPool(st, dest, copy, **kw)


def _right(st, dest, layer, where):
    for e, slot in where:
        ref = st.read_expert(layer, e)
        assert all(np.array_equal(dest[r][slot], ref[r]) for r in st.roles)


def test_right_bytes_from_both_drives(packed, second):
    st, dest, io = _pool(packed, open_copy(PackedStore(packed), second), speed=SLOW, copy_speed=SLOW)
    l, where = next(iter(st.layers)), [(e, 7 - e % 8) for e in range(8)]
    for _ in range(20):
        io.read_now([(l, e, s) for e, s in where])
    _right(st, dest, l, where)
    assert io.first.reads and io.second.reads and io.first.reads + io.second.reads == 160 and io.lost is None
    io.close()
    st.close()
    assert not [t for t in threading.enumerate() if t.name.startswith(("expert-prio-io", "expert-copy"))]


def test_each_read_goes_to_the_drive_that_finishes_it_first(packed, second):
    """Drives with a fixed speed, five reads at once: a slow second drive leaves the urgent ones alone, a fast one takes the first."""
    order, lock = [], threading.Lock()

    class Timed(PackedStore):
        def __init__(self, d, name, s):
            super().__init__(d, verify="size")
            self.name, self.s, self.link = name, s, threading.Lock()

        def read_into(self, layer, expert, bufs, row):
            with lock:
                order.append((self.name, expert))
            with self.link:
                time.sleep(self.s)
            return super().read_into(layer, expert, bufs, row)

    def run(a, b):
        order.clear()
        st = Timed(packed, "first", a)
        dest = st.alloc(next(iter(st.layers)), 8)
        copy = Timed(second, "second", b)
        copy.sums = json.loads((second / "mirror.json").read_text())["sums"]
        copy.sums = {int(l): v for l, v in copy.sums.items()}
        io = MirrorPool(st, dest, copy, speed=(1e-4, a), copy_speed=(1e-4, b))
        futs = [io.submit(next(iter(st.layers)), e, e, "prefetch", (1, e)) for e in range(5)]
        io.gather(futs)
        io.close()
        st.close()
        return {e for n, e in order if n == "second"}

    slow, fast = run(0.02, 0.07), run(0.02, 0.005)
    assert len(slow) == 1 and min(slow) >= 2, slow
    assert 0 in fast and len(fast) >= 3, fast


@pytest.mark.parametrize("how", ["garbage, then an error", "short read", "wrong bytes", "hangs"])
def test_second_drive_fails_in_the_middle(packed, second, how):
    copy, said = _broken(second, how, 5), []
    st, dest, io = _pool(packed, copy, speed=(1e-2, 1e-2), copy_speed=FAST, stall_s=0.1, on_loss=said.append)
    l = next(iter(st.layers))
    for n in range(6):
        where = [((e + n) % st.num_experts, e) for e in range(8)]
        res = io.read_now([(l, e, s) for e, s in where])
        assert len(res) == 8
        _right(st, dest, l, where)
    assert io.lost and len(said) == 1 and io.second.reads >= 6
    before = io.second.reads
    io.read_now([(l, e, e) for e in range(8)])
    assert io.second.reads == before, "used again after it failed"
    keep = {r: dest[r].copy() for r in st.roles}
    copy.release.set()                              # the hanging read ends now, with garbage: it must not reach the slots
    time.sleep(0.05)
    assert all(np.array_equal(dest[r], keep[r]) for r in st.roles)
    io.close()
    st.close()
    assert not [t for t in threading.enumerate() if t.name.startswith("expert-prio-io")]


def test_cancel_and_close_with_reads_queued(packed, second):
    st, dest, io = _pool(packed, _broken(second, "hangs", 0), speed=SLOW, copy_speed=FAST, stall_s=0.05)
    l = next(iter(st.layers))
    futs = [io.submit(l, e, e, "prefetch", (1, e)) for e in range(8)]
    gone = [f for f in futs if io.cancel(f)]
    for f in futs:
        if f not in gone:
            f.result(5)
    assert all(f.cancelled() for f in gone)
    futs = [io.submit(l, e, e, "prefetch", (1, e)) for e in range(8)]
    t0 = time.perf_counter()
    io.close()
    assert all(f.done() for f in futs) and time.perf_counter() - t0 < 2
    io.copy.release.set()
    st.close()


def test_measured_speed(packed):
    with PackedStore(packed) as st:
        lat, per = measure(st)
        assert 0 < lat < 0.1 and 0 < per < 0.1


# ------------------------------------------------------------------ answers
@pytest.mark.parametrize("how,good", [(None, 0), ("garbage, then an error", 0), ("garbage, then an error", 150), ("wrong bytes", 90), ("hangs", 60), ("short read", 200)])
def test_answers_stay_the_same(tiny_spec, tiny_manifest, tiny_engines, look, packed, second, how, good):  # noqa: F811
    e = build_engine(tiny_spec, "cached", tiny_manifest, lookahead=look((0.0, 0.0)), store=PackedStore(packed), wait_mode="block", lookahead_readers=2,
                     cache_cfg=CacheConfig(8, 16, policy="tinylfu", phase_mode="separate", prefetch_slots=10))
    copy = _broken(second, how, good) if how else open_copy(e.store, second)
    io = attach(e.runtime, copy, speed=SLOW, copy_speed=FAST, stall_s=0.05)
    try:
        for p in PROMPTS[:10]:
            assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK))
            e.runtime.cache.check()
            assert not e.runtime.pending and not e.runtime.cache.pins and not e.runtime.cache.inflight and not io._prio and not io._begun
        assert io.first.reads and io.second.reads
        assert (io.lost is None) == (how is None), io.lost
    finally:
        if how:
            copy.release.set()
        close_engine(e)
    assert not [t for t in threading.enumerate() if t.name.startswith(("expert-prio-io", "expert-copy"))]


def test_no_memory_left_behind(tiny_spec, tiny_manifest, look, packed, second):  # noqa: F811
    """Opening, using and closing the second drive again and again: threads, file descriptors and memory stay flat."""
    import os

    import mlx.core as mx

    e = build_engine(tiny_spec, "cached", tiny_manifest, lookahead=look((0.0, 0.0)), store=PackedStore(packed), wait_mode="block", lookahead_readers=2,
                     cache_cfg=CacheConfig(8, 16, policy="tinylfu", phase_mode="separate", prefetch_slots=10))
    seen = []
    for i in range(12):
        attach(e.runtime, open_copy(e.store, second))
        generate(e, PROMPTS[i % 5], 8, prefill_chunk=CHUNK)
        seen.append((mx.get_active_memory(), threading.active_count(), len(os.listdir("/dev/fd"))))
    close_engine(e)
    assert max(s[0] for s in seen[4:]) - min(s[0] for s in seen[4:]) < 2**20 and len({s[1:] for s in seen[2:]}) == 1, seen


def test_every_sorted_queue_of_the_profiles(tiny_spec, tiny_manifest, tiny_engines, look, packed, second, tmp_path):  # noqa: F811
    from types import SimpleNamespace

    from engine.storage.io.aio import IOPool, PriorityIOPool

    e = build_engine(tiny_spec, "cached", tiny_manifest, lookahead=look((0.0, 0.0)), store=PackedStore(packed), wait_mode="block", lookahead_readers=2,
                     cache_cfg=CacheConfig(8, 16, policy="tinylfu", phase_mode="separate", prefetch_slots=10))
    rt = e.runtime
    arms = SimpleNamespace(eng=e, ios={("fifo", 16): IOPool(rt.store, rt.pool.host), ("sorted", 2): rt.io, ("sorted", 3): PriorityIOPool(rt.store, rt.pool.host)})
    assert not use_copy(arms, None) and not use_copy(arms, tmp_path / "not connected") and type(rt.io) is PriorityIOPool
    assert use_copy(arms, second) and rt.io is arms.ios["sorted", 2]
    assert [type(x) for x in arms.ios.values()] == [IOPool, MirrorPool, MirrorPool] and arms.ios["sorted", 3].workers == 3
    for key in (("sorted", 2), ("sorted", 3)):
        rt.io = arms.ios[key]
        assert_same(generate(e, PROMPTS[0], NEW_TOKENS, prefill_chunk=CHUNK), generate(tiny_engines["resident"], PROMPTS[0], NEW_TOKENS, prefill_chunk=CHUNK))
        rt._drain()
    rt.resize(20)                                          # the pool moves; both drives write to the new one
    assert_same(generate(e, PROMPTS[1], NEW_TOKENS, prefill_chunk=CHUNK), generate(tiny_engines["resident"], PROMPTS[1], NEW_TOKENS, prefill_chunk=CHUNK))
    for io in arms.ios.values():
        io.close()
    close_engine(e)


def test_compact_experts(tiny_spec, tiny_manifest, tmp_path):
    """The other file format: its tables are copied too, and the numbers that are not in the layer files reach the slots."""
    compact = pytest.importorskip("engine.storage.packer.compact")
    compact.build_compact(tiny_manifest, tiny_spec.path, tmp_path / "a", progress=None)
    make_copy(tmp_path / "a", tmp_path / "b", spare=0, progress=None)
    verify_copy(tmp_path / "b")
    st = compact.CompactStore(tmp_path / "a")
    l = sorted(st.layers)[-1]
    dest = st.alloc(l, 8)
    io = MirrorPool(st, dest, open_copy(st, tmp_path / "b"), speed=SLOW, copy_speed=FAST)
    for _ in range(5):
        io.read_now([(l, e, 7 - e) for e in range(8)])
    assert io.second.reads and io.lost is None
    _right(st, dest, l, [(e, 7 - e) for e in range(8)])
    io.close()
    st.close()
