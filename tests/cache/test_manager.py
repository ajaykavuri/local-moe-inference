"""S2.1 / S2.2 groundwork: SlotCache invariants and pin safety (property test)."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engine.cache.manager import CacheCapacityError, CacheConfig, SlotCache, quotas
from engine.cache.policies import POLICIES

pytestmark = pytest.mark.synthetic

LAYERS = [2, 3, 4]
E = 16


def test_quotas_sum_and_proportion():
    q = quotas(10, [1, 2, 3], None)
    assert sum(q.values()) == 10 and max(q.values()) - min(q.values()) <= 1
    q = quotas(100, [1, 2], {1: 3.0, 2: 1.0})
    assert q == {1: 75, 2: 25}


def test_hit_miss_and_relabel_promotion():
    c = SlotCache(CacheConfig(capacity_slots=4, ring_slots=8, phase_mode="separate"), LAYERS, E)
    p = c.access(2, [1, 2, 3], "prefill")       # separate mode: prefill misses go to the ring
    assert [e for e, _ in p.reads] == [1, 2, 3] and all(c.region(2, e) == "ring" for e in (1, 2, 3))
    c.release()
    slot = dict(zip(p.experts, p.slots))[2]
    p = c.access(2, [2], "decode")              # ring hit -> promoted into the cache, same slot
    assert p.reads == [] and c.region(2, 2) == "cache" and p.slots == [slot]
    assert c.stats["decode"].ring_hits == 1 and c.stats["decode"].promotions == 1
    c.release()
    c.check()


def test_separate_prefill_does_not_pollute_cache():
    c = SlotCache(CacheConfig(capacity_slots=3, ring_slots=16, phase_mode="separate"), LAYERS, E)
    for e in (0, 1, 2):
        c.access(2, [e], "decode"); c.release()
    c.access(2, list(range(3, 16)), "prefill"); c.release()
    assert all(c.region(2, e) == "cache" for e in (0, 1, 2))
    c.check()


def test_shared_prefill_pollutes_lru_cache():
    c = SlotCache(CacheConfig(capacity_slots=3, ring_slots=16, phase_mode="shared"), LAYERS, E)
    for e in (0, 1, 2):
        c.access(2, [e], "decode"); c.release()
    c.access(2, list(range(3, 16)), "prefill"); c.release()
    assert not any(c.region(2, e) == "cache" for e in (0, 1, 2))
    c.check()


def test_call_larger_than_cache_uses_ring_scratch():
    c = SlotCache(CacheConfig(capacity_slots=2, ring_slots=16), LAYERS, E)
    p = c.access(3, list(range(10)), "prefill")
    assert len(set(p.slots)) == 10 and len(p.reads) == 10
    c.release(); c.check()


def test_ring_too_small_raises():
    c = SlotCache(CacheConfig(capacity_slots=0, ring_slots=4), LAYERS, E)
    with pytest.raises(CacheCapacityError):
        c.access(2, list(range(6)), "prefill")


def test_per_layer_quota_respected():
    c = SlotCache(CacheConfig(capacity_slots=6, ring_slots=16, allocation="per_layer"), LAYERS, E)
    for e in range(E):
        c.access(2, [e], "decode"); c.release()
    assert sum(1 for k, (r, _) in c.where.items() if r == "cache" and c.split(k)[0] == 2) == 2
    c.check()


def test_prefetch_used_wasted_and_dedup():
    c = SlotCache(CacheConfig(capacity_slots=4, ring_slots=8, prefetch_slots=2), LAYERS, E)
    s = c.prefetch_reserve(2, 5)
    assert s is not None and c.prefetch_reserve(2, 5) is None     # in flight: no duplicate read
    c.prefetch_done(2, 5)
    p = c.access(2, [5], "decode")
    assert p.reads == [] and p.slots == [s] and c.prefetch["used"] == 1
    c.release()
    c.prefetch_reserve(2, 6); c.prefetch_done(2, 6)
    c.prefetch_reserve(2, 7); c.prefetch_done(2, 7)
    c.prefetch_reserve(2, 8); c.prefetch_done(2, 8)               # overwrites 6, never used
    assert c.prefetch["wasted"] == 1
    c.check()


def test_failed_prefetch_frees_slot_and_demand_reads():
    c = SlotCache(CacheConfig(capacity_slots=4, ring_slots=8, prefetch_slots=2), LAYERS, E)
    c.prefetch_reserve(3, 9)
    c.prefetch_done(3, 9, ok=False)
    assert c.region(3, 9) is None
    p = c.access(3, [9], "decode")
    assert p.reads == [(9, p.slots[0])]
    c.release(); c.check()


def test_inflight_prefetch_demanded_is_a_wait_not_a_read():
    c = SlotCache(CacheConfig(capacity_slots=4, ring_slots=8, prefetch_slots=2), LAYERS, E)
    s = c.prefetch_reserve(4, 1)
    p = c.access(4, [1], "decode")
    assert p.waits == [1] and p.reads == [] and p.slots == [s]
    c.prefetch_done(4, 1)
    c.release(); c.check()


# ----------------------------------------------------------------------- property test
ops = st.lists(
    st.one_of(
        st.tuples(st.just("access"), st.sampled_from(LAYERS), st.lists(st.integers(0, E - 1), min_size=1, max_size=8),
                  st.sampled_from(["prefill", "decode"])),
        st.tuples(st.just("release"), st.integers(0, 2)),
        st.tuples(st.just("prefetch"), st.sampled_from(LAYERS), st.integers(0, E - 1), st.booleans()),
    ),
    min_size=1, max_size=120,
)


@settings(max_examples=150, deadline=None)
@given(ops=ops, policy=st.sampled_from(sorted(POLICIES)), mode=st.sampled_from(["shared", "separate"]),
       alloc=st.sampled_from(["global", "per_layer"]), cap=st.integers(0, 12))
def test_pinned_experts_are_never_evicted_or_moved(ops, policy, mode, alloc, cap):
    c = SlotCache(CacheConfig(capacity_slots=cap, ring_slots=24, prefetch_slots=3, policy=policy,
                              allocation=alloc, phase_mode=mode), LAYERS, E)
    pending = []                       # prefetches in flight
    for op in ops:
        snapshot = {k: c.where[k][1] for k in c.pins}
        if op[0] == "access":
            new = {c.key(op[1], e) for e in op[2]}
            try:
                plan = c.access(op[1], op[2], op[3])
            except CacheCapacityError:
                # legitimate only when unreleased calls pin more experts than the ring holds (the engine releases every call)
                assert len(set(c.pins) | new) > 24
                return
            assert len(set(plan.slots)) == len(plan.slots)
            for e in plan.waits:      # complete in-flight prefetches the call waits on
                c.prefetch_done(op[1], e)
                pending = [p for p in pending if p != (op[1], e)]
        elif op[0] == "release":
            c.release(keep_last=op[1])
        else:
            _, l, e, ok = op
            if c.prefetch_reserve(l, e) is not None:
                pending.append((l, e))
            if pending and ok:
                pl, pe = pending.pop(0)
                c.prefetch_done(pl, pe, ok=True)
        for k, slot in snapshot.items():
            if k in c.pins:
                assert k in c.where and c.where[k][1] == slot, "pinned expert evicted or moved"
        c.check()
