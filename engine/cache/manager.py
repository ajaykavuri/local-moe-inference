"""Slot-level expert cache shared by the trace simulator and the engine (Sprint 2 items 3-5, 13).

Every routed expert of a model has the same byte size (asserted by the caller), so memory is a
pool of equal SLOTS. A slot belongs to one of three regions at a time:

    cache     persistent decode cache: replacement policy + optional admission filter, byte budget
              split by the allocation mode (global, or a quota per layer)
    ring      bounded staging FIFO: prefill traffic in phase-separated mode, and scratch for any
              expert the cache cannot or will not hold for the current call
    prefetch  bounded FIFO of speculative reads (decode); promoted into the cache when demanded

Moving an expert between regions is a RELABEL of its slot: no bytes move. The engine maps slots
onto rows of one preallocated MLX tensor per weight role, so hits are used in place.

Pins: every slot used by a call stays pinned until `release()`. The engine releases at the next
host sync (router readback), which guarantees the GPU finished every kernel that read those slots;
nothing pinned is ever evicted, overwritten or handed to a prefetch.

The same object driven by the same access sequence makes the same decisions, which is what keeps
simulator and engine hit rates equal (S2.3).
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field

from engine.cache.policies import Policy, make_policy

PHASES = ("prefill", "decode")


@dataclass
class CacheConfig:
    capacity_slots: int                  # persistent cache size (budget_bytes // expert_bytes)
    ring_slots: int                      # staging ring; must hold the largest single call
    policy: str = "lru"
    policy_kw: dict = field(default_factory=dict)
    allocation: str = "global"           # "global" | "per_layer"
    layer_weights: dict | None = None    # per_layer: quota proportional to these (None = equal)
    phase_mode: str = "shared"           # "shared" | "separate"
    prefetch_slots: int = 0

    def __post_init__(self):
        if self.allocation not in ("global", "per_layer"):
            raise ValueError(f"allocation must be global|per_layer, not {self.allocation!r}")
        if self.phase_mode not in ("shared", "separate"):
            raise ValueError(f"phase_mode must be shared|separate, not {self.phase_mode!r}")
        if self.capacity_slots < 0 or self.ring_slots < 1 or self.prefetch_slots < 0:
            raise ValueError("slot counts must be non-negative (ring >= 1)")

    @property
    def total_slots(self) -> int:
        return self.capacity_slots + self.ring_slots + self.prefetch_slots


class CacheCapacityError(RuntimeError):
    """A single call needs more slots than the ring can provide (configuration error)."""


@dataclass
class _Part:
    policy: Policy
    quota: int
    count: int = 0


@dataclass
class PhaseStats:
    accesses: int = 0
    hits: int = 0          # persistent cache
    ring_hits: int = 0
    prefetch_hits: int = 0
    misses: int = 0        # demand reads from SSD
    evictions: int = 0
    rejections: int = 0    # admission filter said no (expert used from the ring instead)
    promotions: int = 0    # ring/prefetch -> cache relabels

    @property
    def resident_hits(self) -> int:
        return self.hits + self.ring_hits + self.prefetch_hits

    def hit_rate(self) -> float:
        return self.resident_hits / self.accesses if self.accesses else float("nan")


@dataclass
class CallPlan:
    layer: int
    phase: str
    experts: list[int]           # sorted unique experts of this call
    slots: list[int]             # slot of experts[i]
    reads: list[tuple[int, int]] = field(default_factory=list)   # (expert, slot) demand reads to do
    waits: list[int] = field(default_factory=list)               # experts whose prefetch is in flight


def quotas(capacity: int, layers: list[int], weights: dict | None) -> dict[int, int]:
    """Split `capacity` slots across layers, proportionally to `weights` (equal if None), using
    largest remainders so the quotas sum exactly to capacity."""
    w = [float(weights[l]) if weights else 1.0 for l in layers]
    tot = sum(w) or 1.0
    raw = [capacity * x / tot for x in w]
    q = [int(r) for r in raw]
    for i in sorted(range(len(layers)), key=lambda i: raw[i] - q[i], reverse=True)[: capacity - sum(q)]:
        q[i] += 1
    return dict(zip(layers, q))


class SlotCache:
    def __init__(self, cfg: CacheConfig, layers: list[int], num_experts: int, events: list | None = None):
        self.cfg = cfg
        self.E = num_experts
        self.layers = list(layers)
        self.t = 0
        self.free = list(range(cfg.total_slots - 1, -1, -1))
        self.where: dict[int, tuple[str, int]] = {}      # key -> (region, slot)
        self.ring: OrderedDict[int, int] = OrderedDict()
        self.pf: OrderedDict[int, int] = OrderedDict()
        self.pf_used: dict[int, bool] = {}
        self.inflight: set[int] = set()
        self.cancelled: set[int] = set()
        self.pins: dict[int, int] = {}
        self._pinned_calls: list[list[int]] = []
        self.stats = {p: PhaseStats() for p in PHASES}
        self.prefetch_limit = cfg.prefetch_slots         # slots in use at most; benchmarks lower it to compare settings in one pool
        self.prefetch = {"issued": 0, "used": 0, "wasted": 0, "skipped_resident": 0, "dropped_no_slot": 0}
        self.events = events
        if cfg.allocation == "global":
            part = _Part(make_policy(cfg.policy, cfg.capacity_slots, **cfg.policy_kw), cfg.capacity_slots)
            self._part = {l: part for l in self.layers}
        else:
            q = quotas(cfg.capacity_slots, self.layers, cfg.layer_weights)
            self._part = {l: _Part(make_policy(cfg.policy, q[l], **cfg.policy_kw), q[l]) for l in self.layers}

    # ------------------------------------------------------------------ helpers
    def key(self, layer: int, expert: int) -> int:
        return layer * self.E + expert

    def split(self, k: int) -> tuple[int, int]:
        return divmod(k, self.E)

    def _ev(self, *rec):
        if self.events is not None:
            self.events.append((time.perf_counter_ns(), self.t) + rec)

    def region(self, layer: int, expert: int) -> str | None:
        w = self.where.get(self.key(layer, expert))
        return w[0] if w else None

    def counts(self) -> dict[str, int]:
        c = {"cache": 0, "ring": len(self.ring), "prefetch": len(self.pf)}
        c["cache"] = sum(1 for r, _ in self.where.values() if r == "cache")
        return c

    def ring_pinned(self) -> int:
        return sum(k in self.pins for k in self.ring)

    def _pinned(self):
        return self.pins

    def _take_free(self) -> int:
        return self.free.pop()

    def _drop(self, k: int, reason: str) -> int:
        """Remove k from whatever region holds it; return its slot (NOT freed)."""
        region, slot = self.where.pop(k)
        if region == "cache":
            part = self._part[self.split(k)[0]]
            part.policy.remove(k)
            part.count -= 1
        elif region == "ring":
            del self.ring[k]
        else:
            del self.pf[k]
            if not self.pf_used.pop(k, False):
                self.prefetch["wasted"] += 1
        self._ev("evict", k, region, reason)
        return slot

    # ------------------------------------------------------------------ region insertion
    def _cache_insert(self, k: int, phase: str, slot: int | None) -> int | None:
        """Admit k into the persistent cache. `slot` = relabel an existing slot (ring/prefetch);
        None = take a free one. Returns the slot, or None if full of pinned keys / rejected."""
        layer = self.split(k)[0]
        part = self._part[layer]
        if part.quota == 0:
            return None
        if part.count >= part.quota:
            v = part.policy.victim(self.pins)
            if v is None:
                return None
            if not part.policy.admit(k, v):
                self.stats[phase].rejections += 1
                self._ev("reject", k, v)
                return None
            vslot = self._drop(v, "replace")
            self.stats[phase].evictions += 1
            if slot is None:
                slot = vslot
            else:
                self.free.append(vslot)
        elif slot is None:
            slot = self._take_free()
        part.policy.insert(k, self.t)
        part.count += 1
        self.where[k] = ("cache", slot)
        self._ev("admit", k)
        return slot

    def _ring_insert(self, k: int, slot: int | None = None) -> int:
        while len(self.ring) >= self.cfg.ring_slots:
            victim = next((r for r in self.ring if r not in self.pins), None)
            if victim is None:
                raise CacheCapacityError(f"ring of {self.cfg.ring_slots} slots is fully pinned by the current call")
            self.free.append(self._drop(victim, "ring_overwrite"))
        if slot is None:
            slot = self._take_free()
        self.ring[k] = slot
        self.where[k] = ("ring", slot)
        return slot

    # ------------------------------------------------------------------ demand path
    def access(self, layer: int, experts, phase: str) -> CallPlan:
        """Plan one MoE call: every expert gets a slot, misses get a demand read. All returned slots
        are pinned until release()."""
        if phase not in PHASES:
            raise ValueError(phase)
        uniq = sorted({int(e) for e in experts})
        st = self.stats[phase]
        separate_prefill = self.cfg.phase_mode == "separate" and phase == "prefill"
        part = self._part[layer]
        plan = CallPlan(layer, phase, uniq, [])
        pinned_now = []
        for e in uniq:
            k = self.key(layer, e)
            self.t += 1
            st.accesses += 1
            if not separate_prefill:
                part.policy.observe(k, self.t)
            region, slot = self.where.get(k, (None, None))
            if region == "cache":
                st.hits += 1
                if not separate_prefill:
                    part.policy.hit(k, self.t)
            elif region in ("ring", "prefetch"):
                if region == "ring":
                    st.ring_hits += 1
                else:
                    st.prefetch_hits += 1
                    if not self.pf_used.get(k):
                        self.prefetch["used"] += 1
                    self.pf_used[k] = True
                    if k in self.inflight:
                        plan.waits.append(e)
                    self._ev("pf_demand", k, k in self.inflight)   # lead time = this - read end (S2.7)
                if not separate_prefill and k not in self.inflight:
                    # promote by relabel: same slot, now owned by the cache
                    old = self.ring if region == "ring" else self.pf
                    del old[k]
                    if region == "prefetch":
                        self.pf_used.pop(k, None)
                    del self.where[k]
                    s2 = self._cache_insert(k, phase, slot)
                    if s2 is None:      # cache full of pinned keys or rejected: keep it where it was
                        old[k] = slot
                        self.where[k] = (region, slot)
                        if region == "prefetch":
                            self.pf_used[k] = True
                    else:
                        st.promotions += 1
            else:
                st.misses += 1
                self._ev("miss", k, phase)
                slot = None if separate_prefill else self._cache_insert(k, phase, None)
                if slot is None:
                    slot = self._ring_insert(k)
                plan.reads.append((e, slot))
            self.pins[k] = self.pins.get(k, 0) + 1
            pinned_now.append(k)
            plan.slots.append(self.where[k][1])
        self._pinned_calls.append(pinned_now)
        return plan

    def invalidate(self, k: int) -> None:
        """Forget an expert whose bytes never arrived. Not while it is pinned."""
        if k in self.where:
            if k in self.pins:
                raise RuntimeError(f"invalidate({k}) while it is pinned")
            self.free.append(self._drop(k, "read_failed"))

    def release(self, keep_last: int = 0) -> None:
        """Unpin every call except the most recent `keep_last` ones."""
        n = len(self._pinned_calls) - keep_last
        for keys in self._pinned_calls[:n]:
            for k in keys:
                c = self.pins[k] - 1
                if c:
                    self.pins[k] = c
                else:
                    del self.pins[k]
        del self._pinned_calls[:n]

    # ------------------------------------------------------------------ prefetch path
    def prefetch_reserve(self, layer: int, expert: int) -> int | None:
        """Reserve a prefetch slot for (layer, expert). None if it is already resident/in flight or
        no slot can be freed. The caller reads into the slot then calls prefetch_done()."""
        k = self.key(layer, expert)
        if k in self.where:
            self.prefetch["skipped_resident"] += 1
            return None
        if self.prefetch_limit == 0:
            self.prefetch["dropped_no_slot"] += 1
            return None
        while len(self.pf) >= self.prefetch_limit:
            victim = next((r for r in self.pf if r not in self.pins and r not in self.inflight), None)
            if victim is None:
                self.prefetch["dropped_no_slot"] += 1
                return None
            self.free.append(self._drop(victim, "prefetch_overwrite"))
        slot = self._take_free()
        self.pf[k] = slot
        self.pf_used[k] = False
        self.where[k] = ("prefetch", slot)
        self.inflight.add(k)
        self.prefetch["issued"] += 1
        self._ev("prefetch_issue", k)
        return slot

    def prefetch_done(self, layer: int, expert: int, ok: bool = True) -> None:
        """Main thread, after the read finished (or was cancelled before starting). Only now may a
        failed/cancelled prefetch give its slot back: the read can no longer write into it."""
        k = self.key(layer, expert)
        self.inflight.discard(k)
        cancelled = k in self.cancelled
        self.cancelled.discard(k)
        if (not ok or cancelled) and k in self.where and self.where[k][0] == "prefetch" and k not in self.pins:
            if not ok:
                self.pf_used[k] = True  # a failed / never-started read moved no bytes: not "waste"
            self.free.append(self._drop(k, "prefetch_cancelled" if cancelled else "prefetch_failed"))
        self._ev("prefetch_done", k, ok and not cancelled)

    def prefetch_cancel(self, layer: int, expert: int) -> None:
        """Mark an in-flight prefetch stale. Its slot is released by prefetch_done() once the read has
        stopped; until then it stays reserved."""
        k = self.key(layer, expert)
        if k in self.inflight and k not in self.pins:
            self.cancelled.add(k)

    def prefetch_failed_demanded(self, layer: int, expert: int) -> None:
        """A demanded expert's prefetch failed after the call was planned: its slot stays pinned
        and the caller performs a demand read into the same slot."""
        self.inflight.discard(self.key(layer, expert))

    # ------------------------------------------------------------------ adaptive budget (Sprint 3 item 4)
    def resize(self, capacity: int, *, renumber: bool = True) -> dict[int, int]:
        """Make the persistent cache `capacity` slots big, at a point where nothing is pinned and no prefetch is in flight.

        Growing adds free slot numbers after the current ones; every expert keeps its slot. Shrinking evicts the policy's victims
        until the cache fits, empties the ring and the prefetch FIFO, and renumbers the experts that stay to slots 0, 1, ... so the
        caller can allocate a smaller pool. Returns {old slot: new slot} of every expert that stays. Global allocation only.
        renumber=False: only the experts in the slots that go away move, into free ones, and only they are returned."""
        if self.cfg.allocation != "global":
            raise ValueError("resizing needs allocation='global'")
        if self.pins or self.inflight:
            raise RuntimeError("resize while experts are pinned or reads are in flight")
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        part = self._part[self.layers[0]]
        old_total = self.cfg.total_slots
        if capacity >= self.cfg.capacity_slots:
            self.free = list(range(old_total + capacity - self.cfg.capacity_slots - 1, old_total - 1, -1)) + self.free
            keep = {slot: slot for _, slot in self.where.values()}
        else:
            evicted = 0
            while part.count > capacity:
                self._drop(part.policy.victim(self.pins), "budget")
                evicted += 1
            for k in list(self.ring) + list(self.pf):
                self._drop(k, "budget")
            keep, total = {}, capacity + self.cfg.ring_slots + self.cfg.prefetch_slots
            if renumber:
                for k, (region, slot) in sorted(self.where.items(), key=lambda kv: kv[1][1]):
                    keep[slot] = len(keep)
                    self.where[k] = (region, keep[slot])
                self.free = list(range(total - 1, len(keep) - 1, -1))
            else:
                self.free = sorted(set(range(total)) - {slot for _, slot in self.where.values()}, reverse=True)
                for k, (region, slot) in list(self.where.items()):
                    if slot >= total:
                        keep[slot] = self.free.pop()
                        self.where[k] = (region, keep[slot])
            self.cancelled.clear()
            self._ev("budget_evict", -1, evicted)
        self.cfg.capacity_slots = capacity
        part.quota = capacity
        part.policy.resize(capacity)
        self._ev("resize", -1, capacity)
        return keep

    # ------------------------------------------------------------------ invariants (tests)
    def check(self) -> None:
        slots = [s for _, s in self.where.values()]
        assert len(slots) == len(set(slots)), "two keys share a slot"
        assert not set(slots) & set(self.free), "a used slot is on the free list"
        assert len(slots) + len(self.free) == self.cfg.total_slots, "slot leak"
        assert len(self.ring) <= self.cfg.ring_slots and len(self.pf) <= self.cfg.prefetch_slots
        seen = set()
        for l in self.layers:
            part = self._part[l]
            if id(part) in seen:
                continue
            seen.add(id(part))
            assert part.count <= part.quota and part.count == len(part.policy)
        for k in self.ring:
            assert self.where[k][0] == "ring"
        for k in self.pf:
            assert self.where[k][0] == "prefetch"
