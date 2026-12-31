"""Expert-cache replacement and admission policies (spec §7, Sprint 2 item 2).

All policies work on integer keys (layer * num_experts + expert) and know nothing about bytes or
slots; `engine.cache.manager.SlotCache` owns capacity, slots and pins. Interface:

    insert(k, t)       k was admitted (it is resident from now on)
    hit(k, t)          resident k was accessed
    remove(k)          k left the cache (evicted or relabelled)
    victim(pinned)     resident key to evict next, skipping keys in `pinned`; None if none is evictable
    observe(k, t)      every access, hit or miss (admission filters count here); default no-op
    admit(k, v)        may candidate k replace victim v? (admission control); default True

Logical time `t` is the global access counter, so decay is per access event, not wall-clock.
"""

from __future__ import annotations

import heapq
import math
from collections import OrderedDict

import numpy as np


class Policy:
    name = "base"

    def insert(self, k: int, t: int) -> None:
        raise NotImplementedError

    def hit(self, k: int, t: int) -> None:
        raise NotImplementedError

    def remove(self, k: int) -> None:
        raise NotImplementedError

    def victim(self, pinned) -> int | None:
        raise NotImplementedError

    def observe(self, k: int, t: int) -> None:
        pass

    def admit(self, k: int, v: int | None) -> bool:
        return True

    def resize(self, capacity: int) -> None:
        """The cache now holds `capacity` keys (adaptive budget). Only policies that size internal queues by it care."""

    def __len__(self) -> int:
        raise NotImplementedError

    def __contains__(self, k: int) -> bool:
        raise NotImplementedError


# --------------------------------------------------------------------------------------- LRU
class LRU(Policy):
    name = "lru"

    def __init__(self, capacity: int = 0):
        self._od: OrderedDict[int, None] = OrderedDict()

    def insert(self, k, t):
        self._od[k] = None
        self._od.move_to_end(k)

    def hit(self, k, t):
        self._od.move_to_end(k)

    def remove(self, k):
        self._od.pop(k, None)

    def victim(self, pinned):
        for k in self._od:  # oldest first
            if k not in pinned:
                return k
        return None

    def __len__(self):
        return len(self._od)

    def __contains__(self, k):
        return k in self._od


# ----------------------------------------------------------------------------- heap-based base
class _ScoredHeap(Policy):
    """Min-heap of (priority, tiebreak, key) with lazy invalidation. A subclass only defines how
    an access changes a key's state and the resulting *time-invariant* priority (the order of two
    keys never changes between their accesses, so stale heap entries are the only bookkeeping)."""

    def __init__(self):
        self._prio: dict[int, tuple] = {}
        self._heap: list[tuple] = []

    def _push(self, k, prio):
        self._prio[k] = prio
        heapq.heappush(self._heap, (prio, k))
        if len(self._heap) > 4 * len(self._prio) + 64:  # drop stale entries
            self._heap = [(p, kk) for kk, p in self._prio.items()]
            heapq.heapify(self._heap)

    def remove(self, k):
        self._prio.pop(k, None)
        self._state.pop(k, None)

    def victim(self, pinned):
        skipped, out = [], None
        while self._heap:
            p, k = self._heap[0]
            if self._prio.get(k) != p:
                heapq.heappop(self._heap)  # stale
                continue
            if k in pinned:
                skipped.append(heapq.heappop(self._heap))
                continue
            out = k
            break
        for e in skipped:
            heapq.heappush(self._heap, e)
        return out

    def __len__(self):
        return len(self._prio)

    def __contains__(self, k):
        return k in self._prio


class LRFU(_ScoredHeap):
    """S(e,t) = sum_i lambda^(t - t_i) (spec §7.4). Comparing S_a(t) and S_b(t) at a common t is
    the same as comparing log S + t_last*|log lambda| (the t term cancels), which only changes on
    access: lazy score updates with an O(log n) heap."""

    name = "lrfu"

    def __init__(self, capacity: int = 0, lam: float = 0.99):
        super().__init__()
        if not 0.0 < lam < 1.0:
            raise ValueError("lambda must be in (0, 1)")
        self.lam = lam
        self._nl = -math.log(lam)
        self._state: dict[int, tuple[float, int]] = {}  # k -> (S at t_last, t_last)

    def _access(self, k, t):
        s, tl = self._state.get(k, (0.0, t))
        s = s * self.lam ** (t - tl) + 1.0
        self._state[k] = (s, t)
        self._push(k, (math.log(s) + t * self._nl, t))

    insert = hit = _access

    def score(self, k, t) -> float:
        s, tl = self._state[k]
        return s * self.lam ** (t - tl)


class DecayedLFU(_ScoredHeap):
    """Access counts that halve every `half_life` accesses (aging, spec §7.3); ties go to recency.
    The count is stored with the epoch it was last updated in; count * 2^epoch is time-invariant."""

    name = "lfu"

    def __init__(self, capacity: int = 0, half_life: int = 10_000):
        super().__init__()
        self.half_life = max(1, int(half_life))
        self._state: dict[int, tuple[float, int]] = {}  # k -> (count at epoch, epoch)

    def _access(self, k, t):
        ep = t // self.half_life
        c, e0 = self._state.get(k, (0.0, ep))
        c = c * 0.5 ** (ep - e0) + 1.0
        self._state[k] = (c, ep)
        self._push(k, (math.log2(c) + ep, t))

    insert = hit = _access


# ------------------------------------------------------------------------------------ 2Q
class TwoQ(Policy):
    """Full 2Q (Johnson & Shasha): new keys enter the FIFO A1in; a key re-referenced after falling
    out of A1in (it is remembered in the ghost list A1out) goes to the protected LRU Am. One-off scans
    pass through A1in without disturbing Am."""

    name = "2q"

    def __init__(self, capacity: int, kin: float = 0.25, kout: float = 0.5):
        self._fractions = (kin, kout)
        self.a1in: OrderedDict[int, None] = OrderedDict()
        self.am: OrderedDict[int, None] = OrderedDict()
        self.a1out: OrderedDict[int, None] = OrderedDict()
        self.resize(capacity)

    def resize(self, capacity):
        kin, kout = self._fractions
        self.capacity = max(1, capacity)
        self.kin = max(1, int(round(kin * self.capacity)))
        self.kout = max(1, int(round(kout * self.capacity)))
        while len(self.a1out) > self.kout:
            self.a1out.popitem(last=False)

    def insert(self, k, t):
        if k in self.a1out:
            del self.a1out[k]
            self.am[k] = None
        else:
            self.a1in[k] = None

    def hit(self, k, t):
        if k in self.am:
            self.am.move_to_end(k)
        # a hit in A1in leaves it in place (correlated references do not promote)

    def remove(self, k):
        if k in self.a1in:
            del self.a1in[k]
            self.a1out[k] = None
            while len(self.a1out) > self.kout:
                self.a1out.popitem(last=False)
        else:
            self.am.pop(k, None)

    def victim(self, pinned):
        # A1in at/over its target gives up its oldest page, so a scan only ever cycles A1in.
        order = (self.a1in, self.am) if len(self.a1in) >= self.kin or not self.am else (self.am, self.a1in)
        for q in order:
            for k in q:
                if k not in pinned:
                    return k
        return None

    def __len__(self):
        return len(self.a1in) + len(self.am)

    def __contains__(self, k):
        return k in self.a1in or k in self.am


# ------------------------------------------------------------------------------- TinyLFU
class CountMinSketch:
    """4-row count-min sketch with periodic halving ("reset" in TinyLFU), so the frequency estimate
    tracks recent history (Einziger et al.)."""

    def __init__(self, width: int, depth: int = 4, sample: int | None = None, seed: int = 0x5EED):
        self.width = max(16, int(width))
        self.depth = depth
        self.table = np.zeros((depth, self.width), np.int32)
        rng = np.random.default_rng(seed)
        self._a = [int(x) | 1 for x in rng.integers(1, 2**31 - 1, depth)]
        self._b = [int(x) for x in rng.integers(0, 2**31 - 1, depth)]
        self.sample = sample or 10 * self.width
        self._n = 0
        self._flat = memoryview(self.table).cast("B").cast("i")       # single numbers: several times faster than through numpy
        self._where: dict = {}                                        # key -> its places in _flat

    def _cols(self, k):
        at = self._where.get(k)
        if at is None:
            at = self._where[k] = tuple(r * self.width + ((a * k + b) % 2_147_483_647) % self.width for r, (a, b) in enumerate(zip(self._a, self._b)))
        return at

    def add(self, k):
        flat = self._flat
        for i in self._cols(k):
            flat[i] += 1
        self._n += 1
        if self._n >= self.sample:
            self.table >>= 1                                          # in place: _flat sees it
            self._n //= 2

    def estimate(self, k) -> int:
        flat = self._flat
        return min(flat[i] for i in self._cols(k))


class TinyLFU(Policy):
    """LRU eviction + TinyLFU admission: a missed key is admitted only if its recent frequency
    estimate beats the victim's (spec §7.5). Rejected keys are still used for the current call
    (from staging); they just do not displace a more valuable resident expert."""

    name = "tinylfu"

    def __init__(self, capacity: int, width_factor: int = 16, sample_factor: int = 10):
        self.main = LRU()
        w = width_factor * max(1, capacity)
        self.sketch = CountMinSketch(w, sample=sample_factor * max(1, capacity))

    def observe(self, k, t):
        self.sketch.add(k)

    def admit(self, k, v):
        return v is None or self.sketch.estimate(k) > self.sketch.estimate(v)

    def insert(self, k, t):
        self.main.insert(k, t)

    def hit(self, k, t):
        self.main.hit(k, t)

    def remove(self, k):
        self.main.remove(k)

    def victim(self, pinned):
        return self.main.victim(pinned)

    def __len__(self):
        return len(self.main)

    def __contains__(self, k):
        return k in self.main


POLICIES = {"lru": LRU, "lrfu": LRFU, "lfu": DecayedLFU, "2q": TwoQ, "tinylfu": TinyLFU}


def make_policy(name: str, capacity: int, **kw) -> Policy:
    try:
        cls = POLICIES[name]
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}") from None
    return cls(capacity, **kw)
