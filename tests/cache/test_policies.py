"""S2.1: replacement/admission policy unit tests (pure Python, no model)."""

import pytest

from engine.cache.policies import LRFU, LRU, POLICIES, DecayedLFU, TinyLFU, TwoQ, make_policy

pytestmark = pytest.mark.synthetic


class Sim:
    """Minimal fixed-capacity cache driving a policy the same way engine.cache.manager does."""

    def __init__(self, policy, cap):
        self.p, self.cap, self.t, self.hits, self.n = policy, cap, 0, 0, 0

    def get(self, k, pinned=frozenset()):
        self.t += 1
        self.n += 1
        self.p.observe(k, self.t)
        if k in self.p:
            self.hits += 1
            self.p.hit(k, self.t)
            return True
        if len(self.p) >= self.cap:
            v = self.p.victim(pinned)
            if v is None or not self.p.admit(k, v):
                return False
            self.p.remove(v)
        self.p.insert(k, self.t)
        return False


def test_lru_order():
    s = Sim(LRU(), 3)
    for k in (1, 2, 3, 1, 4):   # 2 is least recent when 4 arrives
        s.get(k)
    assert 2 not in s.p and {1, 3, 4} <= {k for k in (1, 3, 4) if k in s.p}


def test_lru_victim_skips_pinned():
    p = LRU()
    for k in range(5):
        p.insert(k, k)
    assert p.victim({0, 1}) == 2
    assert p.victim(set(range(5))) is None


def test_lrfu_lambda_extremes():
    # lambda -> 0 behaves like LRU; lambda -> 1 like LFU
    lru_like = LRFU(lam=1e-6)
    for t, k in enumerate((1, 1, 1, 2, 3)):
        (lru_like.hit if k in lru_like else lru_like.insert)(k, t)
    assert lru_like.victim(set()) == 1          # oldest access, despite 3 uses
    lfu_like = LRFU(lam=0.999999)
    for t, k in enumerate((1, 1, 1, 2, 3)):
        (lfu_like.hit if k in lfu_like else lfu_like.insert)(k, t)
    assert lfu_like.victim(set()) == 2          # fewest uses, oldest among ties


def test_lrfu_score_matches_formula():
    p, lam = LRFU(lam=0.9), 0.9
    times = [0, 3, 7]
    for t in times:
        (p.hit if 5 in p else p.insert)(5, t)
    expected = sum(lam ** (20 - ti) for ti in times)
    assert abs(p.score(5, 20) - expected) < 1e-12


def test_lrfu_heap_compaction_keeps_order():
    p = LRFU(lam=0.95)
    for t in range(5000):
        k = t % 7
        (p.hit if k in p else p.insert)(k, t)
    assert len(p._heap) <= 4 * len(p) + 64 + 1
    assert p.victim(set()) == 4993 % 7  # equal frequency: the least recently used key


def test_decayed_lfu_ages():
    p = DecayedLFU(half_life=10)
    for t in range(9):
        (p.hit if 1 in p else p.insert)(1, t)      # 9 old accesses
    for t in range(100, 103):
        (p.hit if 2 in p else p.insert)(2, t)      # 3 recent ones
    # after 10 halvings key 1's count is ~0.009: key 1 goes first
    assert p.victim(set()) == 1


def test_2q_ghost_hit_promotes_to_am():
    p = TwoQ(8)                          # kin 2, kout 4
    s = Sim(p, 8)
    for k in range(8):
        s.get(k)                         # all in A1in
    for k in range(100, 103):
        s.get(k)                         # evicts 0, 1, 2 from A1in into the ghost list A1out
    assert 0 not in p and 0 in p.a1out
    s.get(0)                             # re-reference after eviction: goes straight to Am
    assert 0 in p.am


def _scan_hot_hit_rate(policy, cap=32, hot=16, filler=24, scan=400, rounds=4):
    """A hot set (16 keys) is reused at a distance longer than 2Q's A1in but inside its ghost list
    (hot pass, 24 one-off filler keys, hot pass), then a one-off scan of 400 keys runs. Returns
    the hit rate of the hot set right after the last scan."""
    s = Sim(policy, cap)
    hot_keys = list(range(hot))
    nxt = 10_000

    def once(n):
        nonlocal nxt
        for _ in range(n):
            s.get(nxt)
            nxt += 1

    for _ in range(rounds):
        for k in hot_keys:
            s.get(k)
        once(filler)
        for k in hot_keys:
            s.get(k)
        once(scan)
    s.hits = s.n = 0
    for k in hot_keys:
        s.get(k)
    return s.hits / s.n


def test_scan_resistance_2q_and_tinylfu_keep_working_set_lru_loses_it():
    lru = _scan_hot_hit_rate(LRU())
    twoq = _scan_hot_hit_rate(TwoQ(32))
    # TinyLFU's frequency window (sketch halving period) must span the hot set's reuse distance
    # (~440 accesses here): 20x capacity. With the default 10x it still wins on a 200-key scan.
    tiny = _scan_hot_hit_rate(TinyLFU(32, sample_factor=20))
    tiny_default_short = _scan_hot_hit_rate(TinyLFU(32), scan=200)
    assert lru == 0.0 and _scan_hot_hit_rate(LRU(), scan=200) == 0.0
    assert twoq >= 0.9, twoq
    assert tiny >= 0.9 and tiny_default_short >= 0.9, (tiny, tiny_default_short)


def test_tinylfu_rejects_one_off_candidate():
    p = TinyLFU(4)
    s = Sim(p, 4)
    for _ in range(5):
        for k in (1, 2, 3, 4):
            s.get(k)
    s.get(999)                    # seen once: must not displace a hot key
    assert 999 not in p and all(k in p for k in (1, 2, 3, 4))


@pytest.mark.parametrize("name", sorted(POLICIES))
def test_every_policy_fills_and_evicts_consistently(name):
    p = make_policy(name, 16)
    s = Sim(p, 16)
    import random

    rng = random.Random(0)
    for _ in range(3000):
        s.get(rng.randrange(64))
        assert len(p) <= 16
    v = p.victim(set())
    assert v is not None and v in p


def test_unknown_policy():
    with pytest.raises(ValueError):
        make_policy("arc", 4)
