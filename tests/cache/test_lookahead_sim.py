"""The simulator behind S4.1: Belady is optimal, and drafts that are right approach it."""

import functools
import itertools

import numpy as np
import pytest

from cache.lookahead import belady, least_stale, library, run

pytestmark = pytest.mark.synthetic


def _seq(T=60, L=3, k=2, n=12, seed=0):
    """Skewed random accesses; experts of one layer are distinct within a token."""
    g = np.random.default_rng(seed)
    p = 1 / np.arange(1, n + 1)
    return np.stack([[g.choice(n, k, replace=False, p=p / p.sum()) + 256 * l for l in range(L)] for _ in range(T)])


def _hints(seq, K):
    return [[seq[u].reshape(-1) for u in range(t, min(t + K, len(seq)))] for t in range(len(seq))]


def test_belady_equals_exhaustive_search():
    """The accesses of a row happen together; afterwards any `cap` of the cached and the fetched experts may stay."""
    g = np.random.default_rng(1)
    for _ in range(20):
        s = np.stack([[g.choice(6, 2, replace=False)] for _ in range(9)])
        rows = [frozenset(r[0].tolist()) for r in s]

        @functools.lru_cache(None)
        def best(i, cached):
            if i == len(rows):
                return 0
            have = cached | rows[i]
            keep = itertools.combinations(sorted(have), min(3, len(have)))
            return len(cached & rows[i]) + max(best(i + 1, frozenset(c)) for c in keep)

        assert belady(s, 3) == pytest.approx(best(0, frozenset()) / s.size)


def test_no_policy_beats_belady_and_full_knowledge_reaches_it():
    for seed in range(3):
        s = _seq(seed=seed)
        top = belady(s, 9)
        for x in (library(s, 9, "lru", {}), least_stale(s, 9), least_stale(s, 9, "passed"), run(s, 9, lam=0.95), run(s, 9, lam=0.95, hints=_hints(s, 2))):
            assert x <= top + 1e-12
        full = run(s, 9, lam=0.95, hints=_hints(s, len(s)))
        assert run(s, 9, lam=0.95) < full <= top + 1e-12 and full > top - 0.02


def test_without_trust_hints_change_nothing():
    s = _seq()
    assert run(s, 9, lam=0.95, hints=_hints(s, 4), trust=1e-9) == pytest.approx(run(s, 9, lam=0.95), abs=0.03)
