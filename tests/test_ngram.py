"""Predictor unit tests (Sprint 2 item 7): counts, smoothing/backoff, request isolation."""

import numpy as np
import pytest

from engine.prefetch.ngram import NgramConfig, NgramPredictor, _Trigrams

pytestmark = pytest.mark.synthetic
E, L = 16, 3


def _seq(rows):
    return np.array(rows, dtype=np.int64)


def test_spatial_bigram_learns_deterministic_transition():
    # layer 0 picks {1,2}; layer 1 always picks {5,6} after it
    seq = _seq([[[1, 2], [5, 6], [9, 10]]] * 20)
    p = NgramPredictor(E, L, NgramConfig(tier="spatial", alpha=0.5)).fit([seq])
    top = NgramPredictor.top(p.score(1, (None, np.array([1, 2])), (None, None)), 2)
    assert set(top) == {5, 6}


def test_temporal_bigram_learns_alternation():
    a, b = [3, 4], [7, 8]
    seq = _seq([[a, a, a], [b, b, b]] * 15)
    p = NgramPredictor(E, L, NgramConfig(tier="temporal", alpha=0.5)).fit([seq])
    top = NgramPredictor.top(p.score(2, (None, None), (None, np.array(a))), 2)
    assert set(top) == set(b)


def test_unseen_context_backs_off_to_unigram():
    seq = _seq([[[1, 2], [5, 6], [9, 10]]] * 10)
    p = NgramPredictor(E, L, NgramConfig(tier="spatial", alpha=1.0)).fit([seq])
    s = p.score(1, (None, np.array([13, 14])), (None, None))   # never-seen previous experts
    assert np.allclose(s, p._prior[1])


def test_counts_never_cross_requests():
    """Two requests: the last token of r1 must not form a temporal pair with the first of r2."""
    r1 = _seq([[[1, 2]] * L] * 3)
    r2 = _seq([[[9, 10]] * L] * 3)
    p = NgramPredictor(E, L, NgramConfig(tier="temporal")).fit([r1, r2])
    for l in range(L):
        assert p.tm[l][1, 9] == 0 and p.tm[l][2, 10] == 0
        assert p.tm[l][1, 1] == 2 and p.tm[l][9, 9] == 2


def test_online_session_state_resets():
    seq = _seq([[[1, 2]] * L] * 5)
    p = NgramPredictor(E, L, NgramConfig(tier="combined", online="decay")).fit([seq])
    p.observe_token(np.array([[3, 4]] * L), np.array([[5, 6]] * L))
    assert p._s_tm.sum() > 0
    p.reset_session()
    assert p._s_tm.sum() == 0


def test_trigram_equals_brute_force_counts():
    rng = np.random.default_rng(0)
    E2, T = 32, 400
    # top-k routing never repeats an expert within one set
    c1, c2, tg = (np.array([rng.choice(E2, 3, replace=False) for _ in range(T)]) for _ in range(3))
    t = _Trigrams(E2)
    t.fit(c1, c2, tg)
    lower = rng.random(E2)
    lower /= lower.sum()
    checked = 0
    for min_count in (1, 2):
        for _ in range(40):
            a, b = rng.choice(E2, 3, replace=False), rng.choice(E2, 3, replace=False)
            rows = []
            for x in a:
                for y in b:
                    m = (c1 == x).any(1) & (c2 == y).any(1)      # tokens where the pair occurred
                    if m.sum() >= min_count:
                        row = np.bincount(tg[m].ravel(), minlength=E2)
                        rows.append((row + 2.0 * lower) / (m.sum() + 2.0))
            got = t.smoothed_mean(a, b, lower, 2.0, min_count)
            if rows:
                assert np.allclose(got, np.mean(rows, axis=0))
                checked += 1
            else:
                assert got is None
    assert checked > 20


def test_trigram_tables_are_compact():
    rng = np.random.default_rng(1)
    E2 = 256
    c1, c2, tg = (np.array([rng.choice(E2, 6, replace=False) for _ in range(500)]) for _ in range(3))
    t = _Trigrams(E2)
    t.fit(c1, c2, tg)
    assert t.nbytes <= 3 * len(t.cnt) + 8 * (E2 * E2 + 1)
