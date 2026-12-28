import numpy as np
import pytest

from cache.sim import Dataset, Trace
from prefetch.savings import A, B, GAP, simulate

pytestmark = pytest.mark.synthetic


def test_perfect_and_useless_predictions_by_hand():
    """No cache, 3 layers, 2 new experts per layer: a perfect prefetch hides GAP per layer, a wrong one delays the demand reads."""
    dec = np.array([[[0, 1], [2, 3], [4, 5]]])
    ds = Dataset({"r": Trace("r", "c", "test", None, dec[:0], dec)}, ["r"], [1, 2, 3], 16, 2, 8)
    kw = dict(slots=0, policy_kw={}, latency_ms=0.0)
    ones = np.ones((1, 3, 2))
    none = simulate(ds, ["r"], dec, ones, m=0, cutoff=0, order="after", **kw)
    assert none["saving_ms_per_token"] == pytest.approx(0) and none["wait_ms_per_token"] == pytest.approx(3 * (A + 2 * B))
    after = simulate(ds, ["r"], dec, ones, m=2, cutoff=0, order="after", **kw)
    assert after["saving_ms_per_token"] == pytest.approx(2 * GAP), "both later layers start their two reads one GAP earlier"
    early = simulate(ds, ["r"], dec, ones, m=2, cutoff=0, order="early", **kw)
    # layer 2's reads follow layer 1's without idle latency: saves GAP + A, still waits w = 2B - GAP. Layer 3's are submitted when layer 2 has
    # routed, w before layer 2 is done: they get GAP + w.
    assert early["saving_ms_per_token"] == pytest.approx((GAP + A) + (GAP + 2 * B - GAP))
    wrong = simulate(ds, ["r"], dec + 8, ones, m=2, cutoff=0, order="after", **kw)
    assert wrong["saving_ms_per_token"] == pytest.approx(-2 * max(0, 2 * B - GAP))
