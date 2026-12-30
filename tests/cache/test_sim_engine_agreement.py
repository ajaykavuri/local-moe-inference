"""S2.3 groundwork: the trace simulator and the engine drive the same SlotCache with the same call
sequence, so their cache counters must agree EXACTLY (the report's 2-point tolerance is for
real-checkpoint noise sources, of which there should be none without prefetch)."""

import numpy as np
import pytest

from engine.cache.manager import CacheConfig
from engine.cache.sim import Dataset, Trace, replay
from engine.runtime.engine import build_engine, close_engine, generate
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS

pytestmark = pytest.mark.synthetic


@pytest.mark.parametrize("cfg", [
    CacheConfig(10, 16, policy="lru", phase_mode="shared"),
    CacheConfig(25, 16, policy="tinylfu", phase_mode="separate"),
    CacheConfig(25, 16, policy="2q", allocation="per_layer", phase_mode="separate"),
], ids=["lru-shared", "tinylfu-separate", "2q-perlayer"])
def test_simulator_matches_engine_exactly(tiny_spec, tiny_manifest, cfg):
    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=cfg, prefill_order="chunk")
    traces, order = {}, []
    for i, p in enumerate(PROMPTS[:12]):
        g = generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK)
        rid = f"r{i}"
        traces[rid] = Trace(rid, "x", "test", None, g.routes["prefill"][1].astype(np.int32), g.routes["decode"][1].astype(np.int32))
        order.append(rid)
    ds = Dataset(traces, order, tiny_spec.moe_layers, tiny_spec.num_experts, tiny_spec.top_k, CHUNK)
    sim = replay(ds, cfg, order)
    for ph, st in e.runtime.cache.stats.items():
        assert {k: v for k, v in st.__dict__.items()} == \
               {k: v for k, v in sim["stats"][ph].items() if k != "hit_rate"}, ph
    close_engine(e)
