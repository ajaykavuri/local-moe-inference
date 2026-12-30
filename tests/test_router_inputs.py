"""Capturing router inputs (S3.3 data) changes nothing and records exactly what the routers saw."""

import mlx.core as mx
import numpy as np
import pytest

from engine.cache.manager import CacheConfig
from engine.runtime.engine import build_engine, close_engine, generate
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same
from engine.traces.router_inputs import RouterInputs, bf16_to_f32

pytestmark = pytest.mark.synthetic


def test_router_inputs_reproduce_the_routes(tiny_spec, tiny_manifest):
    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(30, 16, phase_mode="separate"), prefill_order="layer")
    ref = generate(e, PROMPTS[5], NEW_TOKENS, prefill_chunk=CHUNK)
    gates = [e.lm.model.layers[l].mlp.gate for l in tiny_spec.moe_layers]
    with RouterInputs(e, 4) as tap:
        g = generate(e, PROMPTS[5], NEW_TOKENS, prefill_chunk=CHUNK)
        pre, dec = tap.take()
        assert not any(tap.decode.values()) and not tap.prefill
    assert_same(g, ref)
    assert dec.shape[:2] == (NEW_TOKENS - 1, len(tiny_spec.moe_layers))
    for x, routes in ((pre, g.routes["prefill"][1][-len(pre):]), (dec, g.routes["decode"][1])):
        for i, l in enumerate(tiny_spec.moe_layers):
            block = e.lm.model.layers[l].mlp
            idx, _ = block.route(mx.array(x[:, i])[None].view(mx.bfloat16))
            assert np.array_equal(np.sort(np.array(idx)[0], -1), routes[:, i])
    assert [e.lm.model.layers[l].mlp.gate for l in tiny_spec.moe_layers] == gates
    v = mx.array([1.5, -0.25, 3e-5], mx.bfloat16)
    assert np.array_equal(bf16_to_f32(np.array(v.view(mx.uint16))), np.array(v.astype(mx.float32)))
    close_engine(e)
