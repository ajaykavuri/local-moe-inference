"""E0-ref (layer streaming) must reproduce E0 exactly: validated on flint-tiny every commit."""

import numpy as np
import pytest

from engine.runtime.engine import generate
from engine.runtime.layerstream import LayerStreamer, stream_generate

pytestmark = pytest.mark.synthetic


def test_stream_generate_matches_resident(tiny_spec, tiny_engines):
    rng = np.random.default_rng(5)
    prompts = [rng.integers(2, 512, size=n).tolist() for n in (7, 70, 150)]
    refs = [generate(tiny_engines["resident"], p, 12, prefill_chunk=64) for p in prompts]
    st = LayerStreamer(tiny_spec)
    outs = stream_generate(st, prompts, 12, prefill_chunk=64)
    for r, o in zip(refs, outs):
        assert o["tokens"] == r.tokens
        assert np.array_equal(o["topk_logits"], r.topk_logits)
        for ph in ("prefill", "decode"):
            assert np.array_equal(o[f"{ph}_positions"], r.routes[ph][0])
            assert np.array_equal(o[f"{ph}_experts"], r.routes[ph][1])
            assert np.array_equal(o[f"{ph}_weights"], r.routes[ph][2])
    assert st.loads == tiny_spec.num_layers * 12  # one load per layer per forward step, shared by all prompts
