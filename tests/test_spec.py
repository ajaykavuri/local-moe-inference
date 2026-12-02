"""S1.1: architecture facts derived from the checkpoint files."""

import pytest


@pytest.mark.synthetic
def test_tiny_spec(tiny_spec):
    s = tiny_spec
    assert s.num_layers == 6 and s.dense_layers == [0] and s.moe_layers == [1, 2, 3, 4, 5]
    assert s.num_experts == 16 and s.top_k == 2 and s.shared_experts_per_layer == 1
    assert len({s.expert_nbytes(l) for l in s.moe_layers}) == 1


@pytest.mark.layer_slice
def test_real_flint_spec(real_spec):
    s = real_spec
    assert s.num_layers == 49
    assert len(s.dense_layers) == 2 and s.dense_layers == [0, 1]
    assert len(s.moe_layers) == 47
    assert s.num_experts == 256
    assert s.top_k == 6
    assert s.shared_experts_per_layer == 1
    assert s.attention_counts == {"full_attention": 14, "sliding_attention": 35}
    assert s.score_function == "sigmoid" and s.norm_topk_prob
    # per-expert byte sizes are known for every (layer, expert): one stride per role per layer
    for l in s.moe_layers:
        assert s.expert_nbytes(l) > 0
        assert len(s.expert_extents(l, 0)) == 9 and len(s.expert_extents(l, 255)) == 9
    assert {s.proj_quant(l, p)["bits"] for l in s.moe_layers for p in ("gate_proj", "up_proj", "down_proj")} == {3}
