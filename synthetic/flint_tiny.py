"""Build `flint-tiny`: a seeded random-weight Flint checkpoint with the real checkpoint's
on-disk format (MLX safetensors shards + index, stacked routed experts, mixed 3/4/8-bit
quantization, BF16 router) so every T1 test exercises the same code paths as the real model.

    python -m synthetic.flint_tiny --out synthetic/out/flint-tiny
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

TINY_CONFIG = {
    "architectures": ["FlintForCausalLM"],
    "model_type": "flint",
    "attention_bias": False,
    "attention_sink": True,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 256,
    "intermediate_size": 512,
    "layer_types": ["full_attention", "sliding_attention", "sliding_attention",
                    "full_attention", "sliding_attention", "full_attention"],
    "max_position_embeddings": 4096,
    "mlp_only_layers": [0],
    "moe_intermediate_size": 128,
    "no_rope_layer_indices": [0, 3, 5],
    "norm_topk_prob": True,
    "num_attention_heads": 4,
    "num_experts": 16,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 6,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "rope_theta": 10000.0,
    "router_score_function": "sigmoid",
    "shared_expert_intermediate_size": 128,
    "sliding_window": 33,
    "softmax_type": "learnable",
    "tie_word_embeddings": False,
    "use_sliding_window": True,
    "vocab_size": 512,
    "eos_token_id": [1],
    "bos_token_id": 0,
}

EXPERT_BITS, DEFAULT_BITS, EMBED_BITS, GROUP = 3, 4, 8, 64


def _quant_for(path: str, module) -> dict | bool:
    if not hasattr(module, "to_quantized"):
        return False
    if path.endswith("mlp.gate"):
        return False  # router stays BF16, as in the real checkpoint
    if ".switch_mlp." in path:
        return {"group_size": GROUP, "bits": EXPERT_BITS}
    if path.endswith("embed_tokens"):
        return {"group_size": GROUP, "bits": EMBED_BITS}
    return hasattr(module, "to_quantized")


def build(out: Path, seed: int = 0, config: dict | None = None, n_shards: int = 2) -> Path:
    from mlx_vlm.models.flint.config import ModelConfig
    from mlx_vlm.models.flint.language import LanguageModel

    cfg = dict(TINY_CONFIG if config is None else config)
    mx.random.seed(seed)
    lm = LanguageModel(ModelConfig.from_dict(cfg))
    # Give the learned per-head attention sinks and norms non-trivial values.
    for layer in lm.model.layers:
        layer.self_attn.softmax_offset = mx.random.normal(layer.self_attn.softmax_offset.shape) * 0.5
    lm.set_dtype(mx.bfloat16)

    quant = {"group_size": GROUP, "bits": DEFAULT_BITS}

    def predicate(path, module):
        q = _quant_for(path, module)
        if isinstance(q, dict):
            quant[path] = q
        return q

    nn.quantize(lm, group_size=GROUP, bits=DEFAULT_BITS, class_predicate=predicate)
    weights = dict(tree_flatten(lm.parameters()))
    # The real checkpoint carries no expert_bias tensor (router_expert_bias=false).
    weights = {k: v for k, v in weights.items() if not k.endswith("mlp.expert_bias")}
    mx.eval(weights)

    out.mkdir(parents=True, exist_ok=True)
    names = sorted(weights)
    per = (len(names) + n_shards - 1) // n_shards
    weight_map = {}
    for i in range(n_shards):
        shard = f"model-{i+1:05d}-of-{n_shards:05d}.safetensors"
        part = {k: weights[k] for k in names[i * per : (i + 1) * per]}
        mx.save_safetensors(str(out / shard), part, metadata={"format": "mlx"})
        weight_map.update({k: shard for k in part})
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))
    cfg["quantization"] = quant
    cfg["quantization_config"] = quant
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic/out/flint-tiny")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(build(Path(a.out), a.seed))


if __name__ == "__main__":
    main()
