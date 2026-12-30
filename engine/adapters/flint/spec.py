"""Flint model adapter: architecture facts derived from the checkpoint itself (spec §3.2, §3.4).

Nothing here is hardcoded from the model card. Layer roles come from which tensors each
layer actually has, and are cross-checked against config.json.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from engine.storage.safetensors_header import TensorInfo, checkpoint_tensors

ROUTED_PROJ = ("gate_proj", "up_proj", "down_proj")
ROUTED_KINDS = ("weight", "scales", "biases")
ROUTED_ROLES = tuple(f"{p}.{k}" for p in ROUTED_PROJ for k in ROUTED_KINDS)  # 9 extents per expert
_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")


@dataclass(frozen=True)
class RoutedTensor:
    """One stacked routed-expert tensor [num_experts, ...] for one MoE layer."""
    role: str                    # e.g. "gate_proj.weight"
    info: TensorInfo
    per_expert_shape: tuple[int, ...]
    expert_stride: int           # bytes between consecutive experts (== per-expert bytes; tensor is dense)

    def extent(self, expert: int) -> tuple[str, int, int]:
        """(shard, absolute offset, length) of this expert's slice."""
        return self.info.shard, self.info.start + expert * self.expert_stride, self.expert_stride


@dataclass
class FlintSpec:
    model_id: str
    revision: str
    path: Path
    config: dict
    num_layers: int
    layer_types: list[str]               # "full_attention" | "sliding_attention" per layer
    dense_layers: list[int]
    moe_layers: list[int]
    num_experts: int
    top_k: int
    score_function: str
    norm_topk_prob: bool
    shared_experts_per_layer: int
    sliding_window: int | None
    routed: dict[int, dict[str, RoutedTensor]] = field(repr=False)   # layer -> role -> tensor
    tensors: dict[str, TensorInfo] = field(repr=False)
    quant: dict = field(repr=False)

    # ---------------------------------------------------------------- derived facts
    @property
    def attention_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.layer_types:
            out[t] = out.get(t, 0) + 1
        return out

    def expert_nbytes(self, layer: int) -> int:
        return sum(t.expert_stride for t in self.routed[layer].values())

    def expert_extents(self, layer: int, expert: int) -> list[tuple[str, str, int, int]]:
        """[(role, shard, offset, length)] in ROUTED_ROLES order."""
        return [(r, *self.routed[layer][r].extent(expert)) for r in ROUTED_ROLES]

    @property
    def routed_bytes_total(self) -> int:
        return sum(self.expert_nbytes(l) * self.num_experts for l in self.moe_layers)

    @property
    def total_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors.values())

    def proj_quant(self, layer: int, proj: str) -> dict:
        key = f"model.layers.{layer}.mlp.switch_mlp.{proj}"
        q = self.quant.get(key)
        if not isinstance(q, dict):
            q = {"group_size": self.quant["group_size"], "bits": self.quant["bits"]}
        return {"group_size": q["group_size"], "bits": q["bits"], "mode": q.get("mode", "affine")}

    def summary(self) -> dict:
        sizes = {self.expert_nbytes(l) for l in self.moe_layers}
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "num_layers": self.num_layers,
            "dense_layers": self.dense_layers,
            "moe_layers": f"{len(self.moe_layers)} layers: {self.moe_layers[0]}..{self.moe_layers[-1]}",
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "router": f"{self.score_function}, norm_topk_prob={self.norm_topk_prob}",
            "shared_experts_per_moe_layer": self.shared_experts_per_layer,
            "attention": self.attention_counts,
            "sliding_window": self.sliding_window,
            "routed_expert_bits": sorted({self.proj_quant(l, p)["bits"] for l in self.moe_layers for p in ROUTED_PROJ}),
            "per_expert_bytes": sorted(sizes),
            "extents_per_expert": len(ROUTED_ROLES),
            "routed_bytes_total": self.routed_bytes_total,
            "checkpoint_bytes_total": self.total_bytes,
            "non_routed_bytes": self.total_bytes - self.routed_bytes_total,
        }


def resolve_checkpoint(model_id: str, revision: str) -> Path:
    """Snapshot dir in the local HF cache. Never downloads."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, revision=revision, local_files_only=True))


def load_spec(path: Path, model_id: str = "", revision: str = "") -> FlintSpec:
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    if cfg.get("model_type") != "flint":
        raise ValueError(f"not a Flint checkpoint: model_type={cfg.get('model_type')}")
    tensors = checkpoint_tensors(path)
    n_layers = cfg["num_hidden_layers"]
    E = cfg["num_experts"]

    by_layer: dict[int, list[str]] = {}
    for name in tensors:
        m = _LAYER_RE.match(name)
        if m:
            by_layer.setdefault(int(m.group(1)), []).append(name)
    if sorted(by_layer) != list(range(n_layers)):
        raise ValueError(f"checkpoint has layers {sorted(by_layer)[:5]}..., config says {n_layers}")

    dense, moe, shared = [], [], set()
    routed: dict[int, dict[str, RoutedTensor]] = {}
    for l in range(n_layers):
        names = set(by_layer[l])
        p = f"model.layers.{l}.mlp."
        has_switch = any(n.startswith(p + "switch_mlp.") for n in names)
        has_dense = f"{p}gate_proj.weight" in names
        if has_switch == has_dense:
            raise ValueError(f"layer {l}: cannot classify (switch={has_switch}, dense={has_dense})")
        if has_dense:
            dense.append(l)
            continue
        moe.append(l)
        if f"{p}gate.weight" not in names:
            raise ValueError(f"layer {l}: MoE layer without router mlp.gate.weight")
        if tensors[f"{p}gate.weight"].shape[0] != E:
            raise ValueError(f"layer {l}: router width != num_experts")
        shared.add(sum(1 for n in names if n.startswith(p + "shared_expert") and n.endswith("gate_proj.weight")))
        routed[l] = {}
        for role in ROUTED_ROLES:
            ti = tensors.get(f"{p}switch_mlp.{role}")
            if ti is None:
                raise ValueError(f"layer {l}: missing routed tensor {role}")
            if ti.shape[0] != E or ti.nbytes % E:
                raise ValueError(f"layer {l} {role}: shape {ti.shape} not stacked over {E} experts")
            routed[l][role] = RoutedTensor(role, ti, ti.shape[1:], ti.nbytes // E)

    if sorted(dense) != sorted(cfg.get("mlp_only_layers", [])):
        raise ValueError(f"dense layers from tensors {dense} != config mlp_only_layers {cfg.get('mlp_only_layers')}")
    if len(shared) != 1:
        raise ValueError(f"inconsistent shared-expert count across MoE layers: {shared}")

    return FlintSpec(
        model_id=model_id or cfg.get("_name_or_path", ""),
        revision=revision,
        path=path,
        config=cfg,
        num_layers=n_layers,
        layer_types=list(cfg["layer_types"]),
        dense_layers=dense,
        moe_layers=moe,
        num_experts=E,
        top_k=cfg["num_experts_per_tok"],
        score_function=cfg.get("router_score_function", cfg.get("scoring_func", "")),
        norm_topk_prob=bool(cfg.get("norm_topk_prob")),
        shared_experts_per_layer=shared.pop(),
        sliding_window=cfg.get("sliding_window") if cfg.get("use_sliding_window", True) else None,
        routed=routed,
        tensors=tensors,
        quant=cfg.get("quantization", {}),
    )


def load_model_config(config_path: str | Path) -> dict:
    return yaml.safe_load(Path(config_path).read_text())


def spec_from_config(config_path: str | Path) -> FlintSpec:
    """configs/*.yaml -> FlintSpec. `model.path` overrides HF cache resolution (synthetic models)."""
    cfg = load_model_config(config_path)["model"]
    path = Path(cfg["path"]) if cfg.get("path") else resolve_checkpoint(cfg["id"], cfg["revision"])
    if not path.is_absolute():
        from engine.common.sysinfo import REPO_ROOT
        path = REPO_ROOT / path
    return load_spec(path, cfg["id"], cfg.get("revision", ""))
