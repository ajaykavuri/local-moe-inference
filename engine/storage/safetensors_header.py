"""Minimal safetensors header reader: tensor name -> (dtype, shape, absolute byte range)."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "U16": 2, "I16": 2,
               "F16": 2, "BF16": 2, "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shard: str          # file name relative to the checkpoint dir
    dtype: str          # safetensors dtype string, e.g. "U32", "BF16"
    shape: tuple[int, ...]
    start: int          # absolute byte offset of the tensor data in the shard file
    nbytes: int

    @property
    def end(self) -> int:
        return self.start + self.nbytes


def read_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return n, json.loads(f.read(n))


def shard_tensors(path: Path) -> dict[str, TensorInfo]:
    n, hdr = read_header(path)
    base = 8 + n
    out = {}
    for name, t in hdr.items():
        if name == "__metadata__":
            continue
        s, e = t["data_offsets"]
        shape = tuple(t["shape"])
        nbytes = e - s
        expect = DTYPE_BYTES[t["dtype"]]
        for d in shape:
            expect *= d
        if expect != nbytes:
            raise ValueError(f"{path.name}:{name} header size {nbytes} != dtype*shape {expect}")
        out[name] = TensorInfo(name, path.name, t["dtype"], shape, base + s, nbytes)
    return out


def checkpoint_tensors(ckpt: Path) -> dict[str, TensorInfo]:
    """All tensors across all shards of an MLX/HF safetensors checkpoint directory."""
    idx = ckpt / "model.safetensors.index.json"
    shards = sorted(set(json.loads(idx.read_text())["weight_map"].values())) if idx.exists() else ["model.safetensors"]
    out: dict[str, TensorInfo] = {}
    for s in shards:
        for name, ti in shard_tensors(ckpt / s).items():
            if name in out:
                raise ValueError(f"tensor {name} appears in two shards")
            out[name] = ti
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
        if set(wm) != set(out):
            raise ValueError("index weight_map and shard headers disagree")
        bad = [k for k, v in wm.items() if out[k].shard != v]
        if bad:
            raise ValueError(f"index points {bad[:3]} at the wrong shard")
    return out
