"""Expert manifest over the ORIGINAL safetensors shards (no copy) — SPRINTS.md S1 item 4.

Per MoE layer and routed role we record the stacked tensor's absolute base offset and the
per-expert stride, so expert e's extent for a role is [base + e*stride, base + (e+1)*stride).
We also record a per-expert checksum and each shard's size + SHA-256 so the store can refuse
a changed checkpoint.

    python -m engine.storage.manifest.build --config configs/flint.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import xxhash

from engine.adapters.flint.spec import ROUTED_ROLES, FlintSpec, load_model_config, spec_from_config
from engine.common.sysinfo import REPO_ROOT

MANIFEST_VERSION = 1
_SHA_HEX = set("0123456789abcdef")


def hf_blob_sha256(path: Path) -> str | None:
    """HF-cache LFS blobs are named by their SHA-256 (verified by huggingface_hub on download)."""
    if not path.is_symlink():
        return None
    name = Path(os.path.realpath(path)).name
    return name if len(name) == 64 and set(name) <= _SHA_HEX else None


def file_sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def expert_checksum(chunks) -> str:
    h = xxhash.xxh3_64()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def build_manifest(spec: FlintSpec, compute_shard_sha: bool | None = None) -> dict:
    shards = sorted({t.shard for t in spec.tensors.values()})
    shard_info = {}
    for s in shards:
        p = spec.path / s
        sha = hf_blob_sha256(p)
        source = "hf-blob-name"
        if sha is None or compute_shard_sha:
            sha, source = file_sha256(p), "computed"
        shard_info[s] = {"size": p.stat().st_size, "sha256": sha, "sha256_source": source}

    layers = {}
    for l in spec.moe_layers:
        layers[str(l)] = {
            "expert_nbytes": spec.expert_nbytes(l),
            "tensors": [
                {
                    "role": r,
                    "name": spec.routed[l][r].info.name,
                    "shard": spec.routed[l][r].info.shard,
                    "base": spec.routed[l][r].info.start,
                    "stride": spec.routed[l][r].expert_stride,
                    "per_expert_shape": list(spec.routed[l][r].per_expert_shape),
                    "dtype": spec.routed[l][r].info.dtype,
                }
                for r in ROUTED_ROLES
            ],
        }

    # Per-expert checksums: stream each stacked tensor once (sequential reads), hashing
    # each expert's slices in ROUTED_ROLES order.
    checksums: dict[str, list[str]] = {}
    fds = {s: os.open(spec.path / s, os.O_RDONLY) for s in shards}
    try:
        for l in spec.moe_layers:
            per_role = []
            for r in ROUTED_ROLES:
                t = spec.routed[l][r]
                data = os.pread(fds[t.info.shard], t.info.nbytes, t.info.start)
                if len(data) != t.info.nbytes:
                    raise IOError(f"short read on {t.info.name}")
                per_role.append((memoryview(data), t.expert_stride))
            checksums[str(l)] = [
                expert_checksum(mv[e * st : (e + 1) * st] for mv, st in per_role) for e in range(spec.num_experts)
            ]
            del per_role
    finally:
        for fd in fds.values():
            os.close(fd)

    return {
        "manifest_version": MANIFEST_VERSION,
        "model_id": spec.model_id,
        "revision": spec.revision,
        "num_experts": spec.num_experts,
        "top_k": spec.top_k,
        "moe_layers": spec.moe_layers,
        "roles": list(ROUTED_ROLES),
        "checksum": "xxh3_64 over the expert's 9 extents in `roles` order",
        "shards": shard_info,
        "layers": layers,
        "expert_checksums": checksums,
        "created_unix": int(time.time()),
    }


def manifest_path_from_config(config_path: str | Path) -> Path:
    p = Path(load_model_config(config_path)["manifest"])
    return p if p.is_absolute() else REPO_ROOT / p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--compute-shard-sha", action="store_true", help="hash shards even if the HF blob name gives the SHA")
    args = ap.parse_args()
    spec = spec_from_config(args.config)
    t0 = time.time()
    m = build_manifest(spec, compute_shard_sha=args.compute_shard_sha or None)
    out = manifest_path_from_config(args.config)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1))
    print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
