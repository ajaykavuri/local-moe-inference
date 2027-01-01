"""Packed expert store (spec §6.1, Sprint 2 item 12 / S2.8).

One file per MoE layer; expert e of that layer is the contiguous byte range
[e * expert_nbytes, (e+1) * expert_nbytes), its 9 components back to back in manifest role order
(the same order Sprint 1's xxh3 expert checksums hash, so those checksums verify the packed bytes
unchanged). Flint's 1,376,256-byte experts are exactly 84 x 16 KiB pages: every expert starts
page-aligned without padding. One expert = one preadv with 9 iovecs that scatter straight into
the engine's slot-pool rows.

    python -m engine.storage.packer.pack --out ~/.cache/moe_inference/packed/flint-b1c3058      # build
    python -m engine.storage.packer.pack --out ... --dry-run                                     # size/space only

The source checkpoint is only read. The packed manifest records the source revision, the source
shards' SHA-256 and the expert checksums; `PackedStore` refuses to start if the packed files or the
source checkpoint changed.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from engine.storage.io.store import F_NOCACHE, NP_DTYPE, ReadStats, StoreIntegrityError, _Tensor, aligned_empty
from engine.storage.manifest.build import expert_checksum, hf_blob_sha256

FORMAT = "packed-experts/v1"
MARGIN_BYTES = 10 * 10**9   # S2.8: refuse unless copy size + 10 GB stays free


def _layout(source_manifest: dict) -> tuple[list[dict], int]:
    """Role layout inside one packed expert, from the source manifest (identical for every layer)."""
    lay0 = None
    for l, v in source_manifest["layers"].items():
        roles = [{"role": t["role"], "nbytes": t["stride"], "shape": t["per_expert_shape"], "dtype": t["dtype"]}
                 for t in v["tensors"]]
        if lay0 is None:
            lay0 = roles
        elif roles != lay0:
            raise ValueError(f"layer {l}: expert layout differs; the packed format assumes uniform experts")
    order = {r: i for i, r in enumerate(source_manifest["roles"])}
    lay0 = sorted(lay0, key=lambda r: order[r["role"]])
    off = 0
    for r in lay0:
        r["offset"] = off
        off += r["nbytes"]
    return lay0, off


def required_bytes(source_manifest: dict) -> int:
    _, nb = _layout(source_manifest)
    return nb * source_manifest["num_experts"] * len(source_manifest["layers"])


def check_space(out_dir: Path, need: int) -> tuple[bool, int]:
    probe = out_dir
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    return free - need >= MARGIN_BYTES, free


def build_packed(source_manifest: dict, ckpt_path: Path, out_dir: Path, *, progress=print) -> dict:
    """Read each layer's stacked expert tensors once (sequentially) and write them interleaved."""
    out_dir = Path(out_dir)
    roles, expert_nbytes = _layout(source_manifest)
    E = source_manifest["num_experts"]
    need = required_bytes(source_manifest)
    ok, free = check_space(out_dir, need)
    if not ok:
        raise RuntimeError(f"not enough disk space: packing needs {need/1e9:.1f} GB and {MARGIN_BYTES/1e9:.0f} GB must "
                           f"stay free; {free/1e9:.1f} GB free")
    out_dir.mkdir(parents=True, exist_ok=True)
    fds = {}
    for s in source_manifest["shards"]:
        fd = os.open(Path(ckpt_path) / s, os.O_RDONLY)
        fcntl.fcntl(fd, F_NOCACHE, 1)
        fds[s] = fd
    layers = {}
    t0 = time.perf_counter()
    try:
        for li, (l, v) in enumerate(sorted(source_manifest["layers"].items(), key=lambda kv: int(kv[0]))):
            buf = np.empty((E, expert_nbytes), np.uint8)
            by_role = {t["role"]: t for t in v["tensors"]}
            for r in roles:
                t = by_role[r["role"]]
                src = np.empty((E, t["stride"]), np.uint8)
                got = os.preadv(fds[t["shard"]], [memoryview(src).cast("B")], t["base"])
                if got != src.nbytes:
                    raise IOError(f"short read layer {l} {r['role']}")
                buf[:, r["offset"] : r["offset"] + r["nbytes"]] = src
            name = f"layer-{int(l):03d}.bin"
            tmp = out_dir / (name + ".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                fcntl.fcntl(fd, F_NOCACHE, 1)
                mv = memoryview(buf).cast("B")
                done = 0
                while done < len(mv):
                    done += os.write(fd, mv[done:])
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp, out_dir / name)
            st = (out_dir / name).stat()
            layers[l] = {"file": name, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                         "sha256": hashlib.sha256(buf).hexdigest()}
            if progress:
                progress(f"layer {l}: {st.st_size/1e6:.0f} MB  ({li + 1}/{len(source_manifest['layers'])}, "
                         f"{time.perf_counter() - t0:.0f} s)")
    finally:
        for fd in fds.values():
            os.close(fd)
    man = {
        "format": FORMAT, "model_id": source_manifest["model_id"], "revision": source_manifest["revision"],
        "num_experts": E, "expert_nbytes": expert_nbytes, "roles": roles, "layers": layers,
        "source": {"shards": {s: {"size": i["size"], "sha256": i["sha256"]} for s, i in source_manifest["shards"].items()}},
        "expert_checksums": source_manifest["expert_checksums"],
        "created_unix": int(time.time()),
    }
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


class PackedStore:
    """Same read interface as engine.storage.io.store.ExpertStore, one preadv per expert."""

    FORMAT = FORMAT

    def __init__(self, packed_dir: str | Path, *, ckpt_path: str | Path | None = None, nocache: bool = True,
                 verify: str = "auto"):
        """verify: "auto" = packed files' size + mtime, and the source shards' size + HF-blob SHA;
        "full" = also recompute every packed file's SHA-256; "size" = sizes only."""
        self.path = Path(packed_dir)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        if self.manifest.get("format") != self.FORMAT:
            raise StoreIntegrityError(f"{self.path}: not a {self.FORMAT} store")
        self.num_experts = self.manifest["num_experts"]
        self.nbytes = self.manifest["expert_nbytes"]
        self.roles = tuple(r["role"] for r in self.manifest["roles"])
        self._verify(verify, ckpt_path)
        self._fds = {}
        for l, info in self.manifest["layers"].items():
            fd = os.open(self.path / info["file"], os.O_RDONLY)
            if nocache:
                fcntl.fcntl(fd, F_NOCACHE, 1)
            self._fds[int(l)] = fd
        tensors = [_Tensor(r["role"], "", r["offset"], r["nbytes"], tuple(r["shape"]), np.dtype(NP_DTYPE[r["dtype"]]))
                   for r in self.manifest["roles"]]
        self.layers = {int(l): tensors for l in self.manifest["layers"]}
        self.expert_nbytes = {int(l): self.nbytes for l in self.manifest["layers"]}
        self.stats = ReadStats()
        self._stats_lock = threading.Lock()

    def _verify(self, mode: str, ckpt_path) -> None:
        for l, info in self.manifest["layers"].items():
            p = self.path / info["file"]
            if not p.exists():
                raise StoreIntegrityError(f"packed file {p} missing")
            st = p.stat()
            if st.st_size != info["size"]:
                raise StoreIntegrityError(f"{p.name}: size {st.st_size} != manifest {info['size']}")
            if mode == "size":
                continue
            if mode == "full":
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 24), b""):
                        h.update(chunk)
                if h.hexdigest() != info["sha256"]:
                    raise StoreIntegrityError(f"{p.name}: sha256 differs from the packed manifest")
            elif st.st_mtime_ns != info["mtime_ns"]:
                raise StoreIntegrityError(f"{p.name}: modified after packing (mtime changed); re-pack or use verify='full'")
        if ckpt_path is not None:
            for s, info in self.manifest["source"]["shards"].items():
                p = Path(ckpt_path) / s
                if not p.exists() or p.stat().st_size != info["size"]:
                    raise StoreIntegrityError(f"source shard {s} missing or resized: packed store is stale")
                if mode != "size":
                    sha = hf_blob_sha256(p)
                    if sha is not None and sha != info["sha256"]:
                        raise StoreIntegrityError(f"source shard {s} changed (sha256): packed store is stale")

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def alloc(self, layer: int, n: int) -> dict[str, np.ndarray]:
        return {t.role: aligned_empty((n, *t.shape), t.dtype) for t in self.layers[layer]}

    def read_into(self, layer: int, expert: int, bufs: dict[str, np.ndarray], row: int) -> ReadStats:
        st = ReadStats(experts=1, extents=1)
        iov = [memoryview(bufs[t.role][row]).cast("B") for t in self.layers[layer]]
        t0 = time.perf_counter_ns()
        got = os.preadv(self._fds[layer], iov, expert * self.nbytes)
        st.syscall_ns = time.perf_counter_ns() - t0
        if got != self.nbytes:
            raise IOError(f"short packed read layer {layer} expert {expert}: {got}/{self.nbytes}")
        st.bytes = got
        with self._stats_lock:
            self.stats.add(st)
        return st

    def read_experts(self, layer: int, experts):
        experts = list(experts)
        bufs = self.alloc(layer, len(experts))
        total = ReadStats()
        for i, e in enumerate(experts):
            total.add(self.read_into(layer, int(e), bufs, i))
        return bufs, total

    def read_expert(self, layer: int, expert: int) -> dict[str, np.ndarray]:
        bufs, _ = self.read_experts(layer, [expert])
        return {k: v[0] for k, v in bufs.items()}

    def checksum(self, layer: int, expert: int) -> str:
        b = self.read_expert(layer, expert)
        return expert_checksum(memoryview(b[r]).cast("B") for r in self.roles)

    def verify_expert(self, layer: int, expert: int) -> bool:
        return self.checksum(layer, expert) == self.manifest["expert_checksums"][str(layer)][expert]


def default_out(config_path) -> Path:
    from engine.adapters.flint.spec import load_model_config

    rev = load_model_config(config_path)["model"]["revision"][:7]
    return Path.home() / ".cache/moe_inference/packed" / f"flint-{rev}"


def main() -> None:
    from engine.adapters.flint.spec import spec_from_config
    from engine.storage.manifest.build import manifest_path_from_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    spec = spec_from_config(a.config)
    src = json.loads(manifest_path_from_config(a.config).read_text())
    out = Path(a.out) if a.out else default_out(a.config)
    need = required_bytes(src)
    ok, free = check_space(out, need)
    print(f"packed copy: {need/1e9:.2f} GB -> {out}; free {free/1e9:.1f} GB; after copy {(free - need)/1e9:.1f} GB "
          f"(needs >= {MARGIN_BYTES/1e9:.0f} GB) -> {'OK' if ok else 'REFUSED'}")
    if a.dry_run or not ok:
        raise SystemExit(0 if ok else 1)
    build_packed(src, spec.path, out)
    print(f"wrote {out}/manifest.json")


if __name__ == "__main__":
    main()
