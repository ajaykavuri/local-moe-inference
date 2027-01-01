"""In-place expert store: pread()s each expert's 9 extents straight out of the HF-cache
safetensors shards (opened read-only; this module never writes to the checkpoint).

Framework-agnostic: returns numpy arrays. BF16 tensors come back as uint16 (numpy has no
bfloat16); the MLX runtime reinterprets them with `.view(mx.bfloat16)`.
"""

from __future__ import annotations

import fcntl
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from engine.storage.manifest.build import expert_checksum, file_sha256, hf_blob_sha256

F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
NP_DTYPE = {"U32": np.uint32, "U16": np.uint16, "BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U8": np.uint8}


def aligned_empty(shape, dtype) -> np.ndarray:
    """Page-aligned (mmap-backed) array. Measured on this Mac: an F_NOCACHE preadv into misaligned
    destination buffers costs ~1.4 ms per 1.3 MB expert vs ~0.42 ms page-aligned (the kernel cannot DMA
    straight into the user buffer). The engine's MLX slot pool rows are already 16 KiB-aligned."""
    import mmap

    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    buf = mmap.mmap(-1, max(n, 1))
    return np.frombuffer(buf, dtype=dtype, count=int(np.prod(shape))).reshape(shape)


class StoreIntegrityError(RuntimeError):
    pass


@dataclass
class ReadStats:
    experts: int = 0
    extents: int = 0
    bytes: int = 0
    syscall_ns: int = 0
    reads: list = field(default_factory=list)  # optional per-read log: (layer, expert, nbytes, ns)

    def add(self, other: "ReadStats") -> None:
        self.experts += other.experts
        self.extents += other.extents
        self.bytes += other.bytes
        self.syscall_ns += other.syscall_ns


@dataclass(frozen=True)
class _Tensor:
    role: str
    shard: str
    base: int
    stride: int
    shape: tuple[int, ...]
    dtype: np.dtype


class ExpertStore:
    def __init__(self, manifest: dict | str | Path, ckpt_path: str | Path, *, nocache: bool = True,
                 verify: str = "auto", log_reads: bool = False):
        """verify: "auto" = size check + SHA from HF blob name (computed if not an HF blob),
        "full" = always recompute shard SHA-256, "size" = size only."""
        if not isinstance(manifest, dict):
            manifest = json.loads(Path(manifest).read_text())
        self.manifest = manifest
        self.path = Path(ckpt_path)
        self.nocache = nocache
        self.log_reads = log_reads
        self.num_experts = manifest["num_experts"]
        self.roles = tuple(manifest["roles"])
        self._verify_shards(verify)
        self._fds = {}
        for s in manifest["shards"]:
            fd = os.open(self.path / s, os.O_RDONLY)
            if nocache:
                fcntl.fcntl(fd, F_NOCACHE, 1)
            self._fds[s] = fd
        self.layers: dict[int, list[_Tensor]] = {
            int(l): [_Tensor(t["role"], t["shard"], t["base"], t["stride"], tuple(t["per_expert_shape"]),
                             np.dtype(NP_DTYPE[t["dtype"]])) for t in v["tensors"]]
            for l, v in manifest["layers"].items()
        }
        self.expert_nbytes = {int(l): v["expert_nbytes"] for l, v in manifest["layers"].items()}
        self.stats = ReadStats()
        self._stats_lock = threading.Lock()  # read_into runs on IOPool worker threads

    # ------------------------------------------------------------------ integrity
    def _verify_shards(self, mode: str) -> None:
        for s, info in self.manifest["shards"].items():
            p = self.path / s
            if not p.exists():
                raise StoreIntegrityError(f"shard {s} missing under {self.path}")
            size = p.stat().st_size
            if size != info["size"]:
                raise StoreIntegrityError(f"shard {s}: size {size} != manifest {info['size']}")
            if mode == "size":
                continue
            sha = None if mode == "full" else hf_blob_sha256(p)
            if sha is None:
                sha = file_sha256(p)
            if sha != info["sha256"]:
                raise StoreIntegrityError(f"shard {s}: sha256 {sha[:12]}… != manifest {info['sha256'][:12]}…")

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ reads
    def extents(self, layer: int, expert: int) -> list[tuple[str, str, int, int]]:
        return [(t.role, t.shard, t.base + expert * t.stride, t.stride) for t in self.layers[layer]]

    def alloc(self, layer: int, n: int) -> dict[str, np.ndarray]:
        """Destination buffers for n experts of `layer`: role -> page-aligned array [n, *per_expert_shape]."""
        return {t.role: aligned_empty((n, *t.shape), t.dtype) for t in self.layers[layer]}

    def read_into(self, layer: int, expert: int, bufs: dict[str, np.ndarray], row: int) -> ReadStats:
        st = ReadStats(experts=1)
        t0 = time.perf_counter_ns()
        for t in self.layers[layer]:
            dst = memoryview(bufs[t.role][row]).cast("B")
            off = t.base + expert * t.stride
            got = os.preadv(self._fds[t.shard], [dst], off)
            if got != t.stride:
                raise IOError(f"short read layer {layer} expert {expert} {t.role}: {got}/{t.stride}")
            st.extents += 1
            st.bytes += got
        st.syscall_ns = time.perf_counter_ns() - t0
        if self.log_reads:
            st.reads.append((layer, expert, st.bytes, st.syscall_ns))
        with self._stats_lock:
            self.stats.add(st)
        return st

    def read_experts(self, layer: int, experts) -> tuple[dict[str, np.ndarray], ReadStats]:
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
        bufs = self.read_expert(layer, expert)
        return expert_checksum(memoryview(bufs[r]).cast("B") for r in self.roles)

    def verify_expert(self, layer: int, expert: int) -> bool:
        return self.checksum(layer, expert) == self.manifest["expert_checksums"][str(layer)][expert]

    # ------------------------------------------------------------------ benchmark helper
    def coalesced_read_ns(self, layer: int, expert: int) -> tuple[int, int]:
        """Read the same byte count as one expert in ONE contiguous pread (from the expert's
        first extent onward). Used by S1.5 to price the 9-extent layout vs a packed layout."""
        t = self.layers[layer][0]
        n = self.expert_nbytes[layer]
        buf = bytearray(n)
        t0 = time.perf_counter_ns()
        got = os.preadv(self._fds[t.shard], [buf], t.base + expert * t.stride)
        return got, time.perf_counter_ns() - t0
