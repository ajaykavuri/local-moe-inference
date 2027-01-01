"""Compact expert files (Sprint 6): the same experts, bit for bit, in 78 instead of 84 pages of 16 KiB.

Besides its 3-bit weights, an expert stores a scale and a bias (BF16 each) for every group of 64 weights. The bias is nearly always the scale times
-4, -5 or -3, give or take the last bit, because that is how the weights were quantized. So both fit into one 16-bit WORD:

    bit 15      sign of the scale
    bits 12-14  code: 0: bias = -4 s;  1, 2, 3: BF16(-5 s) minus one, exactly, plus one step;  4, 5, 6: the same with -3;  7: look it up
    bits 0-11   |scale| in BF16 steps above BASE; with code 7, bits 0-11 and 15 count this expert's exceptions

The exceptions (0.01% of Flint's groups) are listed as pairs in one table per projection, 0.2 MB in all, which stays in RAM. The GPU multiplies with the words
directly (engine/runtime/compact.py), so an expert is read from the SSD straight into its place.

    python -m engine.storage.packer.compact              # build from the checkpoint, 15.4 GB
    python -m engine.storage.packer.compact --verify     # compare every expert with the checkpoint, bit for bit
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from engine.storage.io.store import F_NOCACHE, ExpertStore, ReadStats, StoreIntegrityError, _Tensor, aligned_empty
from engine.storage.packer.pack import MARGIN_BYTES, PackedStore, check_space, default_out

FORMAT = "compact-experts/v1"
PAGE = 16_384
BASE = 13_121                    # BF16 bits of 4.5e-8, the smallest scale a word can hold; 32 powers of two fit above it
PROJ = ("gate_proj", "up_proj", "down_proj")
TABLE_MAX = 8192                 # exceptions per expert and projection that a word can count


def _float(bits) -> np.ndarray:
    return (np.asarray(bits).astype(np.uint32) << 16).view(np.float32)


def _bf16(x) -> np.ndarray:
    """float32 -> BF16 bits, rounding to even like the GPU code."""
    b = np.asarray(x, np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def encode(s: np.ndarray, z: np.ndarray, table: list) -> tuple[np.ndarray, np.ndarray]:
    """BF16 bits of scales and biases [n, rows, groups] -> words of the same shape, and where each expert's exceptions start in `table`, which grows."""
    m, S = (s & 0x7FFF).astype(np.int32) - BASE, _float(s)
    word = np.full(s.shape, 7, np.uint16)
    with np.errstate(over="ignore", invalid="ignore"):
        for code, q, d in ((6, -3, 1), (5, -3, 0), (4, -3, -1), (3, -5, 1), (2, -5, 0), (1, -5, -1), (0, -4, 0)):
            word[_bf16(S * np.float32(q)).astype(np.int32) + d == z] = code
    word[(m < 0) | (m > 4095)] = 7
    first = np.full(len(s), len(table), np.uint32)
    out = ((s & 0x8000) | (word << 12) | np.clip(m, 0, 4095).astype(np.uint16)).astype(np.uint16)
    for i in np.flatnonzero((word == 7).any((1, 2))):
        at = np.nonzero(word[i] == 7)
        n = len(at[0])
        if n > TABLE_MAX:
            raise ValueError(f"expert {i} has {n} groups that do not fit the compact format, at most {TABLE_MAX} can be listed")
        first[i], k = len(table), np.arange(n)
        out[(i, *at)] = ((k & 0x1000) << 3 | 0x7000 | (k & 0xFFF)).astype(np.uint16)
        table.extend((s[i][at].astype(np.uint32) | z[i][at].astype(np.uint32) << 16).tolist())
    return out, first


def decode(word: np.ndarray, first: np.ndarray, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of `encode`: BF16 bits of scales and biases."""
    code = (word >> 12) & 7
    s = ((word & 0x8000) | ((word & 0xFFF) + BASE)).astype(np.uint16)
    S = _float(s)
    five = _bf16(S * np.where(code < 4, np.float32(-5), np.float32(-3))).astype(np.int32) + (code.astype(np.int32) - 1) % 3 - 1
    z = np.where(code == 0, _bf16(S * np.float32(-4)), five.astype(np.uint16))
    at = np.nonzero(code == 7)
    if len(at[0]):
        w = word[at].astype(np.uint32)
        e = table[first[at[0]] + ((w & 0xFFF) | ((w >> 3) & 0x1000))]
        s[at], z[at] = (e & 0xFFFF).astype(np.uint16), (e >> 16).astype(np.uint16)
    return s, z


def layout(source_manifest: dict) -> tuple[list[dict], int]:
    """Parts of one compact expert (per projection its weights, then its words) and its size, rounded up to whole pages."""
    parts, off, shapes = [], 0, None
    for l, v in source_manifest["layers"].items():
        t = {x["role"]: (tuple(x["per_expert_shape"]), x["dtype"], x["stride"]) for x in v["tensors"]}
        if shapes is not None and t != shapes:
            raise ValueError(f"layer {l}: experts differ from those of the other layers")
        shapes = t
    for p in PROJ:
        w, s, z = (shapes[f"{p}.{k}"] for k in ("weight", "scales", "biases"))
        if (w[1], s[1], z[1]) != ("U32", "BF16", "BF16") or s != z:
            raise ValueError(f"{p}: the compact format holds quantized weights with BF16 scales and biases")
        for role, shape, dtype, n in ((f"{p}.weight", w[0], "U32", w[2]), (f"{p}.words", s[0], "U16", s[2])):
            parts.append({"role": role, "shape": list(shape), "dtype": dtype, "nbytes": n, "offset": off})
            off += n
    return parts, -(-off // PAGE) * PAGE


def compact_out(config_path) -> Path:
    d = default_out(config_path)
    return d.with_name(d.name + "-compact")


def build_compact(manifest: dict, ckpt_path, out_dir, *, progress=print) -> dict:
    """Layer by layer from the checkpoint, which is only read. Every layer is decoded again and compared before it is written."""
    out_dir, (parts, nbytes), E = Path(out_dir), layout(manifest), manifest["num_experts"]
    need = nbytes * E * len(manifest["layers"])
    ok, free = check_space(out_dir, need)
    if not ok:
        raise RuntimeError(f"not enough disk space: {need / 1e9:.1f} GB needed and {MARGIN_BYTES / 1e9:.0f} GB must stay free; {free / 1e9:.1f} GB free")
    out_dir.mkdir(parents=True, exist_ok=True)
    layers, tables, t0 = {}, {p: [] for p in PROJ}, time.perf_counter()
    with ExpertStore(manifest, ckpt_path) as src:
        for l in sorted(src.layers):
            raw, _ = src.read_experts(l, range(E))
            buf, first = np.zeros((E, nbytes), np.uint8), {}
            for p in PROJ:
                s, z, start = raw[f"{p}.scales"], raw[f"{p}.biases"], len(tables[p])
                words, first[p] = encode(s, z, tables[p])
                back = decode(words, first[p] - start, np.array(tables[p][start:] or [0], np.uint32))
                if not (np.array_equal(back[0], s) and np.array_equal(back[1], z)):
                    raise RuntimeError(f"layer {l} {p}: the compact form does not give the original back")
                for role, a in ((f"{p}.weight", raw[f"{p}.weight"]), (f"{p}.words", words)):
                    q = next(x for x in parts if x["role"] == role)
                    buf[:, q["offset"] : q["offset"] + q["nbytes"]] = np.ascontiguousarray(a).reshape(E, -1).view(np.uint8)
            name = f"layer-{l:03d}.bin"
            fd = os.open(out_dir / (name + ".tmp"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                fcntl.fcntl(fd, F_NOCACHE, 1)
                view, done = memoryview(buf).cast("B"), 0
                while done < len(view):
                    done += os.write(fd, view[done:])
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(out_dir / (name + ".tmp"), out_dir / name)
            st = (out_dir / name).stat()
            layers[str(l)] = {"file": name, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": hashlib.sha256(buf).hexdigest(),
                              "first": {p: first[p].tolist() for p in PROJ}}
            if progress:
                progress(f"layer {l}: {st.st_size / 1e6:.0f} MB ({len(layers)}/{len(src.layers)}, {time.perf_counter() - t0:.0f} s)")
    np.savez(out_dir / "tables.npz", **{p: np.array(tables[p], np.uint32) for p in PROJ})
    man = {"format": FORMAT, "model_id": manifest["model_id"], "revision": manifest["revision"], "num_experts": E, "expert_nbytes": nbytes, "base": BASE,
           "roles": parts, "layers": layers, "tables_sha256": hashlib.sha256((out_dir / "tables.npz").read_bytes()).hexdigest(),
           "source": {"shards": {s: {"size": i["size"], "sha256": i["sha256"]} for s, i in manifest["shards"].items()}}, "created_unix": int(time.time())}
    (out_dir / "manifest.json").write_text(json.dumps(man))
    return man


class CompactStore(PackedStore):
    """The interface of PackedStore with the roles `*.weight`, `*.words` and `*.first` (one number per expert: where its exceptions start)."""

    FORMAT = FORMAT

    def __init__(self, path, *, ckpt_path=None, nocache: bool = True, verify: str = "auto"):
        super().__init__(path, ckpt_path=ckpt_path, nocache=nocache, verify=verify)
        if self.manifest["base"] != BASE or hashlib.sha256((self.path / "tables.npz").read_bytes()).hexdigest() != self.manifest["tables_sha256"]:
            raise StoreIntegrityError(f"{self.path}: tables changed after packing")
        with np.load(self.path / "tables.npz") as z:
            self.tables = {p: z[p] for p in PROJ}
        self.first = {int(l): [(f"{p}.first", np.array(v["first"][p], np.uint32)) for p in PROJ] for l, v in self.manifest["layers"].items()}
        self._read = {l: [(t.role, t.stride) for t in ts] for l, ts in self.layers.items()}
        self._pad = self.nbytes - sum(n for _, n in next(iter(self._read.values())))
        extra = [_Tensor(f"{p}.first", "", 0, 4, (), np.dtype(np.uint32)) for p in PROJ]
        self.layers = {l: [*ts, *extra] for l, ts in self.layers.items()}
        self.roles = tuple(t.role for t in next(iter(self.layers.values())))

    def read_into(self, layer: int, expert: int, bufs: dict, row: int) -> ReadStats:
        iov, want = [memoryview(bufs[r][row]).cast("B") for r, _ in self._read[layer]], self.nbytes - self._pad
        t0 = time.perf_counter_ns()
        got = os.preadv(self._fds[layer], iov, expert * self.nbytes)
        ns = time.perf_counter_ns() - t0
        if got != want:
            raise IOError(f"short read layer {layer} expert {expert}: {got}/{want}")
        for role, first in self.first[layer]:
            bufs[role][row] = first[expert]
        st = ReadStats(experts=1, extents=1, bytes=got, syscall_ns=ns)
        with self._stats_lock:
            self.stats.add(st)
        return st

    def original(self, layer: int, experts) -> dict[str, np.ndarray]:
        """The experts as the checkpoint has them: role -> [n, ...]."""
        b, _ = self.read_experts(layer, experts)
        out = {}
        for p in PROJ:
            out[f"{p}.weight"] = b[f"{p}.weight"]
            out[f"{p}.scales"], out[f"{p}.biases"] = decode(b[f"{p}.words"], b[f"{p}.first"], self.tables[p])
        return out

    def checksum(self, layer: int, expert: int) -> str:
        raise NotImplementedError("compact files are compared with the checkpoint by `original`, see `compare`")


def open_experts(config_path, ckpt_path, form: str = "auto"):
    """The store for the engine. form: "compact", "packed" (the older files of pack.py), or "auto": compact files if they have been built."""
    if form not in ("auto", "compact", "packed"):
        raise ValueError(f"unknown form {form!r}")
    if form == "compact" or (form == "auto" and (compact_out(config_path) / "manifest.json").exists()):
        return CompactStore(compact_out(config_path), ckpt_path=ckpt_path)
    return PackedStore(default_out(config_path), ckpt_path=ckpt_path)


def compare(store: CompactStore, manifest: dict, ckpt_path, *, progress=None) -> int:
    """Every expert of every layer against the checkpoint, bit for bit. Returns how many were compared; raises at the first difference."""
    n = 0
    with ExpertStore(manifest, ckpt_path) as src:
        for l in sorted(src.layers):
            a, b = src.read_experts(l, range(src.num_experts))[0], store.original(l, range(src.num_experts))
            for r in src.roles:
                if a[r].dtype != b[r].dtype or not np.array_equal(a[r], b[r]):
                    raise StoreIntegrityError(f"layer {l} {r}: the compact file differs from the checkpoint")
            n += src.num_experts
            if progress:
                progress(f"layer {l}: same")
    return n


def main() -> None:
    from engine.adapters.flint.spec import spec_from_config
    from engine.storage.manifest.build import manifest_path_from_config

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--out")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    spec, man = spec_from_config(a.config), json.loads(manifest_path_from_config(a.config).read_text())
    out = Path(a.out) if a.out else compact_out(a.config)
    if not a.verify:
        build_compact(man, spec.path, out)
    with CompactStore(out, ckpt_path=spec.path, verify="full" if a.verify else "auto") as s:
        n = compare(s, man, spec.path)
        print(f"{out}: {n} experts of {s.nbytes:,} bytes equal the checkpoint; exceptions listed: {sum(len(t) for t in s.tables.values()):,}")


if __name__ == "__main__":
    main()
