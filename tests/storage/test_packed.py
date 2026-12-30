"""S2.8: packed expert store. Synthetic tests run on every commit; the real-checkpoint test checks
all 12,032 Flint experts against the in-place extent store once the packed copy exists."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from engine.storage.io.store import ExpertStore, StoreIntegrityError
from engine.storage.packer import pack
from engine.storage.packer.pack import PackedStore, build_packed


@pytest.fixture(scope="module")
def tiny_packed(tiny_spec, tiny_manifest, tmp_path_factory):
    out = tmp_path_factory.mktemp("packed")
    build_packed(tiny_manifest, tiny_spec.path, out, progress=None)
    return out


def _same_everywhere(src: ExpertStore, packed: PackedStore, layers, E):
    for l in layers:
        a, _ = src.read_experts(l, range(E))
        b, _ = packed.read_experts(l, range(E))
        for r in src.roles:
            assert np.array_equal(a[r], b[r]), (l, r)


@pytest.mark.synthetic
def test_packed_bytes_equal_extent_store(tiny_spec, tiny_manifest, tiny_packed):
    src = ExpertStore(tiny_manifest, tiny_spec.path)
    with PackedStore(tiny_packed, ckpt_path=tiny_spec.path) as ps:
        _same_everywhere(src, ps, tiny_spec.moe_layers, tiny_spec.num_experts)
        for l in tiny_spec.moe_layers:
            assert all(ps.verify_expert(l, e) for e in range(tiny_spec.num_experts))
        assert ps.stats.extents == ps.stats.experts            # one read per expert
    src.close()


@pytest.mark.synthetic
def test_packed_full_verify_passes(tiny_spec, tiny_packed):
    PackedStore(tiny_packed, ckpt_path=tiny_spec.path, verify="full").close()


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    m = json.loads((dst / "manifest.json").read_text())
    for info in m["layers"].values():          # copies get new mtimes: re-record them
        info["mtime_ns"] = (dst / info["file"]).stat().st_mtime_ns
    (dst / "manifest.json").write_text(json.dumps(m))
    return dst


@pytest.mark.synthetic
def test_modified_packed_file_is_refused(tiny_spec, tiny_packed, tmp_path):
    d = _copy(tiny_packed, tmp_path / "p")
    f = sorted(d.glob("layer-*.bin"))[0]
    with open(f, "r+b") as fh:                  # same size, one flipped byte
        fh.seek(100)
        b = fh.read(1)
        fh.seek(100)
        fh.write(bytes([b[0] ^ 0xFF]))
    os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 10**9))
    with pytest.raises(StoreIntegrityError, match="modified"):
        PackedStore(d)
    m = json.loads((d / "manifest.json").read_text())
    m["layers"][next(iter(m["layers"]))]["mtime_ns"] = f.stat().st_mtime_ns   # hide the mtime: full verify still catches it
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(StoreIntegrityError, match="sha256"):
        PackedStore(d, verify="full")


@pytest.mark.synthetic
def test_resized_packed_file_is_refused(tiny_packed, tmp_path):
    d = _copy(tiny_packed, tmp_path / "p")
    with open(sorted(d.glob("layer-*.bin"))[-1], "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(StoreIntegrityError, match="size"):
        PackedStore(d, verify="size")


@pytest.mark.synthetic
def test_changed_source_checkpoint_is_refused(tiny_spec, tiny_packed, tmp_path):
    ck = tmp_path / "ckpt"
    shutil.copytree(tiny_spec.path, ck)
    shard = sorted(ck.glob("*.safetensors"))[0]
    with open(shard, "ab") as fh:
        fh.write(b"\0" * 16)
    with pytest.raises(StoreIntegrityError, match="stale"):
        PackedStore(tiny_packed, ckpt_path=ck)


@pytest.mark.synthetic
def test_refuses_without_disk_margin(tiny_spec, tiny_manifest, tmp_path, monkeypatch):
    need = pack.required_bytes(tiny_manifest)
    monkeypatch.setattr(pack.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10**12, 10**12, need + 10**9))
    with pytest.raises(RuntimeError, match="not enough disk space"):
        build_packed(tiny_manifest, tiny_spec.path, tmp_path / "x", progress=None)


@pytest.mark.synthetic
def test_cached_engine_bit_exact_on_packed_store(tiny_spec, tiny_manifest, tiny_engines, tiny_packed):
    from engine.cache.manager import CacheConfig
    from engine.runtime.engine import build_engine, close_engine, generate
    from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same

    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(12, 16, phase_mode="separate"),
                     store=PackedStore(tiny_packed, ckpt_path=tiny_spec.path))
    for p in PROMPTS[:10]:
        assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK),
                    generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK))
    close_engine(e)


# ------------------------------------------------------------------------- real checkpoint
@pytest.mark.layer_slice
def test_real_packed_store_matches_every_expert(real_spec, real_manifest):
    out = pack.default_out(Path(__file__).resolve().parents[2] / "configs/flint.yaml")
    if not (out / "manifest.json").exists():
        pytest.skip(f"packed store not built: python -m engine.storage.packer.pack --out {out}")
    src = ExpertStore(real_manifest, real_spec.path, nocache=True)
    with PackedStore(out, ckpt_path=real_spec.path, nocache=True) as ps:
        assert ps.manifest["revision"] == real_spec.revision
        checked = 0
        for l in real_spec.moe_layers:
            for e0 in range(0, real_spec.num_experts, 32):
                ids = range(e0, e0 + 32)
                a, _ = src.read_experts(l, ids)
                b, _ = ps.read_experts(l, ids)
                for r in src.roles:
                    assert np.array_equal(a[r], b[r]), (l, e0, r)
                for i, e in enumerate(ids):                     # and the Sprint 1 checksum
                    from engine.storage.manifest.build import expert_checksum

                    assert expert_checksum(memoryview(b[r][i]).cast("B") for r in ps.roles) == \
                        ps.manifest["expert_checksums"][str(l)][e]
                checked += len(ids)
        assert checked == 12032
    src.close()
