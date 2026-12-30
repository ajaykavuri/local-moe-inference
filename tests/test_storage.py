"""S1.2: manifest over the original shards + in-place store.

Synthetic tests run on every commit; the `layer_slice`-marked tests check the real checkpoint
(they stream one expert / one shard at a time and stay well under 6 GB)."""

import copy
import json
import shutil

import mlx.core as mx
import numpy as np
import pytest

from engine.adapters.flint.spec import ROUTED_ROLES
from engine.common.sysinfo import proc_mem
from engine.storage.io.store import ExpertStore, StoreIntegrityError


# ----------------------------------------------------------------------------- shared checks
def check_extent_geometry(spec, manifest):
    """(a) inside the shard, no overlap between experts, exact coverage of each stacked tensor."""
    sizes = {s: v["size"] for s, v in manifest["shards"].items()}
    by_shard: dict[str, list[tuple[int, int]]] = {}
    for l in spec.moe_layers:
        lay = manifest["layers"][str(l)]
        assert [t["role"] for t in lay["tensors"]] == list(ROUTED_ROLES)
        assert lay["expert_nbytes"] == sum(t["stride"] for t in lay["tensors"])
        for t in lay["tensors"]:
            ti = spec.tensors[t["name"]]
            assert t["base"] == ti.start and t["shard"] == ti.shard
            assert t["stride"] * spec.num_experts == ti.nbytes            # summed lengths == tensor bytes
            assert t["stride"] == ti.nbytes // spec.num_experts           # == tensor bytes / E
            assert t["base"] + spec.num_experts * t["stride"] <= sizes[t["shard"]]
            for e in range(spec.num_experts):
                by_shard.setdefault(t["shard"], []).append((t["base"] + e * t["stride"], t["stride"]))
    for s, ext in by_shard.items():
        ext.sort()
        for (o1, n1), (o2, _) in zip(ext, ext[1:]):
            assert o1 + n1 <= o2, f"overlapping extents in {s}"


def check_matches_upstream(spec, store, layer, experts):
    """(c) store bytes are bit-identical to mx.load(shard)[name][expert]."""
    for e in experts:
        got = store.read_expert(layer, e)
        for role in ROUTED_ROLES:
            t = spec.routed[layer][role].info
            ref = mx.load(str(spec.path / t.shard))[t.name][e]
            ref_np = np.array(ref.view(mx.uint16) if ref.dtype == mx.bfloat16 else ref)
            assert ref_np.shape == got[role].shape
            assert np.array_equal(ref_np, got[role]), f"layer {layer} expert {e} {role}"


# ----------------------------------------------------------------------------- synthetic
@pytest.mark.synthetic
def test_tiny_extent_geometry(tiny_spec, tiny_manifest):
    check_extent_geometry(tiny_spec, tiny_manifest)


@pytest.mark.synthetic
def test_tiny_all_checksums(tiny_spec, tiny_manifest):
    with ExpertStore(tiny_manifest, tiny_spec.path) as st:
        for l in tiny_spec.moe_layers:
            for e in range(tiny_spec.num_experts):
                assert st.verify_expert(l, e)


@pytest.mark.synthetic
def test_tiny_matches_upstream(tiny_spec, tiny_manifest):
    with ExpertStore(tiny_manifest, tiny_spec.path) as st:
        for l in tiny_spec.moe_layers:
            check_matches_upstream(tiny_spec, st, l, range(tiny_spec.num_experts))


@pytest.mark.synthetic
def test_tiny_refuses_changed_checkpoint(tiny_spec, tiny_manifest, tmp_path):
    shard = next(iter(tiny_manifest["shards"]))
    m = copy.deepcopy(tiny_manifest)
    m["shards"][shard]["size"] += 1
    with pytest.raises(StoreIntegrityError, match="size"):
        ExpertStore(m, tiny_spec.path)
    m = copy.deepcopy(tiny_manifest)
    m["shards"][shard]["sha256"] = "0" * 64
    with pytest.raises(StoreIntegrityError, match="sha256"):
        ExpertStore(m, tiny_spec.path)
    # A same-size byte flip in a copied checkpoint is caught by the content hash.
    ck = tmp_path / "ck"
    shutil.copytree(tiny_spec.path, ck)
    with open(ck / shard, "r+b") as f:
        f.seek(-10, 2)
        b = f.read(1)
        f.seek(-10, 2)
        f.write(bytes([b[0] ^ 0xFF]))
    with pytest.raises(StoreIntegrityError, match="sha256"):
        ExpertStore(tiny_manifest, ck)


@pytest.mark.synthetic
def test_store_opens_readonly(tiny_spec, tiny_manifest):
    import fcntl
    import os

    with ExpertStore(tiny_manifest, tiny_spec.path) as st:
        for fd in st._fds.values():
            assert fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY


# ----------------------------------------------------------------------------- real checkpoint
@pytest.mark.layer_slice
def test_real_extent_geometry(real_spec, real_manifest):
    check_extent_geometry(real_spec, real_manifest)
    assert real_manifest["revision"] == real_spec.revision


@pytest.mark.layer_slice
def test_real_all_checksums(real_spec, real_manifest):
    """(b) every one of the 47 x 256 experts read in place matches its manifest checksum."""
    bad = []
    with ExpertStore(real_manifest, real_spec.path) as st:
        for l in real_spec.moe_layers:
            for e in range(real_spec.num_experts):
                if not st.verify_expert(l, e):
                    bad.append((l, e))
    assert not bad, f"{len(bad)} experts failed checksum, first {bad[:5]}"
    assert len(real_manifest["expert_checksums"]) == 47
    assert proc_mem().lifetime_max_footprint < 6 * 2**30


@pytest.mark.layer_slice
def test_real_matches_upstream(real_spec, real_manifest):
    rng = np.random.default_rng(0)
    with ExpertStore(real_manifest, real_spec.path) as st:
        for l in real_spec.moe_layers:
            check_matches_upstream(real_spec, st, l, [0, 255, *rng.choice(np.arange(1, 255), 1, replace=False)])
            mx.clear_cache()
    assert proc_mem().lifetime_max_footprint < 6 * 2**30


@pytest.mark.layer_slice
def test_real_refuses_changed_manifest(real_spec, real_manifest):
    shard = next(iter(real_manifest["shards"]))
    m = json.loads(json.dumps(real_manifest))
    m["shards"][shard]["size"] -= 4096
    with pytest.raises(StoreIntegrityError, match="size"):
        ExpertStore(m, real_spec.path)
    m = json.loads(json.dumps(real_manifest))
    m["shards"][shard]["sha256"] = "f" * 64
    with pytest.raises(StoreIntegrityError, match="sha256"):
        ExpertStore(m, real_spec.path)
