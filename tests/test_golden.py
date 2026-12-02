"""S1.3c (T3, HEAVY: run only in an announced session): offloaded E1 vs committed E0 golden files.

    uv run pytest -m golden            # (addopts excludes golden by default)
"""

import json

import numpy as np
import pytest

from benchmarks.correctness.golden import compare, golden_dir, load_golden, result_to_arrays
from common.memwatch import MemWatch
from common.sysinfo import REPO_ROOT

pytestmark = pytest.mark.golden
CONFIG = REPO_ROOT / "configs/flint.yaml"
GDIR = golden_dir(CONFIG)
MAX_FOOTPRINT = 8 * 2**30  # S1.3c: E1 at a <= 8 GB budget


def _ids():
    if not (GDIR / "manifest.json").exists():
        return []
    return sorted(json.loads((GDIR / "manifest.json").read_text())["requests"])


@pytest.fixture(scope="module")
def e1(real_spec, real_manifest):
    from runtime.mlx.engine import build_engine

    # nocache=False: correctness does not need cold SSD reads, and page-cache hits make this faster.
    return build_engine(real_spec, "offload", real_manifest, nocache=False)


@pytest.fixture(scope="module")
def meta():
    return json.loads((GDIR / "manifest.json").read_text())


def test_golden_set_shape(meta):
    reqs = meta["requests"]
    assert len(reqs) >= 20
    assert sum(r["prefill_chunks"] > 1 for r in reqs.values()) >= 3
    assert meta["max_new_tokens"] >= 128
    assert meta["mem_total"]["swap_delta"] <= 64 * 2**20, "golden generation itself swapped"


def _fault_ids():
    """S1.4: >= 3 golden prompts under fault injection: the two shortest plus one multi-chunk prompt."""
    if not (GDIR / "manifest.json").exists():
        return []
    reqs = json.loads((GDIR / "manifest.json").read_text())["requests"]
    by_len = sorted(reqs, key=lambda r: reqs[r]["prompt_tokens"])
    multi = [r for r in by_len if reqs[r]["prefill_chunks"] > 1]
    return by_len[:2] + multi[:1]


@pytest.mark.parametrize("rid", _fault_ids())
def test_e1_fault_injection_matches_golden(real_spec, real_manifest, meta, rid):
    from runtime.mlx.engine import build_engine, generate
    from tests.test_correctness_synthetic import FaultyStore

    eng = build_engine(real_spec, "offload", real_manifest, nocache=False)
    eng.store = eng.residency.store = FaultyStore(real_manifest, real_spec.path, seed=11, nocache=False,
                                                  p_reread=0.2, max_delay_s=0.001)
    g = load_golden(GDIR / f"{rid}.npz")
    out = generate(eng, g["prompt_ids"].tolist(), meta["max_new_tokens"], prefill_chunk=meta["prefill_chunk"],
                   topk=meta["topk_logits"])
    assert not compare(g, result_to_arrays(out))
    assert eng.store.rereads > 100


@pytest.mark.parametrize("rid", _ids())
def test_e1_matches_golden(e1, meta, rid):
    from runtime.mlx.engine import generate

    g = load_golden(GDIR / f"{rid}.npz")
    with MemWatch(max_footprint=MAX_FOOTPRINT) as w:
        out = generate(e1, g["prompt_ids"].tolist(), meta["max_new_tokens"], prefill_chunk=meta["prefill_chunk"],
                       topk=meta["topk_logits"])
    errs = compare(g, result_to_arrays(out))
    assert not errs, errs
    assert w.summary().peak_footprint <= MAX_FOOTPRINT
