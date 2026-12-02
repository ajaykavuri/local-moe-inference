"""Trace pipeline on flint-tiny: collect -> validate -> analyze, plus analysis-math sanity checks."""

import json

import numpy as np
import pytest

from runtime.mlx.engine import generate
from traces.analyze import mutual_info, pair_joint, run, stack_and_reuse
from traces.collect import write_trace
from traces.schema.validate import validate_dataset

pytestmark = pytest.mark.synthetic


def test_stack_distance_exact():
    E = 8
    seq = np.array([[0, 1], [2, 3], [0, 4], [1, 2]])
    st, ru, cold = stack_and_reuse(seq, E)
    # t2: expert 0 last at t0; distinct since = {2,3} (1 shares t0 -> not strictly after) => 2
    # t3: expert 1 last at t0 => {2,3,0,4} = 4 ; expert 2 last at t1 => {0,4} = 2
    assert cold == 5 and sorted(st) == [2, 2, 4] and sorted(ru) == [2, 2, 3]


def test_mutual_info_bounds():
    E = 16
    rng = np.random.default_rng(0)
    a = rng.integers(0, E, (5000, 1))
    assert mutual_info(pair_joint(a, a, E)) == pytest.approx(np.log2(E), abs=0.05)   # identical => H
    assert mutual_info(pair_joint(a, rng.integers(0, E, (5000, 1)), E)) < 0.1        # independent => ~0


def test_collect_validate_analyze(tiny_spec, tiny_engines, tmp_path):
    rng = np.random.default_rng(3)
    index = []
    for i in range(6):
        req = {"id": f"syn-{i}", "category": ["general_qa", "coding", "math"][i % 3], "split": ["train", "test"][i % 2],
               "session": None}
        g = generate(tiny_engines["offload"], rng.integers(2, 512, size=40 + 30 * i).tolist(), 20, prefill_chunk=64)
        rec = write_trace(tmp_path, req, g, tiny_spec, 64, {"mode": "offload"})
        rec["model_revision"] = "0" * 40   # synthetic model has no commit hash
        index.append(rec)
    (tmp_path / "index.jsonl").write_text("\n".join(json.dumps(r) for r in index) + "\n")
    assert validate_dataset(tmp_path) == {}

    # Corruptions are caught.
    bad = dict(index[0], decode_tokens=index[0]["decode_tokens"] + 1)
    (tmp_path / "index.jsonl").write_text("\n".join(json.dumps(r) for r in [bad] + index[1:]) + "\n")
    assert "syn-0" in validate_dataset(tmp_path)
    (tmp_path / "index.jsonl").write_text("\n".join(json.dumps(r) for r in index) + "\n")

    res, v = run(tmp_path, tmp_path / "report.md")
    assert set(res) == {"decode", "prefill"} and res["decode"]["tokens"] == 6 * 19
    assert (tmp_path / "report.md").read_text().startswith("# Sprint 1")
    assert set(v["decode"]) == {"spatial", "temporal", "popularity_skew"}
