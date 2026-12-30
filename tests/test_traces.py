"""Trace pipeline on flint-tiny: collect -> validate."""

import json

import numpy as np
import pytest

from engine.runtime.engine import generate
from engine.traces.collect import write_trace
from engine.traces.schema.validate import validate_dataset

pytestmark = pytest.mark.synthetic


def test_collect_and_validate(tiny_spec, tiny_engines, tmp_path):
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
