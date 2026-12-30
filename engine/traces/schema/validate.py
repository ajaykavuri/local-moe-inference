"""python -m engine.traces.schema.validate [dataset_dir]  — validates every trace against route-trace/v1."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

CATEGORIES = {"general_qa", "coding", "math", "long_context", "repeated_session"}
REQ = {"schema": str, "model_id": str, "model_revision": str, "request_id": str, "category": str, "split": str,
       "num_experts": int, "top_k": int, "moe_layers": list, "prefill_chunk": int, "prompt_tokens": int,
       "decode_tokens": int, "file": str, "sha256": str, "runtime": dict, "timestamp_unix": int}


def validate_record(rec: dict, root: Path) -> list[str]:
    e = []
    for k, t in REQ.items():
        if not isinstance(rec.get(k), t):
            e.append(f"field {k!r} missing or not {t.__name__}")
    if "session" not in rec:
        e.append("field 'session' missing")
    if e:
        return e
    if rec["schema"] != "route-trace/v1":
        e.append(f"schema {rec['schema']}")
    if rec["category"] not in CATEGORIES:
        e.append(f"category {rec['category']}")
    if rec["split"] not in ("train", "val", "test"):
        e.append(f"split {rec['split']}")
    if len(rec["model_revision"]) != 40:
        e.append("model_revision is not a full commit hash")
    f = root / rec["file"]
    if not f.exists():
        return e + [f"missing {f.name}"]
    if hashlib.sha256(f.read_bytes()).hexdigest() != rec["sha256"]:
        e.append("npz sha256 mismatch")
    E, K, L = rec["num_experts"], rec["top_k"], len(rec["moe_layers"])
    with np.load(f) as z:
        need = {"prefill_positions", "prefill_experts", "prefill_weights", "decode_positions", "decode_experts",
                "decode_weights", "decode_t_ns"}
        if need - set(z.files):
            return e + [f"npz missing {sorted(need - set(z.files))}"]
        P, D = rec["prompt_tokens"], rec["decode_tokens"]
        for ph, n, start in (("prefill", P, 0), ("decode", D, P)):
            pos, ex, w = z[f"{ph}_positions"], z[f"{ph}_experts"], z[f"{ph}_weights"]
            if not np.array_equal(pos, np.arange(start, start + n)):
                e.append(f"{ph}_positions not contiguous from {start}")
            if ex.shape != (n, L, K) or w.shape != (n, L, K):
                e.append(f"{ph} shape {ex.shape}/{w.shape} != {(n, L, K)}")
                continue
            if n == 0:
                continue
            if ex.min() < 0 or ex.max() >= E:
                e.append(f"{ph} expert id out of range")
            if not (np.diff(ex.astype(np.int32), axis=-1) > 0).all():
                e.append(f"{ph} rows not sorted-unique")
            if not np.allclose(w.sum(-1), 1.0, atol=1e-3):
                e.append(f"{ph} router weights do not sum to 1")
        t = z["decode_t_ns"]
        if len(t) != D or (len(t) > 1 and not (np.diff(t) > 0).all()):
            e.append("decode_t_ns length/monotonicity")
    return e


def validate_dataset(root: Path) -> dict[str, list[str]]:
    recs = [json.loads(l) for l in (root / "index.jsonl").read_text().splitlines() if l.strip()]
    errs = {r.get("request_id", f"#{i}"): validate_record(r, root) for i, r in enumerate(recs)}
    ids = [r["request_id"] for r in recs]
    if len(ids) != len(set(ids)):
        errs["<dataset>"] = ["duplicate request_id"]
    sess = {}
    for r in recs:
        if r.get("session"):
            sess.setdefault(r["session"], set()).add(r["split"])
    leaks = [s for s, v in sess.items() if len(v) > 1]
    if leaks:
        errs.setdefault("<dataset>", []).append(f"sessions split across splits: {leaks}")
    return {k: v for k, v in errs.items() if v}


def main() -> None:
    from engine.traces.collect import dataset_dir

    root = Path(sys.argv[1]) if len(sys.argv) > 1 else dataset_dir("configs/flint.yaml")
    n = sum(1 for l in (root / "index.jsonl").read_text().splitlines() if l.strip())
    bad = validate_dataset(root)
    for k, v in bad.items():
        print(f"INVALID {k}: {v}")
    print(f"{n - len(bad)}/{n} trace records valid in {root}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
