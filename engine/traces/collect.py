"""Collect route traces for the prompt suite (S1.7).

    python -m engine.traces.collect --mode resident --max-new 128      # H1.1, raised wired limit (fast)
    python -m engine.traces.collect --mode offload  --max-new 128      # same routes (bit-exact), ~2.5 GiB, slow
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from engine.adapters.flint.spec import load_model_config, spec_from_config
from engine.common.memwatch import MemWatch
from engine.common.sysinfo import REPO_ROOT, git_state
from engine.traces.prompts import load_suite, render

SCHEMA = "route-trace/v1"


def dataset_dir(config_path) -> Path:
    return REPO_ROOT / f"runs/traces/flint-{load_model_config(config_path)['model']['revision'][:7]}"


def write_trace(out: Path, req: dict, g, spec, chunk: int, runtime: dict) -> dict:
    arrays = {}
    for ph in ("prefill", "decode"):
        pos, e, w = g.routes[ph]
        arrays[f"{ph}_positions"], arrays[f"{ph}_experts"], arrays[f"{ph}_weights"] = pos, e, w
    arrays["decode_t_ns"] = np.asarray(g.decode_t_ns, np.int64)
    f = out / f"{req['id']}.npz"
    np.savez_compressed(f, **arrays)
    return {
        "schema": SCHEMA, "model_id": spec.model_id, "model_revision": spec.revision, "request_id": req["id"],
        "category": req["category"], "split": req["split"], "session": req["session"],
        "num_experts": spec.num_experts, "top_k": spec.top_k, "moe_layers": spec.moe_layers, "prefill_chunk": chunk,
        "prompt_tokens": int(len(arrays["prefill_positions"])), "decode_tokens": int(len(arrays["decode_positions"])),
        "file": f.name, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "runtime": runtime,
        "timestamp_unix": int(time.time()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--mode", choices=("resident", "offload"), default="resident")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--out")
    ap.add_argument("--max-footprint-gb", type=float)
    a = ap.parse_args()

    import importlib.metadata as md

    from transformers import AutoTokenizer

    from engine.runtime.engine import build_engine, generate

    cfg = load_model_config(a.config)
    spec = spec_from_config(a.config)
    out = Path(a.out) if a.out else dataset_dir(a.config)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(spec.path))
    manifest = None
    if a.mode == "offload":
        from engine.storage.manifest.build import manifest_path_from_config

        manifest = json.loads(manifest_path_from_config(a.config).read_text())
    eng = build_engine(spec, a.mode, manifest, nocache=False)
    runtime = {"mode": a.mode, "mlx": md.version("mlx"), "mlx-vlm": md.version("mlx-vlm"), "git": git_state()["sha"]}
    chunk = cfg["runtime"]["prefill_chunk"]
    fp = a.max_footprint_gb or (21.0 if a.mode == "resident" else 8.0)
    index = []
    for r in load_suite():
        ids = render(tok, r)
        with MemWatch(max_footprint=int(fp * 2**30), max_swap_growth=2**30) as w:
            g = generate(eng, ids, a.max_new, prefill_chunk=chunk)
        index.append(write_trace(out, r, g, spec, chunk, runtime))
        print(f"{r['id']:28s} p={len(ids):5d} d={len(g.tokens)-1:4d} peak={w.summary().peak_footprint/2**30:.2f}GiB", flush=True)
    (out / "index.jsonl").write_text("\n".join(json.dumps(x) for x in index) + "\n")
    print(f"wrote {len(index)} traces to {out}")


if __name__ == "__main__":
    main()
