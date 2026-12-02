"""Benchmark harness (T4). One process = one engine mode; each request is measured under MemWatch.

    python -m benchmarks.run --mode offload --split test --max-new 128 --repeats 5 --cache cold \
        --out runs/e1_test.jsonl

Writes one JSON line per (request, repeat) plus a header line with the run manifest (G2).
Rows whose swap grew >64 MB carry "INVALID_SWAP": true (G3).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from adapters.flint.spec import load_model_config, spec_from_config
from common.memwatch import MemWatch
from common.pagecache import evict_checkpoint
from common.sysinfo import run_manifest
from runtime.mlx.engine import build_engine, generate
from storage.manifest.build import manifest_path_from_config
from traces.prompts import load_suite, render


def select(suite, split: str | None, ids: list[str] | None, limit: int | None):
    if ids:  # explicit ids override the split filter
        return [r for r in suite if r["id"] in ids]
    rs = [r for r in suite if split in (None, "all") or r["split"] == split]
    return rs[:limit] if limit else rs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--mode", choices=("resident", "offload", "offload-fill"), required=True)
    ap.add_argument("--budget-gb", type=float, default=0.0, help="offload-fill expert budget")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--bench-set", action="store_true", help="use benchmark.ids / max_new_tokens / repeats from the config")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--cache", choices=("cold", "warm"), default="cold",
                    help="cold: evict the checkpoint from the OS page cache before every request")
    ap.add_argument("--no-nocache", action="store_true", help="let expert reads populate the OS page cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-footprint-gb", type=float, help="watchdog: abort if process footprint exceeds this "
                    "(default 8 for offload modes, 21 for resident)")
    ap.add_argument("--max-swap-growth-gb", type=float, default=1.0, help="watchdog: abort if system swap grows more")
    a = ap.parse_args()
    if a.max_footprint_gb is None:
        # offload-fill holds up to budget_gb of experts on top of the ~2 GiB E1 working set.
        a.max_footprint_gb = {"resident": 21.0, "offload-fill": (a.budget_gb or 0) + 4.0}.get(a.mode, 8.0)
    guard = {"max_footprint": int(a.max_footprint_gb * 2**30), "max_swap_growth": int(a.max_swap_growth_gb * 2**30)}

    cfg = load_model_config(a.config)
    if a.bench_set:
        b = cfg["benchmark"]
        a.ids, a.max_new, a.repeats = b["ids"], b["max_new_tokens"], b["repeats"]
    spec = spec_from_config(a.config)
    manifest = json.loads(manifest_path_from_config(a.config).read_text()) if a.mode != "resident" else None
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(spec.path))
    reqs = select(load_suite(), a.split, a.ids, a.limit)
    chunk = cfg["runtime"]["prefill_chunk"]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.cache == "cold":
        evict_checkpoint(spec.path)
    with MemWatch(**guard) as load_watch:
        eng = build_engine(spec, a.mode, manifest, nocache=not a.no_nocache, budget_bytes=int(a.budget_gb * 1e9))
    header = {"type": "header", **run_manifest(), "args": vars(a), "model": cfg["model"], "prefill_chunk": chunk,
              "load_s": eng.load_s, "load_mem": load_watch.summary().as_dict(), "n_requests": len(reqs)}
    with open(out, "w") as f:
        f.write(json.dumps(header) + "\n")
        for rep in range(a.repeats):
            for r in reqs:
                ids = render(tok, r)
                if a.cache == "cold":
                    evict_checkpoint(spec.path)
                s0 = dict(eng.stats.as_dict())
                mx.reset_peak_memory()
                with MemWatch(**guard) as w:
                    t0 = time.perf_counter()
                    g = generate(eng, ids, a.max_new, prefill_chunk=chunk, record_routes=False)
                    wall = time.perf_counter() - t0
                m = w.summary()
                s1 = eng.stats.as_dict()
                delta = {k: s1[k] - s0[k] for k in s1 if isinstance(s1[k], (int, float))}
                row = {
                    "type": "request", "id": r["id"], "category": r["category"], "repeat": rep, "mode": a.mode,
                    "cache": a.cache, "prompt_tokens": len(ids), "new_tokens": len(g.tokens),
                    "prefill_chunks": g.prefill_chunks, "ttft_s": g.ttft_s, "tpot_s": g.tpot_s,
                    "decode_tok_s": 1.0 / g.tpot_s if g.decode_step_s else None,
                    "prefill_tok_s": len(ids) / g.ttft_s, "wall_s": wall,
                    "decode_step_p50_s": float(np.percentile(g.decode_step_s, 50)) if g.decode_step_s else None,
                    "decode_step_p95_s": float(np.percentile(g.decode_step_s, 95)) if g.decode_step_s else None,
                    "mem": m.as_dict(), "INVALID_SWAP": m.invalid_swap, "mlx_peak": mx.get_peak_memory(),
                    "offload": delta, "resident_expert_bytes": eng.residency.resident_bytes() if eng.residency else None,
                    "kv_bytes": g.kv_bytes, "mlx_active_after": mx.get_active_memory(),
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"[{rep}] {r['id']:28s} p={len(ids):5d} ttft={g.ttft_s:7.2f}s tpot={g.tpot_s*1e3:7.1f}ms "
                      f"peak={m.peak_footprint/2**30:5.2f}GiB swapΔ={m.swap_delta/2**20:+.0f}MB {m.worst_pressure}"
                      + ("  INVALID_SWAP" if m.invalid_swap else ""), flush=True)


if __name__ == "__main__":
    main()
