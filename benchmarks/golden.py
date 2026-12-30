"""Golden reference files (T3).

    # raised wired limit: E0 = upstream mlx-vlm, fully resident -> golden files
    python -m benchmarks.golden make --mode resident
    # E0-ref cross-check (layer streaming, ~1 layer of RAM) against the committed golden files
    python -m benchmarks.golden crosscheck --n 5

Each prompt -> <golden_dir>/<request id>.npz with prompt ids, greedy tokens, top-k logits, and
router selections + weights for every (prefill/decode position, MoE layer). manifest.json carries
the G2 run manifest, settings and per-prompt memory/latency.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from engine.adapters.flint.spec import load_model_config, spec_from_config
from engine.common.memwatch import MemWatch
from engine.common.sysinfo import REPO_ROOT, run_manifest
from engine.traces.prompts import load_suite, render

FIELDS = ("prompt_ids", "tokens", "topk_ids", "topk_logits", "prefill_positions", "prefill_experts",
          "prefill_weights", "decode_positions", "decode_experts", "decode_weights")


def golden_dir(config_path) -> Path:
    cfg = load_model_config(config_path)
    rev = cfg["model"]["revision"][:7]
    return REPO_ROOT / f"tests/golden/flint-{rev}"


def result_to_arrays(g) -> dict[str, np.ndarray]:
    """engine.runtime.engine.GenResult -> golden arrays."""
    d = {"prompt_ids": np.asarray(g.prompt_ids, np.int32), "tokens": np.asarray(g.tokens, np.int32),
         "topk_ids": np.asarray(g.topk_ids, np.int32), "topk_logits": np.asarray(g.topk_logits, np.float32)}
    for ph in ("prefill", "decode"):
        pos, e, w = g.routes[ph]
        d[f"{ph}_positions"], d[f"{ph}_experts"], d[f"{ph}_weights"] = pos, e, w
    return d


def compare(golden: dict, got: dict) -> list[str]:
    """Exact comparison. Returns human-readable mismatches (empty == identical)."""
    errs = []
    for k in FIELDS:
        a, b = np.asarray(golden[k]), np.asarray(got[k])
        if a.shape != b.shape:
            errs.append(f"{k}: shape {b.shape} != golden {a.shape}")
        elif not np.array_equal(a, b):
            if k.endswith("experts"):
                bad = np.argwhere((a != b).any(-1))
                errs.append(f"{k}: {len(bad)} (position, layer) router sets differ; first {bad[:3].tolist()}")
            elif k == "tokens":
                first = int(np.argmax(a != b))
                errs.append(f"tokens diverge at step {first}: {b[first]} != golden {a[first]}")
            else:
                errs.append(f"{k}: max |diff| {np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))):.3g}")
    return errs


def load_golden(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def cmd_make(a) -> None:
    from transformers import AutoTokenizer

    from engine.runtime.engine import build_engine, generate

    cfg = load_model_config(a.config)
    spec = spec_from_config(a.config)
    tok = AutoTokenizer.from_pretrained(str(spec.path))
    reqs = [r for r in load_suite() if r["split"] == a.split]
    out = Path(a.out) if a.out else golden_dir(a.config)
    out.mkdir(parents=True, exist_ok=True)
    chunk = cfg["runtime"]["prefill_chunk"]
    topk = cfg["runtime"]["topk_logits"]
    guard = {"max_footprint": int(a.max_footprint_gb * 2**30), "max_swap_growth": int(a.max_swap_growth_gb * 2**30)}

    per = {}
    with MemWatch(**guard) as total:
        if a.mode == "resident":
            eng = build_engine(spec, "resident")
            for r in reqs:
                ids = render(tok, r)
                with MemWatch(**guard) as w:
                    g = generate(eng, ids, a.max_new, prefill_chunk=chunk, topk=topk)
                np.savez_compressed(out / f"{r['id']}.npz", **result_to_arrays(g))
                per[r["id"]] = {"prompt_tokens": len(ids), "prefill_chunks": g.prefill_chunks, "ttft_s": g.ttft_s,
                                "tpot_s": g.tpot_s, "mem": w.summary().as_dict()}
                print(f"{r['id']:28s} p={len(ids):5d} chunks={g.prefill_chunks} ttft={g.ttft_s:.2f}s "
                      f"tpot={g.tpot_s*1e3:.1f}ms peak={w.summary().peak_footprint/2**30:.2f}GiB", flush=True)
        else:
            raise SystemExit("use `crosscheck` for E0-ref; golden files come from E0 (resident)")
    meta = {**run_manifest(), "generator": f"E0 ({a.mode}, upstream mlx-vlm)", "model": cfg["model"],
            "split": a.split, "max_new_tokens": a.max_new, "prefill_chunk": chunk, "topk_logits": topk,
            "greedy": True, "stop_on_eos": False, "requests": per, "mem_total": total.summary().as_dict()}
    (out / "manifest.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {len(per)} golden files to {out}; peak footprint {total.summary().peak_footprint/2**30:.2f} GiB, "
          f"swap delta {total.summary().swap_delta/2**20:+.0f} MB")


def cmd_crosscheck(a) -> None:
    from engine.runtime.layerstream import LayerStreamer, stream_generate

    spec = spec_from_config(a.config)
    gdir = Path(a.golden) if a.golden else golden_dir(a.config)
    meta = json.loads((gdir / "manifest.json").read_text())
    ids = sorted(meta["requests"])[: a.n] if not a.ids else a.ids
    goldens = {i: load_golden(gdir / f"{i}.npz") for i in ids}
    t0 = time.time()
    with MemWatch(max_footprint=int(8 * 2**30), max_swap_growth=2**30) as w:
        st = LayerStreamer(spec)
        outs = stream_generate(st, [goldens[i]["prompt_ids"].tolist() for i in ids], meta["max_new_tokens"],
                               prefill_chunk=meta["prefill_chunk"], topk=meta["topk_logits"],
                               progress=lambda t, n: print(f"  step {t}/{n}", flush=True) if t % 16 == 0 else None)
    report = {"generator": "E0-ref (layer streaming, upstream mlx-vlm layers)", "golden": str(gdir.relative_to(REPO_ROOT)),
              "results": {}, "wall_s": time.time() - t0, "layer_load_s": st.load_s, "mem": w.summary().as_dict(),
              **{"run": run_manifest()}}
    for i, o in zip(ids, outs):
        errs = compare(goldens[i], o)
        report["results"][i] = errs or "identical"
        print(f"{i:28s} {'IDENTICAL' if not errs else errs}")
    (gdir / "crosscheck_e0ref.json").write_text(json.dumps(report, indent=1))
    n_ok = sum(v == "identical" for v in report["results"].values())
    print(f"E0-ref agrees with golden on {n_ok}/{len(ids)} prompts")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--config", default="configs/flint.yaml")
    m.add_argument("--mode", default="resident")
    m.add_argument("--split", default="test")
    m.add_argument("--max-new", type=int, default=128)
    m.add_argument("--out")
    m.add_argument("--max-footprint-gb", type=float, default=21.0)
    m.add_argument("--max-swap-growth-gb", type=float, default=1.0)
    c = sub.add_parser("crosscheck")
    c.add_argument("--config", default="configs/flint.yaml")
    c.add_argument("--golden")
    c.add_argument("--n", type=int, default=5)
    c.add_argument("--ids", nargs="*")
    a = ap.parse_args()
    {"make": cmd_make, "crosscheck": cmd_crosscheck}[a.cmd](a)


if __name__ == "__main__":
    main()
