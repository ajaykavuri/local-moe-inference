"""Quality, memory and speed of compressed KV on the real model (S3.4), judged by configs/tolerances.yaml.

    python -m benchmarks.kv_quality --out runs/h3_kv          # HEAVY: full checkpoint

Per KV format, on ONE engine (same expert cache, same prompts; only the KV format changes between passes):
  perplexity   teacher-forced, the first 32,768 tokens of the WikiText-2 test split as one context; also the share of positions
               whose most likely next token is the same as with BF16
  retrieval    documents of 4k, 16k and 32k tokens with eight hidden access codes; one conversation per document asks for all eight
  greedy       128 free-running tokens on the five benchmark prompts, compared with the golden (BF16) tokens
The engine is bit-exact with the fully resident model, so quality figures do not depend on expert offloading. Attention time without any
expert work is measured separately by benchmarks/latency/kv_attention.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from common.memwatch import MemWatch
from common.sysinfo import REPO_ROOT, on_ac_power, run_manifest

PRESETS = ("bf16", "int8", "int4", "tq4", "tq4k3v", "int4+swa")
LENGTHS = (4096, 16384, 32768)
BANDS = ((0, 4096), (4096, 16384), (16384, 32768))


def wikitext_ids(tok, n: int) -> list[int]:
    """Cached outside the repo, so that the measuring process does not carry the `datasets` library and the whole text in memory."""
    cache = Path.home() / f".cache/moe_inference/wikitext2_test_{n}.npy"
    if cache.exists():
        return np.load(cache).tolist()
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok.encode("".join(ds["text"]), add_special_tokens=False)
    if len(ids) < n:
        raise SystemExit(f"WikiText-2 test has only {len(ids)} tokens")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, np.asarray(ids[:n], np.int32))
    return ids[:n]


def verdict(summary: dict, base: dict, limits: dict) -> list[str]:
    """Reasons to reject a format (empty = accepted). `summary` / `base`: {"ppl", "top1", "correct": [bool, ...]}."""
    why = []
    inc = summary["ppl"] / base["ppl"] - 1
    if not inc <= limits["max_perplexity_increase"]:
        why.append(f"perplexity {100 * inc:+.2f}%")
    if not summary["top1"] >= limits["min_top1_agreement"]:
        why.append(f"top-1 agreement {100 * summary['top1']:.2f}%")
    if len(summary["correct"]) != len(base["correct"]):
        raise ValueError("different retrieval questions")
    lost = sum(b and not s for s, b in zip(summary["correct"], base["correct"]))
    if lost > limits["max_extra_retrieval_failures"]:
        why.append(f"{lost} retrieval answers lost")
    return why


def perplexity(eng, ids, chunk) -> tuple[dict, np.ndarray, np.ndarray]:
    from runtime.mlx.engine import score

    t0 = time.perf_counter()
    nll, top = score(eng, ids, prefill_chunk=chunk)
    row = {"tokens": len(ids), "chunk": chunk, "ppl": float(np.exp(nll.mean(dtype=np.float64))), "wall_s": time.perf_counter() - t0,
           "ppl_bands": {f"{a}-{b}": float(np.exp(nll[a:b].mean(dtype=np.float64))) for a, b in BANDS if a < len(nll)}}
    return row, nll, top


def retrieval(eng, tok, case, *, max_new, chunk) -> list[dict]:
    """All eight questions as one conversation; the document is processed once."""
    from runtime.mlx.engine import generate
    from traces.long_prompt import ASK, answer_found, follow_up, turn2_ids

    order = [ASK[0]] + [j for j in range(len(case["codes"])) if j != ASK[0]]
    rows, kv, last = [], None, None
    for t, j in enumerate(order):
        q = follow_up(case, j)
        ids = case["ids"] if t == 0 else turn2_ids(tok, q, last)
        g = generate(eng, ids, max_new, prefill_chunk=chunk, record_routes=False, stop_on_eos=True, kv=kv, keep_kv=True)
        kv, last, text = g.kv, g.tokens[-1], tok.decode(g.tokens)
        rows.append({"target_tokens": case["target_tokens"], "turn": t, "warehouse": j, "correct": answer_found(text, q, 0), "ended": g.hit_eos,
                     "expected": q["answers"][0], "text": text, "new_tokens": len(g.tokens), "ttft_s": g.ttft_s, "kv_bytes": g.kv_bytes,
                     "tpot_p50_s": float(np.median(g.decode_step_s)) if g.decode_step_s else None})
    return rows


def greedy(eng, golden: dict, chunk) -> list[dict]:
    from runtime.mlx.engine import generate

    rows = []
    for rid, g in golden.items():
        o = generate(eng, g["prompt_ids"].tolist(), len(g["tokens"]), prefill_chunk=chunk, record_routes=False)
        same = np.asarray(o.tokens) == g["tokens"]
        rows.append({"id": rid, "tokens": len(same), "first_divergence": None if same.all() else int(np.argmin(same))})
    return rows


def main() -> None:
    from transformers import AutoTokenizer

    from adapters.flint.spec import load_model_config, spec_from_config
    from benchmarks.correctness.golden import golden_dir, load_golden
    from benchmarks.run import tuned_policy_kw
    from cache.manager import CacheConfig
    from runtime.mlx.engine import build_engine, close_engine
    from runtime.mlx.kv import resolve
    from storage.manifest.build import manifest_path_from_config
    from storage.packer.pack import PackedStore, default_out
    from traces.long_prompt import build_case
    from traces.popularity import prefill_popularity

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--presets", nargs="*", default=list(PRESETS))
    ap.add_argument("--ppl-only", nargs="*", default=["int4+swa"], help="presets that get the perplexity pass only")
    ap.add_argument("--budget-gb", type=float, default=3.3)
    ap.add_argument("--wait-mode", choices=("auto", "block", "warm"), default="warm",
                    help="warm by default, so that the power source does not change how decode waits for reads")
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--dry-run", action="store_true", help="prepare every input, do not load the model")
    ap.add_argument("--out", required=True, help="directory")
    a = ap.parse_args()
    if a.presets[0] != "bf16":
        ap.error("bf16 must come first: everything is compared with it")
    cfg, spec = load_model_config(a.config), spec_from_config(a.config)
    chunk = cfg["runtime"]["prefill_chunk"]
    tok = AutoTokenizer.from_pretrained(str(spec.path))
    wiki = wikitext_ids(tok, 32_768)
    cases = [build_case(tok, n) for n in LENGTHS]
    golden = {i: load_golden(golden_dir(a.config) / f"{i}.npz") for i in cfg["benchmark"]["ids"]}
    for p in a.presets:
        resolve(p)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    head = {"type": "header", **run_manifest(), "args": vars(a), "model": cfg["model"], "ac_power": on_ac_power(),
            "wikitext_ids_sha256": hashlib.sha256(np.asarray(wiki, np.int32).tobytes()).hexdigest()}
    print(f"wikitext {len(wiki)} tokens, documents {[len(c['ids']) for c in cases]}, golden prompts {len(golden)}", flush=True)
    if a.dry_run:
        return
    nb = spec.expert_nbytes(spec.moe_layers[0])
    guard = {"max_footprint": int(a.budget_gb * 1e9 + 8 * 2**30), "max_swap_growth": 2**30}
    eng = build_engine(spec, "cached", json.loads(manifest_path_from_config(a.config).read_text()), wait_mode=a.wait_mode, prefill_hot=prefill_popularity(),
                       store=PackedStore(default_out(a.config), ckpt_path=spec.path, nocache=True),
                       cache_cfg=CacheConfig(int(a.budget_gb * 1e9 // nb), 256, policy="tinylfu", phase_mode="separate",
                                             policy_kw=tuned_policy_kw("tinylfu", 3.3)))
    base_top = None
    with open(out / "results.jsonl", "w") as f:
        def put(kind, preset, row, mem):
            f.write(json.dumps({"type": kind, "kv": preset, **row, "mem": mem.as_dict(), "INVALID_SWAP": mem.invalid_swap,
                                "ac_power": on_ac_power()}) + "\n")
            f.flush()

        f.write(json.dumps(head) + "\n")
        for p in a.presets:
            eng.kv = resolve(p)
            # the control: BF16 with another chunk size changes nothing but floating-point rounding
            for c in ((chunk, 384) if p == "bf16" else (chunk,)):
                with MemWatch(**guard) as w:
                    row, nll, top = perplexity(eng, wiki, c)
                if base_top is None:
                    base_top = top
                row["top1_vs_bf16"] = float((top == base_top).mean())
                np.savez_compressed(out / f"ppl_{p}_{c}.npz", nll=nll, top=top)
                put("perplexity", p, row, w.summary())
                print(f"{p:9s} chunk {c}: ppl {row['ppl']:.4f} top-1 {row['top1_vs_bf16']:.4f} {row['wall_s']:.0f} s, peak {w.summary().peak_footprint / 2**30:.2f} GiB "
                      f"swapΔ {w.summary().swap_delta / 2**20:+.0f} MB", flush=True)
            if p in a.ppl_only:
                continue
            for case in cases:
                with MemWatch(**guard) as w:
                    rows = retrieval(eng, tok, case, max_new=a.max_new, chunk=chunk)
                for r in rows:
                    put("retrieval", p, r, w.summary())
                print(f"{p:9s} {case['target_tokens']:6d} tokens: {sum(r['correct'] for r in rows)}/{len(rows)} right, ttft {rows[0]['ttft_s']:.1f} s, "
                      f"tpot {np.median([r['tpot_p50_s'] for r in rows]) * 1e3:.0f} ms, kv {rows[0]['kv_bytes'] / 1e6:.0f} MB, "
                      f"peak {w.summary().peak_footprint / 2**30:.2f} GiB swapΔ {w.summary().swap_delta / 2**20:+.0f} MB", flush=True)
            with MemWatch(**guard) as w:
                rows = greedy(eng, golden, chunk)
            for r in rows:
                put("greedy", p, r, w.summary())
            print(f"{p:9s} greedy: first difference at {[r['first_divergence'] for r in rows]}", flush=True)
    close_engine(eng)


if __name__ == "__main__":
    main()
