"""The 32k long-context case (S3.9, S3.10): a ~32k-token document, a question about a fact at 31% depth, then a
second turn of the same conversation asking about a fact at 81% depth.

    # reference tokens, logits and routes from the unmodified model, one layer in RAM at a time (E0-ref)
    python -m benchmarks.long_context ref
    # the cached engine on the same conversation
    python -m benchmarks.long_context run --prefill-order layer --repeats 3 --out runs/long_context/layer.jsonl

Turn 1 is compared with the reference: every router choice for the prompt (as a hash), and tokens, top-8 logits and
router choices of the first 128 generated tokens. Turn 2 has no reference; it must find its own fact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from engine.common.memwatch import MemWatch
from engine.common.sysinfo import on_ac_power, run_manifest

REF_TOKENS = 128


def ref_path(config, target: int) -> Path:
    from benchmarks.golden import golden_dir

    return golden_dir(config) / f"long_context_{target}.npz"


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def digest(d: dict) -> dict:
    """What is kept of a run for comparison. The prompt's routes (tens of MB) are kept as hashes."""
    return {"prompt_ids": np.asarray(d["prompt_ids"], np.int32), "tokens": np.asarray(d["tokens"], np.int32),
            "topk_ids": np.asarray(d["topk_ids"], np.int32), "topk_logits": np.asarray(d["topk_logits"], np.float32),
            "decode_experts": np.asarray(d["decode_experts"], np.int16), "decode_weights": np.asarray(d["decode_weights"], np.float32),
            "prefill_experts_sha": np.array(sha(np.asarray(d["prefill_experts"], np.int16))),
            "prefill_weights_sha": np.array(sha(np.asarray(d["prefill_weights"], np.float32)))}


def agreement(ref: dict, g) -> dict:
    """Turn 1 against the reference, over the tokens both produced (a run may end early at end-of-turn)."""
    n = min(len(ref["tokens"]), len(g.tokens))
    same = np.asarray(ref["tokens"][:n]) == np.asarray(g.tokens[:n])
    out = {"compared": n, "first_divergence": int(np.argmin(same)) if not same.all() else None,
           "tokens_equal": bool(same.all()),
           "topk_logits_equal": bool(np.array_equal(ref["topk_ids"][:n], g.topk_ids[:n])
                                     and np.array_equal(ref["topk_logits"][:n], g.topk_logits[:n]))}
    if g.routes:
        _, pe, pw = g.routes["prefill"]
        _, de, dw = g.routes["decode"]
        m = min(n - 1, len(de))
        out["prefill_routes_equal"] = sha(pe) == str(ref["prefill_experts_sha"]) and sha(pw) == str(ref["prefill_weights_sha"])
        out["decode_routes_equal"] = bool(np.array_equal(ref["decode_experts"][:m], de[:m])
                                          and np.array_equal(ref["decode_weights"][:m], dw[:m]))
    return out


def memory_split(eng, kv_bytes: int, peak_footprint: int) -> dict:
    """Peak process footprint by category (spec §5.1). `runtime` is what is left: working memory, buffers, Python."""
    from mlx.utils import tree_flatten

    stage = eng.prefiller.stage.pool if eng.prefiller else None      # its full size: the peak falls into prefill, whatever the budget manager freed later
    d = {"kv": int(kv_bytes), "expert_pool": eng.runtime.pool.nbytes,
         "expert_stage": stage.expert_nbytes * stage.n_slots if stage else 0,
         "non_expert_weights": int(sum(a.nbytes for _, a in tree_flatten(eng.lm.parameters())))}
    d["runtime"] = int(peak_footprint) - sum(d.values())
    d["peak_footprint"] = int(peak_footprint)
    d["resident_experts"] = eng.runtime.cache.counts()["cache"] * eng.runtime.pool.expert_nbytes
    return d


def measured_turn(eng, ids, max_new, *, chunk, guard, kv=None, record=False,
                  stop_on_eos=True) -> tuple[object, dict]:
    from benchmarks.run import cache_delta, cache_snapshot
    from engine.runtime.engine import generate

    c0 = cache_snapshot(eng)
    with MemWatch(**guard) as w:
        g = generate(eng, ids, max_new, prefill_chunk=chunk, record_routes=record, stop_on_eos=stop_on_eos, kv=kv, keep_kv=True)
    m, d = w.summary(), cache_delta(c0, cache_snapshot(eng))
    nb, rt = eng.runtime.pool.expert_nbytes, d["runtime"]
    steps = np.asarray(g.decode_step_s) if g.decode_step_s else np.array([np.nan])
    row = {"new_prompt_tokens": len(ids), "new_tokens": len(g.tokens), "ended": g.hit_eos, "ttft_s": g.ttft_s,
           "tpot_p50_s": float(np.percentile(steps, 50)), "tpot_p95_s": float(np.percentile(steps, 95)),
           "prefill_ssd_bytes": rt.get("prefill_reads", 0) * nb + rt["stage_wasted_bytes"],
           "decode_ssd_bytes": rt.get("decode_reads", 0) * nb, "decode_hit_rate": d["decode"]["hit_rate"],
           "prefill_io_wait_s": rt.get("prefill_io_wait_ns", 0) / 1e9, "prefill_sync_s": rt.get("prefill_sync_ns", 0) / 1e9,
           "stage_busy_s": rt["stage_busy_ns"] / 1e9, "stage_wasted_bytes": rt["stage_wasted_bytes"],
           "stage_layers": rt["stage_layers"], "stage_layers_waited": rt["stage_layers_waited"],
           "wait_mode": eng.runtime.active_wait, "ac_power": on_ac_power(), "mem": m.as_dict(), "INVALID_SWAP": m.invalid_swap,
           "memory_split": memory_split(eng, g.kv_bytes, m.peak_footprint), "routes_recorded": record}
    return g, row


def run_session(eng, tok, case: dict, ref: dict | None, *, max_new, chunk, guard, record=False) -> list[dict]:
    """Both turns of the conversation, as two result rows."""
    from engine.traces.long_prompt import answer_found, turn2_ids

    g1, r1 = measured_turn(eng, case["ids"], max_new, chunk=chunk, guard=guard, record=record)
    text = tok.decode(g1.tokens)
    r1 |= {"turn": 1, "answer_found": answer_found(text, case, 0), "expected": case["answers"][0], "text": text,
           "agreement": agreement(ref, g1) if ref is not None else None}
    g2, r2 = measured_turn(eng, turn2_ids(tok, case, g1.tokens[-1]), max_new, chunk=chunk, guard=guard, kv=g1.kv)
    text = tok.decode(g2.tokens)
    r2 |= {"turn": 2, "answer_found": answer_found(text, case, 1), "expected": case["answers"][1], "text": text, "agreement": None}
    return [r1, r2]


def cmd_ref(a, spec, cfg, case) -> None:
    from engine.runtime.layerstream import LayerStreamer, stream_generate

    t0 = time.time()
    with MemWatch(max_footprint=int(a.max_footprint_gb * 2**30), max_swap_growth=2**30) as w:
        o = stream_generate(LayerStreamer(spec), [case["ids"]], REF_TOKENS, prefill_chunk=cfg["runtime"]["prefill_chunk"],
                            topk=cfg["runtime"]["topk_logits"],
                            progress=lambda t, n: print(f"  token {t}/{n}  {time.time() - t0:.0f} s", flush=True) if t % 16 == 0 else None)[0]
    p = ref_path(a.config, a.tokens)
    np.savez_compressed(p, **digest(o))
    meta = {**run_manifest(), "generator": "E0-ref (layer streaming, upstream mlx-vlm layers)", "model": cfg["model"],
            "prompt_tokens": len(case["ids"]), "wall_s": time.time() - t0, "mem": w.summary().as_dict(),
            **{k: case[k] for k in ("target_tokens", "seed", "lines", "depths", "answers")}}
    p.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {p.name} ({p.stat().st_size / 1e6:.1f} MB) in {meta['wall_s']:.0f} s, peak {w.summary().peak_footprint / 2**30:.2f} GiB")


def cmd_run(a, spec, cfg, case, tok) -> None:
    from benchmarks.run import cached_engine_kwargs, tuned_policy_kw
    from engine.runtime.engine import build_engine, close_engine
    from engine.storage.manifest.build import manifest_path_from_config

    ref = None
    if ref_path(a.config, a.tokens).exists():
        with np.load(ref_path(a.config, a.tokens)) as z:
            ref = {k: z[k] for k in z.files}
        if ref["prompt_ids"].tolist() != case["ids"]:
            raise SystemExit("the reference was made for a different prompt; rerun `ref`")
    else:
        print("no reference file: turn 1 will not be checked", flush=True)
    # the Sprint 2 best cache configuration: TinyLFU, separate phases, packed store
    a.policy, a.policy_kw, a.phase_mode, a.allocation, a.ring_slots = "tinylfu", "tuned", "separate", "global", 256
    if a.budget_gb not in (0.83, 3.3, 8.3):           # budgets without val-tuned parameters: the 3.3 GB ones
        a.policy_kw = json.dumps(tuned_policy_kw("tinylfu", 3.3))
    a.prefetch, a.prefetch_m, a.prefetch_slots, a.packed, a.no_nocache = "none", 8, None, "default", False
    a.events, a.no_early_start, a.io_workers, a.prefill_ahead_min_tokens = False, False, 16, None
    kw = cached_engine_kwargs(a, spec, None)
    kw.pop("predictor_desc")
    top_gb = max(a.budget_gb, 8.3) if a.adaptive else a.budget_gb        # the adaptive budget may grow the cache to 8.3 GB
    limit = top_gb * 1e9 / 2**30 + 8.0 if a.max_footprint_gb is None else a.max_footprint_gb
    guard = {"max_footprint": int(limit * 2**30), "max_swap_growth": 2**30}
    manifest = json.loads(manifest_path_from_config(a.config).read_text())
    with MemWatch(**guard):
        eng = build_engine(spec, "cached", manifest, kv=a.kv, **kw)
    if a.adaptive:
        from engine.runtime.budget import BudgetConfig, BudgetManager

        eng.budget = BudgetManager(eng, BudgetConfig())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    chunk = cfg["runtime"]["prefill_chunk"]
    with open(out, "w") as f:
        f.write(json.dumps({"type": "header", **run_manifest(), "args": vars(a), "model": cfg["model"], "prefill_chunk": chunk,
                            "prompt_tokens": len(case["ids"]), "depths": case["depths"], "has_reference": ref is not None}) + "\n")
        if ref is not None and not a.no_check and a.kv == "bf16":
            # untimed: all REF_TOKENS tokens (past the model's own end of turn) and every route against the reference
            g, r = measured_turn(eng, case["ids"], REF_TOKENS, chunk=chunk, guard=guard, record=True, stop_on_eos=False)
            r |= {"type": "check", "prefill_order": a.prefill_order, "budget_gb": a.budget_gb, "agreement": agreement(ref, g)}
            del g
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"check against the reference: {r['agreement']} peak={r['mem']['peak_footprint'] / 2**30:.2f}GiB "
                  f"swapΔ={r['mem']['swap_delta'] / 2**20:+.0f}MB", flush=True)
        for rep in range(a.repeats):
            for r in run_session(eng, tok, case, ref, max_new=a.max_new, chunk=chunk, guard=guard):
                r = {"type": "turn", "repeat": rep, "prefill_order": a.prefill_order, "budget_gb": a.budget_gb, "kv": a.kv,
                     "adaptive": a.adaptive, "cache_bytes_now": eng.runtime.cfg.capacity_slots * eng.runtime.pool.expert_nbytes, **r}
                f.write(json.dumps(r) + "\n")
                f.flush()
                ag = r["agreement"]
                print(f"[{rep}] turn {r['turn']} new={r['new_prompt_tokens']:5d} ttft={r['ttft_s']:7.2f}s tpot={r['tpot_p50_s'] * 1e3:6.1f}ms "
                      f"ssd={r['prefill_ssd_bytes'] / 1e9:.1f}+{r['decode_ssd_bytes'] / 1e9:.1f}GB peak={r['mem']['peak_footprint'] / 2**30:.2f}GiB "
                      f"kv={r['memory_split']['kv'] / 1e9:.2f}GB swapΔ={r['mem']['swap_delta'] / 2**20:+.0f}MB answer={'ok' if r['answer_found'] else 'WRONG'}"
                      + (f" ref={ag}" if ag else "") + ("  INVALID_SWAP" if r["INVALID_SWAP"] else ""), flush=True)
    if eng.budget is not None:
        out.with_suffix(".budget.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eng.budget.log))
    close_engine(eng)


def main() -> None:
    from transformers import AutoTokenizer

    from engine.adapters.flint.spec import load_model_config, spec_from_config
    from engine.traces.long_prompt import build_case

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("ref", "run"))
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--tokens", type=int, default=32_768, help="prompt length to aim for")
    ap.add_argument("--max-footprint-gb", type=float)
    ap.add_argument("--budget-gb", type=float, default=3.3)
    ap.add_argument("--prefill-order", choices=("chunk", "layer"), default="layer")
    ap.add_argument("--wait-mode", choices=("auto", "block", "warm"), default="auto")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=384, help="per turn; the model thinks before it answers")
    ap.add_argument("--kv", default="bf16", help="KV format (engine/runtime/kv.py); anything else is lossy, so the reference check is skipped")
    ap.add_argument("--adaptive", action="store_true", help="adaptive expert-cache budget (engine/runtime/budget.py), default thresholds")
    ap.add_argument("--no-check", action="store_true", help="skip the untimed full comparison with the reference")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg, spec = load_model_config(a.config), spec_from_config(a.config)
    tok = AutoTokenizer.from_pretrained(str(spec.path))
    case = build_case(tok, a.tokens)
    if a.cmd == "ref":
        a.max_footprint_gb = a.max_footprint_gb or 8.0
        cmd_ref(a, spec, cfg, case)
    else:
        if not a.out:
            ap.error("run needs --out")
        cmd_run(a, spec, cfg, case, tok)


if __name__ == "__main__":
    main()
