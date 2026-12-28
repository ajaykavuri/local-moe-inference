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
    if ids:  # explicit ids override the split filter; their ORDER is kept (workloads depend on it)
        by_id = {r["id"]: r for r in suite}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"unknown request ids: {missing}")
        return [by_id[i] for i in ids]
    rs = [r for r in suite if split in (None, "all") or r["split"] == split]
    return rs[:limit] if limit else rs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--mode", choices=("resident", "offload", "offload-fill", "cached"), required=True)
    ap.add_argument("--budget-gb", type=float, default=0.0, help="offload-fill / cached expert budget (1e9 bytes)")
    # cached mode (Sprint 2)
    ap.add_argument("--policy", default="lru")
    ap.add_argument("--policy-kw", default="{}", help="policy kwargs as JSON, or 'tuned' (configs/cache_tuned.json)")
    ap.add_argument("--phase-mode", choices=("shared", "separate"), default="shared")
    ap.add_argument("--allocation", choices=("global", "per_layer"), default="global")
    ap.add_argument("--ring-slots", type=int, default=256)
    ap.add_argument("--prefetch", default="none", choices=("none", "unigram", "spatial", "temporal", "combined", "trigram", "activation"))
    ap.add_argument("--prefetch-m", type=int, default=8)
    ap.add_argument("--prefetch-slots", type=int, help="default 2 x prefetch-m")
    ap.add_argument("--prefetch-min-score", default="tuned",
                    help="confidence cutoff on predicted membership, or 'tuned' (configs/prefetch_tuned.json, val-chosen)")
    ap.add_argument("--packed", nargs="?", const="default", help="read experts from the packed store (path or default)")
    ap.add_argument("--io-workers", type=int, default=16)
    ap.add_argument("--no-early-start", action="store_true", help="do not launch a layer's GPU work before the next sync "
                    "(how H2.1 ran; default is early start)")
    ap.add_argument("--wait-mode", choices=("auto", "block", "warm"), default="auto",
                    help="warm: keep the GPU busy with throwaway kernels while decode waits for reads (faster, ~2.8x the energy); "
                    "auto: warm on AC power, block on battery, resolved per request and recorded in every row")
    ap.add_argument("--events", action="store_true", help="write the prefetch/cache event stream next to --out")
    ap.add_argument("--prefill-order", choices=("chunk", "layer"),
                    help="layer (default in cached mode): all chunks through each layer, with two whole-layer staging buffers "
                    "(0.7 GB); chunk: each chunk through all layers (the only order of the other modes, and of Sprint 2)")
    ap.add_argument("--prefill-ahead-min-tokens", type=int, help="layer order: read ahead only for prompts at least this long")
    ap.add_argument("--prefill-chunk", type=int, help="override runtime.prefill_chunk")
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
    if a.prefill_order is None:
        a.prefill_order = "layer" if a.mode == "cached" else "chunk"
    if a.max_footprint_gb is None:
        # offload-fill / cached hold up to budget_gb of experts on top of the ~2 GiB E1 working set
        # (cached also preallocates the ring + prefetch slots).
        extra = (a.ring_slots + (a.prefetch_slots or 2 * a.prefetch_m)) * 1.4e-3 if a.mode == "cached" else 0.0
        extra += 512 * 1.4e-3 if a.prefill_order == "layer" else 0.0
        a.max_footprint_gb = {"resident": 21.0, "offload-fill": (a.budget_gb or 0) + 4.0,
                              "cached": (a.budget_gb or 0) * 1e9 / 2**30 + extra + 4.0}.get(a.mode, 8.0)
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
    chunk = a.prefill_chunk or cfg["runtime"]["prefill_chunk"]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.cache == "cold":
        evict_checkpoint(spec.path)
    extra = cached_engine_kwargs(a, spec, manifest) if a.mode == "cached" else {}
    predictor_desc = extra.pop("predictor_desc", None)
    with MemWatch(**guard) as load_watch:
        eng = build_engine(spec, a.mode, manifest, nocache=not a.no_nocache, budget_bytes=int(a.budget_gb * 1e9), **extra)
    header = {"type": "header", **run_manifest(), "args": vars(a), "model": cfg["model"], "prefill_chunk": chunk,
              "load_s": eng.load_s, "load_mem": load_watch.summary().as_dict(), "n_requests": len(reqs)}
    if eng.runtime is not None:
        header["cache_cfg"] = {k: v for k, v in vars(eng.runtime.cfg).items() if k != "layer_weights"}
        header["pool_bytes"] = eng.runtime.pool.nbytes
        header["stage_bytes"] = eng.prefiller.stage.pool.nbytes if eng.prefiller else 0
        header["store"] = type(eng.store).__name__
        header["predictor"] = predictor_desc
    ev_f = open(out.with_suffix(".events.jsonl"), "w") if a.events and eng.runtime is not None else None
    with open(out, "w") as f:
        f.write(json.dumps(header) + "\n")
        for rep in range(a.repeats):
            for r in reqs:
                ids = render(tok, r)
                if a.cache == "cold":
                    evict_checkpoint(spec.path)
                s0 = dict(eng.stats.as_dict())
                c0 = cache_snapshot(eng)
                mx.reset_peak_memory()
                with MemWatch(**guard) as w:
                    t0 = time.perf_counter()
                    g = generate(eng, ids, a.max_new, prefill_chunk=chunk, record_routes=False)
                    wall = time.perf_counter() - t0
                m = w.summary()
                s1 = eng.stats.as_dict()
                delta = {k: s1[k] - s0[k] for k in s1 if isinstance(s1[k], (int, float))}
                cdelta = cache_delta(c0, cache_snapshot(eng))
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
                if cdelta is not None:
                    row["cache"] = a.cache
                    row["cache_stats"] = cdelta
                    row["wait_mode"], row["prefetch_on"] = eng.runtime.active_wait, eng.runtime.prefetch_on
                    row["resident_expert_bytes"] = eng.runtime.cache.counts()["cache"] * eng.runtime.pool.expert_nbytes
                    if ev_f is not None:
                        write_events(ev_f, eng, r["id"], rep)
                f.write(json.dumps(row) + "\n")
                f.flush()
                hit = (f" dec-hit={cdelta['decode']['hit_rate']:.3f}" if cdelta and cdelta["decode"]["accesses"] else "")
                print(f"[{rep}] {r['id']:28s} p={len(ids):5d} ttft={g.ttft_s:7.2f}s tpot={g.tpot_s*1e3:7.1f}ms "
                      f"peak={m.peak_footprint/2**30:5.2f}GiB swapΔ={m.swap_delta/2**20:+.0f}MB {m.worst_pressure}{hit}"
                      + ("  INVALID_SWAP" if m.invalid_swap else ""), flush=True)
    if ev_f is not None:
        ev_f.close()
    from runtime.mlx.engine import close_engine

    close_engine(eng)


# ----------------------------------------------------------------------------- cached-mode helpers
def cached_engine_kwargs(a, spec, manifest) -> dict:
    from cache.manager import CacheConfig
    from cache.sim import layer_weights_from_traces, load
    from traces.collect import dataset_dir

    nb = spec.expert_nbytes(spec.moe_layers[0])
    pf_slots = (a.prefetch_slots or 2 * a.prefetch_m) if a.prefetch != "none" else 0
    weights = None
    if a.allocation == "per_layer":
        weights = layer_weights_from_traces(load(dataset_dir(a.config)))
    policy_kw = tuned_policy_kw(a.policy, a.budget_gb) if a.policy_kw == "tuned" else json.loads(a.policy_kw)
    a.policy_kw_resolved = policy_kw
    cfg = CacheConfig(int(a.budget_gb * 1e9 // nb), a.ring_slots, policy=a.policy, policy_kw=policy_kw,
                      allocation=a.allocation, layer_weights=weights, phase_mode=a.phase_mode, prefetch_slots=pf_slots)
    kw = {"cache_cfg": cfg, "io_workers": a.io_workers, "record_events": a.events, "prefetch_m": a.prefetch_m,
          "overlap": not a.no_early_start, "wait_mode": a.wait_mode, "prefill_order": a.prefill_order,
          "prefill_ahead_min_tokens": a.prefill_ahead_min_tokens}
    if a.prefill_order == "layer":
        from traces.popularity import prefill_popularity

        kw["prefill_hot"] = prefill_popularity()
    if a.prefetch != "none":
        if a.prefetch_min_score == "tuned":
            from common.sysinfo import REPO_ROOT

            t = json.loads((REPO_ROOT / "configs/prefetch_tuned.json").read_text())["tiers"]
            kw["prefetch_min_score"] = float(t[a.prefetch]["min_score"]) if a.prefetch in t else -float("inf")
        else:
            kw["prefetch_min_score"] = float(a.prefetch_min_score)
        a.prefetch_min_score_resolved = kw["prefetch_min_score"]
    if a.prefetch == "activation":
        from prefetch.activation import EnginePredictor

        kw["predictor"], kw["predictor_desc"] = EnginePredictor.load(ACTIVATION_MAPS), {"tier": "activation", "trained_on": "train split"}
    elif a.prefetch != "none":
        kw["predictor"], kw["predictor_desc"] = trained_predictor(a.config, a.prefetch, spec)
    if a.packed:
        from storage.packer.pack import PackedStore, default_out

        path = default_out(a.config) if a.packed == "default" else Path(a.packed)
        kw["store"] = PackedStore(path, ckpt_path=spec.path, nocache=not a.no_nocache)
    pd = kw.pop("predictor_desc", None)
    kw["predictor_desc"] = pd
    return kw


ACTIVATION_MAPS = Path(__file__).resolve().parent.parent / "runs/activation_maps.npz"       # written by prefetch.activation_eval


def tuned_policy_kw(policy: str, budget_gb: float) -> dict:
    """Policy parameters chosen on the VAL split by `python -m cache.tune` for this budget."""
    from common.sysinfo import REPO_ROOT

    t = json.loads((REPO_ROOT / "configs/cache_tuned.json").read_text())["budgets"]
    key = min(t, key=lambda k: abs(float(k) - budget_gb))
    if abs(float(key) - budget_gb) > 1e-6:
        raise SystemExit(f"no tuned parameters for {budget_gb} GB (tuned: {sorted(t)}); run cache.tune")
    return t[key][policy]["policy_kw"]


def trained_predictor(config, tier: str, spec):
    """Fit on the TRAIN split with the hyperparameters chosen on VAL by prefetch.offline_eval."""
    from cache.sim import load
    from common.sysinfo import REPO_ROOT
    from prefetch.ngram import NgramConfig, NgramPredictor
    from prefetch.offline_eval import sequences
    from traces.collect import dataset_dir

    best = {}
    p = REPO_ROOT / "reports/data/sprint2_predictor_offline.json"
    if p.exists():
        best = json.loads(p.read_text()).get("best_params", {})
    kw = {"spatial": best.get("spatial", {}), "temporal": best.get("temporal", {}), "combined": best.get("combined", {}),
          "trigram": best.get("trigram", {}), "unigram": {}}[tier]
    ds = load(dataset_dir(config))
    pred = NgramPredictor(ds.num_experts, len(ds.moe_layers), NgramConfig(tier=tier, **kw))
    pred.fit(list(sequences(ds, "train").values()))
    return pred, {"tier": tier, "params": kw, "trained_on": "train split"}


def cache_snapshot(eng):
    if eng.runtime is None:
        return None
    rt = eng.runtime
    flat = {k: v for k, v in rt.stats.as_dict().items() if isinstance(v, (int, float))}
    for ph, d in rt.stats.per_phase.items():       # per-phase timers (decode-only stall for S2.7)
        for k, v in d.items():
            flat[f"{ph}_{k}"] = v
    return {"phases": {p: dict(s.__dict__) for p, s in rt.cache.stats.items()}, "prefetch": dict(rt.cache.prefetch),
            "rt": flat}


def cache_delta(a, b):
    if a is None:
        return None
    out = {}
    for p in b["phases"]:
        d = {k: b["phases"][p][k] - a["phases"][p][k] for k in b["phases"][p]}
        d["hit_rate"] = (d["hits"] + d["ring_hits"] + d["prefetch_hits"]) / d["accesses"] if d["accesses"] else None
        out[p] = d
    out["prefetch"] = {k: b["prefetch"][k] - a["prefetch"][k] for k in b["prefetch"]}
    out["runtime"] = {k: b["rt"][k] - a["rt"].get(k, 0) for k in b["rt"]}
    return out


def write_events(f, eng, rid, rep) -> None:
    """Event stream (spec §12.1, second list): cache events from SlotCache + per-read I/O records."""
    rt = eng.runtime
    E = rt.E
    for ev in rt.events or []:
        t_ns, t_logical, kind, key, *rest = ev
        layer, expert = divmod(key, E)
        f.write(json.dumps({"req": rid, "rep": rep, "t_ns": t_ns, "t": t_logical, "event": kind, "layer": layer,
                            "expert": expert, "detail": [str(x) for x in rest]}) + "\n")
    for r in rt.read_log or []:
        f.write(json.dumps({"req": rid, "rep": rep, "event": "read", "kind": r.kind, "layer": r.layer, "expert": r.expert,
                            "submit_ns": r.submit_ns, "start_ns": r.start_ns, "end_ns": r.end_ns, "bytes": r.nbytes}) + "\n")
    if rt.events is not None:
        rt.events.clear()
    if rt.read_log is not None:
        rt.read_log.clear()


if __name__ == "__main__":
    main()
