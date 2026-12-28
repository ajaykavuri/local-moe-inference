"""End-to-end decode time with and without prefetch from the activation predictor (S3.3). HEAVY: full checkpoint, GPU kept warm.

    python -m benchmarks.latency.activation_ab --split val  --arms none early-4 early-6 after-4 --out runs/act_ab/val.jsonl
    python -m benchmarks.latency.activation_ab --split test --arms none early-6 --rounds 6 --out runs/act_ab/test.jsonl

One engine. Each arm makes a whole pass over the prompts before the next arm starts, and the order of the arms reverses every round, so every
prompt finds the cache as the same sequence of other prompts left it. (Alternating arms within a prompt is wrong: the second one finds the
experts the first just loaded, 23 misses per token instead of 55 at 8.3 GB.) Rounds must be even, so that no arm is first more often. An arm is
`none` or `<early|after>-<M>[-<cutoff>]`. Every run's expert choices and weights are compared with the stored traces; tokens and logits are the golden suite's job.
The predictor's 48 MB of maps are loaded in every arm and are not taken out of the cache budget.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common.memwatch import MemWatch
from common.sysinfo import on_ac_power, run_manifest


def set_arm(rt, arm: str) -> None:
    if arm == "none":
        rt.M = 0
        return
    order, m, *cut = arm.split("-", 2)
    rt.early, rt.M, rt.min_score = order == "early", int(m), float(cut[0]) if cut else -float("inf")


def overlap(rt, tokens: int) -> dict:
    """Decode reads of one request, per token: SSD busy time (union of the reads), layers with a read still running when the router was done."""
    dec = [e for e in rt.events if e[2] == "call" and e[4] == "decode"]
    t0 = dec[0][0]
    iv, busy, end = sorted((r.start_ns, r.end_ns) for r in rt.read_log if r.start_ns >= t0), 0, 0
    for a, b in iv:
        busy += max(0, b - max(a, end))
        end = max(end, b)
    out = {"ssd_busy_ms": busy / 1e6 / tokens, "layers_with_misses": sum(e[8] > 0 for e in dec) / tokens, "layers_late_prefetch": sum(e[9] > 0 for e in dec) / tokens,
           "layers_waited": sum(e[8] > 0 or e[9] > 0 for e in dec) / tokens, "read_gb": sum(r.nbytes for r in rt.read_log if r.start_ns >= t0) / 1e9 / tokens}
    rt.events.clear()
    rt.read_log.clear()
    return out


def main() -> None:
    from transformers import AutoTokenizer

    from adapters.flint.spec import load_model_config, spec_from_config
    from benchmarks.run import ACTIVATION_MAPS, cache_delta, cache_snapshot, tuned_policy_kw
    from cache.manager import CacheConfig
    from cache.sim import load
    from prefetch.activation import EnginePredictor
    from prefetch.offline_eval import sequences
    from runtime.mlx.engine import build_engine, close_engine, generate
    from storage.manifest.build import manifest_path_from_config
    from storage.packer.pack import PackedStore, default_out
    from traces.collect import dataset_dir
    from traces.popularity import prefill_popularity
    from traces.prompts import load_suite, render

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--prompts", type=int, default=6, help="spread evenly over the split")
    ap.add_argument("--budget-gb", type=float, default=3.3)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--timeline", action="store_true", help="record every read (slower): adds the overlap figures, not for timing")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.rounds % 2:
        ap.error("--rounds must be even")
    cfg, spec = load_model_config(a.config), spec_from_config(a.config)
    ids = list(sequences(load(dataset_dir(a.config)), a.split))
    ids = [ids[i] for i in np.linspace(0, len(ids) - 1, min(a.prompts, len(ids))).round().astype(int)]
    suite = {r["id"]: r for r in load_suite()}
    tok = AutoTokenizer.from_pretrained(str(spec.path))
    ms = [int(x.split("-")[1]) for x in a.arms if x != "none"]
    nb = spec.expert_nbytes(spec.moe_layers[0])
    with MemWatch(max_footprint=int((a.budget_gb + 9) * 1e9), max_swap_growth=2**30):
        eng = build_engine(spec, "cached", json.loads(manifest_path_from_config(a.config).read_text()), wait_mode="warm", record_events=a.timeline,
                           store=PackedStore(default_out(a.config), ckpt_path=spec.path, nocache=True), prefill_hot=prefill_popularity(),
                           predictor=EnginePredictor.load(ACTIVATION_MAPS), prefetch_m=max(ms),
                           cache_cfg=CacheConfig(int(a.budget_gb * 1e9 // nb), 256, policy="tinylfu", phase_mode="separate", prefetch_slots=2 * max(ms),
                                                 policy_kw=tuned_policy_kw("tinylfu", a.budget_gb)))
    rt, out = eng.runtime, Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out, "w") as f:
        f.write(json.dumps({"type": "header", **run_manifest(), "args": vars(a), "model": cfg["model"], "prompts": ids}) + "\n")
        for rnd in range(-1, a.rounds):                # round -1 warms the cache up and is thrown away
            for arm in (["none"] if rnd < 0 else a.arms if rnd % 2 == 0 else a.arms[::-1]):
                for rid in ids:
                    set_arm(rt, arm)
                    c0 = cache_snapshot(eng)
                    with MemWatch(max_footprint=int((a.budget_gb + 9) * 1e9), max_swap_growth=2**30) as w:
                        g = generate(eng, render(tok, suite[rid]), a.max_new, prefill_chunk=cfg["runtime"]["prefill_chunk"])
                    with np.load(dataset_dir(a.config) / f"{rid}.npz") as z:
                        n = len(g.routes["decode"][1])
                        assert np.array_equal(z["decode_experts"][:n], g.routes["decode"][1]) and np.array_equal(z["decode_weights"][:n], g.routes["decode"][2]), (rid, arm)
                    tl = overlap(eng.runtime, len(g.decode_step_s)) if a.timeline else None
                    if rnd < 0:
                        continue
                    d, m, n = cache_delta(c0, cache_snapshot(eng)), w.summary(), len(g.decode_step_s)
                    r = {"round": rnd, "id": rid, "arm": arm, "tpot_mean_ms": g.tpot_s * 1e3, "tpot_p50_ms": float(np.median(g.decode_step_s) * 1e3),
                         "tpot_p95_ms": float(np.percentile(g.decode_step_s, 95) * 1e3), "ttft_s": g.ttft_s,
                         "demand_wait_ms": d["runtime"].get("decode_io_wait_ns", 0) / 1e6 / n, "prefetch_wait_ms": d["runtime"].get("decode_prefetch_wait_ns", 0) / 1e6 / n,
                         "gpu_wait_ms": d["runtime"].get("decode_sync_ns", 0) / 1e6 / n, "demand_reads": d["runtime"].get("decode_reads", 0) / n,
                         "prefetch": {k: v / n for k, v in d["prefetch"].items()}, "ac_power": on_ac_power(), "swap_delta": m.swap_delta, "INVALID_SWAP": m.invalid_swap, "overlap": tl}
                    rows.append(r)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
            print(f"round {rnd} done", flush=True)
    close_engine(eng)
    base = {(r["round"], r["id"]): r["tpot_mean_ms"] for r in rows if r["arm"] == "none"}
    for arm in a.arms:
        rs = [r for r in rows if r["arm"] == arm]
        dl = [r["tpot_mean_ms"] - base[r["round"], r["id"]] for r in rs]
        q = lambda k: np.mean([r[k] for r in rs])
        pf = lambda k: np.mean([r["prefetch"][k] for r in rs])
        print(f"{arm:14s} TPOT p50 {np.median([r['tpot_p50_ms'] for r in rs]):5.1f} mean {q('tpot_mean_ms'):5.1f} (vs none {np.mean(dl):+5.1f}, worst {max(dl):+.1f}) | demand wait {q('demand_wait_ms'):4.1f} "
              f"prefetch wait {q('prefetch_wait_ms'):4.1f} gpu {q('gpu_wait_ms'):4.1f} | demand reads {q('demand_reads'):5.1f} issued {pf('issued'):5.1f} used {pf('used'):5.1f} no slot {pf('dropped_no_slot'):.1f} | "
              + (f"overlap { {k: round(float(np.mean([r['overlap'][k] for r in rs])), 2) for k in rs[0]['overlap']} } | " if a.timeline else "") +
              f"experts to fetch by arm position {[round(float(np.mean([r['demand_reads'] + r['prefetch']['used'] for r in rs if r['round'] % 2 == k]))) for k in (0, 1)]} | swap flagged {sum(r['INVALID_SWAP'] for r in rs)}", flush=True)


if __name__ == "__main__":
    main()
