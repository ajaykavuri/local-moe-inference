"""End-to-end decode time with prefetch several layers ahead. HEAVY: full checkpoint, GPU kept warm. Design as in activation_ab.py.

    python -m benchmarks.latency.lookahead_ab --split val --arms none early-6 look-0.4,0.4-6-3-16 --out runs/look_ab/val.jsonl

Arms: `none`; `early-<M>[-<readers>]` = the engine's one-layer prefetch (submission order, 16 readers unless given, 2M slots on top of the
cache, as in activation_ab); `look-<cut,cut,...>-<M>-<readers>-<slots>` = one cutoff per horizon, at most M per layer. A look arm pays for what it needs beyond
early-6: its slots beyond 12 and its maps beyond the first horizon are taken out of the expert cache, which is resized between passes.
Every arm makes whole passes over the prompts, the order reverses every round. Expert choices and weights of every run are checked against the traces.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common.memwatch import MemWatch
from common.sysinfo import on_ac_power, run_manifest

LOOKAHEAD_MAPS = Path(__file__).resolve().parents[2] / "runs/lookahead_maps.npz"       # written by prefetch.lookahead_eval
MAP_BYTES = 47 * 256 * 2048 * 2


def parse(arm: str) -> dict:
    kind, *a = arm.split("-")
    if kind == "none":
        return {"kind": kind, "slots": 0, "extra": 0, "H": 0}
    if kind == "early":
        return {"kind": kind, "m": int(a[0]), "readers": int(a[1]) if len(a) > 1 else 16, "slots": 2 * int(a[0]), "extra": 0, "H": 1}
    if kind != "look" or len(a) != 4:
        raise ValueError(arm)
    cuts = tuple(float(c) for c in a[0].split(","))
    slots = int(a[3])
    return {"kind": kind, "cuts": cuts, "m": int(a[1]), "readers": int(a[2]), "slots": slots, "H": len(cuts), "extra": max(0, slots - 12) * 1_376_256 + (len(cuts) - 1) * MAP_BYTES}


class Arms:
    """Switches one engine between settings. All predictors stay loaded; the cache size is what each arm could afford."""

    def __init__(self, eng, arms: list[str], near, capacity: int):
        from prefetch.activation import LookaheadPredictor
        from storage.io.aio import IOPool, PriorityIOPool

        self.rt, self.cap, self.near, self.fifo = eng.runtime, capacity, near, eng.runtime.io
        self.set = {a: parse(a) for a in arms}
        look = [p for p in self.set.values() if p["kind"] == "look"]
        top = self.rt.spec.top_k
        self.preds = {H: LookaheadPredictor.load(LOOKAHEAD_MAPS, cuts=(0.5,) * H, m=8, top_k=top) for H in {p["H"] for p in look}}
        self.ios = {n: PriorityIOPool(self.rt.store, self.rt.pool.host, workers=n) for n in {p["readers"] for p in look}}
        self.fifos = {n: IOPool(self.rt.store, self.rt.pool.host, workers=n) for n in {p["readers"] for p in self.set.values() if p["kind"] == "early"} - {16}}

    def use(self, arm: str) -> None:
        rt, p = self.rt, self.set[arm]
        rt._drain()
        rt.cache.release()
        want = self.cap - -(-p["extra"] // rt.pool.expert_nbytes)
        rt.cache.prefetch_limit = p["slots"]
        if want != rt.cfg.capacity_slots:
            rt.resize(want)
        rt.look = p["kind"] == "look"
        if rt.look:
            rt.predictor, rt.io = self.preds[p["H"]], self.ios[p["readers"]]
            rt.predictor.cuts, rt.predictor.m = p["cuts"], p["m"]
        else:
            rt.predictor, rt.io = self.near, self.fifos.get(p.get("readers"), self.fifo)
        rt.M, rt.early, rt.min_score = p.get("m", 0), True, -float("inf")

    def close(self) -> None:
        self.rt._drain()
        self.rt.io, self.rt.look = self.fifo, False
        for io in [*self.ios.values(), *self.fifos.values()]:
            io.close()


def main() -> None:
    from transformers import AutoTokenizer

    from adapters.flint.spec import load_model_config, spec_from_config
    from benchmarks.latency.activation_ab import overlap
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
    slots = max([parse(x)["slots"] for x in a.arms] + [12])
    cap = int(a.budget_gb * 1e9 // spec.expert_nbytes(spec.moe_layers[0]))
    guard = dict(max_footprint=min(int((a.budget_gb + 7) * 1e9), 13 * 10**9) if a.budget_gb < 5 else 13 * 10**9, max_swap_growth=2**30)
    with MemWatch(**guard):
        near = EnginePredictor.load(ACTIVATION_MAPS)
        eng = build_engine(spec, "cached", json.loads(manifest_path_from_config(a.config).read_text()), wait_mode="warm", record_events=a.timeline,
                           store=PackedStore(default_out(a.config), ckpt_path=spec.path, nocache=True), prefill_hot=prefill_popularity(),
                           predictor=near, prefetch_m=6,
                           cache_cfg=CacheConfig(cap, 256, policy="tinylfu", phase_mode="separate", prefetch_slots=slots, policy_kw=tuned_policy_kw("tinylfu", a.budget_gb)))
        arms = Arms(eng, a.arms, near, cap)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, peak = [], 0
    with open(out, "w") as f:
        f.write(json.dumps({"type": "header", **run_manifest(), "args": vars(a), "model": cfg["model"], "prompts": ids, "arms": arms.set}) + "\n")
        for rnd in range(-1, a.rounds):                # round -1 warms the cache up and is thrown away
            for arm in ([a.arms[0]] if rnd < 0 else a.arms if rnd % 2 == 0 else a.arms[::-1]):
                arms.use(arm)
                for rid in ids:
                    c0 = cache_snapshot(eng)
                    with MemWatch(**guard) as w:
                        g = generate(eng, render(tok, suite[rid]), a.max_new, prefill_chunk=cfg["runtime"]["prefill_chunk"])
                    with np.load(dataset_dir(a.config) / f"{rid}.npz") as z:
                        n = len(g.routes["decode"][1])
                        assert np.array_equal(z["decode_experts"][:n], g.routes["decode"][1]) and np.array_equal(z["decode_weights"][:n], g.routes["decode"][2]), (rid, arm)
                    tl = overlap(eng.runtime, len(g.decode_step_s)) if a.timeline else None
                    if rnd < 0:
                        continue
                    d, m, n = cache_delta(c0, cache_snapshot(eng)), w.summary(), len(g.decode_step_s)
                    peak = max(peak, m.peak_footprint)
                    r = {"round": rnd, "id": rid, "arm": arm, "tpot_mean_ms": g.tpot_s * 1e3, "tpot_p50_ms": float(np.median(g.decode_step_s) * 1e3),
                         "tpot_p95_ms": float(np.percentile(g.decode_step_s, 95) * 1e3), "ttft_s": g.ttft_s,
                         "demand_wait_ms": d["runtime"].get("decode_io_wait_ns", 0) / 1e6 / n, "prefetch_wait_ms": d["runtime"].get("decode_prefetch_wait_ns", 0) / 1e6 / n,
                         "gpu_wait_ms": d["runtime"].get("decode_sync_ns", 0) / 1e6 / n, "demand_reads": d["runtime"].get("decode_reads", 0) / n,
                         "decode_prefetch_gb": d["runtime"].get("prefetch_bytes", 0) / 1e9 / n, "cache_slots": eng.runtime.cfg.capacity_slots,
                         "prefetch": {k: v / n for k, v in d["prefetch"].items()}, "ac_power": on_ac_power(), "swap_delta": m.swap_delta, "INVALID_SWAP": m.invalid_swap,
                         "peak_footprint": m.peak_footprint, "overlap": tl}
                    rows.append(r)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
            print(f"round {rnd} done", flush=True)
    arms.close()
    close_engine(eng)
    summarize(rows, a.arms)
    print(f"peak footprint {peak / 1e9:.1f} GB")


def summarize(rows: list[dict], arms: list[str], ref: str = "early-6") -> dict:
    """Mean difference to `ref` over prompts (each prompt's rounds averaged first), 95% interval resampling prompts. Swap-flagged runs left out."""
    bad = {(r["round"], r["id"]) for r in rows if r["INVALID_SWAP"]}
    ids, out = list(dict.fromkeys(r["id"] for r in rows)), {}
    per = {arm: np.array([np.mean([r["tpot_mean_ms"] for r in rows if r["arm"] == arm and r["id"] == i and (r["round"], i) not in bad]) for i in ids]) for arm in arms}
    base = per.get(ref, per[arms[0]])
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm and (r["round"], r["id"]) not in bad]
        q, pf = lambda k: float(np.mean([r[k] for r in rs])), lambda k: float(np.mean([r["prefetch"][k] for r in rs]))
        d = per[arm] - base
        ci = np.percentile(d[np.random.default_rng(0).integers(0, len(d), (4000, len(d)))].mean(1), (2.5, 97.5))
        nb = 1_376_256 / 1e9
        out[arm] = {"tpot_mean_ms": q("tpot_mean_ms"), "tpot_p50_ms": float(np.median([r["tpot_p50_ms"] for r in rs])), "tpot_p95_ms": float(np.median([r["tpot_p95_ms"] for r in rs])),
                    "vs_ref_ms": float(d.mean()), "vs_ref_ci": ci.tolist(), "vs_ref_pct": float(100 * d.mean() / base.mean()), "prompts_faster": int((d < 0).sum()), "prompts": len(ids),
                    "demand_wait_ms": q("demand_wait_ms"), "prefetch_wait_ms": q("prefetch_wait_ms"), "gpu_wait_ms": q("gpu_wait_ms"), "demand_reads": q("demand_reads"),
                    "prefetch_reads": q("decode_prefetch_gb") / nb, "used": pf("used"), "to_fetch": q("demand_reads") + pf("used"), "cache_slots": rs[0]["cache_slots"], "runs": len(rs),
                    "swap_flagged": sum(r["INVALID_SWAP"] for r in rows if r["arm"] == arm)}
        o = out[arm]
        print(f"{arm:28s} TPOT mean {o['tpot_mean_ms']:5.1f} p50 {o['tpot_p50_ms']:5.1f} p95 {o['tpot_p95_ms']:5.1f} vs {ref} {o['vs_ref_ms']:+5.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] ({o['vs_ref_pct']:+.1f}%), "
              f"faster {o['prompts_faster']}/{len(ids)} | wait {o['demand_wait_ms']:4.1f}+{o['prefetch_wait_ms']:4.1f} gpu {o['gpu_wait_ms']:4.1f} | own reads {o['demand_reads']:5.1f} prefetched {o['prefetch_reads']:5.1f} "
              f"used {o['used']:5.1f} to fetch {o['to_fetch']:.0f} | by position {[round(float(np.mean([r['tpot_mean_ms'] for r in rs if r['round'] % 2 == k])), 1) for k in (0, 1)]} | swap {o['swap_flagged']}"
              + (f" | overlap { {k: round(float(np.mean([r['overlap'][k] for r in rs])), 2) for k in rs[0]['overlap']} }" if rs[0]["overlap"] else ""), flush=True)
    return out


def combine(files: list[str], out: str) -> None:
    """Pool sessions with the same arms and prompts: python -c "from benchmarks.latency.lookahead_ab import combine; combine([...], out)"."""
    rows, heads = [], []
    for i, f in enumerate(files):
        head, *rs = [json.loads(x) for x in Path(f).read_text().splitlines()]
        heads.append(head)
        rows += [{**r, "round": r["round"] + 100 * i} for r in rs]
    assert len({json.dumps([h["prompts"], h["args"]["arms"], h["args"]["budget_gb"]]) for h in heads}) == 1
    refs = [r for r in ("early-6", "early-6-2") if r in heads[0]["args"]["arms"]]       # the engine as it is; the same with two readers
    res = {f"vs {r}": summarize(rows, heads[0]["args"]["arms"], r) for r in refs}
    Path(out).write_text(json.dumps({"files": files, "budget_gb": heads[0]["args"]["budget_gb"], **res}, indent=1) + "\n")


if __name__ == "__main__":
    main()
