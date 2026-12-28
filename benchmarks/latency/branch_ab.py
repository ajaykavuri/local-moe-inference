"""End-to-end decode time of the Sprint 4 decode-loop options on top of prefetch early-6. HEAVY: full checkpoint, GPU kept warm.

    python -m benchmarks.latency.branch_ab --split val  --rounds 2 --arms base spec queue mb queue+mb spec+queue+mb --out runs/branch_ab/val_3.3.jsonl
    python -m benchmarks.latency.branch_ab --split test --rounds 6 --prompts 20 --arms base spec+queue+mb --budget-gb 8.3 --out runs/branch_ab/test_8.3.jsonl
    python -m benchmarks.latency.branch_ab --summarize runs/branch_ab/test_8.3.jsonl

Same design as activation_ab: one engine, whole passes over the prompts per arm, order reversed every round, even number of rounds, every
run's routes and router weights compared with the stored traces. `base` = early-6, the best Sprint 3 configuration. Other arms add options:
    spec / always   rolling speculation (runtime/mlx/branch.py), gated by the prediction / for every layer
    build           no guessing, but build the rest of the layer's graph while its reads run (spec and always include this)
    late            with spec or always: after a miss, build the graph when the reads are done, not while they run
    queue           warm_queue: sleep on the reads, not on the kernels that keep the GPU warm
    gil             decode_switch_us = 20: queued reads start while the main thread is still running Python code
    mb              decode_buffer_mb: do not start a new command buffer for every kernel that reads the expert pool
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.latency.activation_ab import set_arm as set_prefetch
from common.memwatch import MemWatch
from common.sysinfo import on_ac_power, run_manifest

OPTIONS = {"spec", "always", "build", "queue", "mb", "gil", "late"}


def set_arm(eng, arm: str) -> None:
    from runtime.mlx.branch import RollingDecode

    opts = set() if arm == "base" else set(arm.split("+"))
    if opts - OPTIONS or len(opts & {"spec", "always", "build"}) > 1:
        raise ValueError(f"bad arm {arm!r}")
    set_prefetch(eng.runtime, "early-6")
    gate = "predicted" if "spec" in opts else "always" if "always" in opts else None
    eng.rolling = RollingDecode(eng.runtime, gate=gate, build_early="late" not in opts) if gate or "build" in opts else None
    eng.runtime.warm_queue = "queue" in opts
    eng.decode_switch_us = 20 if "gil" in opts else None
    eng.decode_buffer_mb = 1 << 20 if "mb" in opts else None


def summarize(paths, ref: str = "base") -> None:
    """Several files = sessions of the same command; pairs are formed within a session and round."""
    files = [[json.loads(l) for l in Path(p).read_text().splitlines()] for p in paths]
    head = files[0][0]
    if any(f[0]["args"] | {"out": 0} != head["args"] | {"out": 0} or f[0]["prompts"] != head["prompts"] for f in files):
        raise SystemExit("these files are not sessions of one benchmark")
    rows = [r | {"round": r["round"] + 1000 * i} for i, f in enumerate(files) for r in f[1:]]
    print(f"{len(files)} session(s), {len(rows)} runs, {sum(r['INVALID_SWAP'] for r in rows)} dropped for swap growth, {sum(not r['ac_power'] for r in rows)} on battery")
    rows = [r for r in rows if not r["INVALID_SWAP"]]
    arms, base = head["args"]["arms"], {(r["round"], r["id"]): r for r in rows if r["arm"] == ref}
    rng = np.random.default_rng(0)
    print(f"{head['args']['split']} split, {head['args']['budget_gb']} GB, {len(head['prompts'])} prompts, {head['args']['rounds']} rounds")
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        q = lambda k: np.mean([r[k] for r in rs])
        pairs = [(r["id"], r["tpot_mean_ms"] - base[r["round"], r["id"]]["tpot_mean_ms"]) for r in rs if (r["round"], r["id"]) in base]
        by = [np.mean([d for i, d in pairs if i == p]) for p in sorted({i for i, _ in pairs})]
        boot = np.mean(rng.choice(by, (10_000, len(by))), axis=1)          # resampling prompts
        lo, hi = np.percentile(boot, [2.5, 97.5])
        half = [np.mean([r["tpot_mean_ms"] for r in rs if r["round"] % 2 == k]) for k in (0, 1)]
        print(f"{arm:16s} n={len(rs):3d} TPOT p50 {np.median([r['tpot_p50_ms'] for r in rs]):5.1f} p95 {np.median([r['tpot_p95_ms'] for r in rs]):5.1f} mean {q('tpot_mean_ms'):5.1f} | vs {ref} "
              f"{np.mean(by):+5.1f} [{lo:+.1f}, {hi:+.1f}] slower in {sum(d > 0 for _, d in pairs)}/{len(pairs)} | even/odd rounds {half[0]:.1f}/{half[1]:.1f} | gpu wait {q('gpu_wait_ms'):4.1f} "
              f"own reads {q('demand_wait_ms'):4.1f} late prefetch {q('prefetch_wait_ms'):4.1f} | to fetch {q('to_fetch'):6.2f} | guessed {q('spec_layers'):4.1f} right {q('spec_hits'):4.1f} | peak {max(r['peak_gb'] for r in rs):.1f} GB" +
              "".join(f" | {k} {q(k):.0f}" for k in ("demand_queue_us", "demand_read_us", "prefetch_queue_us", "prefetch_read_us") if k in rs[0]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--summarize", nargs="+")
    ap.add_argument("--ref", default="base", help="with --summarize: the arm the others are compared with")
    ap.add_argument("--split", choices=("val", "test"))
    ap.add_argument("--arms", nargs="+", default=["base", "spec+queue+mb"])
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--prompts", type=int, default=6, help="spread evenly over the split")
    ap.add_argument("--budget-gb", type=float, default=3.3)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--timeline", action="store_true", help="record every read: adds how long reads queued and ran; not for timing")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize, a.ref)
    if a.rounds % 2 or not a.split or not a.out or "base" not in a.arms:
        ap.error("needs --split, --out, an even --rounds and the arm 'base'")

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

    cfg, spec = load_model_config(a.config), spec_from_config(a.config)
    ids = list(sequences(load(dataset_dir(a.config)), a.split))
    ids = [ids[i] for i in np.linspace(0, len(ids) - 1, min(a.prompts, len(ids))).round().astype(int)]
    suite, tok = {r["id"]: r for r in load_suite()}, AutoTokenizer.from_pretrained(str(spec.path))
    nb = spec.expert_nbytes(spec.moe_layers[0])
    limit = {"max_footprint": int(min(a.budget_gb + 9, 13) * 1e9), "max_swap_growth": 2**30}
    with MemWatch(**limit):
        eng = build_engine(spec, "cached", json.loads(manifest_path_from_config(a.config).read_text()), wait_mode="warm", record_events=a.timeline,
                           store=PackedStore(default_out(a.config), ckpt_path=spec.path, nocache=True), prefill_hot=prefill_popularity(),
                           predictor=EnginePredictor.load(ACTIVATION_MAPS), prefetch_m=6,
                           cache_cfg=CacheConfig(int(a.budget_gb * 1e9 // nb), 256, policy="tinylfu", phase_mode="separate", prefetch_slots=12,
                                                 policy_kw=tuned_policy_kw("tinylfu", a.budget_gb)))
    st, out = eng.runtime.stats, Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write(json.dumps({"type": "header", **run_manifest(), "args": vars(a), "model": cfg["model"], "prompts": ids}) + "\n")
        for rnd in range(-1, a.rounds):                # round -1 warms the cache up and is thrown away
            for arm in (["base"] if rnd < 0 else a.arms if rnd % 2 == 0 else a.arms[::-1]):
                set_arm(eng, arm)
                for rid in ids:
                    c0, s0 = cache_snapshot(eng), (st.spec_layers, st.spec_hits)
                    with MemWatch(**limit) as w:
                        g = generate(eng, render(tok, suite[rid]), a.max_new, prefill_chunk=cfg["runtime"]["prefill_chunk"])
                    with np.load(dataset_dir(a.config) / f"{rid}.npz") as z:
                        n = len(g.routes["decode"][1])
                        assert np.array_equal(z["decode_experts"][:n], g.routes["decode"][1]) and np.array_equal(z["decode_weights"][:n], g.routes["decode"][2]), (rid, arm)
                    eng.runtime.cache.check()
                    assert not eng.runtime.pending and not eng.runtime.cache.pins
                    reads = {}
                    if a.timeline:
                        for kind in ("demand", "prefetch"):
                            rs = [r for r in eng.runtime.read_log if r.kind == kind and r.start_ns >= g.decode_t_ns[0]]
                            reads |= {f"{kind}_queue_us": float(np.mean([r.queue_ns for r in rs]) / 1e3), f"{kind}_read_us": float(np.mean([r.read_ns for r in rs]) / 1e3)}
                        eng.runtime.read_log.clear()
                        eng.runtime.events.clear()
                    if rnd < 0:
                        continue
                    d, m, n = cache_delta(c0, cache_snapshot(eng)), w.summary(), len(g.decode_step_s)
                    rtd = lambda k: d["runtime"].get(k, 0) / n
                    f.write(json.dumps({"round": rnd, "id": rid, "arm": arm, "tpot_mean_ms": g.tpot_s * 1e3, "tpot_p50_ms": float(np.median(g.decode_step_s) * 1e3),
                                        "tpot_p95_ms": float(np.percentile(g.decode_step_s, 95) * 1e3), "ttft_s": g.ttft_s, "demand_wait_ms": rtd("decode_io_wait_ns") / 1e6,
                                        "prefetch_wait_ms": rtd("decode_prefetch_wait_ns") / 1e6, "gpu_wait_ms": rtd("decode_sync_ns") / 1e6,
                                        "demand_reads": rtd("decode_reads"), "to_fetch": rtd("decode_reads") + d["prefetch"]["used"] / n,
                                        "prefetch": {k: v / n for k, v in d["prefetch"].items()}, "spec_layers": (st.spec_layers - s0[0]) / n, "spec_hits": (st.spec_hits - s0[1]) / n,
                                        "peak_gb": m.peak_footprint / 1e9, "ac_power": on_ac_power(), "swap_delta": m.swap_delta, "INVALID_SWAP": m.invalid_swap, **reads}) + "\n")
                    f.flush()
            print(f"round {rnd} done", flush=True)
    close_engine(eng)
    summarize([out])


if __name__ == "__main__":
    main()
