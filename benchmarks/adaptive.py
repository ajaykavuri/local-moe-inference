"""E15 / S3.5: fixed versus adaptive expert-cache budget while another process takes memory and gives it back.

    python -m benchmarks.adaptive --arm fixed    --out runs/h3_adaptive/fixed-1       # HEAVY: full checkpoint
    python -m benchmarks.adaptive --arm adaptive --out runs/h3_adaptive/adaptive-1

Workload: the 20 golden prompts in order, 128 tokens each, every result compared with its golden file (so the adaptive arm is also the
correctness test DURING resizes). Pressure: benchmarks/memory/pressure.py, started with the first prompt; it ramps to `available +
overshoot` (measured just before it starts, so each arm faces the same squeeze relative to what is free), holds, and gives it all back.
Both arms start at the Sprint 2 best configuration (3.3 GB TinyLFU, separate phases, packed store) with the GPU kept warm.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common.memwatch import MemWatch
from common.sysinfo import REPO_ROOT, on_ac_power, proc_mem, run_manifest

GB = 1e9


def main() -> None:
    from adapters.flint.spec import load_model_config, spec_from_config
    from benchmarks.correctness.golden import compare, golden_dir, load_golden, result_to_arrays
    from benchmarks.run import tuned_policy_kw
    from cache.manager import CacheConfig
    from runtime.mlx.budget import BudgetConfig, BudgetManager, SystemProbe
    from runtime.mlx.engine import build_engine, close_engine, generate
    from storage.manifest.build import manifest_path_from_config
    from storage.packer.pack import PackedStore, default_out
    from traces.popularity import prefill_popularity

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--arm", choices=("fixed", "adaptive"), required=True)
    ap.add_argument("--budget-gb", type=float, default=3.3)
    ap.add_argument("--min-gb", type=float, default=0.5)
    ap.add_argument("--max-gb", type=float, default=8.3)
    ap.add_argument("--overshoot-gb", type=float, default=1.0, help="the workload takes available memory + this ...")
    ap.add_argument("--peak-gb", type=float, help="... or exactly this much (use one value for every arm of a comparison)")
    ap.add_argument("--ramp-s", type=float, default=30)
    ap.add_argument("--hold-s", type=float, default=120)
    ap.add_argument("--start-s", type=float, default=20, help="seconds of generation before the workload starts taking memory")
    ap.add_argument("--max-swap-growth-gb", type=float, default=3.0, help="watchdog for this process (the workload stops at 2 GB)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, spec = load_model_config(a.config), spec_from_config(a.config)
    gdir = golden_dir(a.config)
    meta = json.loads((gdir / "manifest.json").read_text())
    ids = sorted(meta["requests"])
    nb = spec.expert_nbytes(spec.moe_layers[0])
    eng = build_engine(spec, "cached", json.loads(manifest_path_from_config(a.config).read_text()), wait_mode="warm",
                       store=PackedStore(default_out(a.config), ckpt_path=spec.path, nocache=True), prefill_hot=prefill_popularity(),
                       cache_cfg=CacheConfig(int(a.budget_gb * GB // nb), 256, policy="tinylfu", phase_mode="separate",
                                             policy_kw=tuned_policy_kw("tinylfu", 3.3)))
    if a.arm == "adaptive":
        eng.budget = BudgetManager(eng, BudgetConfig(min_bytes=int(a.min_gb * GB), max_bytes=int(a.max_gb * GB)))
    probe = SystemProbe()
    avail0 = probe()["available"]
    peak = a.peak_gb if a.peak_gb is not None else round((avail0 + a.overshoot_gb * GB) / GB, 2)
    t1 = a.start_s + a.ramp_s
    sched = [f"0:0", f"{a.start_s}:0", f"{t1}:{peak}", f"{t1 + a.hold_s}:{peak}", f"{t1 + a.hold_s + a.ramp_s}:0"]
    head = {"type": "header", **run_manifest(), "args": vars(a), "ac_power": on_ac_power(), "available_before_gb": avail0 / GB,
            "pressure_peak_gb": peak, "schedule": sched, "budget": eng.budget.config() if eng.budget else None}
    print(f"[{a.arm}] available {avail0 / GB:.2f} GB -> workload peak {peak} GB; schedule {sched}", flush=True)
    rows, ok = [], True
    guard = {"max_footprint": int((a.max_gb + 8) * 2**30), "max_swap_growth": int(a.max_swap_growth_gb * 2**30)}
    t_start = time.monotonic()
    pressure = subprocess.Popen([sys.executable, "-m", "benchmarks.memory.pressure", "--schedule", *sched, "--max-gb", "16",
                                 "--log", str(out / "pressure.jsonl")], cwd=REPO_ROOT)
    try:
        with open(out / "requests.jsonl", "w") as f:
            f.write(json.dumps(head) + "\n")
            for rid in ids:
                g = load_golden(gdir / f"{rid}.npz")
                st0 = copy.deepcopy(eng.runtime.stats.as_dict())        # per-phase timers are nested dicts
                size0 = eng.runtime.cfg.capacity_slots * nb
                t0 = time.monotonic()
                with MemWatch(**guard) as w:
                    r = generate(eng, g["prompt_ids"].tolist(), meta["max_new_tokens"], prefill_chunk=meta["prefill_chunk"], topk=meta["topk_logits"])
                m = w.summary()
                st1 = eng.runtime.stats.as_dict()
                errs = compare(g, result_to_arrays(r))
                ok &= not errs
                steps = np.asarray(r.decode_step_s)
                d0, d1 = st0["per_phase"].get("decode", {}), st1["per_phase"].get("decode", {})
                stall_s = sum(d1.get(k, 0) - d0.get(k, 0) for k in ("io_wait_ns", "prefetch_wait_ns")) / 1e9
                row = {"type": "request", "id": rid, "arm": a.arm, "t_start": t0 - t_start, "prompt_tokens": len(g["prompt_ids"]),
                       "ttft_s": r.ttft_s, "tpot_p50_s": float(np.median(steps)), "tpot_p95_s": float(np.percentile(steps, 95)),
                       "step_s": steps.tolist(), "step_end_t": [(x / 1e9) for x in r.decode_t_ns],
                       "cache_bytes_start": size0, "cache_bytes_end": eng.runtime.cfg.capacity_slots * nb,
                       "resizes": st1["resizes"] - st0["resizes"], "resize_ms": (st1["resize_ns"] - st0["resize_ns"]) / 1e6,
                       "restore_reads": st1["restore_reads"] - st0["restore_reads"],
                       "footprint_after": proc_mem().phys_footprint, "decode_stall_s": stall_s, "decode_s": float(steps.sum()), "golden_errors": errs, "mem": m.as_dict(), "INVALID_SWAP": m.invalid_swap}
                f.write(json.dumps(row) + "\n")
                f.flush()
                rows.append(row)
                print(f"[{a.arm}] {rid:28s} t={row['t_start']:6.1f}s cache {size0 / GB:4.2f}->{row['cache_bytes_end'] / GB:4.2f} GB "
                      f"tpot p50 {row['tpot_p50_s'] * 1e3:6.1f} p95 {row['tpot_p95_s'] * 1e3:6.1f} ms resizes {row['resizes']} "
                      f"swapΔ {m.swap_delta / 2**20:+.0f} MB {m.worst_pressure} golden {'ok' if not errs else errs[:1]}", flush=True)
    finally:
        if pressure.poll() is None:
            pressure.terminate()
        pressure.wait(timeout=30)
        if eng.budget is not None:
            (out / "budget.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eng.budget.log))
        (out / "anchor.json").write_text(json.dumps({"t_start_monotonic": t_start, "perf_counter_ns_at_end": time.perf_counter_ns(),
                                                     "monotonic_at_end": time.monotonic()}))
        close_engine(eng)
    print(f"[{a.arm}] golden {'all identical' if ok else 'MISMATCH'}; workload exit code {pressure.returncode}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
