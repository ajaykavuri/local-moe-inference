"""Energy per token: sleeping while waiting for reads ("block") vs keeping the GPU busy ("warm").

Start the recorder first, on battery (it needs sudo; this script only reads its file):
    sudo powermetrics --samplers cpu_power,gpu_power -i 1000 -o runs/warm/power.txt
    python -m benchmarks.latency.power_ab run        # ~8 min, then stop the recorder with Ctrl-C
    python -m benchmarks.latency.power_ab report

Decodes short golden prompts in blocks, mirrored order, and logs each block's decode windows. powermetrics covers CPU + GPU +
ANE, not the SSD or display.
"""
import json, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np

OUT = Path("runs/warm"); LOG = OUT / "power_blocks.json"; REC = OUT / "power.txt"
ORDER = ["idle", "block", "warm", "warm", "block", "block", "warm", "idle"]
BLOCK_S, BUDGET = 60, "3.3"


def run():
    from adapters.flint.spec import spec_from_config
    from benchmarks.correctness.golden import golden_dir, load_golden
    from cache.manager import CacheConfig
    from common.memwatch import MemWatch
    from runtime.mlx.engine import build_engine, close_engine, generate
    from storage.manifest.build import manifest_path_from_config
    from storage.packer.pack import PackedStore, default_out

    if subprocess.run(["pgrep", "-x", "powermetrics"], capture_output=True).returncode:
        raise SystemExit("powermetrics is not running: start the recorder first")
    C = "configs/flint.yaml"; spec = spec_from_config(C); man = json.loads(manifest_path_from_config(C).read_text()); gd = golden_dir(C)
    kw = json.load(open("configs/cache_tuned.json"))["budgets"][BUDGET]["tinylfu"]["policy_kw"]
    G = [load_golden(gd / f"{r}.npz") for r in ("general_qa-008", "coding-001", "math-000")]
    eng = build_engine(spec, "cached",man,prefill_order="chunk", store=PackedStore(default_out(C), ckpt_path=spec.path, nocache=True),
                       cache_cfg=CacheConfig(int(float(BUDGET) * 1e9 // spec.expert_nbytes(2)), 256, policy="tinylfu", policy_kw=kw, phase_mode="separate"))

    def one(g, n=128):
        with MemWatch(max_footprint=int(9 * 2**30), max_swap_growth=2**30) as w:
            t0 = time.time(); o = generate(eng, g["prompt_ids"].tolist(), n, prefill_chunk=512, topk=8); t1 = time.time()
        assert o.tokens == g["tokens"][:n].tolist()
        return {"start": t1 - sum(o.decode_step_s), "end": t1, "tokens": len(o.decode_step_s), "tpot_ms": 1e3 * o.tpot_s, "swap": w.summary().invalid_swap}

    for g in G: one(g)                                  # warm the cache
    blocks = []
    for m in ORDER:
        time.sleep(5); b = {"mode": m, "start": time.time(), "reqs": []}
        if m == "idle": time.sleep(30)
        else:
            eng.runtime.wait_mode = m; i = 0
            while time.time() - b["start"] < BLOCK_S: b["reqs"].append(one(G[i % len(G)])); i += 1
        b["end"] = time.time(); blocks.append(b)
        print(m, f"{b['end'] - b['start']:.0f} s", f"TPOT {np.mean([r['tpot_ms'] for r in b['reqs']]):.1f} ms" if b["reqs"] else "", flush=True)
    close_engine(eng)
    batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[0]
    LOG.write_text(json.dumps({"power_source": batt, "budget_gb": BUDGET, "blocks": blocks}, indent=1))
    print("done: stop the recorder now (Ctrl-C)")


def samples():
    """(window start, window end, CPU W, GPU W, combined W, GPU active MHz, GPU active %)"""
    txt = REC.read_text(errors="replace"); out = []
    for part in txt.split("*** Sampled system activity (")[1:]:
        m = re.match(r"(.+?)\) \(([\d.]+)ms elapsed\)", part)
        f = lambda pat: (lambda k: float(k.group(1)) if k else float("nan"))(re.search(pat, part))
        end = datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y %z").timestamp()
        out.append((end - float(m.group(2)) / 1e3, end, f(r"CPU Power: (\d+) mW") / 1e3, f(r"GPU Power: (\d+) mW") / 1e3,
                    f(r"Combined Power[^:]*: (\d+) mW") / 1e3, f(r"GPU HW active frequency: (\d+) MHz"), f(r"GPU HW active residency:\s+([\d.]+)%")))
    return np.array(out)


def report():
    S, log = samples(), json.loads(LOG.read_text()); print(log["power_source"], f"| {log['budget_gb']} GB cache | {len(S)} samples")
    def inside(a, b): return S[(S[:, 0] >= a - 0.0) & (S[:, 1] <= b + 0.0)]
    acc = {}
    for b in log["blocks"]:
        # sample timestamps have 1 s resolution: use only samples at least 1 s inside a decode window
        w = np.concatenate([inside(r["start"] + 1, r["end"] - 1) for r in b["reqs"]]) if b["reqs"] else inside(b["start"] + 3, b["end"] - 1)
        tpot = np.mean([r["tpot_ms"] for r in b["reqs"]]) if b["reqs"] else float("nan")
        p = np.nanmean(w[:, 2:], axis=0); acc.setdefault(b["mode"], []).append((tpot, *p, p[2] * tpot / 1e3, len(w)))
        print(f"  {b['mode']:5s} TPOT {tpot:6.1f} ms  CPU {p[0]:5.2f} W  GPU {p[1]:5.2f} W  CPU+GPU+ANE {p[2]:5.2f} W  GPU clock {p[3]:5.0f} MHz  GPU active {p[4]:4.0f}%  {p[2]*tpot/1e3:5.2f} J/token  ({len(w)} samples)")
    for m, v in acc.items():
        a = np.mean(np.array(v), 0); print(f"{m:5s} mean: TPOT {a[0]:.1f} ms, {a[3]:.2f} W, clock {a[4]:.0f} MHz, {a[6]:.2f} J/token")


{"run": run, "report": report}[sys.argv[1]]()
