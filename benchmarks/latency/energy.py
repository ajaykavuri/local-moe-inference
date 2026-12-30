"""Energy per token of any arm of spec_ab, of the fully loaded model, and of the drafter on the Neural Engine (Sprint 4 items 6 and 7).

    python -m benchmarks.latency.energy run --arms plain:pf=look,w=1 dflash:k=7,stop=1,h=1,pf=look,w=1 --out runs/s4/energy/offloaded.json     # HEAVY
    python -m benchmarks.latency.energy run --resident --out runs/s4/energy/resident.json                          # HEAVY, needs the raised wired limit
    python -m benchmarks.latency.energy cmd --name ane --out runs/s4/energy/ane.json -- <command that prints a JSON line with "calls">
    python -m benchmarks.latency.energy report runs/s4/energy/*.json [--power runs/s4/energy/power.tsv]

GPU energy comes from the chip's counter (common.energy, no sudo). CPU, GPU and Neural Engine power come from `sudo powermetrics`, recorded by
scripts/h4_power.sh, which stamps every sample with the wall clock. Neither covers the SSD, the DRAM or the display. Only decoding counts;
time and energy of a rejected draft are part of the tokens that were accepted."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common.energy import EnergyMeter

IDS = ("coding-001", "math-000", "general_qa-008")


def source() -> str:
    return subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[0]


def save(a, blocks) -> None:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"power_source": source(), "args": {k: v for k, v in vars(a).items() if k != "fn"}, "blocks": blocks}, indent=1) + "\n")


def run(a) -> None:
    from benchmarks.correctness.golden import golden_dir, load_golden
    from common.memwatch import MemWatch

    G = {r: load_golden(golden_dir(a.config) / f"{r}.npz") for r in IDS}
    if a.resident:
        from adapters.flint.spec import spec_from_config
        from runtime.mlx.engine import build_engine, generate

        eng, arms, guard = build_engine(spec_from_config(a.config), "resident", None), ["resident"], dict(max_footprint=int(21e9), max_swap_growth=2**30)
        gen, prepare = lambda arm, ids, n: generate(eng, ids, n, prefill_chunk=512), lambda arm: None
    else:
        from benchmarks.latency.spec_ab import Arms

        x = Arms(a.config, a.arms, a.budget_gb)
        arms, gen, prepare, guard = a.arms, x.generate, x.set, dict(max_footprint=int((a.budget_gb + 9) * 1e9), max_swap_growth=2**30)
    meter, blocks = EnergyMeter(), []

    def one(arm, z):
        """Two generations of the same prompt, 1 and n tokens: the difference is decoding. The counter cannot be read inside `generate`."""
        out = []
        for n in (1, a.max_new):
            with MemWatch(**guard) as w, meter:
                g = gen(arm, z["prompt_ids"].tolist(), n)
                end = time.time()
            assert g.tokens == z["tokens"][:n].tolist()
            out.append((g, meter.gpu_joules, end, w.summary().invalid_swap))
        (_, j1, _, _), (g, j, end, bad) = out
        s = sum(g.decode_step_s)
        return {"start": end - s, "end": end, "tokens": len(g.decode_step_s), "gpu_joules": j - j1, "INVALID_SWAP": bad}

    for arm in arms[:1]:
        prepare(arm)
        for z in G.values():
            one(arm, z)                                       # warm the cache
    for rnd in range(a.rounds):
        for arm in arms if rnd % 2 == 0 else arms[::-1]:
            prepare(arm)
            time.sleep(5)
            b = {"name": arm, "round": rnd, "windows": [one(arm, z) for z in G.values()]}
            blocks.append(b)
            print(rnd, arm, line(b), flush=True)
        save(a, blocks)
    with meter:
        t = time.time()
        time.sleep(20)
    blocks.append({"name": "idle", "round": 0, "windows": [{"start": t, "end": time.time(), "tokens": 0, "gpu_joules": meter.gpu_joules}]})
    save(a, blocks)


def cmd(a) -> None:
    meter = EnergyMeter()
    with meter:
        p = subprocess.Popen(a.command, stdout=subprocess.PIPE, text=True)
        last = [json.loads(s) for s in p.stdout if s.startswith("{")][-1]
        end = time.time()
    if p.wait():
        sys.exit(p.returncode)
    save(a, [{"name": a.name, "round": 0, "windows": [{"start": end - last["seconds"], "end": end, "tokens": last["calls"], "gpu_joules": None}], "result": last}])


def line(b, P=None) -> str:
    n, s = sum(w["tokens"] for w in b["windows"]), sum(w["end"] - w["start"] for w in b["windows"])
    out = f"{1e3 * s / max(1, n):6.1f} ms/token"
    if all(w["gpu_joules"] is not None for w in b["windows"]):
        out += f", GPU {sum(w['gpu_joules'] for w in b['windows']) / s:5.2f} W" + (f" = {sum(w['gpu_joules'] for w in b['windows']) / n:5.3f} J/token" if n else "")
    if P is not None:                                         # a sample covers the interval before its stamp
        w = np.concatenate([P[(P[:, 0] - P[:, 1] >= w["start"]) & (P[:, 0] <= w["end"])] for w in b["windows"]])
        if len(w):
            c, g, ne, tot = w[:, 2:].mean(0)
            out += f" | powermetrics CPU {c:5.2f} GPU {g:5.2f} ANE {ne:5.2f} total {tot:5.2f} W" + (f" = {tot * s / n:5.3f} J/token" if n else "") + f" ({len(w)} samples)"
    return out


def report(a) -> None:
    P = np.loadtxt(a.power, ndmin=2) if a.power else None      # stamp, interval s, CPU W, GPU W, ANE W, combined W
    for f in a.files:
        d = json.loads(Path(f).read_text())
        print(f, "|", d["power_source"])
        for name in dict.fromkeys(b["name"] for b in d["blocks"]):
            print(f"  {name:28s}", line({"windows": [w for b in d["blocks"] if b["name"] == name for w in b["windows"]]}, P))


def stamp(a) -> None:
    """stdin: powermetrics text; stdout: one line per sample."""
    import re

    v = {}
    for s in sys.stdin:
        if m := re.search(r"\(([\d.]+)ms elapsed\)", s):
            v = {"dt": float(m[1]) / 1e3}
        elif m := re.match(r"(CPU|GPU|ANE|Combined) Power[^:]*: (\d+) mW", s):
            v.setdefault(m[1], int(m[2]) / 1e3)
        if len(v) == 5:
            print(f"{time.time():.3f} {v['dt']:.3f} {v['CPU']:.3f} {v['GPU']:.3f} {v['ANE']:.3f} {v['Combined']:.3f}", flush=True)
            v = {}


def main() -> None:
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="what", required=True)
    p = s.add_parser("run")
    p.add_argument("--config", default="configs/flint.yaml")
    p.add_argument("--arms", nargs="+", default=["plain:pf=look,w=1"])
    p.add_argument("--resident", action="store_true")
    p.add_argument("--budget-gb", type=float, default=3.3)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=run)
    p = s.add_parser("cmd")
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd)
    p = s.add_parser("report")
    p.add_argument("files", nargs="+")
    p.add_argument("--power")
    p.set_defaults(fn=report)
    s.add_parser("stamp").set_defaults(fn=stamp)
    a = ap.parse_args()
    if a.what == "cmd":
        a.command = a.command[1:] if a.command[:1] == ["--"] else a.command
    a.fn(a)


if __name__ == "__main__":
    main()
