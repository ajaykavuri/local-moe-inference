"""Render reports/sprint1_baseline.md (S1.5, S1.6) from benchmark run files.

    python -m benchmarks.report_baseline runs/h1/*.jsonl --expert-read runs/h1/expert_read.json
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from adapters.flint.spec import spec_from_config
from common.sysinfo import REPO_ROOT

GiB = 2**30


def weight_categories(spec) -> dict[str, int]:
    cats: dict[str, int] = defaultdict(int)
    for name, t in spec.tensors.items():
        if name.startswith("model.embed_tokens"):
            c = "embeddings (8-bit)"
        elif name.startswith("lm_head"):
            c = "output head (lm_head)"
        elif ".self_attn." in name:
            c = "attention (all 49 layers)"
        elif ".switch_mlp." in name:
            c = "routed experts (47 x 256)"
        elif ".shared_expert." in name:
            c = "shared experts (47)"
        elif name.endswith("mlp.gate.weight"):
            c = "routers (BF16)"
        elif ".mlp." in name:
            c = "dense MLP (layers 0-1)"
        else:
            c = "norms"
        cats[c] += t.nbytes
    return dict(cats)


def load_runs(paths):
    runs = []
    for p in paths:
        lines = [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
        if not lines or lines[0].get("type") != "header":
            continue
        runs.append({"path": Path(p), "header": lines[0], "rows": [r for r in lines[1:] if r.get("type") == "request"]})
    return runs


def label(h) -> str:
    a = h["args"]
    base = {"resident": "E0", "offload": "E1", "offload-fill": "E0-max"}[a["mode"]]
    if a["mode"] == "offload-fill":
        base += f" ({a['budget_gb']:g} GB)"
    return f"{base} · {a['cache']}"


def p(xs, q):
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, q)) if xs else float("nan")


def render_sweep(paths) -> list[str]:
    """E0-max budget sweep (default wired limit, swap guard 256 MB): largest budget with zero swap growth."""
    rows = []
    for path in paths:
        recs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        hdr = next((r for r in recs if r.get("type") == "header"), recs[0] if recs else {})
        reqs = [r for r in recs if "mem" in r and "ttft_s" in r]
        b = hdr.get("args", {}).get("budget_gb")
        if b is None:
            continue
        ok = bool(reqs) and not any(r.get("INVALID_SWAP") for r in reqs)
        rows.append((b, ok, reqs))
    rows.sort(key=lambda t: t[0])
    best = 0
    for b, ok, _ in rows:
        if not ok:
            break
        best = b
    L = ["", "## E0-max budget sweep (default wired limit)", "",
         "Expert budget filled by long_context-005 then math-000 (64 new tokens, warm cache); the watchdog aborts "
         "a run when system swap grows > 256 MB.", "",
         "| budget (GB) | result | peak footprint max (GiB) | swap Δ max (MB) | TPOT p50 (ms) |", "|---|---|---|---|---|"]
    for b, ok, reqs in rows:
        if reqs:
            L.append(f"| {b:g} | {'zero swap growth' if ok else 'swap growth'} | "
                     f"{max(r['mem']['peak_footprint'] for r in reqs)/GiB:.2f} | "
                     f"{max(r['mem']['swap_delta'] for r in reqs)/2**20:+.0f} | {1e3*p([r['tpot_s'] for r in reqs], 50):.0f} |")
        else:
            L.append(f"| {b:g} | **aborted by swap guard (> 256 MB)** | – | – | – |")
    L += ["", f"**Largest zero-swap expert budget on this 24 GB machine: {best:g} GB** (default wired limit). "
          "Swap Δ is system-wide, so small values within the 64 MB INVALID_SWAP tolerance count as zero."]
    return L


def render(runs, expert_read, spec, sweep=()) -> str:
    L = [f"# Sprint 1 — Baseline: E0 / E1 / E0-max on {spec.model_id} @ {spec.revision[:7]}", ""]
    h0 = runs[0]["header"] if runs else {}
    hw = h0.get("hardware", {})
    L += [f"Hardware: {hw.get('chip')} · {hw.get('memsize_bytes', 0)/GiB:.0f} GiB unified memory · macOS {hw.get('macos')} · "
          f"mlx {h0.get('versions', {}).get('mlx')} · mlx-vlm {h0.get('versions', {}).get('mlx-vlm')} · git {h0.get('git', {}).get('sha', '')[:10]}",
          "", "Raw per-request rows (with full run manifests) are in `reports/data/sprint1/`. "
          "p50/p95 are over all (request × repeat) rows of each configuration.", ""]

    L += ["## Latency, memory and I/O", "",
          "| Config | wired limit | rows | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | decode tok/s p50 | peak footprint p50 / max (GiB) | "
          "swap Δ max (MB) | SSD read / request p50 (GB) | INVALID_SWAP |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        rows = r["rows"]
        if not rows:
            continue
        h = r["header"]
        L.append(
            f"| {label(h)} | {h['hardware']['wired_limit_mb'] or 'default'} | {len(rows)} | "
            f"{p([x['ttft_s'] for x in rows], 50):.2f} / {p([x['ttft_s'] for x in rows], 95):.2f} | "
            f"{1e3*p([x['tpot_s'] for x in rows], 50):.0f} / {1e3*p([x['tpot_s'] for x in rows], 95):.0f} | "
            f"{p([x['decode_tok_s'] for x in rows], 50):.2f} | "
            f"{p([x['mem']['peak_footprint'] for x in rows], 50)/GiB:.2f} / {max(x['mem']['peak_footprint'] for x in rows)/GiB:.2f} | "
            f"{max(x['mem']['swap_delta'] for x in rows)/2**20:+.0f} | "
            f"{p([x['mem']['disk_bytes_read'] for x in rows], 50)/1e9:.2f} | "
            f"{sum(x['INVALID_SWAP'] for x in rows)} |")
    L += ["", "Per-request breakdown (p50 over repeats):", "",
          "| Config | request | prompt tok | chunks | TTFT (s) | TPOT (ms) | experts/MoE call | syscall s | materialize s | router-sync s |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        by = defaultdict(list)
        for x in r["rows"]:
            by[x["id"]].append(x)
        for rid, xs in by.items():
            o = [x["offload"] for x in xs]
            epc = [q["experts_requested"] / q["calls"] for q in o if q.get("calls")]
            L.append(f"| {label(r['header'])} | {rid} | {xs[0]['prompt_tokens']} | {xs[0]['prefill_chunks']} | "
                     f"{p([x['ttft_s'] for x in xs], 50):.2f} | {1e3*p([x['tpot_s'] for x in xs], 50):.0f} | "
                     f"{np.median(epc) if epc else float('nan'):.1f} | {p([q.get('syscall_ns', 0)/1e9 for q in o], 50):.2f} | "
                     f"{p([q.get('materialize_ns', 0)/1e9 for q in o], 50):.2f} | {p([q.get('sync_ns', 0)/1e9 for q in o], 50):.2f} |")

    if expert_read:
        nb = expert_read["expert_bytes"]
        L += ["", f"## Read-to-ready per expert ({nb/2**20:.2f} MiB, n={expert_read['n']} random experts)", "",
              "| cache | 9 extents (in place) p50 / p95 ms | 1 coalesced read p50 / p95 ms | materialize p50 / p95 ms | extents ÷ coalesced (mean) |",
              "|---|---|---|---|---|"]
        for c in ("cold", "warm"):
            d = expert_read[c]
            L.append(f"| {c} | {d['extents_9']['p50_ms']:.2f} / {d['extents_9']['p95_ms']:.2f} | "
                     f"{d['coalesced_1']['p50_ms']:.2f} / {d['coalesced_1']['p95_ms']:.2f} | "
                     f"{d['materialize']['p50_ms']:.2f} / {d['materialize']['p95_ms']:.2f} | "
                     f"{d['extents_9']['mean_ms']/d['coalesced_1']['mean_ms']:.2f}× |")

    if sweep:
        L += render_sweep(sweep)

    cats = weight_categories(spec)
    L += ["", "## Memory accounting (spec §5.1)", "",
          "**Checkpoint weight bytes by category** (exact, from the safetensors headers):", "",
          "| category | GB | resident in E0 | resident in E1 / E0-max |", "|---|---|---|---|"]
    for c, b in sorted(cats.items(), key=lambda kv: -kv[1]):
        L.append(f"| {c} | {b/1e9:.3f} | yes | {'no (SSD; E0-max: up to budget)' if c.startswith('routed') else 'yes'} |")
    L.append(f"| **total** | **{sum(cats.values())/1e9:.3f}** | | |")
    L += ["", "**Measured breakdown per configuration** (median request; `runtime + other` = peak footprint minus the "
          "categories above that are resident, KV and resident experts; it includes MLX buffer cache, activations, "
          "staging buffers and the Python process):", "",
          "| Config | non-routed weights | resident routed experts | KV cache | runtime + other | **peak footprint** | metric |",
          "|---|---|---|---|---|---|---|"]
    nonrouted = sum(b for c, b in cats.items() if not c.startswith("routed"))
    routed = cats.get("routed experts (47 x 256)", 0)
    for r in runs:
        rows = r["rows"]
        if not rows:
            continue
        mode = r["header"]["args"]["mode"]
        fp = p([x["mem"]["peak_footprint"] for x in rows], 50)
        kv = p([x.get("kv_bytes", 0) for x in rows], 50)
        rex = routed if mode == "resident" else p([x.get("resident_expert_bytes") or 0 for x in rows], 50)
        other = fp - nonrouted - rex - kv
        L.append(f"| {label(r['header'])} | {nonrouted/GiB:.2f} GiB | {rex/GiB:.2f} GiB | {kv/2**20:.0f} MiB | {other/GiB:.2f} GiB | "
                 f"**{fp/GiB:.2f} GiB** | phys_footprint peak |")
    L += ["", "**Spec §5.3 provisional figures (17.5 / 9.6 / 4.9 / 2.5 GB at 100 / 50 / 20 / 5 %) are retired.** They "
          "came from a different model/quantization with an unrecorded accounting basis (unknown whether dense/shared "
          "weights, KV, runtime or buffers were included, and whether RSS or footprint was measured), so they are not "
          "comparable. The table above replaces them: same checkpoint, a stated metric, and an explicit split into "
          "the §5.1 categories."]
    L += ["", "Metric definitions: *peak footprint* = max of `ri_phys_footprint` sampled every 50 ms (what Activity Monitor "
          "reports as Memory; includes Metal buffers, unlike RSS). *SSD read* = `ri_diskio_bytesread` delta (page-cache "
          "hits excluded). Swap Δ is system-wide `vm.swapusage` used delta during the request.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--expert-read")
    ap.add_argument("--sweep", nargs="*", default=[], help="e0max_sweep_*.jsonl files")
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--out", default=str(REPO_ROOT / "reports/sprint1_baseline.md"))
    a = ap.parse_args()
    spec = spec_from_config(a.config)
    runs = load_runs(a.runs)
    er = json.loads(Path(a.expert_read).read_text()) if a.expert_read else None
    data = REPO_ROOT / "reports/data/sprint1"
    data.mkdir(parents=True, exist_ok=True)
    for r in runs:
        shutil.copy(r["path"], data / r["path"].name)
    if a.expert_read:
        shutil.copy(a.expert_read, data / Path(a.expert_read).name)
    for sp in a.sweep:
        shutil.copy(sp, data / Path(sp).name)
    Path(a.out).write_text(render(runs, er, spec, a.sweep))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
