"""Sprint 2 reports from heavy-session runs.

    python -m benchmarks.report_sprint2 cache    --runs runs/h2   # reports/sprint2_cache_policies.md  (S2.3, S2.4, S2.8, S2.9)
    python -m benchmarks.report_sprint2 prefetch --runs runs/h2   # reports/sprint2_prefetch.md        (S2.7)

Every engine number comes from benchmarks/run.py JSONL rows; every simulator number is recomputed here
from the route traces (cache.sim), using the configuration recorded in each run's header.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from cache.manager import CacheConfig
from cache.sim import load, replay, slots_for, workload
from common.sysinfo import REPO_ROOT

EXPERT_BYTES = 1_376_256
GiB = 2**30
ROUTED_BYTES = 16.559e9


# ------------------------------------------------------------------------------------ loading
def load_run(path: Path) -> dict:
    lines = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return {"name": path.stem, "path": path, "header": lines[0], "rows": [r for r in lines[1:] if r.get("type") == "request"]}


def runs(d: Path, prefix: str) -> list[dict]:
    return [load_run(p) for p in sorted(d.glob(f"{prefix}*.jsonl")) if not p.name.endswith(".events.jsonl")]


def pct(xs, q):
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, q)) if xs else float("nan")


def cfg_from_header(h: dict) -> CacheConfig:
    c = dict(h["cache_cfg"])
    c.pop("layer_weights", None)
    return CacheConfig(**c)


def engine_totals(rows) -> dict:
    tot = defaultdict(float)
    for r in rows:
        cs = r["cache_stats"]
        for ph in ("prefill", "decode"):
            for k in ("accesses", "hits", "ring_hits", "prefetch_hits", "misses", "evictions", "rejections"):
                tot[f"{ph}_{k}"] += cs[ph][k]
        tot["bytes_read"] += cs["runtime"]["bytes_read"]
        tot["prefetch_bytes"] += cs["runtime"].get("prefetch_bytes", 0)
    acc = tot["prefill_accesses"] + tot["decode_accesses"]
    res_hit = lambda ph: (tot[f"{ph}_hits"] + tot[f"{ph}_ring_hits"] + tot[f"{ph}_prefetch_hits"]) / tot[f"{ph}_accesses"] \
        if tot[f"{ph}_accesses"] else float("nan")
    return {"decode_hit": res_hit("decode"), "prefill_hit": res_hit("prefill"),
            "total_hit": 1 - (tot["prefill_misses"] + tot["decode_misses"]) / acc if acc else float("nan"),
            "evict_rate": (tot["prefill_evictions"] + tot["decode_evictions"]) / acc if acc else float("nan"),
            "gb_read_per_req": tot["bytes_read"] / 1e9 / max(len(rows), 1), "raw": dict(tot)}


def sim_same_sequence(ds, h: dict) -> dict:
    a = h["args"]
    reqs = [i for _ in range(a["repeats"]) for i in a["ids"]]
    return replay(ds, cfg_from_header(h), reqs, prefill_chunk=h["prefill_chunk"], max_decode=a["max_new"] - 1)


def valid(rows) -> list:
    """Rows without swap growth. INVALID_SWAP rows never enter a timing or memory figure (G3); cache counters keep
    every row, because the cache state (and the simulator replay) depends on the full request sequence."""
    return [r for r in rows if not r.get("INVALID_SWAP")]


def timing(rows) -> dict:
    invalid, rows = sum(bool(r.get("INVALID_SWAP")) for r in rows), valid(rows)
    return {"ttft50": pct([r["ttft_s"] for r in rows], 50), "ttft95": pct([r["ttft_s"] for r in rows], 95),
            "tpot50": 1e3 * pct([r["tpot_s"] for r in rows], 50), "tpot95": 1e3 * pct([r["tpot_s"] for r in rows], 95),
            "fp50": pct([r["mem"]["peak_footprint"] for r in rows], 50) / GiB,
            "fpmax": max(r["mem"]["peak_footprint"] for r in rows) / GiB,
            "invalid": invalid}


def label(run) -> tuple[str, float]:
    m = re.match(r"s23_(.+)_([\d.]+)$", run["name"])
    return (m.group(1), float(m.group(2))) if m else (run["name"], float("nan"))


# --------------------------------------------------------------------------------- cache report
def cache_report(d: Path, ds) -> str:
    L = ["# Sprint 2 — Expert-cache policies and prefill/decode separation", "",
         f"Model: flint-mixed-3-4bit @ b1c3058 · routed experts {ROUTED_BYTES/1e9:.2f} GB (12,032 × 1.38 MB) · "
         "M4 Pro 24 GB, default wired limit · experts read with F_NOCACHE from the packed store through the async I/O "
         "pool (16 workers) unless stated · policy parameters chosen on the VAL split (`configs/cache_tuned.json`).", ""]

    # ---- S2.3 simulator on the test split
    tuned = json.loads((REPO_ROOT / "configs/cache_tuned.json").read_text())["budgets"]
    test_reqs = workload(ds, "test")
    L += ["## S2.3a Simulator: E1–E5 on the 20 held-out test requests", "",
          "Requests replayed in suite order with one persistent cache (prefill chunk 512, 127 decode tokens each).", "",
          "| budget | % of routed | config | decode hit | prefill hit | total hit | SSD GB / request | evictions / access |",
          "|---|---|---|---|---|---|---|---|"]
    cfgs = [("E1 no cache", "lru", "shared", True), ("E2 LRU", "lru", "shared", False), ("E3 LRFU", "lrfu", "shared", False),
            ("E4a 2Q", "2q", "shared", False), ("E4b TinyLFU", "tinylfu", "shared", False),
            ("E5 separate + LRU", "lru", "separate", False), ("E5′ separate + TinyLFU", "tinylfu", "separate", False)]
    sim_rows = []
    for b in sorted(tuned, key=float):
        n = slots_for(float(b) * 1e9, EXPERT_BYTES)
        for name, pol, mode, nocache in cfgs:
            if nocache and b != sorted(tuned, key=float)[0]:
                continue
            kw = tuned[b].get(pol, {}).get("policy_kw", {})
            r = replay(ds, CacheConfig(0 if nocache else n, 256, policy=pol, policy_kw=kw, phase_mode=mode), test_reqs)
            st = r["stats"]
            gb = r["total"]["misses"] * EXPERT_BYTES / 1e9 / len(test_reqs)
            acc = r["total"]["accesses"]
            sim_rows.append((b, name, r))
            L.append(f"| {'0' if nocache else b} GB | {0 if nocache else 100 * float(b) * 1e9 / ROUTED_BYTES:.0f}% | {name} | "
                     f"{st['decode']['hit_rate']:.3f} | {st['prefill']['hit_rate']:.3f} | {r['total']['hit_rate']:.3f} | "
                     f"{gb:.1f} | {r['total']['evictions'] / acc:.3f} |")

    # ---- S2.3 engine
    eng = runs(d, "s23_")
    if eng:
        L += ["", "## S2.3b Engine: E1–E5 on the benchmark set, simulator cross-check", "",
              f"Benchmark set ({len(eng[0]['header']['args']['ids'])} requests × {eng[0]['header']['args']['repeats']} repeats, "
              f"{eng[0]['header']['args']['max_new']} new tokens), one engine per row whose cache persists across "
              "requests and repeats. Timings exclude rows whose swap grew (INVALID_SWAP). *sim decode hit* replays the identical request sequence through the simulator "
              "with the configuration recorded in the run header; S2.3 requires |Δ| ≤ 2 points.", "",
              "| config | budget | decode hit | sim decode hit | Δ (pts) | total hit | sim total hit | SSD GB / req | evictions / access | "
              "TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | peak footprint p50 / max (GiB) | rows excluded (INVALID_SWAP) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        worst = 0.0
        for run in sorted(eng, key=lambda r: (label(r)[1], label(r)[0])):
            name, b = label(run)
            e = engine_totals(run["rows"])
            s = sim_same_sequence(ds, run["header"])
            dd = 100 * (e["decode_hit"] - s["stats"]["decode"]["hit_rate"])
            dt = 100 * (e["total_hit"] - s["total"]["hit_rate"])
            worst = max(worst, abs(dd), abs(dt))
            t = timing(run["rows"])
            L.append(f"| {name} | {b:g} GB | {e['decode_hit']:.3f} | {s['stats']['decode']['hit_rate']:.3f} | {dd:+.2f} | "
                     f"{e['total_hit']:.3f} | {s['total']['hit_rate']:.3f} | {e['gb_read_per_req']:.2f} | {e['evict_rate']:.3f} | "
                     f"{t['ttft50']:.2f} / {t['ttft95']:.2f} | {t['tpot50']:.0f} / {t['tpot95']:.0f} | "
                     f"{t['fp50']:.2f} / {t['fpmax']:.2f} | {t['invalid']} |")
        L += ["", f"**Simulator vs engine: largest |Δ| = {worst:.2f} points** "
              f"({'within' if worst <= 2 else 'OUTSIDE'} the 2-point requirement)."]

        again = runs(d / "reruns", "s23_")
        if again:
            orig = {r["name"]: r for r in eng}
            L += ["", "### Repeatability: four configurations measured again in a later session", "",
                  "The table above is one session (on battery). These configurations were re-run hours later (on AC, with "
                  "other apps open) because the originals had swap-flagged rows or a 15 s laptop sleep nearby. They are NOT "
                  "substituted into the table: the drift between sessions is as large as the differences between policies, so "
                  "mixing sessions would bias the comparison. One TinyLFU 3.3 GB row near the sleep remains in the table.", "",
                  "| config | budget | TPOT p50 table / re-run (ms) | rows excluded table / re-run |", "|---|---|---|---|"]
            drift = []
            for run in sorted(again, key=lambda r: label(r)[1]):
                t0, t1 = timing(orig[run["name"]]["rows"]), timing(run["rows"])
                drift.append(abs(t1["tpot50"] - t0["tpot50"]))
                L.append(f"| {label(run)[0]} | {label(run)[1]:g} GB | {t0['tpot50']:.0f} / {t1['tpot50']:.0f} | {t0['invalid']} / {t1['invalid']} |")
            L += ["", f"**Session-to-session drift reaches {max(drift):.0f} ms in TPOT p50, so TPOT differences of that size between "
                  "policies at the same budget are not meaningful.** Hit rates and bytes read are deterministic and unaffected."]

    # ---- S2.4 pollution
    pol = runs(d, "s24_")
    if pol:
        L += ["", "## S2.4 Prefill/decode separation on the pollution workload (§8.4)", "",
              "Workload: a 4-turn session with two ~2k-token prompts arriving between turns — "
              f"`{' → '.join(pol[0]['header']['args']['ids'])}` — 64 new tokens each, "
              f"{pol[0]['header']['args']['repeats']} repeats, 3.3 GB decode cache, one engine per configuration. "
              "*Decode hit after long prefill* = decode-cache hit rate of the session turns that directly follow a long prompt.", "",
              "| configuration | decode hit after long prefill | decode hit (all) | SSD GB total | TPOT p50 (session turns, ms) | "
              "TTFT p50 long prompts (s) | TTFT p50 turns (s) | peak footprint max (GiB) | end-to-end (s) |",
              "|---|---|---|---|---|---|---|---|---|"]
        ids = pol[0]["header"]["args"]["ids"]
        after_long = {ids[i] for i in range(1, len(ids)) if ids[i - 1].startswith("long_context")}
        longs = {i for i in ids if i.startswith("long_context")}
        scored = []
        for run in pol:
            rows = run["rows"]
            al = [r for r in rows if r["id"] in after_long]
            dec_hit_after = sum(r["cache_stats"]["decode"]["hits"] + r["cache_stats"]["decode"]["ring_hits"]
                                + r["cache_stats"]["decode"]["prefetch_hits"] for r in al) / \
                max(1, sum(r["cache_stats"]["decode"]["accesses"] for r in al))
            e = engine_totals(rows)
            rows = valid(rows)
            turns = [r for r in rows if r["id"] not in longs]
            tpot = 1e3 * pct([r["tpot_s"] for r in turns], 50)
            gb = e["raw"]["bytes_read"] / 1e9
            wall = sum(r["wall_s"] for r in rows)
            scored.append((tpot, gb, run["name"]))
            L.append(f"| {run['name'].replace('s24_', '')} | {dec_hit_after:.3f} | {e['decode_hit']:.3f} | {gb:.1f} | {tpot:.0f} | "
                     f"{pct([r['ttft_s'] for r in rows if r['id'] in longs], 50):.2f} | "
                     f"{pct([r['ttft_s'] for r in turns], 50):.2f} | {max(r['mem']['peak_footprint'] for r in rows)/GiB:.2f} | "
                     f"{wall:.0f} |")
        win = min(scored)
        L += ["", f"**Winner (lowest session-turn TPOT p50, ties broken by total SSD bytes): "
              f"`{win[2].replace('s24_', '')}`.** Later Sprint 2 work (S2.7) uses this configuration.",
              "The margin between configurations 2 and 3 is ~1 ms, within the drift above: separation itself is supported by "
              "the SSD-byte and long-prompt TTFT columns, the choice of TinyLFU over LRU is not.",
              "Configuration 4 changes the prefill chunk size, which changes floating-point accumulation order, so "
              "its outputs are not expected to be bit-identical to the 512-chunk golden files (S2.2 covers configurations 1–3)."]

    # ---- S2.9 all-hit floor
    ah = runs(d, "s29_")
    if ah:
        rows = ah[0]["rows"]
        L += ["", "## S2.9 Fixed-pool cache: the all-hit floor", "",
              "`coding-001` with a 10 GB cache: the first run fills the cache; later runs find every expert resident. "
              "Sprint 1's E0-max (fill-until-budget, concatenated slot tensors) had a 42 ms floor for exactly this case; "
              "E0 (fully resident) is 14 ms.", "",
              "| repeat | demand reads | TPOT (ms) | TTFT (s) |", "|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['repeat']} | {r['cache_stats']['runtime']['demand_reads']} | {1e3 * r['tpot_s']:.1f} | {r['ttft_s']:.2f} |")
        hit = [r for r in rows if r["cache_stats"]["runtime"]["demand_reads"] == 0]
        if hit:
            L += ["", f"All-hit TPOT p50: **{1e3 * pct([r['tpot_s'] for r in hit], 50):.1f} ms** "
                  f"(Sprint 1 floor 42 ms, E0 14 ms)."]

    # ---- S2.8 packed store
    er = next(iter(sorted(d.glob("expert_read_packed*.json"))), None) or (REPO_ROOT / "runs/s2/expert_read_packed.json")
    s1 = REPO_ROOT / "reports/data/sprint1/expert_read.json"
    if Path(er).exists():
        x = json.loads(Path(er).read_text())
        y = json.loads(s1.read_text()) if s1.exists() else None
        L += ["", "## S2.8 Packed expert store", "",
              "One preadv per expert into page-aligned slot rows (9 iovecs), vs Sprint 1's in-place 9 extents.", "",
              "| cache | Sprint 1: 9 extents p50 (ms) | Sprint 1: 1 coalesced read p50 (ms) | **packed p50 (ms)** | packed p95 (ms) |",
              "|---|---|---|---|---|"]
        for c in ("cold", "warm"):
            s1c = y[c] if y else x[c]
            L.append(f"| {c} | {s1c['extents_9']['p50_ms']:.2f} | {s1c['coalesced_1']['p50_ms']:.2f} | "
                     f"**{x[c]['packed_1']['p50_ms']:.2f}** | {x[c]['packed_1']['p95_ms']:.2f} |")
        if "token_batch" in x:
            L += ["", "One decode token's worth of misses (6 random experts × 47 layers) through the async I/O pool:", "",
                  "| cache | extents: ms / token | packed: ms / token | packed GB/s |", "|---|---|---|---|"]
            for c in ("cold", "warm"):
                tb = x["token_batch"][c]
                L.append(f"| {c} | {tb['extents']['ms_per_token_p50']:.0f} | {tb['packed']['ms_per_token_p50']:.0f} | "
                         f"{tb['packed']['GBps']:.2f} |")
        L += ["", "Destination alignment matters: the same packed read into misaligned buffers costs ~1.4 ms cold "
              "(F_NOCACHE cannot DMA into them); the engine's MLX pool rows are 16 KiB-aligned."]

    # ---- golden (latest run of the cached golden tests)
    log = d / "golden_cached.log"
    m = re.findall(r"(\d+ passed[^\n]*)", log.read_text()) if log.exists() else []
    if m:
        L += ["", "## Correctness (S2.2 / S2.6 / S2.8 golden half)", "",
              "`pytest -m golden -k cached`, 20 golden prompts per configuration: no cache on the packed store (E1), 2 GB shared LRU "
              "on the in-place store, 6 GB phase-separated TinyLFU on the packed store, and 4 GB separate LRU with prefetch on the "
              f"packed store: **{m[-1]}**."]
    L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------------------- prefetch report
def lead_times(events_path: Path) -> dict:
    """lead = demand time - completion of the prefetch read that served it (ms); negative = the read was
    still in flight when the layer needed it. Each demand is matched to the latest prefetch read of the
    same (request, repeat, layer, expert) submitted before the demand."""
    if not events_path.exists():
        return {}
    reads, demands = defaultdict(list), []
    for line in events_path.open():
        ev = json.loads(line)
        k = (ev["req"], ev["rep"], ev["layer"], ev["expert"])
        if ev["event"] == "read" and ev.get("kind") == "prefetch":
            reads[k].append((ev["submit_ns"], ev["end_ns"]))
        elif ev["event"] == "pf_demand":
            demands.append((k, ev["t_ns"], bool(ev["detail"]) and ev["detail"][0] == "True"))
    leads, late = [], 0
    for k, t, inflight in demands:
        late += inflight
        cand = [end for sub, end in reads.get(k, ()) if sub <= t]
        if cand:
            leads.append((t - max(cand)) / 1e6)
    if not leads:
        return {"n": len(demands), "late": late}
    a = np.array(leads)
    return {"n": len(demands), "late": late, "late_frac": late / max(len(demands), 1),
            "p10": float(np.percentile(a, 10)), "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90))}


def bootstrap_tpot(base_rows, rows, B=4000, seed=0) -> tuple[float, float, float]:
    """Mean TPOT difference (rows - base, ms) with a 95% CI, resampling repeats within each request."""
    rng = np.random.default_rng(seed)
    by = lambda rs: {i: np.array([r["tpot_s"] for r in rs if r["id"] == i]) for i in {r["id"] for r in rs}}
    a, b = by(valid(base_rows)), by(valid(rows))
    ids = sorted(set(a) & set(b))
    d = np.mean([b[i].mean() - a[i].mean() for i in ids]) * 1e3
    boots = []
    for _ in range(B):
        boots.append(np.mean([rng.choice(b[i], len(b[i])).mean() - rng.choice(a[i], len(a[i])).mean() for i in ids]) * 1e3)
    return float(d), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def prefetch_report(d: Path) -> str:
    rs = runs(d, "s27_")
    if not rs:
        raise SystemExit("no s27_*.jsonl runs")
    # Baseline = no prefetch but with the same early GPU start the prefetch runs use. `E5-base` predates that
    # fix (its GPU work started only at the next sync), so it is kept as a row but not used as the baseline.
    base = next((r for r in rs if r["name"] == "s27_E5-earlystart"), None) or next(r for r in rs if "E5" in r["name"])
    h = base["header"]
    L = ["# Sprint 2 — Runtime prefetch (S2.7)", "",
         "> **Superseded on AC power.** These gains were measured while the GPU clocked down during read waits. With the GPU kept "
         "warm (now the default on AC), combined prefetch made decode ~4-5 ms *slower* at both cache sizes: see "
         "`gpu_idle_slowdown.md`.", "",
         f"Fixed decode-cache budget {h['args']['budget_gb']} GB, base configuration = the S2.4 winner "
         f"(`{h['cache_cfg']['policy']}`, {h['cache_cfg']['phase_mode']}), packed store, async I/O pool. One-layer "
         "lookahead: after layer l routes, the predictor scores layer l+1 and the top-M candidates whose predicted "
         "membership clears the tier's confidence cutoff (chosen on the val split, `configs/prefetch_tuned.json`) are read "
         f"into the prefetch FIFO. Benchmark set, {h['args']['repeats']} repeats, {h['args']['max_new']} new tokens. "
         "Decode-phase metrics only.", "",
         "| run | predictor | M | cutoff | TPOT p50 / p95 (ms) | ΔTPOT vs E5 mean [95% CI] (ms) | demand-miss stall / token (ms) | "
         "demanded experts served by prefetch | prefetch accuracy (used / issued) | wasted prefetch GB / request | "
         "lead time p10 / p50 / p90 (ms) | late (in flight at demand) | candidates skipped as resident/in-flight |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    verdicts = []
    for run in sorted(rs, key=lambda r: r["name"]):
        a = run["header"]["args"]
        rows = run["rows"]
        dec_tokens = sum(max(r["new_tokens"] - 1, 0) for r in rows)
        stall = sum(r["cache_stats"]["runtime"].get("decode_io_wait_ns", 0)
                    + r["cache_stats"]["runtime"].get("decode_prefetch_wait_ns", 0) for r in rows)
        pf = defaultdict(int)
        acc = phits = 0
        for r in rows:
            for k, v in r["cache_stats"]["prefetch"].items():
                pf[k] += v
            acc += r["cache_stats"]["decode"]["accesses"]
            phits += r["cache_stats"]["decode"]["prefetch_hits"]
        lt = lead_times(run["path"].with_suffix(".events.jsonl"))
        t = timing(rows)
        if run is base:
            dcell = "—"
        else:
            dm, lo, hi = bootstrap_tpot(base["rows"], rows)
            dcell = f"{dm:+.1f} [{lo:+.1f}, {hi:+.1f}]"
            verdicts.append((run["name"], dm, lo, hi))
        cand = pf["issued"] + pf["skipped_resident"] + pf["dropped_no_slot"]
        L.append(f"| {run['name'].replace('s27_', '')} | {a.get('prefetch')} | {a.get('prefetch_m')} | "
                 f"{a.get('prefetch_min_score_resolved', '—')} | {t['tpot50']:.0f} / {t['tpot95']:.0f} | {dcell} | "
                 f"{stall / 1e6 / max(dec_tokens, 1):.1f} | {phits / max(acc, 1):.3f} | "
                 f"{pf['used'] / max(pf['issued'], 1):.3f} | {pf['wasted'] * EXPERT_BYTES / 1e9 / max(len(rows), 1):.2f} | "
                 + (f"{lt['p10']:.2f} / {lt['p50']:.2f} / {lt['p90']:.2f} | {lt['late_frac']:.1%} | " if "p50" in lt else "— | — | ")
                 + f"{pf['skipped_resident'] / max(cand, 1):.1%} |")
    L += ["", "Runs were sequential on a Mac in normal use (browser and music player open), so treat differences of a few ms "
          "between predictors as ties. Between-run activity is not captured by the CIs, which resample repeats within a run; "
          "`E5-earlystart` and `E5-earlystart-end` bracket the trigram runs and show how far the machine drifted.", "",
          "Duplicate prefetch reads are impossible by construction (a candidate that is resident or already in "
          "flight is skipped; a demand for an in-flight expert waits on that read), so the duplicate-prefetch rate is 0; "
          "the last column is how often deduplication fired. Stall = decode-phase main-thread time blocked on demand "
          "reads plus in-flight prefetches it needed, per decode token.", "",
          "## Did prefetch lower TPOT beyond noise?", ""]
    for name, dm, lo, hi in verdicts:
        v = "**yes**" if hi < 0 else ("**no — slower**" if lo > 0 else "**no (within noise)**")
        L.append(f"- `{name.replace('s27_', '')}`: ΔTPOT {dm:+.1f} ms [{lo:+.1f}, {hi:+.1f}] → {v}")
    L.append("")
    L += prefetch_8gb_section(d.parent / "h2_8gb")
    return "\n".join(L)


def prefetch_8gb_section(d: Path) -> list[str]:
    """Prefetch at an 8.3 GB cache: each setup run twice in mirrored order (scripts/prefetch_8gb.sh)."""
    order = ("none-1", "combined-1", "trigram-1", "trigram-2", "combined-2", "none-2")
    if not all((d / f"{n}.jsonl").exists() for n in order):
        return []
    R = {n: load_run(d / f"{n}.jsonl")["rows"] for n in order}
    L = ["## Prefetch at an 8.3 GB cache", "",
         "Same base configuration and benchmark set, 5 repeats per run, run in the order " + " → ".join(order) +
         " so slow drift cancels out (on battery, other apps open). Δ is the mean TPOT difference against both no-prefetch runs "
         "pooled, with a 95% bootstrap CI; swap-flagged rows are excluded from timings.", "",
         "| setup | TPOT p50 run 1 / run 2 (ms) | pooled p50 (ms) | ΔTPOT mean [95% CI] (ms) | read stall / token (ms) | demand reads / token | "
         "prefetches issued / token | used / issued | late | rows excluded |", "|---|---|---|---|---|---|---|---|---|---|"]
    base = R["none-1"] + R["none-2"]
    for k in ("none", "combined", "trigram"):
        rows = R[f"{k}-1"] + R[f"{k}-2"]
        tok = sum(r["new_tokens"] - 1 for r in rows)
        tot = lambda grp, key: sum(r["cache_stats"][grp].get(key, 0) for r in rows)
        stall = (tot("runtime", "decode_io_wait_ns") + tot("runtime", "decode_prefetch_wait_ns")) / 1e6 / tok
        lts = [lead_times(d / f"{k}-{i}.events.jsonl") for i in (1, 2)]
        n = sum(x.get("n", 0) for x in lts)
        late = f"{sum(x.get('late', 0) for x in lts) / n:.0%}" if n else "—"
        delta = "—" if k == "none" else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*bootstrap_tpot(base, rows))
        iss = tot("prefetch", "issued")
        L.append(f"| {k} | {timing(R[k + '-1'])['tpot50']:.1f} / {timing(R[k + '-2'])['tpot50']:.1f} | {timing(rows)['tpot50']:.1f} | {delta} | "
                 f"{stall:.1f} | {tot('decode', 'misses') / tok:.0f} | {iss / tok:.0f} | "
                 + (f"{tot('prefetch', 'used') / iss:.2f}" if iss else "—") + f" | {late} | {timing(rows)['invalid']}/{len(rows)} |")
    dm, lo, hi = bootstrap_tpot(R["none-1"], R["none-2"])
    L += ["", f"Drift between the first and last run (both without prefetch): {dm:+.1f} ms [{lo:+.1f}, {hi:+.1f}]. The trigram "
          "tables use 0.34 GB outside the cache budget, so trigram's lead over combined is not at equal memory.", ""]
    return L


def main() -> None:
    from traces.collect import dataset_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("cache", "prefetch"))
    ap.add_argument("--runs", default="runs/h2")
    ap.add_argument("--config", default="configs/flint.yaml")
    a = ap.parse_args()
    d = Path(a.runs)
    data = REPO_ROOT / "reports/data/sprint2"
    data.mkdir(parents=True, exist_ok=True)
    if a.what == "cache":
        out = REPO_ROOT / "reports/sprint2_cache_policies.md"
        out.write_text(cache_report(d, load(dataset_dir(a.config))))
        pats = ("s23_*.jsonl", "s24_*.jsonl", "s29_*.jsonl", "expert_read_packed*.json")
    else:
        out = REPO_ROOT / "reports/sprint2_prefetch.md"
        out.write_text(prefetch_report(d))
        pats = ("s27_*.jsonl",)
        (data / "prefetch_8gb").mkdir(exist_ok=True)
        for p in (d.parent / "h2_8gb").glob("*.jsonl"):
            if not p.name.endswith(".events.jsonl"):
                shutil.copy(p, data / "prefetch_8gb" / p.name)
    for p in (d / "reruns").glob("s23_*.jsonl") if a.what == "cache" else ():
        (data / "reruns").mkdir(exist_ok=True)
        shutil.copy(p, data / "reruns" / p.name)
    for pat in pats:
        for p in d.glob(pat):
            if not p.name.endswith(".events.jsonl"):
                shutil.copy(p, data / p.name)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
