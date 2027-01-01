"""Speculative decoding against plain decoding, end to end (S4.2, S4.4). HEAVY: full checkpoint, GPU kept warm in every arm.

    python -m benchmarks.spec_ab --split val --arms none early-6 plain:pf=look,w=1 dflash:k=3,pf=look,w=1 --out runs/s4/val.jsonl

One engine: each arm makes a whole pass over the prompts, the order of the arms reverses every round, rounds are
even. Every arm gets the same memory, `--budget-gb`: a drafter's weights and the slots for predicted reads are taken OUT of its expert cache
(the 48 MB of one-layer predictor maps are not, in any arm). Every request is compared with the reference: routes and router weights always, tokens and
logits where golden files exist (test split).

Arms: `<drafter>[:key=value,...]`, drafter plain (no drafting), dflash, copy, self, stall (self, but inside the SSD waits). Short names: `none` = plain; `early-6` = plain:pf=early.
    pf    prefetch: none (default), early (next layer), look (next two layers, sorted queue)
    m     predicted experts per token and layer (6)
    r     threads reading from the SSD while decoding (early: 16, look: 2)
    w     1: the three cheaper waits (warm_queue, decode_buffer_mb, decode_switch_us)
    g     gates: layers queued on the GPU while it waits for the host inside a kernel (0: stop at every layer; 3)
    f     1: the work between two passes shortened: gates served by a thread of their own (then g=8), readers with priority, output layer read once
          for all tokens, leaner draft queued behind it (lean.py)
    v     1: most of Flint's word vectors stay on the SSD (word_vectors.py) and their 0.3 GB go to the expert cache. The other arms of such a run
          use the same table but do not get the memory
    b     1: prompts are read into rows lent by the expert cache, which is 512 experts larger for it (prefill.LayerMajorPrefill.borrow)
    s     slots for predicted reads (default: 2 * m * (k + 1), at most 64)
    k     most tokens drafted per pass (7)
    us    stall only: microseconds one piece of a draft is given (160)
    h     1: the pending token goes ahead and its reads start before the draft (speculative.HeadStart)
    t     1: draw the tokens with the checkpoint's recommended settings instead of taking the most likely one. No stored reference exists for that:
          all arms with t=1 have to produce the same tokens as the first of them
    stop  1: verify only the drafted tokens that are expected to pay for themselves (configs/spec_stopper.json)
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np

from engine.common.memwatch import MemWatch
from engine.common.sysinfo import on_ac_power, run_manifest
from engine.runtime.profiles import STOPPER, Arms, dflash_path, parse, stop_key  # noqa: F401  (other benchmarks take them from here)


def ssd_use(reads, gates, times) -> dict:
    """What the SSD did while the tokens were generated. reads: ReadResults; gates: the log of GatedDecode; times: when each pass ended, in ns.
    Between two passes = from opening the last gate of one to seeing the first route of the next."""
    t0, t1, L = min(t for *_, t, _ in gates), max(times), max(at for _, at, *_ in gates)
    last, first = {p: o for p, at, _, o in gates if at == L}, {p: s for p, at, s, _ in gates if at == 0}
    gaps = [(last[p], first[p + 1]) for p in sorted(last) if p + 1 in first]
    idle, end, busy, n = [], t0, 0, 0
    for a, b, size in sorted((r.start_ns, r.end_ns, r.nbytes) for r in reads if r.end_ns > t0 and r.start_ns < t1):
        if a > end:
            idle.append((end, a))
        busy, end, n = busy + max(0, b - max(a, end)), max(end, b), n + size
    idle.append((end, t1))
    between = [sum(max(0, min(y, b) - max(x, a)) for x, y in idle) for a, b in gaps]
    return {"busy": busy / (t1 - t0), "gb_s": n / max(busy, 1), "idle_between_ms": float(np.mean(between)) / 1e6, "between_ms": float(np.mean([b - a for a, b in gaps])) / 1e6}


def check(config, rid: str, g) -> str:
    """Raises unless `g` equals the stored reference. Returns what was compared."""
    from benchmarks.golden import golden_dir, load_golden
    from engine.traces.collect import dataset_dir

    with np.load(dataset_dir(config) / f"{rid}.npz") as z:
        n = len(g.routes["decode"][1])
        if not (np.array_equal(z["decode_experts"][:n], g.routes["decode"][1]) and np.array_equal(z["decode_weights"][:n], g.routes["decode"][2])):
            raise AssertionError(f"{rid}: routes or router weights differ from the stored trace")
    f = golden_dir(config) / f"{rid}.npz"
    if not f.exists():
        return "routes+weights"
    z, n = load_golden(f), len(g.tokens)
    if g.tokens != z["tokens"][:n].tolist() or not np.array_equal(g.topk_logits, z["topk_logits"][:n]) or not np.array_equal(g.topk_ids, z["topk_ids"][:n]):
        raise AssertionError(f"{rid}: tokens or logits differ from the golden file")
    return "routes+weights+tokens+logits"


def same_as_first(seen: dict, rid: str, g) -> str:
    ref = seen.setdefault(rid, g)
    if g.tokens != ref.tokens or not np.array_equal(g.topk_logits, ref.topk_logits) or not np.array_equal(g.topk_ids, ref.topk_ids):
        raise AssertionError(f"{rid}: drawn tokens or logits differ between two arms")
    return "tokens+logits, against the first arm"


def main() -> None:
    from transformers import AutoTokenizer

    from benchmarks.run import cache_delta, cache_snapshot
    from engine.cache.sim import load
    from engine.prefetch.offline_eval import sequences
    from engine.traces.collect import dataset_dir
    from engine.traces.prompts import load_suite, render

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--split", choices=("train", "val", "test"), required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--prompts", type=int, default=6, help="spread evenly over the split")
    ap.add_argument("--budget-gb", type=float, default=3.3)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--drafter-bits", type=int, default=8, help="0: BF16")
    ap.add_argument("--form", choices=("auto", "compact", "packed"), default="auto", help="which expert files (storage/packer/compact.py)")
    ap.add_argument("--ssd", action="store_true", help="also record what the SSD does while decoding (arms with gates only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.rounds % 2:
        ap.error("--rounds must be even")
    ids = list(sequences(load(dataset_dir(a.config)), a.split))
    ids = [ids[i] for i in np.linspace(0, len(ids) - 1, min(a.prompts, len(ids))).round().astype(int)]
    guard = dict(max_footprint=int((a.budget_gb + 9) * 1e9), max_swap_growth=2**30)
    with MemWatch(**guard):
        x = Arms(a.config, a.arms, a.budget_gb, bits=a.drafter_bits, form=a.form)
    suite, tok, out = {r["id"]: r for r in load_suite()}, AutoTokenizer.from_pretrained(str(x.spec.path)), Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, drawn = [], {}
    with open(out, "w") as f:
        f.write(json.dumps({"type": "header", **run_manifest(), "args": vars(a), "model": x.cfg["model"], "prompts": ids, "arms": x.arms,
                            "drafter_bytes": {k: d.nbytes for k, d in x.drafters.items()}}) + "\n")
        for rnd in range(-1, a.rounds):                 # round -1 warms the cache up and is thrown away
            for arm in (a.arms[:1] if rnd < 0 else a.arms if rnd % 2 == 0 else a.arms[::-1]):
                slots = x.set(arm)
                for rid in ids:
                    c0 = cache_snapshot(x.eng)
                    if a.ssd:
                        x.eng.runtime.read_log, x.eng.gates.log = [], []
                    with MemWatch(**guard) as w:
                        g = x.generate(arm, render(tok, suite[rid]), a.max_new, seed=(0, zlib.crc32(rid.encode())))
                    checked = same_as_first(drawn, rid, g) if x.arms[arm]["t"] else check(a.config, rid, g)
                    if rnd < 0:
                        continue
                    d, m, n = cache_delta(c0, cache_snapshot(x.eng)), w.summary(), len(g.decode_step_s)
                    q = d["runtime"]
                    r = {"round": rnd, "id": rid, "arm": arm, "slots": slots, "tokens": n, "tpot_mean_ms": g.tpot_s * 1e3,
                         "tpot_p50_ms": float(np.median(g.decode_step_s) * 1e3), "tpot_p95_ms": float(np.percentile(g.decode_step_s, 95) * 1e3), "ttft_s": g.ttft_s,
                         "io_wait_ms": (q.get("decode_io_wait_ns", 0) + q.get("decode_prefetch_wait_ns", 0)) / 1e6 / n, "gpu_wait_ms": q.get("decode_sync_ns", 0) / 1e6 / n,
                         "demand_reads": q.get("decode_reads", 0) / n, "prefetch": {k: v / n for k, v in d["prefetch"].items()},
                         "ssd_mb": (q["bytes_read"] - q["stage_wasted_bytes"] - q.get("prefill_reads", 0) * x.nb) / 1e6 / n,
                         "checked": checked, "ac_power": on_ac_power(), "peak_footprint": m.peak_footprint, "swap_delta": m.swap_delta, "INVALID_SWAP": m.invalid_swap}
                    if a.ssd:
                        r["ssd"] = ssd_use(x.eng.runtime.read_log, x.eng.gates.log, g.decode_t_ns)
                        x.eng.runtime.read_log = x.eng.gates.log = None
                    if hasattr(g, "spec"):
                        s = g.spec
                        r["spec"] = {"rounds": s.rounds, "drafted": s.drafted, "accepted": s.accepted, "draft_ms": s.draft_ns / 1e6, "propose_ms": s.propose_ns / 1e6, "verify_ms": s.verify_ns / 1e6, "log": s.log}
                    rows.append(r)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
            print(f"round {rnd} done", flush=True)
    x.close()
    summarize(rows, a.arms)


def summarize(rows, arms) -> None:
    base = {(r["round"], r["id"]): r["tpot_mean_ms"] for r in rows if r["arm"] == arms[0]}
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        q = lambda k: float(np.mean([r[k] for r in rs]))
        dl = [r["tpot_mean_ms"] - base[r["round"], r["id"]] for r in rs]
        line = (f"{arm:22s} slots {rs[0]['slots']} TPOT mean {q('tpot_mean_ms'):5.1f} ({np.mean(dl):+5.1f} vs {arms[0]}, worst {max(dl):+.1f}) | wait reads {q('io_wait_ms'):4.1f} gpu {q('gpu_wait_ms'):4.1f} | "
                f"demand {q('demand_reads'):5.1f} pf issued {np.mean([r['prefetch']['issued'] for r in rs]):5.1f} used {np.mean([r['prefetch']['used'] for r in rs]):5.1f} | "
                f"SSD {q('ssd_mb'):.0f} MB/token | swap flagged {sum(r['INVALID_SWAP'] for r in rs)}")
        if "spec" in rs[0]:
            s = {k: sum(r["spec"][k] for r in rs) for k in ("rounds", "drafted", "accepted", "draft_ms", "verify_ms")}
            line += (f" | {s['accepted'] / s['rounds'] + 1:.2f} tokens/pass, accepted {s['accepted'] / max(1, s['drafted']):.0%} of {s['drafted'] / s['rounds']:.1f}, "
                     f"draft {s['draft_ms'] / s['rounds']:.1f} ms, pass {s['verify_ms'] / s['rounds']:.0f} ms")
        if "ssd" in rs[0]:
            s = {k: float(np.mean([r["ssd"][k] for r in rs])) for k in rs[0]["ssd"]}
            line += f" | SSD busy {s['busy']:.0%} at {s['gb_s']:.2f} GB/s, between passes {s['between_ms']:.1f} ms, idle for {s['idle_between_ms']:.1f} of them"
        by = {}
        for r in rs:
            by.setdefault(r["id"], []).append(r["tpot_mean_ms"] - base[r["round"], r["id"]])
        d, rng = np.array([np.mean(v) for v in by.values()]), np.random.default_rng(0)
        lo, hi = np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), (2.5, 97.5))
        print(line + f" | 95% interval of the difference {lo:+.2f} to {hi:+.2f}", flush=True)


if __name__ == "__main__":
    main()
