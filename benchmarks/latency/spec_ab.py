"""Speculative decoding against plain decoding, end to end (S4.2, S4.4). HEAVY: full checkpoint, GPU kept warm in every arm.

    python -m benchmarks.latency.spec_ab --split val --arms none early-6 plain:pf=look,w=1 dflash:k=3,pf=look,w=1 --out runs/s4/val.jsonl

Same design as activation_ab: one engine, each arm makes a whole pass over the prompts, the order of the arms reverses every round, rounds are
even. Every arm gets the same memory, `--budget-gb`: a drafter's weights and the slots for predicted reads are taken OUT of its expert cache
(the 48 MB of one-layer predictor maps are not, in any arm). Every request is compared with the reference: routes and router weights always, tokens and
logits where golden files exist (test split).

Arms: `<drafter>[:key=value,...]`, drafter plain (no drafting), dflash, copy, self, stall (self, but inside the SSD waits). Short names: `none` = plain; `early-6` = plain:pf=early.
    pf    prefetch: none (default), early (next layer), look (next two layers, sorted queue)
    m     predicted experts per token and layer (6)
    r     threads reading from the SSD while decoding (early: 16, look: 2)
    w     1: the three cheaper waits (warm_queue, decode_buffer_mb, decode_switch_us)
    g     gates: layers queued on the GPU while it waits for the host inside a kernel (0: stop at every layer; 3)
    s     slots for predicted reads (default: 2 * m * (k + 1), at most 64)
    k     most tokens drafted per pass (7)
    us    stall only: microseconds one piece of a draft is given (160)
    h     1: the pending token goes ahead and its reads start before the draft (speculative.HeadStart)
    stop  1: verify only the drafted tokens that are expected to pay for themselves (configs/spec_stopper.json)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common.memwatch import MemWatch
from common.sysinfo import REPO_ROOT, on_ac_power, run_manifest

LOOK_CUTS = {3.3: (0.4, 0.6), 8.3: (0.3, 0.4)}          # chosen on validation (reports/data/lookahead)
STOPPER = REPO_ROOT / "configs/spec_stopper.json"
DFLASH = ("incoai/Flint-DFlash2", "39b0a7f7a12a14461b9eac8d90a9fcec24168889")


def dflash_path() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(DFLASH[0], revision=DFLASH[1], allow_patterns=["*.json", "*.safetensors", "README.md"], local_files_only=True)


def parse(arm: str) -> dict:
    kind, _, rest = {"none": "plain", "early-6": "plain:pf=early"}.get(arm, arm).partition(":")
    given = {k: v if k == "pf" else float(v) if "." in v else int(v) for k, v in (x.split("=") for x in rest.split(",") if x)}
    pf = given.get("pf", "none")
    o = {"kind": kind, "pf": pf, "k": 0 if kind == "plain" else 7, "m": 0 if pf == "none" else 6, "r": 2 if pf == "look" else 16, "w": 0, "h": 0, "g": 0, "stop": 0}
    if kind not in ("plain", "dflash", "copy", "self", "stall") or pf not in ("none", "early", "look") or set(given) - set(o) - {"s", "us"} or (pf == "none" and "m" in given):
        raise ValueError(f"bad arm {arm!r}")
    o |= given
    return {"s": min(64, 2 * o["m"] * (o["k"] + 1))} | o


def stop_key(a: dict, budget_gb: float) -> str:
    """The cost of a pass depends on the engine around the drafter, so each combination has its own rule."""
    return f"{a['kind']}|{budget_gb} GB|pf={a['pf']},w={a['w']}" + (",g" if a["g"] else "")


class Arms:
    """Builds the engine once and switches it between arms."""

    def __init__(self, config, arms, budget_gb, *, timeline=False, bits=8):
        from adapters.flint.spec import load_model_config, spec_from_config
        from benchmarks.run import ACTIVATION_MAPS, tuned_policy_kw
        from cache.manager import CacheConfig
        from benchmarks.latency.lookahead_ab import LOOKAHEAD_MAPS
        from prefetch.activation import EnginePredictor, LookaheadPredictor
        from runtime.mlx.engine import build_engine
        from storage.io.aio import IOPool, PriorityIOPool
        from runtime.mlx.speculative import CopyDrafter, DFlashDrafter, SelfDrafter, StallDrafter
        from storage.manifest.build import manifest_path_from_config
        from storage.packer.pack import PackedStore, default_out
        from traces.popularity import prefill_popularity

        self.cfg, self.spec, self.config = load_model_config(config), spec_from_config(config), config
        self.arms, self.budget = {a: parse(a) for a in arms}, budget_gb * 1e9
        self.nb = self.spec.expert_nbytes(self.spec.moe_layers[0])
        smax = max(a["s"] for a in self.arms.values())
        self.eng = build_engine(self.spec, "cached", json.loads(manifest_path_from_config(config).read_text()), wait_mode="warm", record_events=timeline,
                                store=PackedStore(default_out(config), ckpt_path=self.spec.path, nocache=True), prefill_hot=prefill_popularity(),
                                predictor=EnginePredictor.load(ACTIVATION_MAPS), prefetch_m=6,
                                cache_cfg=CacheConfig(int(self.budget // self.nb), 256, policy="tinylfu", phase_mode="separate", prefetch_slots=max(smax, 6),
                                                      policy_kw=tuned_policy_kw("tinylfu", budget_gb)))
        rt = self.eng.runtime
        self.near, self.look, self.ios = rt.predictor, None, {("fifo", 16): rt.io}
        if any(a["pf"] == "look" for a in self.arms.values()):
            self.look = LookaheadPredictor.load(LOOKAHEAD_MAPS, cuts=LOOK_CUTS[budget_gb], m=6, top_k=self.spec.top_k)
        for a in self.arms.values():
            key = ("sorted" if a["pf"] == "look" else "fifo", a["r"])
            if key not in self.ios:
                self.ios[key] = (PriorityIOPool if a["pf"] == "look" else IOPool)(rt.store, rt.pool.host, workers=a["r"])
        self.drafters, self.gates = {}, {}
        for a in self.arms.values():
            if a["kind"] == "dflash" and "dflash" not in self.drafters:
                self.drafters["dflash"] = DFlashDrafter(self.eng.lm, dflash_path(), bits=bits or None)
            elif a["kind"] == "copy":
                self.drafters["copy"] = CopyDrafter()
            elif a["kind"] == "self":
                self.drafters["self"] = SelfDrafter(self.eng)
            elif a["kind"] == "stall":
                self.drafters["stall"] = StallDrafter(self.eng)
        self.stoppers = json.loads(STOPPER.read_text()) if STOPPER.exists() else {}

    def set(self, arm: str) -> int:
        """Prepare a pass of `arm`; returns its cache size in slots."""
        a, rt = self.arms[arm], self.eng.runtime
        rt._drain()
        rt.cache.release()
        rt.M, rt.early, rt.min_score, rt.look = a["m"], True, -float("inf"), a["pf"] == "look"
        rt.predictor, rt.io = self.look if rt.look else self.near, self.ios["sorted" if rt.look else "fifo", a["r"]]
        if rt.look:
            rt.predictor.m = a["m"]
        rt.cache.prefetch_limit = a["s"]
        rt.warm_queue, self.eng.decode_buffer_mb, self.eng.decode_switch_us = (True, 1 << 20, 20) if a["w"] else (False, None, None)
        self.eng.gates = self._gates(a["g"])
        if a["kind"] == "stall":
            self.drafters["stall"].piece_s = a.get("us", 160) * 1e-6
        extra = self.drafters[a["kind"]].nbytes if a["kind"] in self.drafters else 0
        if rt.look:
            extra += self.look.nbytes - self.near.nbytes      # one layer ahead is in every arm; the second is paid for
        slots = int((self.budget - extra) // self.nb) - a["s"]
        if slots != rt.cfg.capacity_slots:
            rt.resize(slots)
        return slots

    def _gates(self, lead: int):
        if not lead:
            return None
        if lead not in self.gates:
            from runtime.mlx.gated import GatedDecode

            self.gates[lead] = GatedDecode(self.eng.runtime, lead=lead)
        return self.gates[lead]

    def generate(self, arm: str, ids, max_new: int):
        from runtime.mlx.engine import generate
        from runtime.mlx.speculative import Stopper, generate_speculative

        a, chunk = self.arms[arm], self.cfg["runtime"]["prefill_chunk"]
        if a["kind"] == "plain":
            return generate(self.eng, ids, max_new, prefill_chunk=chunk)
        stop = None
        if a["stop"]:
            s = self.stoppers[stop_key(a, self.budget / 1e9)]
            stop = Stopper(s["cost_ms"], tuple(s["calib"]), a["k"], s["draft_ms"])
        return generate_speculative(self.eng, ids, max_new, self.drafters[a["kind"]], k=a["k"], stopper=stop, prefill_chunk=chunk, head_start=bool(a["h"]))

    def close(self):
        from runtime.mlx.engine import close_engine

        rt = self.eng.runtime
        rt._drain()
        self.gates.clear()
        rt.io, rt.look = self.ios.pop(("fifo", 16)), False
        for io in self.ios.values():
            io.close()
        for d in self.drafters.values():
            d.close()
        self.drafters.clear()
        close_engine(self.eng)


def check(config, rid: str, g) -> str:
    """Raises unless `g` equals the stored reference. Returns what was compared."""
    from benchmarks.correctness.golden import golden_dir, load_golden
    from traces.collect import dataset_dir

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


def main() -> None:
    from transformers import AutoTokenizer

    from benchmarks.run import cache_delta, cache_snapshot
    from cache.sim import load
    from prefetch.offline_eval import sequences
    from traces.collect import dataset_dir
    from traces.prompts import load_suite, render

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--split", choices=("train", "val", "test"), required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--prompts", type=int, default=6, help="spread evenly over the split")
    ap.add_argument("--budget-gb", type=float, default=3.3)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--drafter-bits", type=int, default=8, help="0: BF16")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.rounds % 2:
        ap.error("--rounds must be even")
    ids = list(sequences(load(dataset_dir(a.config)), a.split))
    ids = [ids[i] for i in np.linspace(0, len(ids) - 1, min(a.prompts, len(ids))).round().astype(int)]
    guard = dict(max_footprint=int((a.budget_gb + 9) * 1e9), max_swap_growth=2**30)
    with MemWatch(**guard):
        x = Arms(a.config, a.arms, a.budget_gb, bits=a.drafter_bits)
    suite, tok, out = {r["id"]: r for r in load_suite()}, AutoTokenizer.from_pretrained(str(x.spec.path)), Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out, "w") as f:
        f.write(json.dumps({"type": "header", **run_manifest(), "args": vars(a), "model": x.cfg["model"], "prompts": ids, "arms": x.arms,
                            "drafter_bytes": {k: d.nbytes for k, d in x.drafters.items()}}) + "\n")
        for rnd in range(-1, a.rounds):                 # round -1 warms the cache up and is thrown away
            for arm in (a.arms[:1] if rnd < 0 else a.arms if rnd % 2 == 0 else a.arms[::-1]):
                slots = x.set(arm)
                for rid in ids:
                    c0 = cache_snapshot(x.eng)
                    with MemWatch(**guard) as w:
                        g = x.generate(arm, render(tok, suite[rid]), a.max_new)
                    checked = check(a.config, rid, g)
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
        print(line, flush=True)


if __name__ == "__main__":
    main()
