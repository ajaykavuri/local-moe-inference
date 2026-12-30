"""Trace-driven expert-cache simulator (Sprint 2 item 1).

Replays route traces through `engine.cache.manager.SlotCache` with the engine's exact call structure:
one call per (prefill chunk, MoE layer) and per (decode token, MoE layer), each carrying that
call's unique experts, the cache persisting across the requests of a workload. Because the engine
drives the same SlotCache with the same calls, simulator and engine make identical decisions.

    python -m engine.cache.sim --budgets-gb 0.83 3.3 8.3 --workload test
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engine.cache.manager import CacheConfig, SlotCache

GB = 1e9


@dataclass
class Trace:
    request_id: str
    category: str
    split: str
    session: str | None
    prefill: np.ndarray   # [P, n_moe, k] int
    decode: np.ndarray    # [D, n_moe, k] int  (D = generated tokens - 1)


@dataclass
class Dataset:
    traces: dict[str, Trace]
    order: list[str]
    moe_layers: list[int]
    num_experts: int
    top_k: int
    prefill_chunk: int


def load(root: str | Path) -> Dataset:
    root = Path(root)
    recs = [json.loads(l) for l in (root / "index.jsonl").read_text().splitlines() if l.strip()]
    traces = {}
    for r in recs:
        with np.load(root / r["file"]) as z:
            traces[r["request_id"]] = Trace(r["request_id"], r["category"], r["split"], r.get("session"),
                                            z["prefill_experts"].astype(np.int32), z["decode_experts"].astype(np.int32))
    m = recs[0]
    return Dataset(traces, [r["request_id"] for r in recs], m["moe_layers"], m["num_experts"], m["top_k"], m["prefill_chunk"])


# ------------------------------------------------------------------------------- call stream
def calls(tr: Trace, layers: list[int], prefill_chunk: int, max_decode: int | None = None):
    """Yield (phase, step, layer, experts) in engine order. step = prefill chunk index or decode token."""
    P = tr.prefill.shape[0]
    for ci, c0 in enumerate(range(0, P, prefill_chunk)):
        blk = tr.prefill[c0 : c0 + prefill_chunk]
        for li, l in enumerate(layers):
            yield "prefill", ci, l, np.unique(blk[:, li, :])
    D = tr.decode.shape[0] if max_decode is None else min(max_decode, tr.decode.shape[0])
    for t in range(D):
        for li, l in enumerate(layers):
            yield "decode", t, l, tr.decode[t, li, :]


def interleaved_decode(trs: list[Trace], layers: list[int], prefill_chunk: int, max_decode: int | None = None):
    """Prefill every request, then alternate decode tokens round-robin (two users sharing a cache)."""
    for tr in trs:
        yield from (c for c in calls(tr, layers, prefill_chunk, 0))
    D = max(tr.decode.shape[0] for tr in trs) if max_decode is None else max_decode
    for t in range(D):
        for tr in trs:
            if t < tr.decode.shape[0]:
                for li, l in enumerate(layers):
                    yield "decode", t, l, tr.decode[t, li, :]


# ----------------------------------------------------------------------------------- replay
def replay(ds: Dataset, cfg: CacheConfig, request_ids: list[str], *, prefill_chunk: int | None = None,
           max_decode: int | None = None, interleave: bool = False, per_request: bool = False) -> dict:
    cache = SlotCache(cfg, ds.moe_layers, ds.num_experts)
    chunk = prefill_chunk or ds.prefill_chunk
    trs = [ds.traces[r] for r in request_ids]
    per = []
    if interleave:
        streams = [("interleaved", interleaved_decode(trs, ds.moe_layers, chunk, max_decode))]
    else:
        streams = [(tr.request_id, calls(tr, ds.moe_layers, chunk, max_decode)) for tr in trs]
    for rid, stream in streams:
        before = {p: (s.accesses, s.resident_hits, s.misses) for p, s in cache.stats.items()}
        for phase, _, layer, experts in stream:
            cache.access(layer, experts, phase)
            cache.release()
        if per_request:
            row = {"request_id": rid}
            for p, s in cache.stats.items():
                a, h, m = (x - y for x, y in zip((s.accesses, s.resident_hits, s.misses), before[p]))
                row[p] = {"accesses": a, "hit_rate": h / a if a else float("nan"), "misses": m}
            per.append(row)
    out = {"stats": {p: dict(s.__dict__, hit_rate=s.hit_rate()) for p, s in cache.stats.items()},
           "prefetch": dict(cache.prefetch)}
    tot_acc = sum(s.accesses for s in cache.stats.values())
    tot_miss = sum(s.misses for s in cache.stats.values())
    out["total"] = {"accesses": tot_acc, "misses": tot_miss,
                    "hit_rate": 1 - tot_miss / tot_acc if tot_acc else float("nan"),
                    "evictions": sum(s.evictions for s in cache.stats.values())}
    if per_request:
        out["per_request"] = per
    return out


# --------------------------------------------------------------------------------- workloads
def workload(ds: Dataset, name: str, *, bench_ids: list[str] | None = None, repeats: int = 1) -> list[str]:
    if name == "test":
        return [r for r in ds.order if ds.traces[r].split == "test"]
    if name in ("train", "val"):
        return [r for r in ds.order if ds.traces[r].split == name]
    if name == "all":
        return list(ds.order)
    if name == "bench":
        if not bench_ids:
            raise ValueError("bench workload needs bench_ids")
        return [r for _ in range(repeats) for r in bench_ids]
    if name == "pollution":
        return pollution_workload(ds)
    raise ValueError(f"unknown workload {name!r}")


def pollution_workload(ds: Dataset, session: str | None = None) -> list[str]:
    """Multi-turn session with long prompts arriving between turns (spec §8 / item 6):
        t0, t1, LONG_a, t2, LONG_b, t3
    The session turns' decode-cache hit rate after each long prefill is the pollution signal."""
    sessions = sorted({t.session for t in ds.traces.values() if t.session})
    sess = session or sessions[0]
    turns = sorted((t for t in ds.traces.values() if t.session == sess), key=lambda t: t.request_id)
    longs = sorted((t for t in ds.traces.values() if t.category == "long_context"),
                   key=lambda t: -t.prefill.shape[0])[:2]
    if len(turns) < 4 or len(longs) < 2:
        raise ValueError("pollution workload needs a 4-turn session and 2 long-context requests")
    seq = [turns[0], turns[1], longs[0], turns[2], longs[1], turns[3]]
    return [t.request_id for t in seq]


def layer_weights_from_traces(ds: Dataset, split: str = "train") -> dict[int, float]:
    """'Proportional to measured reuse': mean unique decode experts per request, per layer (train
    split only). Layers whose decode working set is wider get more slots."""
    acc = np.zeros(len(ds.moe_layers))
    n = 0
    for t in ds.traces.values():
        if t.split != split or t.decode.shape[0] == 0:
            continue
        n += 1
        for li in range(len(ds.moe_layers)):
            acc[li] += len(np.unique(t.decode[:, li, :]))
    return {l: float(acc[i] / max(n, 1)) for i, l in enumerate(ds.moe_layers)}


def slots_for(budget_bytes: float, expert_bytes: int) -> int:
    return int(budget_bytes // expert_bytes)


# --------------------------------------------------------------------------------------- CLI
def main() -> None:
    from engine.traces.collect import dataset_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--traces")
    ap.add_argument("--workload", default="test")
    ap.add_argument("--budgets-gb", type=float, nargs="+", default=[0.83, 3.3, 8.3])
    ap.add_argument("--policies", nargs="+", default=["lru", "lrfu", "lfu", "2q", "tinylfu"])
    ap.add_argument("--allocation", nargs="+", default=["global"])
    ap.add_argument("--phase-mode", nargs="+", default=["shared"])
    ap.add_argument("--expert-bytes", type=int, default=1_376_256)
    ap.add_argument("--ring-slots", type=int, default=256)
    ap.add_argument("--out")
    a = ap.parse_args()
    ds = load(a.traces or dataset_dir(a.config))
    reqs = workload(ds, a.workload)
    weights = layer_weights_from_traces(ds)
    rows = []
    for b in a.budgets_gb:
        for alloc in a.allocation:
            for mode in a.phase_mode:
                for pol in a.policies:
                    cfg = CacheConfig(slots_for(b * GB, a.expert_bytes), a.ring_slots, policy=pol, allocation=alloc,
                                      layer_weights=weights if alloc == "per_layer" else None, phase_mode=mode)
                    r = replay(ds, cfg, reqs)
                    rows.append({"budget_gb": b, "policy": pol, "allocation": alloc, "phase_mode": mode, **r})
                    d = r["stats"]["decode"]
                    print(f"{b:5.2f} GB {alloc:9s} {mode:8s} {pol:8s} decode hit {d['hit_rate']:.3f}  "
                          f"total hit {r['total']['hit_rate']:.3f}  misses {r['total']['misses']}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
