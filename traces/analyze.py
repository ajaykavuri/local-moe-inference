"""Routing-trace analysis (S1.8): is expert access cacheable and predictable?

    python -m traces.analyze [dataset_dir] [--out reports/sprint1_trace_analysis.md]

For decode and prefill separately: per-layer frequency/top-N coverage, routing entropy, unique
experts per request, reuse distance and LRU stack distance (=> exact per-layer LRU hit rate vs
cache size), and mutual information across adjacent MoE layers (spatial) and consecutive tokens
(temporal), each against a shuffled-trace null. Ends with a go/no-go on each signal.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.sysinfo import REPO_ROOT

LRU_SIZES = (6, 12, 24, 32, 48, 64, 96, 128)
TOPN = (8, 16, 32, 64)
N_SHUFFLES = 5


@dataclass
class Req:
    rid: str
    category: str
    split: str
    phases: dict  # phase -> experts [N, L, K]


def load_dataset(root: Path) -> tuple[list[Req], dict]:
    recs = [json.loads(l) for l in (root / "index.jsonl").read_text().splitlines() if l.strip()]
    reqs = []
    for r in recs:
        with np.load(root / r["file"]) as z:
            reqs.append(Req(r["request_id"], r["category"], r["split"],
                            {"prefill": z["prefill_experts"].astype(np.int32), "decode": z["decode_experts"].astype(np.int32)}))
    return reqs, recs[0]


# ----------------------------------------------------------------------------- statistics
def entropy_bits(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def mutual_info(joint: np.ndarray) -> float:
    n = joint.sum()
    if n == 0:
        return 0.0
    p = joint / n
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (px @ py)[nz])).sum())


def pair_joint(a: np.ndarray, b: np.ndarray, E: int) -> np.ndarray:
    """a, b: [N, K] expert sets aligned row-by-row -> joint counts over all K*K (e, f) pairs."""
    if len(a) == 0:
        return np.zeros((E, E))
    idx = (a[:, :, None] * E + b[:, None, :]).ravel()
    return np.bincount(idx, minlength=E * E).reshape(E, E).astype(np.float64)


def stack_and_reuse(seq: np.ndarray, E: int) -> tuple[list[int], list[int], int]:
    """seq: [T, K] sets for one (request, layer). Returns (LRU stack distances, token reuse distances,
    cold misses). Experts selected in the same token are accessed simultaneously."""
    last = np.full(E, -1, dtype=np.int64)
    stack, reuse, cold = [], [], 0
    for t, s in enumerate(seq):
        for e in s:
            if last[e] < 0:
                cold += 1
            else:
                # distinct experts used strictly after e's last use (before this token)
                stack.append(int((last > last[e]).sum()))
                reuse.append(t - int(last[e]))
        last[s] = t
    return stack, reuse, cold


def analyze_phase(reqs: list[Req], phase: str, E: int, rng: np.random.Generator) -> dict:
    seqs = [r.phases[phase] for r in reqs if len(r.phases[phase]) > 1]
    if not seqs:
        return {}
    L, K = seqs[0].shape[1], seqs[0].shape[2]
    out: dict = {"requests": len(seqs), "tokens": int(sum(len(s) for s in seqs)), "layers": L, "top_k": K}

    counts = np.zeros((L, E))
    for s in seqs:
        for l in range(L):
            counts[l] += np.bincount(s[:, l].ravel(), minlength=E)
    srt = -np.sort(-counts, axis=1)
    out["topN_coverage"] = {n: (srt[:, :n].sum(1) / srt.sum(1)).tolist() for n in TOPN}
    out["entropy_bits"] = [entropy_bits(c) for c in counts]
    out["experts_never_used"] = (counts == 0).sum(1).tolist()
    out["unique_per_request"] = np.mean([[len(np.unique(s[:, l])) for l in range(L)] for s in seqs], axis=0).tolist()
    out["counts"] = counts.astype(int).tolist()

    # Reuse / stack distance (per request, per layer; request boundaries reset history).
    hits = np.zeros((L, len(LRU_SIZES)))
    accesses = np.zeros(L)
    reuse_all = []
    for s in seqs:
        for l in range(L):
            st, ru, cold = stack_and_reuse(s[:, l], E)
            st = np.asarray(st)
            accesses[l] += len(st) + cold
            for j, c in enumerate(LRU_SIZES):
                # Lookups for a token's whole set happen before its misses are admitted (and the
                # current set is pinned), so an access hits iff < c distinct experts were used since.
                hits[l, j] += (st < c).sum()
            reuse_all += ru
    out["lru_hit_rate"] = {c: (hits[:, j] / accesses).tolist() for j, c in enumerate(LRU_SIZES)}
    ru = np.asarray(reuse_all)
    out["reuse_distance_cdf"] = {d: float((ru <= d).mean()) for d in (1, 2, 4, 8, 16, 32, 64, 128)} if len(ru) else {}
    out["first_touch_fraction"] = float(1 - len(ru) / (accesses.sum() + 1e-9))

    # Spatial MI: adjacent MoE layers, same token.  Null: shuffle token alignment within request.
    sp, sp_null = [], []
    for l in range(L - 1):
        j = sum(pair_joint(s[:, l], s[:, l + 1], E) for s in seqs)
        sp.append(mutual_info(j))
        nulls = []
        for _ in range(N_SHUFFLES):
            jn = sum(pair_joint(s[:, l], s[rng.permutation(len(s)), l + 1], E) for s in seqs)
            nulls.append(mutual_info(jn))
        sp_null.append((float(np.mean(nulls)), float(np.std(nulls))))
    out["spatial_mi"] = sp
    out["spatial_mi_null"] = sp_null

    # Temporal MI: same layer, consecutive tokens.  Null: shuffle the t+1 side within request.
    tp, tp_null, ov, ov_null = [], [], [], []
    for l in range(L):
        j = sum(pair_joint(s[:-1, l], s[1:, l], E) for s in seqs)
        tp.append(mutual_info(j))
        nulls = []
        for _ in range(N_SHUFFLES):
            jn = sum(pair_joint(s[:-1, l], s[1:, l][rng.permutation(len(s) - 1)], E) for s in seqs)
            nulls.append(mutual_info(jn))
        tp_null.append((float(np.mean(nulls)), float(np.std(nulls))))
        inter = [np.mean([len(np.intersect1d(a, b)) for a, b in zip(s[:-1, l], s[1:, l])]) for s in seqs]
        ov.append(float(np.mean(inter)))
        shuf = [np.mean([len(np.intersect1d(a, b)) for a, b in zip(s[:-1, l], s[1:, l][rng.permutation(len(s) - 1)])])
                for s in seqs]
        ov_null.append(float(np.mean(shuf)))
    out["temporal_mi"] = tp
    out["temporal_mi_null"] = tp_null
    out["temporal_overlap"] = ov
    out["temporal_overlap_null"] = ov_null
    out["overlap_uniform_random"] = K * K / E
    return out


def verdict(res: dict) -> dict:
    """A signal is PRESENT if, for a majority of layers / layer pairs, the observed MI exceeds the
    shuffled-null mean by more than 10 null standard deviations AND by >= 0.05 bits."""
    def sig(obs, nulls):
        ok = [o - m > max(10 * sd, 0.05) for o, (m, sd) in zip(obs, nulls)]
        return sum(ok), len(ok)

    v = {}
    for ph, r in res.items():
        if not r:
            continue
        s_ok, s_n = sig(r["spatial_mi"], r["spatial_mi_null"])
        t_ok, t_n = sig(r["temporal_mi"], r["temporal_mi_null"])
        v[ph] = {"spatial": {"layers_significant": s_ok, "of": s_n, "present": s_ok > s_n / 2},
                 "temporal": {"layers_significant": t_ok, "of": t_n, "present": t_ok > t_n / 2},
                 "popularity_skew": {"median_top32_coverage": float(np.median(r["topN_coverage"][32])),
                                     "uniform_top32": 32 / len(r["counts"][0]),
                                     "present": float(np.median(r["topN_coverage"][32])) > 1.5 * 32 / len(r["counts"][0])}}
    return v


# ----------------------------------------------------------------------------- report
def _q(xs) -> str:
    xs = np.asarray(xs, dtype=float)
    return f"{np.min(xs):.3f} / {np.median(xs):.3f} / {np.max(xs):.3f}"


def render_report(res: dict, v: dict, meta: dict, moe_layers: list[int], root: Path) -> str:
    L = [f"# Sprint 1 — Routing trace analysis ({meta['model_id']} @ {meta['model_revision'][:7]})", ""]
    L += [f"Dataset: `{root.relative_to(REPO_ROOT) if root.is_relative_to(REPO_ROOT) else root}` · "
          f"{res['decode']['requests'] if res.get('decode') else 0} requests · top-{meta['top_k']} of "
          f"{meta['num_experts']} experts · {len(moe_layers)} MoE layers · raw numbers in `reports/data/sprint1_trace_analysis.json`.",
          "", "Cells written `a / b / c` are min / median / max across MoE layers (or adjacent-layer pairs).", ""]
    L += ["## Go / no-go", "", "| Phase | Signal | Layers significant | Verdict |", "|---|---|---|---|"]
    for ph, d in v.items():
        for name in ("spatial", "temporal"):
            L.append(f"| {ph} | {name} MI | {d[name]['layers_significant']}/{d[name]['of']} | "
                     f"{'**GO** (signal present)' if d[name]['present'] else '**NO-GO** (no signal)'} |")
        ps = d["popularity_skew"]
        L.append(f"| {ph} | popularity skew | top-32 covers {ps['median_top32_coverage']:.1%} (uniform {ps['uniform_top32']:.1%}) | "
                 f"{'**GO**' if ps['present'] else '**NO-GO**'} |")
    L += ["", "Criterion: a layer (pair) is significant when observed MI exceeds the shuffled-trace null mean by "
          f"> max(10 σ_null, 0.05 bits) over {N_SHUFFLES} shuffles; a signal is present when a majority of layers are significant.", ""]
    for ph in ("decode", "prefill"):
        r = res.get(ph)
        if not r:
            continue
        L += [f"## {ph.capitalize()} ({r['tokens']} tokens over {r['requests']} requests)", ""]
        L += ["| Metric | min / median / max over layers |", "|---|---|"]
        for n in TOPN:
            L.append(f"| top-{n} expert share of accesses | {_q(r['topN_coverage'][n])} |")
        L.append(f"| routing entropy (bits; uniform = {np.log2(meta['num_experts']):.0f}) | {_q(r['entropy_bits'])} |")
        L.append(f"| experts never selected | {_q(r['experts_never_used'])} |")
        L.append(f"| unique experts per request | {_q(r['unique_per_request'])} |")
        L.append(f"| spatial MI, adjacent MoE layers (bits) | {_q(r['spatial_mi'])} |")
        L.append(f"| spatial MI, shuffled null (bits) | {_q([m for m, _ in r['spatial_mi_null']])} |")
        L.append(f"| temporal MI, consecutive tokens (bits) | {_q(r['temporal_mi'])} |")
        L.append(f"| temporal MI, shuffled null (bits) | {_q([m for m, _ in r['temporal_mi_null']])} |")
        L.append(f"| experts shared with previous token (of {meta['top_k']}) | {_q(r['temporal_overlap'])} |")
        L.append(f"| … shuffled null / uniform random | {_q(r['temporal_overlap_null'])} / {r['overlap_uniform_random']:.3f} |")
        L += ["", "**Per-layer LRU hit rate** (exact, from LRU stack distance; history resets at request boundaries; "
              f"first touches count as misses: {r['first_touch_fraction']:.1%} of accesses):", "",
              "| LRU slots / layer | " + " | ".join(str(c) for c in LRU_SIZES) + " |",
              "|---|" + "---|" * len(LRU_SIZES),
              "| median hit rate | " + " | ".join(f"{np.median(r['lru_hit_rate'][c]):.1%}" for c in LRU_SIZES) + " |",
              "| worst layer | " + " | ".join(f"{np.min(r['lru_hit_rate'][c]):.1%}" for c in LRU_SIZES) + " |", ""]
        if r["reuse_distance_cdf"]:
            L += ["**Reuse distance CDF** (tokens since the same expert was last used in the same layer):", "",
                  "| ≤ d tokens | " + " | ".join(str(d) for d in r["reuse_distance_cdf"]) + " |",
                  "|---|" + "---|" * len(r["reuse_distance_cdf"]),
                  "| fraction | " + " | ".join(f"{x:.1%}" for x in r["reuse_distance_cdf"].values()) + " |", ""]
        L += ["<details><summary>Per-layer table</summary>", "",
              "| layer | top-32 share | entropy | uniq/req | temporal MI (null) | overlap | LRU-32 hit |", "|---|---|---|---|---|---|---|"]
        for i, l in enumerate(moe_layers):
            L.append(f"| {l} | {r['topN_coverage'][32][i]:.1%} | {r['entropy_bits'][i]:.2f} | {r['unique_per_request'][i]:.0f} | "
                     f"{r['temporal_mi'][i]:.3f} ({r['temporal_mi_null'][i][0]:.3f}) | {r['temporal_overlap'][i]:.2f} | "
                     f"{r['lru_hit_rate'][32][i]:.1%} |")
        L += ["", "</details>", ""]
    return "\n".join(L)


def run(root: Path, out: Path, seed: int = 0) -> tuple[dict, dict]:
    reqs, meta = load_dataset(root)
    rng = np.random.default_rng(seed)
    E = meta["num_experts"]
    res = {ph: analyze_phase(reqs, ph, E, rng) for ph in ("decode", "prefill")}
    v = verdict(res)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = out.parent / "data" / (out.stem + ".json")
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text(json.dumps({"meta": {k: meta[k] for k in ("model_id", "model_revision", "num_experts", "top_k", "moe_layers")},
                                "verdict": v, "results": res}))
    out.write_text(render_report(res, v, meta, meta["moe_layers"], root))
    return res, v


def main() -> None:
    from traces.collect import dataset_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?")
    ap.add_argument("--out", default=str(REPO_ROOT / "reports/sprint1_trace_analysis.md"))
    a = ap.parse_args()
    root = Path(a.root) if a.root else dataset_dir("configs/flint.yaml")
    _, v = run(root, Path(a.out))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
