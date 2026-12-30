"""Offline predictor evaluation (Sprint 2 item 8 -> S2.5).

    python -m engine.prefetch.offline_eval            # writes runs/offline_eval.{md,json} and configs/ngram_params.json

Hyperparameters are chosen on the VAL split; every number in the report is on the held-out TEST
split (split by whole request / session; tests/test_traces.py asserts no request id is in two
splits). Decode phase only (spec §9.6). Each request's sequence starts with its last prompt token,
so the first decode token has a temporal context from the same request; nothing crosses requests.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from engine.cache.sim import load
from engine.common.sysinfo import REPO_ROOT
from engine.prefetch.ngram import NgramConfig, NgramPredictor

MS = (6, 8, 12, 16)
LADDER = [("P0", None), ("P1", "unigram"), ("P2", "spatial"), ("P3", "temporal"), ("P4", "combined"), ("P5", "trigram")]


def sequences(ds, split=None, category=None):
    out = {}
    for rid in ds.order:
        t = ds.traces[rid]
        if (split and t.split != split) or (category and t.category != category) or t.decode.shape[0] == 0:
            continue
        out[rid] = np.concatenate([t.prefill[-1:], t.decode]).astype(np.int64)
    return out


def evaluate(pred: NgramPredictor | None, seqs: dict, k: int, ms=MS, timing: bool = False) -> dict:
    """Per request: hits@M summed over (token, layer) predictions, and prediction count."""
    per, t_score, n_score = {}, 0.0, 0
    mmax = max(ms)
    for rid, seq in seqs.items():
        T, L, _ = seq.shape
        hits = np.zeros(len(ms))
        n = 0
        if pred is not None:
            pred.reset_session()
        for t in range(1, T):
            for l in range(L):
                truth = seq[t, l]
                n += 1
                if pred is None:
                    continue
                sp = (seq[t, l - 2] if l >= 2 else None, seq[t, l - 1] if l >= 1 else None)
                tm = (seq[t - 2, l] if t >= 2 else None, seq[t - 1, l])
                t0 = time.perf_counter()
                s = pred.score(l, sp, tm)
                top = NgramPredictor.top(s, mmax)
                if timing:
                    t_score += time.perf_counter() - t0
                    n_score += 1
                inter = np.isin(top, truth)
                hits += np.array([inter[:m].sum() for m in ms])
            if pred is not None:
                pred.observe_token(seq[t - 1], seq[t])
        per[rid] = {"hits": hits, "n": n}
    hits = sum(v["hits"] for v in per.values())
    n = sum(v["n"] for v in per.values())
    res = {"recall": {m: float(h / (k * n)) for m, h in zip(ms, hits)},
           "precision": {m: float(h / (m * n)) for m, h in zip(ms, hits)},
           "per_request": per, "predictions": n}
    if timing and n_score:
        res["cpu_us_per_prediction"] = 1e6 * t_score / n_score
    return res


def bootstrap_delta(a: dict, b: dict, k: int, m_index: int, B: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Recall@M difference (a - b) with a 95% CI, resampling whole requests."""
    rids = sorted(a["per_request"])
    ha = np.array([a["per_request"][r]["hits"][m_index] for r in rids])
    hb = np.array([b["per_request"][r]["hits"][m_index] for r in rids])
    n = np.array([a["per_request"][r]["n"] for r in rids], float) * k
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rids), (B, len(rids)))
    d = ha[idx].sum(1) / n[idx].sum(1) - hb[idx].sum(1) / n[idx].sum(1)
    return float(ha.sum() / n.sum() - hb.sum() / n.sum()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def fit(ds, train, cfg: NgramConfig) -> NgramPredictor:
    return NgramPredictor(ds.num_experts, len(ds.moe_layers), cfg).fit(list(train.values()))


def tune(ds, train, val, k) -> dict:
    """Grid search on VAL, objective recall@8."""
    best = {}
    for tier in ("spatial", "temporal"):
        best[tier] = max(({"alpha": a} for a in (0.05, 0.15, 0.5, 2.0, 8.0)),
                         key=lambda kw: evaluate(fit(ds, train, NgramConfig(tier=tier, **kw)), val, k)["recall"][8])
    a = best["spatial"]["alpha"]
    grid = [dict(w_spatial=ws, w_temporal=wt, w_unigram=max(0.0, round(1 - ws - wt, 2)), alpha=a)
            for ws, wt in itertools.product((0.5, 0.6, 0.7, 0.8, 0.9, 1.0), (0.0, 0.05, 0.1, 0.2, 0.3, 0.4))
            if ws + wt <= 1.0 + 1e-9]
    scored = [(evaluate(fit(ds, train, NgramConfig(tier="combined", **g)), val, k)["recall"][8], g) for g in grid]
    best["combined"] = max(scored, key=lambda x: x[0])[1]
    tri = [dict(best["combined"], tri_min_count=c, alpha_tri=at) for c in (1, 2, 4) for at in (0.25, 1.0, 4.0)]
    best["trigram"] = max(tri, key=lambda kw: evaluate(fit(ds, train, NgramConfig(tier="trigram", **kw)), val, k)["recall"][8])
    online = [dict(best["combined"], online=o, online_gamma=g, online_weight=w)
              for o, g, w in [("nodecay", 1.0, 1.0), ("decay", 0.9, 4.0), ("decay", 0.97, 4.0), ("decay", 0.97, 16.0), ("decay", 0.99, 4.0)]]
    best["online"] = {o["online"]: max((x for x in online if x["online"] == o["online"]),
                                       key=lambda kw: evaluate(fit(ds, train, NgramConfig(tier="combined", **kw)), val, k)["recall"][8])
                      for o in online}
    return best


def cfg_for(tier, best) -> NgramConfig:
    if tier in ("spatial", "temporal"):
        return NgramConfig(tier=tier, **best[tier])
    if tier == "combined":
        return NgramConfig(tier="combined", **best["combined"])
    if tier == "trigram":
        return NgramConfig(tier="trigram", **best["trigram"])
    return NgramConfig(tier=tier)


def run(root: Path, expert_bytes: int) -> dict:
    ds = load(root)
    k = ds.top_k
    train, val, test = (sequences(ds, s) for s in ("train", "val", "test"))
    best = tune(ds, train, val, k)
    res = {"best_params": best, "ladder": {}, "k": k, "n_test_requests": len(test), "n_train_requests": len(train)}
    for name, tier in LADDER:
        p = None if tier is None else fit(ds, train, cfg_for(tier, best))
        res["ladder"][name] = evaluate(p, test, k, timing=True)
    p1 = res["ladder"]["P1"]
    res["vs_p1"] = {name: {m: bootstrap_delta(res["ladder"][name], p1, k, i) for i, m in enumerate(MS)}
                    for name in ("P2", "P3", "P4", "P5")}
    res["online"] = {}
    for mode in ("off", "nodecay", "decay"):
        kw = best["combined"] if mode == "off" else best["online"][mode]
        res["online"][mode] = evaluate(fit(ds, train, NgramConfig(tier="combined", **kw)), test, k, timing=True)
    # distribution shift: train on general QA only, test on coding (test split)
    tr_g = sequences(ds, "train", "general_qa")
    te_c = sequences(ds, "test", "coding")
    tr_c = sequences(ds, "train", "coding")
    res["shift"] = {"train_general_test_coding": {}, "train_coding_test_coding": {},
                    "n": {"train_general": len(tr_g), "train_coding": len(tr_c), "test_coding": len(te_c)}}
    for name, tier in (("P1", "unigram"), ("P4", "combined")):
        res["shift"]["train_general_test_coding"][name] = evaluate(fit(ds, tr_g, cfg_for(tier, best)), te_c, k)
        res["shift"]["train_coding_test_coding"][name] = evaluate(fit(ds, tr_c, cfg_for(tier, best)), te_c, k)
    res["expert_bytes"] = expert_bytes
    res["n_layers"] = len(ds.moe_layers)
    return res


def render(res: dict, root: Path) -> str:
    k, L, eb = res["k"], res["n_layers"], res["expert_bytes"]
    lad = res["ladder"]
    out = ["# Sprint 2 — Offline routing-history predictor evaluation", "",
           f"Traces: `{root.relative_to(REPO_ROOT) if root.is_relative_to(REPO_ROOT) else root}` · decode phase · "
           f"top-{k} of 256 experts · {L} MoE layers · trained on {res['n_train_requests']} train requests, "
           f"hyperparameters chosen on the val split, **all numbers below on the {res['n_test_requests']} held-out test requests** "
           "(split by whole request/session; no request id appears in two splits, asserted by `tests/test_traces.py`).", "",
           "Recall@M = fraction of the router's 6 experts that are among the M predicted; Precision@M = fraction of the M "
           "predicted that the router selects. Each prediction is for one (token, MoE layer); the spatial context is the same "
           "token's previous MoE layer, the temporal context the previous token's same layer.", "",
           "## Ladder (test split)", "",
           "| Predictor | " + " | ".join(f"Recall@{m}" for m in MS) + " | " + " | ".join(f"Prec@{m}" for m in MS) +
           " | wasted MB/token @8 | CPU µs / prediction |",
           "|---|" + "---|" * (2 * len(MS) + 2)]
    names = {"P0": "P0 none", "P1": "P1 popularity", "P2": "P2 spatial bigram", "P3": "P3 temporal bigram",
             "P4": "P4 spatial+temporal", "P5": "P5 + trigram backoff"}
    for n, _ in LADDER:
        r = lad[n]
        waste = (8 - r["precision"][8] * 8) * eb * L / 1e6 if n != "P0" else 0.0
        cpu = f"{r.get('cpu_us_per_prediction', 0):.0f}" if n != "P0" else "–"
        out.append(f"| {names[n]} | " + " | ".join(f"{r['recall'][m]:.3f}" for m in MS) + " | " +
                   " | ".join(f"{r['precision'][m]:.3f}" for m in MS) + f" | {waste:.0f} | {cpu} |")
    out += ["", "*Wasted MB/token @8*: bytes of the 8 predicted experts per layer that the router did not pick, summed over the "
            f"{L} MoE layers, before any cache effect (an already-resident prediction costs no read; S2.7 measures the real waste).", "",
            "## Do P2–P5 beat P1 by more than noise?", "",
            "The predictors are deterministic, so run-to-run noise is request-sampling noise: 95% bootstrap CI of the recall "
            "difference vs P1, resampling whole test requests (2000 resamples).", "",
            "| Predictor | " + " | ".join(f"ΔRecall@{m} vs P1 [95% CI]" for m in MS) + " | beats P1? |",
            "|---|" + "---|" * (len(MS) + 1)]
    for n in ("P2", "P3", "P4", "P5"):
        cells, ok = [], True
        for m in MS:
            d, lo, hi = res["vs_p1"][n][m]
            cells.append(f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            ok &= lo > 0
        out.append(f"| {names[n]} | " + " | ".join(cells) + f" | **{'yes' if ok else 'no'}** |")
    d45 = [res["ladder"]["P5"]["recall"][m] - res["ladder"]["P4"]["recall"][m] for m in MS]
    out += ["", f"P5 vs P4 (does trigram context add anything?): ΔRecall@6/8/12/16 = " + " / ".join(f"{x:+.3f}" for x in d45) + ".", ""]
    out += ["## Online session adaptation (P4)", "",
            "| Variant | " + " | ".join(f"Recall@{m}" for m in MS) + " | CPU µs / prediction |", "|---|" + "---|" * (len(MS) + 1)]
    for mode, label in (("off", "static offline counts"), ("nodecay", "online, no decay"), ("decay", "online, exponential decay")):
        r = res["online"][mode]
        out.append(f"| {label} | " + " | ".join(f"{r['recall'][m]:.3f}" for m in MS) + f" | {r.get('cpu_us_per_prediction', 0):.0f} |")
    sh = res["shift"]
    out += ["", "## Distribution shift", "",
            f"Train on general-QA requests only ({sh['n']['train_general']} train requests), test on coding test requests "
            f"({sh['n']['test_coding']}); in-domain reference: train on coding ({sh['n']['train_coding']}), same test set.", "",
            "| Predictor | train general → test coding Recall@8 | train coding → test coding Recall@8 | gap |", "|---|---|---|---|"]
    for n in ("P1", "P4"):
        a = sh["train_general_test_coding"][n]["recall"][8]
        b = sh["train_coding_test_coding"][n]["recall"][8]
        out.append(f"| {names[n]} | {a:.3f} | {b:.3f} | {a - b:+.3f} |")
    out += ["", "## Chosen hyperparameters (val split)", "", "```json", json.dumps(res["best_params"], indent=1), "```", ""]
    return "\n".join(out)


def main() -> None:
    from engine.traces.collect import dataset_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--traces")
    ap.add_argument("--expert-bytes", type=int, default=1_376_256)
    ap.add_argument("--out", default=str(REPO_ROOT / "runs/offline_eval.md"))
    a = ap.parse_args()
    root = Path(a.traces) if a.traces else dataset_dir(a.config)
    res = run(root, a.expert_bytes)
    Path(a.out).write_text(render(res, root))
    data = REPO_ROOT / "runs/offline_eval.json"
    data.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))

    data.write_text(json.dumps(res, default=conv, indent=1))
    (REPO_ROOT / "configs/ngram_params.json").write_text(json.dumps({"best_params": res["best_params"], "test_recall8_trigram": res["ladder"]["P5"]["recall"][8]}, default=conv, indent=1) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
