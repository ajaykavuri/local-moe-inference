"""Choose each predictor tier's prefetch confidence cutoff on the VAL split (Sprint 2 item 10).

Rule: the lowest cutoff whose val precision@8 is >= TARGET (at least 60% of prefetched experts are
demanded), so speculative reads do not crowd out demand reads on a bandwidth-bound SSD. Measured
before this rule existed: M=8 with no cutoff raised TPOT (130 -> ~145 ms at 1 GB) because ~70% of
the prefetched bytes were never used.

    python -m engine.prefetch.cutoff          # -> configs/prefetch_tuned.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from engine.cache.sim import load
from engine.common.sysinfo import REPO_ROOT
from engine.prefetch.ngram import NgramConfig, NgramPredictor
from engine.prefetch.offline_eval import fit, sequences

TARGET = 0.6
GRID = [round(x, 3) for x in np.arange(0.0, 0.61, 0.025)]


def scores_and_hits(pred, seqs, m=8):
    sc, hit = [], []
    for seq in seqs.values():
        pred.reset_session()
        for t in range(1, seq.shape[0]):
            for l in range(seq.shape[1]):
                s = pred.score(l, (seq[t, l - 2] if l >= 2 else None, seq[t, l - 1] if l >= 1 else None),
                               (seq[t - 2, l] if t >= 2 else None, seq[t - 1, l]))
                top = NgramPredictor.top(s, m)
                sc.append(s[top])
                hit.append(np.isin(top, seq[t, l]))
            pred.observe_token(seq[t - 1], seq[t])
    return np.array(sc), np.array(hit)


def main() -> None:
    from engine.traces.collect import dataset_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--out", default=str(REPO_ROOT / "configs/prefetch_tuned.json"))
    a = ap.parse_args()
    ds = load(dataset_dir(a.config))
    tr, va = sequences(ds, "train"), sequences(ds, "val")
    best = json.loads((REPO_ROOT / "configs/ngram_params.json").read_text())["best_params"]
    out = {"rule": f"lowest cutoff with val precision@8 >= {TARGET}", "tiers": {}}
    for tier in ("unigram", "spatial", "temporal", "combined", "trigram"):
        p = fit(ds, tr, NgramConfig(tier=tier, **best.get(tier, {})))
        sc, hit = scores_and_hits(p, va)
        n = len(sc)
        curve = []
        for c in GRID:
            m = sc >= c
            curve.append({"cutoff": c, "issued_per_layer": float(m.sum(1).mean()),
                          "precision": float(hit[m].mean()) if m.any() else float("nan"),
                          "recall": float(hit[m].sum() / (6 * n))})
        ok = [r for r in curve if r["precision"] >= TARGET]
        pick = ok[0] if ok else curve[-1]
        out["tiers"][tier] = {"min_score": pick["cutoff"], "val": pick, "curve": curve}
        print(f"{tier:9s} cutoff {pick['cutoff']:.3f}: issued/layer {pick['issued_per_layer']:.2f} "
              f"precision {pick['precision']:.3f} recall {pick['recall']:.3f}", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
