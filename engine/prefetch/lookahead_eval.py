"""Expert prediction several MoE layers ahead: accuracy and calibrated confidence per horizon (offline, CPU).

    python -m engine.prefetch.lookahead_eval         # needs engine.traces.router_inputs; ~6 GB RAM, ~15 minutes
                                              # -> runs/lookahead_horizons.json, runs/lookahead_{candidates,maps}.npz

Horizon h: the router input x_s of MoE layer s predicts the experts of layer s + h; past the last layer that is layer s + h - 47 of the next
token, whose identity is not known yet at that point. Same formula as engine.prefetch.activation:  z ~ G_t x_s + W x_s + b, W by ridge regression.
Low rank: W's 256 outputs projected on the r directions that carry most of its variance on the training rows (r x (2048 + 256) numbers
instead of 256 x 2048); G_t is in memory anyway. Fitted on TRAIN decode rows; lambda chosen on VAL per map (recall@8).

Confidence: P(candidate is among the 6) = sigmoid(a * margin + c), margin = its score minus the middle between the 6th and 7th best
score of the same prediction; (a, c) per map, fitted on VAL, checked on TEST.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from engine.cache.sim import load
from engine.common.memwatch import MemWatch
from engine.common.sysinfo import REPO_ROOT, run_manifest
from engine.prefetch.activation import hits_at, ridge, sigmoid
from engine.prefetch.activation_eval import gates
from engine.prefetch.offline_eval import sequences
from engine.traces.router_inputs import bf16_to_f32, hidden_dir

LAMS, RANKS, MS, TOP = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0), (16, 32, 64), (4, 6, 8, 12), 12
CUTS = (0.3, 0.5, 0.7, 0.8, 0.9)


def f32_to_bf16(a: np.ndarray) -> np.ndarray:
    """Bits, rounded to nearest."""
    return ((np.ascontiguousarray(a, np.float32).view(np.uint32) + 0x8000) >> 16).astype(np.uint16)


class Split:
    """Decode rows of one split; `x(s, back)`: router inputs of layer s for the same token (back = 0) or the previous one (1)."""

    def __init__(self, root, seqs: dict):
        self.rids, self.n = list(seqs), []
        last, dec = [], []
        for r in self.rids:
            with np.load(root / f"{r}.npz") as z:
                last.append(z["prefill_x"][-1:])
                dec.append(z["decode_x"])
            assert len(dec[-1]) == len(seqs[r]) - 1
            self.n.append(len(dec[-1]))
        self.last, self.dec, self.truth = last, dec, np.concatenate([seqs[r][1:] for r in self.rids])

    def x(self, s: int, back: int = 0) -> np.ndarray:
        if back:
            return bf16_to_f32(np.concatenate([np.concatenate([p[:, s], d[:-1, s]]) for p, d in zip(self.last, self.dec)]))
        return bf16_to_f32(np.concatenate([d[:, s] for d in self.dec]))


def top_margin(sc: np.ndarray, k: int, m: int = TOP):
    """(ids [n, m], margins [n, m]) of the m best-scored experts, best first."""
    top = np.argpartition(-sc, m - 1, axis=1)[:, :m]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sc, top, 1), axis=1, kind="stable"), 1)
    v = np.take_along_axis(sc, top, 1)
    return top, v - (v[:, k - 1 : k] + v[:, k : k + 1]) / 2


def fit_logistic(m: np.ndarray, y: np.ndarray, steps: int = 30) -> tuple[float, float]:
    """P(y = 1) = sigmoid(a * m + c), by Newton's method with a touch of L2."""
    X, w = np.stack([m.ravel() / m.std(), np.ones(m.size)], 1).astype(np.float64), np.zeros(2)
    y = y.ravel()
    for _ in range(steps):
        p = sigmoid(X @ w)
        w += np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-3 * np.eye(2), X.T @ (y - p) - 1e-3 * w)
    return float(w[0] / m.std()), float(w[1])


def boot(per_request: np.ndarray, denom: np.ndarray, B: int = 2000) -> list[float]:
    """95% interval of sum(x) / sum(n), resampling requests."""
    i = np.random.default_rng(0).integers(0, len(denom), (B, len(denom)))
    return np.percentile(per_request[i].sum(1) / denom[i].sum(1), (2.5, 97.5)).tolist()


def main() -> None:
    from engine.adapters.flint.spec import spec_from_config
    from engine.traces.collect import dataset_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--horizons", type=int, default=8)
    a = ap.parse_args()
    ds, H = load(dataset_dir(a.config)), a.horizons
    k, L = ds.top_k, len(ds.moe_layers)
    G, bias = gates(spec_from_config(a.config))
    D = {s: Split(hidden_dir(a.config), sequences(ds, s)) for s in ("train", "val", "test")}
    nt = {s: len(D[s].truth) for s in D}
    kinds = ("lens", *(f"rank{r}" for r in RANKS), "full")
    hits = {s: {n: np.zeros((nt[s], L, H, len(MS)), np.int8) for n in kinds} for s in ("val", "test")}
    ids = {s: np.zeros((nt[s], L, H, TOP), np.int16) for s in ("val", "test")}
    conf = {(s, n): np.zeros((nt[s], L, H, TOP), np.float32) for s in ("val", "test") for n in ("full", "rank32")}
    lids = {s: np.zeros((nt[s], L, H, TOP), np.int16) for s in ("val", "test")}
    maps, off = np.zeros((H, L, *G.shape[1:]), np.uint16), np.zeros((H, L, G.shape[1]), np.float32)
    low = {"U": np.zeros((H, L, G.shape[1], 32), np.float32), "V": np.zeros((H, L, 32, G.shape[2]), np.float32)}
    lam_of, cal = np.zeros((H, L)), np.zeros((H, L, 2))
    t0 = time.time()
    for s in range(L):
        for back in ((0, 1) if s + H >= L else (0,)):
            hs = [h for h in range(1, H + 1) if (s + h >= L) == bool(back)]
            if not hs:
                continue
            X, xv = D["train"].x(s, back), {q: D[q].x(s, back) for q in ("val", "test")}
            tg = [(s + h) % L for h in hs]
            fits = ridge(X, np.concatenate([(D["train"].x(t) - X) @ G[t].T for t in tg], 1), LAMS)      # one factorization for all horizons
            E = G.shape[1]
            for j, (h, t) in enumerate(zip(hs, tg)):
                best = None
                for lam, (W, b) in zip(LAMS, fits):
                    M, bb = G[t] + W[j * E : (j + 1) * E], b[j * E : (j + 1) * E]
                    r = hits_at(sigmoid(xv["val"] @ M.T + bb) + bias[t], D["val"].truth[:, t], (8,)).mean()
                    if best is None or r > best[0]:
                        best = (r, lam, W[j * E : (j + 1) * E], bb)
                _, lam_of[h - 1, t], W, b = best
                maps[h - 1, t], off[h - 1, t] = f32_to_bf16(G[t] + W), b
                mu = X.mean(0)
                P = (X - mu) @ W.T
                U = np.linalg.eigh((P.T @ P).astype(np.float64))[1][:, ::-1].astype(np.float32)          # output directions by variance
                cb = W @ mu + b                                                                           # correction at the mean input
                var = {"lens": (G[t], np.zeros_like(b)), "full": (G[t] + W, b)}
                for r in RANKS:
                    Wr = U[:, :r] @ (U[:, :r].T @ W)
                    var[f"rank{r}"] = (G[t] + Wr, cb - Wr @ mu)
                low["U"][h - 1, t], low["V"][h - 1, t] = U[:, :32], U[:, :32].T @ W
                for q in ("val", "test"):
                    tr = D[q].truth[:, t]
                    for n, (M, bb) in var.items():
                        sc = sigmoid(xv[q] @ M.T + bb) + bias[t]
                        hits[q][n][:, t, h - 1] = hits_at(sc, tr, MS)
                        if n in ("full", "rank32"):
                            top, mg = top_margin(sc, k)
                            y = (top[:, :, None] == tr[:, None, :]).any(-1)
                            if q == "val":
                                ab = fit_logistic(mg, y)
                                if n == "full":
                                    cal[h - 1, t] = ab
                                else:
                                    ab32 = ab
                            else:
                                ab = tuple(cal[h - 1, t]) if n == "full" else ab32
                            conf[q, n][:, t, h - 1] = sigmoid(ab[0] * mg + ab[1])
                            (ids if n == "full" else lids)[q][:, t, h - 1] = top
        print(f"layer {s:2d} {time.time() - t0:.0f}s", flush=True)
    res = {"manifest": run_manifest(), "lams": LAMS, "lam_chosen": lam_of.tolist(), "ms": MS, "test": {}, "val": {}, "calibration": {}}
    for q in ("val", "test"):
        split = np.cumsum(D[q].n)[:-1]
        for n in kinds:
            rows = []
            for h in range(1, H + 1):
                same = np.arange(L) >= h                       # target in the same token as its source
                hh = hits[q][n][:, :, h - 1]
                per = np.stack([p[:, same].sum((0, 1)) for p in np.split(hh, split)])
                den = np.array(D[q].n) * same.sum() * k
                rows.append({"h": h, "recall": {m: float(per[:, i].sum() / den.sum()) for i, m in enumerate(MS)}, "recall8_ci": boot(per[:, 2], den),
                             "recall8_next_token": float(hh[:, ~same, 2].mean() / k), "recall8_by_layer": (hh[:, :, 2].mean(0) / k).tolist()})
            res[q][n] = rows
        for n, I in (("full", ids), ("rank32", lids)):
            for h in range(1, H + 1):
                same = np.arange(L) >= h
                p, y = conf[q, n][:, same, h - 1], (I[q][:, same, h - 1][..., None] == D[q].truth[:, same][:, :, None]).any(-1)
                b = np.minimum((p * 10).astype(int), 9)
                res["calibration"][f"{q}_{n}_{h}"] = {
                    "bins": [[float(p[b == i].mean()), float(y[b == i].mean()), int((b == i).sum())] for i in range(10) if (b == i).any()],
                    "ece": float(sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(10) if (b == i).any())),
                    "cutoffs": {c: {"precision": float(y[p >= c].mean()), "recall": float(y[p >= c].sum() / (nt[q] * same.sum() * k)),
                                    "issued_per_layer": float((p >= c).sum() / (nt[q] * same.sum()))} for c in CUTS}}
    (REPO_ROOT / "runs/lookahead_horizons.json").write_text(json.dumps(res, indent=1) + "\n")
    np.savez(REPO_ROOT / "runs/lookahead_candidates.npz", **{f"{q}_ids": ids[q] for q in ids}, **{f"{q}_conf": conf[q, "full"] for q in ids},
             **{f"{q}_ids_rank32": lids[q] for q in ids}, **{f"{q}_conf_rank32": conf[q, "rank32"] for q in ids}, **{f"{q}_rids": np.array(D[q].rids) for q in ids})
    np.savez(REPO_ROOT / "runs/lookahead_maps.npz", maps_bf16=maps, offset=off, bias=bias, calibration=cal, U=low["U"], V=low["V"])
    for n in kinds:
        print(f"{n:7s} test recall@8 by horizon", [round(r["recall"][8], 3) for r in res["test"][n]], "next token", [round(r["recall8_next_token"], 3) for r in res["test"][n]])
    for h in range(1, H + 1):
        c = res["calibration"][f"test_full_{h}"]
        print(h, "ece", round(c["ece"], 3), {q: {a: round(v, 2) for a, v in d.items()} for q, d in c["cutoffs"].items()})


if __name__ == "__main__":
    with MemWatch(max_footprint=9 * 10**9, max_swap_growth=2**30):
        main()
