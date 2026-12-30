"""Offline comparison of the activation-aware predictors P6 / P7 with the best n-gram tier (S3.3, E10/E11).

    python -m engine.prefetch.activation_eval         # needs engine.traces.router_inputs; ~5 GB RAM, a few minutes
                                               # -> runs/predictors.json, runs/activation_maps.npz

Same split, same (token, layer) predictions and same counting as engine.prefetch.offline_eval: fitted on TRAIN requests, the ridge strength and
the hybrid weight chosen on VAL (recall@8), everything reported on TEST. Decode phase only.
"""

from __future__ import annotations

import argparse
import json
import time

import mlx.core as mx
import numpy as np

from engine.cache.sim import load
from engine.common.sysinfo import REPO_ROOT, run_manifest
from engine.prefetch.activation import ActivationPredictor, hits_at, ridge, sigmoid, zscore
from engine.prefetch.ngram import NgramPredictor
from engine.prefetch.offline_eval import MS, bootstrap_delta, cfg_for, fit, sequences
from engine.traces.router_inputs import bf16_to_f32, hidden_dir

LAMS = (3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0)
WEIGHTS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def gates(spec) -> tuple[np.ndarray, np.ndarray]:
    """Every MoE layer's router matrix [L, E, d] and expert_bias [L, E], from the checkpoint."""
    from mlx_vlm.utils import load_model

    lm = load_model(spec.path, lazy=True).language_model
    G, B = [], []
    for l in spec.moe_layers:
        m = lm.model.layers[l].mlp
        g = m.gate
        if hasattr(g, "scales"):
            w = mx.dequantize(g.weight, g.scales, g.biases, g.group_size, g.bits)
        else:
            w = g.weight
        G.append(np.array(w.astype(mx.float32)))
        B.append(np.array(m.expert_bias.astype(mx.float32)))
    return np.stack(G), np.stack(B)


class Inputs:
    """Router inputs of a split as BF16 bits, with the predicting input of layer position l lined up with its target."""

    def __init__(self, root, rids, decode: dict, prompt_rows: bool):
        self.rids = rids
        self.pre, self.dec, self.truth, self.n = [], [], [], []
        for r in rids:
            with np.load(root / f"{r}.npz") as z:
                p, d = z["prefill_x"], z["decode_x"]
            seq = decode[r]                        # [1 + T, L, k]: last prompt token, then the decode tokens
            assert len(d) == len(seq) - 1
            self.pre.append(p if prompt_rows else p[-1:])
            self.dec.append(d)
            self.truth.append(seq[1:])
            self.n.append(len(d))
        self.truth = np.concatenate(self.truth)

    def source(self, l: int) -> np.ndarray:
        """[decode tokens, d]: x of layer l-1 for the same token; for l = 0, x of the last layer for the previous token."""
        if l:
            return bf16_to_f32(np.concatenate([d[:, l - 1] for d in self.dec]))
        return bf16_to_f32(np.concatenate([np.concatenate([p[-1:, -1], d[:-1, -1]]) for p, d in zip(self.pre, self.dec)]))

    def own(self, l: int) -> np.ndarray:
        return bf16_to_f32(np.concatenate([d[:, l] for d in self.dec]))

    def prompt_pairs(self, l: int):
        """(source, own input) of the prompt rows, as extra training data."""
        if l:
            return tuple(bf16_to_f32(np.concatenate([p[:, i] for p in self.pre])) for i in (l - 1, l))
        return tuple(bf16_to_f32(np.concatenate([p[a:b, i] for p in self.pre])) for a, b, i in ((None, -1, -1), (1, None, 0)))

    def per_request(self, h: np.ndarray) -> list[np.ndarray]:
        return np.split(h, np.cumsum(self.n)[:-1])


def ngram_scores(pred: NgramPredictor, seqs: dict, rids) -> np.ndarray:
    """[tokens, L, E] scores, in the order of Inputs."""
    out = []
    for r in rids:
        seq = seqs[r]
        pred.reset_session()
        for t in range(1, len(seq)):
            out.append([pred.score(l, (seq[t, l - 2] if l >= 2 else None, seq[t, l - 1] if l >= 1 else None),
                                   (seq[t - 2, l] if t >= 2 else None, seq[t - 1, l])) for l in range(seq.shape[1])])
    return np.asarray(out, np.float32)


def summarize(name_hits: dict, data: Inputs, L: int, k: int) -> dict:
    res = {}
    for name, h in name_hits.items():               # h: [tokens, L, len(MS)]
        per = {r: {"hits": x.sum((0, 1)), "n": len(x) * L} for r, x in zip(data.rids, data.per_request(h))}
        tot, n = h.sum((0, 1)), h.shape[0] * L
        res[name] = {"recall": {m: float(v / (k * n)) for m, v in zip(MS, tot)}, "precision": {m: float(v / (m * n)) for m, v in zip(MS, tot)},
                     "recall8_by_layer": (h[:, :, MS.index(8)].mean(0) / k).tolist(), "per_request": per, "predictions": n}
    return res


def main() -> None:
    from engine.adapters.flint.spec import load_model_config, spec_from_config
    from engine.traces.collect import dataset_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    a = ap.parse_args()
    spec = spec_from_config(a.config)
    ds, root = load(dataset_dir(a.config)), hidden_dir(a.config)
    k, L, E = ds.top_k, len(ds.moe_layers), ds.num_experts
    seqs = {s: sequences(ds, s) for s in ("train", "val", "test")}
    G, bias = gates(spec)
    D = {s: Inputs(root, list(seqs[s]), seqs[s], prompt_rows=s == "train") for s in seqs}
    i8 = MS.index(8)
    # the recorded inputs reproduce the recorded routes (guards against any misalignment)
    chk = np.mean([hits_at(sigmoid(D["val"].own(l) @ G[l].T) + bias[l], D["val"].truth[:, l], (k,)).mean() / k for l in range(L)])
    print(f"own router on own input: {chk:.4f} of the recorded routes")
    assert chk > 0.98
    best = json.loads((REPO_ROOT / "configs/ngram_params.json").read_text())["best_params"]
    ng = fit(ds, seqs["train"], cfg_for("trigram", best))
    S5 = {s: ngram_scores(ng, seqs[s], D[s].rids) for s in ("val", "test")}
    P1 = ng._prior
    p4 = fit(ds, seqs["train"], cfg_for("combined", best))
    S4 = {s: ngram_scores(p4, seqs[s], D[s].rids) for s in ("val", "test")}
    keep = {s: {"P4": S4[s], "P5": S5[s], "P6": np.zeros_like(S5[s])} for s in ("val", "test")}

    maps, off = np.zeros_like(G), np.zeros((L, E), np.float32)
    lam_hits = np.zeros((2, len(LAMS)))             # [decode rows only / + prompt rows][lambda], val recall@8, for the record
    chosen = []
    H = {s: {n: np.zeros((len(D[s].truth), L, len(MS))) for n in ("P5", "lens", "P6")} for s in ("val", "test")}
    hyb = {s: np.zeros((len(WEIGHTS), len(D[s].truth), L, len(MS)), np.int16) for s in ("val", "test")}
    t0 = time.time()
    for l in range(L):
        src, own = D["train"].source(l), D["train"].own(l)
        psrc, pown = D["train"].prompt_pairs(l)
        val, test = D["val"].source(l), D["test"].source(l)
        cands = []
        for j, (X, O) in enumerate(((src, own), (np.concatenate([src, psrc]), np.concatenate([own, pown])))):
            for i, (W, b) in enumerate(ridge(X, (O - X) @ G[l].T, LAMS)):
                M = G[l] + W
                r = hits_at(sigmoid(val @ M.T + b) + bias[l], D["val"].truth[:, l], MS)[:, i8].mean() / k
                lam_hits[j, i] += r / L
                cands.append((r, j, i, M, b))
        r, j, i, M, b = max(cands, key=lambda c: c[0])
        chosen.append({"prompt_rows": bool(j), "lam": LAMS[i], "val_recall8": float(r)})
        maps[l], off[l] = M, b
        for s, x in (("val", val), ("test", test)):
            tr = D[s].truth[:, l]
            sc = sigmoid(x @ M.T + b) + bias[l]
            keep[s]["P6"][:, l] = sc
            H[s]["P5"][:, l] = hits_at(S5[s][:, l], tr, MS)
            H[s]["lens"][:, l] = hits_at(sigmoid(x @ G[l].T) + bias[l], tr, MS)
            H[s]["P6"][:, l] = hits_at(sc, tr, MS)
            z6, z5 = zscore(sc), zscore(np.log(S5[s][:, l] + 1e-6))
            for wi, w in enumerate(WEIGHTS):
                hyb[s][wi, :, l] = hits_at(z6 + w * z5, tr, MS)
        print(f"layer {l:2d}: P5 {H['val']['P5'][:, l, i8].mean() / k:.3f} lens {H['val']['lens'][:, l, i8].mean() / k:.3f} "
              f"P6 {r:.3f} (val recall@8, lam {LAMS[i]}, prompt rows {bool(j)}) {time.time() - t0:.0f}s", flush=True)
    wi = int(np.argmax(hyb["val"][..., i8].sum((1, 2))))
    H["test"]["P7"], H["val"]["P7"] = hyb["test"][wi].astype(float), hyb["val"][wi].astype(float)
    H["test"]["P1"] = np.stack([hits_at(np.repeat(P1[l][None], len(D["test"].truth), 0), D["test"].truth[:, l], MS) for l in range(L)], 1).astype(float)
    res = {s: summarize(H[s], D[s], L, k) for s in ("val", "test")}
    save = {}                                       # the 8 best candidates per prediction, for prefetch.savings
    for s in ("val", "test"):
        keep[s]["P7"] = zscore(keep[s]["P6"]) + WEIGHTS[wi] * zscore(np.log(S5[s] + 1e-6))
        for n, sc in keep[s].items():
            top = np.argsort(-sc, axis=-1, kind="stable")[..., :8]
            save[f"{s}_{n}_ids"], save[f"{s}_{n}_scores"] = top.astype(np.int16), np.take_along_axis(sc, top, -1)
        save[f"{s}_oracle_ids"] = np.pad(D[s].truth, ((0, 0), (0, 0), (0, 8 - k)), mode="edge").astype(np.int16)
        save[f"{s}_oracle_scores"] = np.ones(save[f"{s}_oracle_ids"].shape, np.float32)
        save[f"{s}_rids"] = np.array(D[s].rids)
    np.savez(REPO_ROOT / "runs/predictor_candidates.npz", **save)
    vs = {n: {m: bootstrap_delta(res["test"][n], res["test"]["P5"], k, i) for i, m in enumerate(MS)} for n in ("lens", "P6", "P7")}
    assert abs(res["test"]["P5"]["recall"][8] - json.loads((REPO_ROOT / "configs/ngram_params.json").read_text())["test_recall8_trigram"]) < 1e-6

    # latency per (token, layer) prediction, top-16 included, one at a time as in the engine
    p6 = ActivationPredictor(maps, off, bias)
    xs = D["test"].source(5)[:200]
    lat = {}
    raw = np.concatenate([d[:, 4] for d in D["test"].dec])[:200]

    def t_p6(i, l):
        return p6.score(l, bf16_to_f32(raw[i]))

    seq = seqs["test"][D["test"].rids[0]]

    def t_p5(i, l):
        t = 2 + i % (len(seq) - 2)
        return ng.score(l, (seq[t, l - 2], seq[t, l - 1]), (seq[t - 2, l], seq[t - 1, l]))

    for name, f in (("P5", t_p5), ("P6", t_p6), ("P7", lambda i, l: zscore(t_p6(i, l)) + WEIGHTS[wi] * zscore(np.log(t_p5(i, l) + 1e-6)))):
        ts = []
        for i in range(len(xs)):
            for l in range(2, L):
                t = time.perf_counter()
                NgramPredictor.top(f(i, l), 16)
                ts.append(time.perf_counter() - t)
        lat[name] = {"p50_us": float(np.median(ts) * 1e6), "p95_us": float(np.percentile(ts, 95) * 1e6)}
    tri_bytes = sum(t.nbytes for t in ng.sp3 + ng.tm3) + sum(x.nbytes for x in (ng.uni, ng.sp, ng.sp_n, ng.tm, ng.tm_n))
    out = {"manifest": run_manifest(), "best_ngram": "P5 trigram", "lams": LAMS, "weights": WEIGHTS, "hybrid_weight": WEIGHTS[wi], "chosen": chosen,
           "val_recall8_by_lambda": {"decode rows": lam_hits[0].tolist(), "decode + prompt rows": lam_hits[1].tolist()},
           "val": res["val"], "test": res["test"], "vs_P5": vs, "latency": lat, "own_router_check": float(chk),
           "bytes": {"P5": tri_bytes, "P6": p6.nbytes, "P6_as_bf16": p6.maps.nbytes // 2, "P7": p6.nbytes + tri_bytes},
           "train_rows": {"decode": int(sum(D["train"].n)), "prompt": int(sum(len(p) for p in D["train"].pre))}, "k": k, "n_layers": L}

    def conv(o):
        return o.tolist() if isinstance(o, np.ndarray) else o.item()

    (REPO_ROOT / "runs/predictors.json").write_text(json.dumps(out, default=conv, indent=1) + "\n")
    np.savez(REPO_ROOT / "runs/activation_maps.npz", maps=maps, offset=off, bias=bias, val_scores_note="scores = sigmoid(x@maps.T+offset)+bias")
    for n in ("P1", "P5", "lens", "P6", "P7"):
        print(n, {m: round(v, 3) for m, v in res["test"][n]["recall"].items()})
    print("vs P5 @8:", {n: v[8] for n, v in vs.items()}, "latency", lat)


if __name__ == "__main__":
    main()
