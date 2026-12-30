"""Can the draft model say which EXPERTS come next, not only which tokens? (Sprint 4, offline test of an idea.)

    python -m prefetch.draft_experts record      # HEAVY: full checkpoint. Every traced request again, a DFlash-2 block before every token
    python -m prefetch.draft_experts evaluate    # CPU, needs traces.router_inputs -> reports/data/sprint4/draft_experts.json
    python -m prefetch.draft_experts savings     # CPU: what those guesses would save, in the timing model of prefetch.lookahead_savings

The draft model turns Flint's states into one vector per position of its block: position 0 is the pending token t, position j its guess at token
t + j. A linear map per MoE layer turns that vector into router logits: z(t + j, layer) ~ W h_j(t) + b, ridge regression on the TRAIN requests,
lambda per map on VAL, results on TEST. Ranking as the router does it: sigmoid(z) + expert_bias.

Compared with, for the same token and layer:
    layers      the engine's look-ahead: router input of the layer h before, h = 1..8 (reports/data/lookahead/horizons.json, same formula)
    flint       the same ridge regression from Flint's own last router input of token t - 1, which needs no draft model
    both        draft vector and Flint's vector together
    previous    the experts token t - 1 used in that layer, then the most frequent ones
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from common.memwatch import MemWatch
from common.sysinfo import REPO_ROOT, run_manifest

STATES = REPO_ROOT / "runs/s4/draft_states"
KEEP = 5                                    # block positions kept
LAMS, MS, TOP = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0), (6, 8, 12), 12


def record(a) -> None:
    import mlx.core as mx
    from transformers import AutoTokenizer

    from benchmarks.latency.spec_ab import Arms, check
    from runtime.mlx.speculative import Drafter, generate_speculative
    from traces.prompts import load_suite, render

    arm = "dflash:k=1"
    guard = dict(max_footprint=12 * 10**9, max_swap_growth=2**30)
    with MemWatch(**guard):
        x = Arms(a.config, [arm], 3.3)
    x.set(arm)
    d = x.drafters["dflash"]

    class Tap(Drafter):
        """Runs the draft model before every token, keeps its vectors, drafts nothing."""

        capture = d.capture

        def start(self, prompt_ids, hidden):
            d.start(prompt_ids, hidden)
            self.h, self.toks = [], []

        def committed(self, tokens, hidden):
            d.committed(tokens, hidden)

        def propose(self, last, k):
            ids = mx.array([[int(last)] + [d.cfg.mask_token_id] * d.kmax], mx.int32)
            h = d.m._hidden(ids, d.pending, d.kv)
            d.pending = None
            self.toks.append(d.choose(h[:, 1:], last, KEEP - 1, [c.state for c in d.kv])[0])
            self.h.append(np.array(h[0, :KEEP].astype(mx.bfloat16).view(mx.uint16)))
            return [], []

    tap, tok = Tap(), AutoTokenizer.from_pretrained(str(x.spec.path))
    STATES.mkdir(parents=True, exist_ok=True)
    for r in load_suite():
        f = STATES / f"{r['id']}.npz"
        ids = render(tok, r)
        if f.exists() or len(ids) > a.max_prompt:
            continue
        with MemWatch(**guard) as w:
            g = generate_speculative(x.eng, ids, 128, tap, k=1, prefill_chunk=x.cfg["runtime"]["prefill_chunk"])
        check(a.config, r["id"], g)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, h=np.stack(tap.h), draft=np.array(tap.toks), tokens=np.array(g.tokens))      # row i: before decode step i
        tmp.rename(f)
        print(f"{r['id']:28s} {len(tap.h)} rows, {g.tpot_s * 1e3:.0f} ms/token, swap {w.summary().swap_delta / 2**20:+.0f} MB", flush=True)
    x.close()


class Ridge:
    """prefetch.activation.ridge with the factorization kept, so that many targets can be fitted a few at a time."""

    def __init__(self, X):
        self.mu = X.mean(0)
        self.A = X - self.mu
        g = (self.A.T @ self.A).astype(np.float64)
        self.ev, self.U = np.linalg.eigh(g)
        self.scale = np.trace(g) / len(g)

    def fit(self, Y, lam):
        my = Y.mean(0)
        uc = self.U.T @ (self.A.T @ (Y - my)).astype(np.float64)
        for x in lam:
            W = (self.U @ (uc / (np.maximum(self.ev, 0) + x * self.scale)[:, None])).T.astype(np.float32)
            yield W, (my - W @ self.mu).astype(np.float32)


def _rows(ds, config, split):
    """Per request: draft vectors [T, KEEP, d], router inputs [T, L, d], those of the token before the first, routes [T, L, k]. BF16 bits."""
    from prefetch.offline_eval import sequences
    from traces.router_inputs import hidden_dir

    out = []
    for r, seq in sequences(ds, split).items():
        if not (STATES / f"{r}.npz").exists():
            continue
        with np.load(STATES / f"{r}.npz") as z, np.load(hidden_dir(config) / f"{r}.npz") as q:
            h, last, dec = z["h"], q["prefill_x"][-1:], q["decode_x"]
        T = len(dec)
        if len(h) < T:                       # the last step has no room for a draft, so nothing was recorded before it
            h = np.concatenate([h, np.zeros((T - len(h), *h.shape[1:]), h.dtype)])
        out.append((h, last, dec, seq[1:], seq[:-1]))
    return out


def evaluate(a) -> None:
    from adapters.flint.spec import spec_from_config
    from cache.sim import load
    from prefetch.activation import hits_at, sigmoid
    from prefetch.activation_eval import gates
    from prefetch.lookahead_eval import boot, fit_logistic, top_margin
    from traces.collect import dataset_dir
    from traces.router_inputs import bf16_to_f32

    ds, t0 = load(dataset_dir(a.config)), time.time()
    G, bias = gates(spec_from_config(a.config))
    L, E, k = len(ds.moe_layers), ds.num_experts, ds.top_k
    D = {s: _rows(ds, a.config, s) for s in ("train", "val", "test")}
    freq = np.stack([np.bincount(np.concatenate([r[3][:, l].ravel() for r in D["train"]]), minlength=E) for l in range(L)])

    def rows(split, j):
        """(source rows, target rows) for `position j predicts token t + j`: requests without room are cut; the last recorded row is dropped."""
        return [(np.arange(len(r[2]) - 1 - j), np.arange(j, len(r[2]) - 1)) for r in D[split]]

    def features(split, j, kind):
        X = []
        for r, (src, _) in zip(D[split], rows(split, j)):
            p = []
            if kind in ("draft", "both"):
                p.append(bf16_to_f32(r[0][src, j]))
            if kind in ("flint", "both"):               # Flint's own state when token t starts: its last router input for token t - 1
                p.append(bf16_to_f32(np.concatenate([r[1][:, -1], r[2][:-1, -1]])[src]))
            X.append(np.concatenate(p, 1))
        X = np.concatenate(X)
        return X

    def targets(split, j, what):
        return np.concatenate([r[what][dst] for r, (_, dst) in zip(D[split], rows(split, j))])

    res, cand = {"manifest": run_manifest(), "ms": MS, "recall": {}, "requests": {s: len(D[s]) for s in D}}, {}
    for j in range(a.positions):
        tr = {s: targets(s, j, 3) for s in D}
        n = {s: np.array([len(dst) for _, dst in rows(s, j)]) for s in D}
        split = np.cumsum(n["test"])[:-1]
        prev = np.concatenate([r[4][src] for r, (src, _) in zip(D["test"], rows("test", j))])
        got = np.zeros((len(prev), L, len(MS)), np.int8)
        for l in range(L):
            sc = np.tile(freq[l] / freq[l].max(), (len(prev), 1))
            np.put_along_axis(sc, prev[:, l].astype(int), 2 + np.take_along_axis(sc, prev[:, l].astype(int), 1), 1)
            got[:, l] = hits_at(sc, tr["test"][:, l], MS)
        allh = {"previous": got}
        for kind in ("draft", "flint", "both"):
            X = {s: features(s, j, kind) for s in D}
            mu, sd = X["train"].mean(0), X["train"].std(0) + 1e-6
            if kind == "both":                          # two sources of different scale
                X = {s: (v - mu) / sd for s, v in X.items()}
            got = np.zeros((len(X["test"]), L, len(MS)), np.int8)
            I, C = {}, {}
            for s in ("val", "test"):
                I[s], C[s] = np.zeros((len(X[s]), L, TOP), np.int16), np.zeros((len(X[s]), L, TOP), np.float32)
            R = Ridge(X["train"])
            for l0 in range(0, L, 8):
                ls = range(l0, min(L, l0 + 8))
                xt = {l: bf16_to_f32(np.concatenate([r[2][dst, l] for r, (_, dst) in zip(D["train"], rows("train", j))])) for l in ls}
                pv, pt = [], []
                for W, b in R.fit(np.concatenate([xt[l] @ G[l].T for l in ls], 1), LAMS):
                    pv.append(X["val"] @ W.T + b)
                    pt.append(X["test"] @ W.T + b)
                for i, l in enumerate(ls):
                    c = slice(i * E, (i + 1) * E)
                    rv = [hits_at(sigmoid(p[:, c]) + bias[l], tr["val"][:, l], (8,)).mean() for p in pv]
                    q = int(np.argmax(rv))
                    sv, st = sigmoid(pv[q][:, c]) + bias[l], sigmoid(pt[q][:, c]) + bias[l]
                    got[:, l] = hits_at(st, tr["test"][:, l], MS)
                    iv, mv = top_margin(sv, k)
                    ab = fit_logistic(mv, (iv[:, :, None] == tr["val"][:, l][:, None, :]).any(-1))
                    I["val"][:, l], C["val"][:, l] = iv, sigmoid(ab[0] * mv + ab[1])
                    I["test"][:, l], mt = top_margin(st, k)
                    C["test"][:, l] = sigmoid(ab[0] * mt + ab[1])
            allh[kind] = got
            if kind in ("draft", "both"):
                for s in ("val", "test"):
                    cand[f"{kind}_{s}_{j}_ids"], cand[f"{kind}_{s}_{j}_conf"] = I[s], C[s]
        out = {}
        for name, h in allh.items():
            per = np.stack([p.sum((0, 1)) for p in np.split(h, split)])
            den = n["test"] * L * k
            out[name] = {"recall": {m: float(per[:, i].sum() / den.sum()) for i, m in enumerate(MS)}, "recall8_ci": boot(per[:, 1], den),
                         "recall8_by_layer": (h[:, :, 1].mean(0) / k).round(3).tolist()}
        res["recall"][j] = out
        print(f"token t+{j}: recall@8", {m: round(v["recall"][8], 3) for m, v in out.items()}, f"{time.time() - t0:.0f}s", flush=True)
    p = REPO_ROOT / "reports/data/sprint4/draft_experts.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1) + "\n")
    np.savez(REPO_ROOT / "runs/s4/draft_expert_candidates.npz", **cand)


DRAFT_BYTES, ANE_LAYERS = 428_000_000, 10   # the 8-bit draft model; MoE layers that pass until the block for the pending token is there (~13 ms)


def _job(a):
    """One policy in the timing model of prefetch.lookahead_savings, in a worker process."""
    from benchmarks.run import tuned_policy_kw
    from cache.sim import load
    from prefetch import lookahead_savings as S
    from traces.collect import dataset_dir

    gb, split, source, start, free, kw, tokens = a
    ds = load(dataset_dir("configs/flint.yaml"))
    z, d = np.load(REPO_ROOT / "runs/lookahead_candidates.npz"), np.load(REPO_ROOT / "runs/s4/draft_expert_candidates.npz")
    rids = [str(r) for r in z[f"{split}_rids"]]
    n = [len(ds.traces[r].decode) for r in rids]
    at = dict(zip(rids, np.cumsum([0] + n)))
    use = [r for r in rids if (STATES / f"{r}.npz").exists()]
    rows = np.concatenate([np.arange(at[r], at[r] + len(ds.traces[r].decode)) for r in use])
    ids, conf = z[f"{split}_ids"][rows], z[f"{split}_conf"][rows].copy()
    L = ids.shape[1]
    H = len(kw.get("cuts", ()))
    if source != "layers" and H >= start:
        # full[j]: candidates for token t, layer l from the block j tokens earlier; no confidence where nothing was recorded
        full = {}
        for j in (0, 1):
            I, C, i, o = np.zeros((len(ids), L, TOP), np.int16), np.zeros((len(ids), L, TOP), np.float32), 0, 0
            for r in use:
                T = len(ds.traces[r].decode)
                m = T - 1 - j
                if source == "truth":
                    I[o + j : o + T - 1, :, :6], C[o + j : o + T - 1, :, :6] = ds.traces[r].decode[j : T - 1], 1.0
                else:
                    I[o + j : o + T - 1], C[o + j : o + T - 1] = d[f"{source}_{split}_{j}_ids"][i : i + m], d[f"{source}_{split}_{j}_conf"][i : i + m]
                i, o = i + m, o + T
            full[j] = I, C
        for h in range(start, H + 1):
            for l in range(L):
                j = 0 if l - h >= ANE_LAYERS else 1           # asked for h layers before layer l: which block is finished by then?
                if h > ids.shape[2]:
                    raise ValueError("at most 8 layers ahead")
                ids[:, l, h - 1], conf[:, l, h - 1] = full[j][0][:, l], full[j][1][:, l]

    class P(S.Policy):
        @property
        def extra_bytes(self):
            base = max(0, self.slots - 12) * S.EXPERT + (min(H, start - 1 if source != "layers" else H) - 1) * S.MAP_BYTES
            return base + (0 if free or source == "layers" else DRAFT_BYTES + 2 * S.MAP_BYTES)

    r = S.simulate(ds, use, (ids, conf), P(**kw), cache_slots=int(gb * 1e9 // S.EXPERT), policy_kw=tuned_policy_kw("tinylfu", gb), tokens=tokens)
    return a, r


def savings(a) -> None:
    """Would reading what the draft says pay? Horizons below `start` keep the engine's own predictions, the ones from `start` on are the draft's."""
    from concurrent.futures import ProcessPoolExecutor

    out = {"manifest": run_manifest(), "tokens": a.tokens, "budgets": {}}
    with ProcessPoolExecutor(8) as ex:
        for gb, base in ((3.3, (0.4, 0.4)), (8.3, (0.3, 0.4))):
            kw = lambda cuts, slots: {"cuts": cuts, "m": 6, "depth": 2, "slots": slots}
            jobs = [(gb, "val", "layers", 9, False, kw(base, 16), a.tokens)]
            jobs += [(gb, "val", "layers", 9, False, kw(base + (c,) * (H - 2), s), a.tokens) for H in (4, 8) for c in (0.6, 0.85) for s in (16, 48)]
            for src in ("draft", "both", "truth"):
                for free in (False, True):
                    jobs += [(gb, "val", src, 3, free, kw(base + (c,) * (H - 2), s), a.tokens)
                             for H in (4, 8) for c in ((0.5,) if src == "truth" else (0.5, 0.7, 0.85)) for s in (16, 48)]
            val = [(j, r) for j, r in ex.map(_job, jobs)]
            best = {}
            for j, r in val:
                key = "engine" if j is jobs[0] or (j[2] == "layers" and len(j[5]["cuts"]) == 2) else j[2] + (", memory free" if j[4] else "")
                if key not in best or r["tpot_ms"] < best[key][1]["tpot_ms"]:
                    best[key] = (j, r)
            test = dict(zip(best, (r for _, r in ex.map(_job, [(j[0], "test", *j[2:]) for j, _ in best.values()]))))
            ref = np.array(list(test["engine"]["per_request"].values()))
            for k, t in test.items():
                x = np.array(list(t["per_request"].values())) - ref
                ci = np.percentile(x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1), (2.5, 97.5))
                out["budgets"].setdefault(str(gb), {})[k] = {"policy": best[k][0][5], "val_ms": best[k][1]["tpot_ms"], "test": t, "vs_engine_ms": float(x.mean()), "ci": ci.tolist()}
                print(f"{gb} GB {k:20s} val {best[k][1]['tpot_ms']:.1f} test {t['tpot_ms']:.1f} ms ({x.mean():+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]) reads {t['reads']:.0f} demand {t['demand_reads']:.0f} "
                      f"used {t['used']:.0f}/{t['issued']:.0f} slots {t['cache_slots']} | {best[k][0][5]}", flush=True)
    (REPO_ROOT / "reports/data/sprint4/draft_experts_savings.json").write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("record", "evaluate", "savings"))
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--positions", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=64, help="savings: tokens per request")
    ap.add_argument("--max-prompt", type=int, default=10**6, help="record: skip longer prompts")
    a = ap.parse_args()
    if a.cmd == "record":
        record(a)
    elif a.cmd == "savings":
        savings(a)
    else:
        with MemWatch(max_footprint=12 * 10**9, max_swap_growth=2**30):
            evaluate(a)


if __name__ == "__main__":
    main()
