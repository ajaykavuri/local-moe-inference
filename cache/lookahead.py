"""Eviction with a look into the future (Sprint 4 item 1, S4.1). Offline: decode accesses of the stored traces, cache persists over requests.

    python -m cache.lookahead bounds                       # what a PERFECT K-token look-ahead could reach
    python -m cache.lookahead policies --hints runs/draft_hints   # every policy of S4.1, with recorded draft hints

All policies run in one small simulator, `run`: same accesses, a miss may bypass the cache (as TinyLFU's admission does in the engine). Each
resident expert has an estimate of when it is needed next, and the one needed last goes:

    lru, least-stale, lrfu      history only
    ngram                       the Sprint 2 bigram tables: probability that the next token uses the expert
    draft-*                     what a draft says about the current token and the K-1 after it; LRFU for everything it did not name:
                                self, dflash = the routes it asked for in a pass over the experts in RAM; state = read off the draft model's vectors
    oracle-K                    the same with the true routes: the best any draft of K tokens could do with this rule
    belady                      the true next use of everything (MIN, with bypass): no policy can beat it

Least-Stale is SpecMD's (arXiv:2602.03921, section 4.2): experts last used in an earlier token go first, in layer order, then those of the current one.
Draft-informed eviction is not new: MoE-SpeQ (2511.14102) and MoE-SpAc (2603.09983) do it between GPU and CPU memory.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from cache.policies import make_policy
from cache.sim import load
from common.sysinfo import REPO_ROOT

EXPERT_BYTES = 1_376_256
BUDGETS = (0.83, 3.3, 8.3)
FAR = 1 << 40


def requests(ds, split):
    return [ds.traces[r] for r in ds.order if ds.traces[r].split == split]


def keys_of(ds, traces) -> np.ndarray:
    """[tokens, L, k] expert keys (layer position * E + expert) of all decode steps, in time order."""
    off = np.arange(len(ds.moe_layers))[None, :, None] * ds.num_experts
    return np.concatenate([t.decode.astype(np.int64) + off for t in traces])


def belady(seq: np.ndarray, cap: int) -> float:
    """MIN with bypass. The k experts of a layer are used together: hits first, then the misses may take any slot, also one just used."""
    import heapq

    s, k = seq.reshape(-1), seq.shape[-1]
    nxt, last = np.full(len(s), FAR, np.int64), {}
    for i in range(len(s) - 1, -1, -1):
        key = int(s[i])
        nxt[i] = last.get(key, FAR)
        last[key] = i
    cur, heap, hits, s, nxt = {}, [], 0, s.tolist(), nxt.tolist()
    for i in range(0, len(s), k):
        row = list(zip(s[i : i + k], nxt[i : i + k]))
        miss = [x for x in row if x[0] not in cur]
        hits += k - len(miss)
        for key, n in [x for x in row if x[0] in cur] + miss:
            if key not in cur and len(cur) >= cap:
                while cur.get(heap[0][1]) != -heap[0][0]:
                    heapq.heappop(heap)
                if -heap[0][0] <= n:
                    continue                   # needed later than everything cached: bypass
                del cur[heapq.heappop(heap)[1]]
            cur[key] = n
            heapq.heappush(heap, (-n, key))
    return hits / len(s)


def library(seq: np.ndarray, cap: int, name: str, kw: dict) -> float:
    """A policy of cache/policies.py on the same accesses."""
    p, hits = make_policy(name, cap, **kw), 0
    s = seq.reshape(-1).tolist()
    for t, k in enumerate(s):
        p.observe(k, t)
        if k in p:
            hits += 1
            p.hit(k, t)
            continue
        if len(p) >= cap:
            v = p.victim(())
            if not p.admit(k, v):
                continue
            p.remove(v)
        p.insert(k, t)
    return hits / len(s)


def least_stale(seq: np.ndarray, cap: int, order: str = "layer") -> float:
    """order: which stale experts go first: "layer" = lowest layer first, "passed" = the layer passed most recently first."""
    T, L, k = seq.shape
    n_keys = int(seq.max()) + 1
    used, res, hits = np.full(n_keys, -1, np.int64), np.zeros(n_keys, bool), 0
    layer = np.arange(n_keys) // 256
    count = 0
    for t in range(T):
        for l in range(L):
            row = seq[t, l]
            for key in row.tolist():
                if res[key]:
                    hits += 1
                else:
                    if count >= cap:
                        c = np.flatnonzero(res)
                        pos = layer[c] if order == "layer" else (l - layer[c]) % L
                        prio = (used[c] == t) * 10_000 + pos
                        res[c[np.argmin(prio)]] = False
                        count -= 1
                    res[key] = True
                    count += 1
                used[key] = t
    return hits / seq.size


def run(seq: np.ndarray, cap: int, *, lam: float, hints=None, ngram=None, trust: float = 1.0) -> float:
    """Evict the resident expert whose next use is estimated to be furthest away, in tokens.

    History only: 1 / rate, with rate the LRFU rate of use per token (ngram: [T] -> [keys], the probability that the next token uses it, is
    averaged in). hints[t] = one key array per draft step j: token t + j is predicted to use them. A named expert is needed then; one that is
    NOT named is not needed before the window ends. `trust` in [0, 1] mixes this with the history: 1 believes the draft fully."""
    T, L, _ = seq.shape
    n = (int(seq.max()) // 256 + 1) * 256
    rate, last = np.zeros(n), np.zeros(n)          # decayed count and the token it was updated in
    res, hits, count = np.zeros(n, bool), 0, 0
    decay, layer = np.log(lam), np.arange(n) // 256
    for t in range(T):
        r = rate * np.exp(decay * (t - last)) * (1 - lam)                  # uses per token, recent ones weigh more
        if ngram is not None:
            r = 0.5 * r + 0.5 * ngram(t)
        guess = 1.0 / np.maximum(r, 1e-6)
        first, later = guess, guess                                         # tokens until the next use, before / after this token's layer
        if hints is not None:
            K, frac = len(hints[t]), layer / L
            first, later = np.maximum(guess, K + frac), np.maximum(guess, K + frac)
            for j in range(K - 1, -1, -1):
                h = hints[t][j]
                first[h] = j + frac[h]
                if j:
                    later[h] = j + frac[h]
            if trust < 1:                                                   # geometric mean: distances span orders of magnitude
                first, later = first**trust * guess ** (1 - trust), later**trust * guess ** (1 - trust)
        for l in range(L):
            row = seq[t, l]
            miss = row[~res[row]]
            hits += len(row) - len(miss)
            if len(miss):
                d = np.where(layer > l, first, later)
                d[row] = later[row] if hints is not None else 1.0 / np.maximum(r[row] + (1 - lam), 1e-6)
                for key in miss.tolist():
                    if count < cap:
                        count += 1
                    else:
                        i = int(np.argmax(np.where(res, d, -1.0)))
                        if d[key] >= d[i]:
                            continue                                        # needed later than everything cached: bypass
                        res[i] = False
                    res[key] = True
        ks = seq[t].reshape(-1)
        rate[ks] = rate[ks] * np.exp(decay * (t - last[ks])) + 1.0
        last[ks] = t
    return hits / seq.size


def oracle_hints(ds, traces, K: int) -> list:
    """True routes of tokens t .. t+K-1, not looking past the end of the request."""
    out = []
    for tr in traces:
        s = keys_of(ds, [tr])
        out += [[s[u].reshape(-1) for u in range(t, min(t + K, len(s)))] for t in range(len(s))]
    return out


def recorded_hints(ds, traces, root: Path, source: str, K: int) -> list:
    """What a draft said (prefetch.draft_hints), as key arrays per step. The last request rows have no drafts past the end of the request."""
    L, E, out = len(ds.moe_layers), ds.num_experts, []
    off = (np.arange(L) * E)[:, None]
    for tr in traces:
        with np.load(root / f"{tr.request_id}.npz") as z:
            r = z[f"{source}_routes"].astype(np.int64)
        T = len(tr.decode)
        for t in range(T):                       # the engine drafts before each decoded token; the final one has nothing to draft
            row = r[t] if t < len(r) else tr.decode[t][None].astype(np.int64)
            out.append([(row[j] + off).reshape(-1) for j in range(min(K, len(row), T - t))])
    return out


def state_hints(ds, traces, K: int) -> list:
    """The 6 experts per layer that a linear map reads off the draft model's vectors (prefetch.draft_experts), for tokens t .. t+K-1, K <= 3.
    Needs no pass of Flint, unlike the recorded routes."""
    from prefetch.offline_eval import sequences

    split, L = traces[0].split, len(ds.moe_layers)
    off, per = (np.arange(L) * ds.num_experts)[:, None], {}
    with np.load(REPO_ROOT / "runs/s4/draft_expert_candidates.npz") as z:
        for j in range(K):
            ids, i = z[f"draft_{split}_{j}_ids"][:, :, :6].astype(np.int64) + off, 0
            for r, seq in sequences(ds, split).items():
                n = len(seq) - 2 - j                                          # rows of draft_experts: the last decode step has no draft
                per[r, j] = ids[i : i + n]
                i += n
            assert i == len(ids)
    return [[per[tr.request_id, j][t].reshape(-1) for j in range(K) if t < len(per[tr.request_id, j])] or [tr.decode[t].astype(np.int64).reshape(-1) + off.repeat(6)]
            for tr in traces for t in range(len(tr.decode))]


@lru_cache(4)
def _load(config, split):
    from traces.collect import dataset_dir

    ds = load(dataset_dir(config))
    tr = requests(ds, split)
    return ds, tr, keys_of(ds, tr)


@lru_cache(8)
def _hints(config, split, root, src, K):
    ds, tr, _ = _load(config, split)
    return oracle_hints(ds, tr, K) if src == "oracle" else state_hints(ds, tr, K) if src == "state" else recorded_hints(ds, tr, Path(root), src, K)


def _run(a) -> float:
    """One simulation in a worker process."""
    config, split, root, cap, src, K, lam, trust = a
    ds, tr, seq = _load(config, split)
    return run(seq, cap, lam=lam, trust=trust, hints=None if src == "history" else _hints(config, split, root, src, K))


def ngram_next(ds, traces):
    """t -> [keys]: the Sprint 2 temporal bigram's probability that token t uses each expert, from the routes of token t - 1."""
    from benchmarks.run import trained_predictor

    pred, _ = trained_predictor("configs/flint.yaml", "temporal", None)
    rows = np.concatenate([np.concatenate([t.prefill[-1:], t.decode[:-1]]) for t in traces]).astype(np.int64)
    L = len(ds.moe_layers)
    return lambda t: np.concatenate([pred.score(l, (None, None), (None, rows[t, l])) for l in range(L)])


def gap(x, best, bel):
    return (x - best) / (bel - best)


def tuned(gb):
    return json.loads((REPO_ROOT / "configs/cache_tuned.json").read_text())["budgets"][str(gb)]


def cmd_bounds(a) -> None:
    from traces.collect import dataset_dir

    ds = load(dataset_dir(a.config))
    tr = requests(ds, a.split)
    seq, res = keys_of(ds, tr), {}
    for gb in a.budgets:
        cap = int(gb * 1e9 // EXPERT_BYTES)
        r = {p: library(seq, cap, p, tuned(gb)[p]["policy_kw"]) for p in ("lru", "tinylfu", "lrfu")}
        r["belady"] = belady(seq, cap)
        for K in a.ks:
            h = oracle_hints(ds, tr, K) if K else None
            r[f"oracle-{K}"] = max(run(seq, cap, lam=lam, hints=h) for lam in a.lams)
            print(gb, K, r[f"oracle-{K}"], f"closes {gap(r[f'oracle-{K}'], max(r[p] for p in ('lru', 'tinylfu', 'lrfu')), r['belady']):.2f} of the gap", flush=True)
        res[gb] = r
        print(gb, {k: round(v, 4) for k, v in r.items()}, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"split": a.split, "hit_rates": res}, indent=1) + "\n")


def cmd_policies(a) -> None:
    from traces.collect import dataset_dir

    ds = load(dataset_dir(a.config))
    val, test = requests(ds, "val"), requests(ds, "test")
    out = {"budgets": {}, "chosen_on": "val, 3.3 GB"}
    grid = lambda f, opts: max(opts, key=f)
    sv, cap = keys_of(ds, val), int(3.3e9 // EXPERT_BYTES)
    root = Path(a.hints + "_3.3")
    ex = ProcessPoolExecutor(6)
    pick = {"lrfu": {"lam": grid(lambda x: run(sv, cap, lam=x), LAMS)}, "ngram": {"lam": grid(lambda x: run(sv, cap, lam=x, ngram=ngram_next(ds, val)), LAMS)}}
    pick["least-stale"] = {"order": grid(lambda o: least_stale(sv, cap, o), ("layer", "passed"))}
    for src in ("self", "dflash", "state"):
        o = [(K, lam, tr) for K in ((1, 2, 3) if src == "state" else (2, 4, 8)) for lam in LAMS for tr in (0.25, 0.5, 0.75, 1.0)]
        score = dict(zip(o, ex.map(_run, [(a.config, "val", str(root), cap, src, *x) for x in o])))
        best = max(score, key=score.get)
        pick[f"draft-{src}"] = {"K": best[0], "lam": best[1], "trust": best[2], "val_hit": score[best]}
        print(src, pick[f"draft-{src}"], flush=True)
    out["params"] = pick
    st = keys_of(ds, test)
    for gb in BUDGETS:
        cap = int(gb * 1e9 // EXPERT_BYTES)
        r = {p: library(st, cap, p, tuned(gb)[p]["policy_kw"]) for p in ("lru", "2q", "lrfu", "tinylfu")}
        r["least-stale"] = least_stale(st, cap, pick["least-stale"]["order"])
        r["lrfu + bypass"] = run(st, cap, **pick["lrfu"])
        r["ngram"] = run(st, cap, ngram=ngram_next(ds, test), **pick["ngram"])
        root = Path(f"{a.hints}_{gb}")
        srcs = ("self", "dflash", "state")
        jobs = [(a.config, "test", str(root), cap, s, pick[f"draft-{s}"]["K"], pick[f"draft-{s}"]["lam"], pick[f"draft-{s}"]["trust"]) for s in srcs]
        jobs += [(a.config, "test", "", cap, "oracle", K, pick["lrfu"]["lam"], 1.0) for K in (2, 4, 8, 16)]
        r |= dict(zip([f"draft-{s}" for s in srcs] + [f"oracle-{K}" for K in (2, 4, 8, 16)], ex.map(_run, jobs)))
        r["belady"] = belady(st, cap)
        best = max(v for k, v in r.items() if not k.startswith(("draft", "oracle", "belady")))
        out["budgets"][gb] = {"hit": r, "best_existing": best, "gap_closed": {k: gap(v, best, r["belady"]) for k, v in r.items()}}
        print(gb, {k: (round(v, 3), round(gap(v, best, r["belady"]), 2)) for k, v in r.items()}, flush=True)
    recall = {}
    for src in ("self", "dflash", "state"):             # how good are the hints themselves?
        h = state_hints(ds, test, 3) if src == "state" else recorded_hints(ds, test, Path(a.hints + "_3.3"), src, 8)
        rec = [[] for _ in range(8)]
        truth = oracle_hints(ds, test, 8)
        for x, y in zip(h, truth):
            for j in range(min(len(x), len(y))):
                rec[j].append(np.isin(y[j], x[j]).mean())
        recall[src] = [float(np.mean(v)) for v in rec if v]
        print("recall by step", src, np.round(recall[src], 3))
    out["hint_recall_by_step"] = recall
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


LAMS = (0.9, 0.95, 0.97, 0.985, 0.993)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bounds")
    b.add_argument("--split", default="val")
    b.add_argument("--budgets", type=float, nargs="+", default=[3.3])
    b.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 4, 8, 16])
    b.add_argument("--lams", type=float, nargs="+", default=[0.97])
    b.add_argument("--out", default="runs/s4/lookahead_bounds.json")
    b.set_defaults(fn=cmd_bounds)
    p = sub.add_parser("policies")
    p.add_argument("--hints", default="runs/s4/hints", help="directories <hints>_<budget> written by prefetch.draft_hints")
    p.add_argument("--out", default="reports/data/sprint4/eviction.json")
    p.set_defaults(fn=cmd_policies)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
