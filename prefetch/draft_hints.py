"""Record which experts a draft says the next tokens will use (S4.1). HEAVY: full checkpoint.

    python -m prefetch.draft_hints --split val test --budget-gb 3.3       # -> runs/s4/hints_3.3/<request>.npz

At every decoded token (none of the drafts is used), two drafts look K tokens ahead:
    self      Flint drafts token by token with the experts that are in RAM (runtime.mlx.speculative.SelfDrafter)
    dflash    Flint-DFlash2 proposes a block of 7 tokens; one pass with the experts in RAM over the block gives the routes
Row t, step j holds the experts wanted for token t + j; j = 0 is the current token, whose identity is known. -1: past the end of the request.
The resident set is that of the engine's TinyLFU cache at that moment; a different policy would have drafted with another one."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from common.memwatch import MemWatch
from runtime.mlx.speculative import Drafter, SelfDrafter, _ResidentOnly, _snapshot


class Recorder(Drafter):
    def __init__(self, eng, dflash, K):
        self.eng, self.dflash, self.K, self.me = eng, dflash, K, SelfDrafter(eng)
        self.capture = dflash.capture

    def start(self, prompt_ids, hidden):
        self.dflash.start(prompt_ids, hidden)
        self.me.target_kv = self.target_kv
        self.out = {"self_routes": [], "self_tokens": [], "dflash_routes": [], "dflash_tokens": []}

    def committed(self, tokens, hidden):
        self.dflash.committed(tokens, hidden)

    def propose(self, last, k):
        toks, _ = self.me.propose(last, self.K)
        self.out["self_routes"].append(self.me.routes)
        self.out["self_tokens"].append(toks)
        block = [int(last), *self.dflash.propose(last, self.K - 1)[0]]
        old, wants, lm = [_snapshot(c) for c in self.target_kv], [], self.eng.lm
        with _ResidentOnly(self.eng, wants):
            h = lm.model(mx.array([block]), cache=self.target_kv)
            w = mx.concatenate(wants, axis=0)                      # [L, T, k]
            mx.eval(h, w)
        for c, o in zip(self.target_kv, old):
            c.keys, c.values, c.offset = o[:3]
            if o[3] is not None:
                c._idx = o[3]
        self.out["dflash_routes"].append(np.array(w).transpose(1, 0, 2).astype(np.int16))
        self.out["dflash_tokens"].append(block[1:])
        return [], []


def main() -> None:
    from transformers import AutoTokenizer

    from benchmarks.latency.spec_ab import Arms, check
    from cache.sim import load
    from prefetch.offline_eval import sequences
    from runtime.mlx.speculative import generate_speculative
    from traces.collect import dataset_dir
    from traces.prompts import load_suite, render

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--split", nargs="+", default=["val", "test"])
    ap.add_argument("--budget-gb", type=float, default=3.3)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out or f"runs/s4/hints_{a.budget_gb}")
    out.mkdir(parents=True, exist_ok=True)
    guard = dict(max_footprint=int((a.budget_gb + 9) * 1e9), max_swap_growth=2**30)
    with MemWatch(**guard):
        x = Arms(a.config, ["none", "dflash:k=7"], a.budget_gb)
    x.set("none")
    rec, ds = Recorder(x.eng, x.drafters["dflash"], a.k), load(dataset_dir(a.config))
    suite, tok = {r["id"]: r for r in load_suite()}, AutoTokenizer.from_pretrained(str(x.spec.path))
    for split in a.split:
        for rid in sequences(ds, split):
            if (out / f"{rid}.npz").exists():
                continue
            with MemWatch(**guard) as w:
                g = generate_speculative(x.eng, render(tok, suite[rid]), a.max_new, rec, k=1, prefill_chunk=x.cfg["runtime"]["prefill_chunk"])
            check(a.config, rid, g)
            n, t = len(rec.out["self_routes"]), np.array(g.tokens)
            m = lambda key: [float(np.mean([rec.out[key][i][j] == t[i + 1 + j] for i in range(n) if i + 1 + j < len(t)])) for j in (0, 1, 3, 6)]
            np.savez_compressed(out / f"{rid}.npz", tokens=t, **{k: np.array(v) for k, v in rec.out.items()})
            print(f"{split} {rid:26s} {n} tokens; token match at +1,+2,+4,+7: self {np.round(m('self_tokens'), 2)} dflash {np.round(m('dflash_tokens'), 2)}; "
                  f"swap {w.summary().swap_delta / 2**20:+.0f} MB", flush=True)
    x.close()


if __name__ == "__main__":
    main()
