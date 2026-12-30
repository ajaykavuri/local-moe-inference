"""The MLX side of the Neural Engine probe (Sprint 4 item 7, step c). HEAVY: full checkpoint.

    python -m benchmarks.ane.exchange dump --out runs/s4/ane/rounds.npz       # real drafting rounds: what the drafter was given and answered
    python -m benchmarks.ane.exchange score --rounds runs/s4/ane/rounds.npz --hidden runs/s4/ane/<model>.hidden.npz
    python -m benchmarks.ane.exchange decode --seconds 60 --out F                # keep Flint decoding, for the measurement under load (under_load.sh)

Core ML runs in another environment (benchmarks/ane/measure.py), so the two sides exchange files."""

from __future__ import annotations

import argparse
import time

import mlx.core as mx
import numpy as np

CONFIG = "configs/flint.yaml"
f16 = lambda a: np.array(a.astype(mx.float32)).astype(np.float16)


DRAFTING, BEST = "dflash:k=7,pf=early", "plain:pf=look,w=1"


def _engine(arm):
    from benchmarks.latency.spec_ab import Arms

    x = Arms(CONFIG, [arm], 3.3)
    x.set(arm)
    return x


def dump(a) -> None:
    from benchmarks.correctness.golden import golden_dir, load_golden
    from benchmarks.latency.spec_ab import check
    from runtime.mlx.speculative import generate_speculative

    x = _engine(DRAFTING)
    d, rounds = x.drafters["dflash"], []
    real = d.propose

    def spy(last, k):
        ctx, off = d.pending, d.kv[0].offset
        h = {}
        orig = d.m._hidden
        d.m._hidden = lambda *z: h.setdefault("h", orig(*z))
        try:
            toks, ps = real(last, k)
        finally:
            del d.m._hidden
        block = mx.array([[int(last)] + [d.cfg.mask_token_id] * d.kmax])
        rounds.append({"ctx": f16(ctx[0]), "offset": off, "last": last, "embed": f16(d.m.embed_tokens(block)[0]), "hidden": f16(h["h"][0]), "toks": toks})
        return toks, ps

    d.propose, out = spy, {}
    for p, rid in enumerate(a.ids):
        z = load_golden(golden_dir(CONFIG) / f"{rid}.npz")
        rounds.clear()
        # k = 1: one or two new context tokens per round, so that every golden position gets drafted at
        g = generate_speculative(x.eng, z["prompt_ids"].tolist(), a.max_new, d, k=7, prefill_chunk=512)
        check(CONFIG, rid, g)
        pos = len(z["prompt_ids"])
        for i, r in enumerate(rounds):
            at = r["offset"] + len(r["ctx"]) - pos                  # index of `last` in the golden tokens
            truth = z["tokens"][at + 1 : at + 8]
            for k, v in r.items():
                out[f"{p}/{i}/{k}"] = np.asarray(v)
            out[f"{p}/{i}/truth"] = truth
        print(rid, len(rounds), "rounds", flush=True)
    out["ids"] = np.array(a.ids)
    np.savez(a.out, **out)
    x.close()


def score(a) -> None:
    """Turn the Neural Engine's hidden states into tokens with Flint's own head and compare: with the GPU drafter and with the golden tokens."""
    from adapters.flint.spec import spec_from_config
    from benchmarks.latency.spec_ab import dflash_path
    from mlx_vlm.utils import load_model
    from runtime.mlx.speculative import DFlashDrafter

    lm = load_model(spec_from_config(CONFIG).path, lazy=True).language_model
    d = DFlashDrafter(lm, dflash_path(), bits=None)
    R, H = np.load(a.rounds), np.load(a.hidden)
    n, same, first, acc = 0, 0, {"gpu": 0, "ane": 0}, {"gpu": [], "ane": []}
    lead = {(w, m): [] for w in ("gpu", "ane") for m in (1, 2, 4)}
    for key in H.files:
        h = mx.array(H[key].astype(np.float32))[None, 1:].astype(mx.bfloat16)
        toks = d.choose(h, int(R[key + "/last"]), 7)[0]
        ref, truth = R[key + "/toks"].tolist(), R[key + "/truth"].tolist()
        if len(ref) < 7 or len(truth) < 7:
            continue
        n += 1
        same += toks[: len(ref)] == ref
        for who, t in (("gpu", ref), ("ane", toks)):
            k = 0
            while k < 7 and t[k] == truth[k]:
                k += 1
            acc[who].append(k)
            for m in (1, 2, 4):
                lead[who, m].append(k >= m)
    print({"rounds": n, "identical_blocks": same / n, "accepted_mean": {w: float(np.mean(v)) for w, v in acc.items()},
           "first_m_right": {f"{w} {m}": float(np.mean(v)) for (w, m), v in lead.items()}})


def decode(a) -> None:
    """Keeps generating; saves every token's wall-clock end (s) and duration (ms), for `measure.py windows` running next to it."""
    from benchmarks.correctness.golden import golden_dir, load_golden

    x = _engine(a.arm)
    ids = load_golden(golden_dir(CONFIG) / "coding-001.npz")["prompt_ids"].tolist()
    x.generate(a.arm, ids, 128)
    print("READY", flush=True)
    end, rows = time.time() + a.seconds, []
    while time.time() < end:
        off = time.time_ns() - time.perf_counter_ns()
        t = np.array(x.generate(a.arm, ids, 128).decode_t_ns)
        rows.append(np.stack([(t[1:] + off) / 1e9, np.diff(t) / 1e6], 1))
    x.close()
    np.savetxt(a.out, np.concatenate(rows), fmt="%.4f")


def main() -> None:
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("dump")
    p.add_argument("--ids", nargs="+", default=["math-000", "coding-001", "general_qa-008", "repeated_session-00-t2"])
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=dump)
    p = s.add_parser("score")
    p.add_argument("--rounds", required=True)
    p.add_argument("--hidden", required=True)
    p.set_defaults(fn=score)
    p = s.add_parser("decode")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--arm", default=BEST)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=decode)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
