"""The chat with the real model (S5.2). HEAVY: full checkpoint.

    python -m benchmarks.chat --out runs/chat --memory large          # one of large, small

One conversation of 20 invented messages, with the most likely token (greedy) and with drawn tokens. Each conversation runs through ChatSession and
through the engine's own loop, fed the same token ids, in alternating order: the difference is what the chat itself costs. The tokens have to be the
same. Then a new conversation: after its first message the memory in use has to be what it was after the first message of the one before. (Right after
`/new` it is not: macOS takes freed pages back only with the next work.)"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from engine.common.memwatch import MemWatch
from engine.common.sysinfo import on_ac_power, proc_mem, run_manifest

TURNS = ["Hi! What can you help me with?", "I want to learn to bake bread. Where do I start?", "What does kneading do?", "Can I skip it?", "Give me the simplest recipe as a list.",
         "How much would that cost, roughly?", "Now something else: write a Python function that returns the n-th Fibonacci number.", "Make it iterative.", "What is its running time?",
         "Write three short tests for it.", "Explain recursion to a ten-year-old.", "Shorter, please.", "Name three rivers in Europe and the seas they end in.", "Which of them is the longest?",
         "Translate 'the bread is ready' into French and Spanish.", "What was the first thing I asked you about in this conversation?", "Write a haiku about winter.",
         "What is 17 * 23? Show the steps.", "Summarise our conversation in three sentences.", "Thanks, bye!"]


def memory() -> float:
    mx.synchronize()
    mx.clear_cache()
    return proc_mem().phys_footprint / 1e9


def by_session(session, max_new: int):
    from chat.session import Done

    rows, after_first = [], None
    for text in TURNS:
        for e in session.send(text, max_new=max_new):
            pass
        assert isinstance(e, Done)
        rows.append({"reason": e.reason, **e.stats})
        after_first = after_first or memory()
    ids = session.ids + session._carry
    full = memory()
    session.reset()
    for _ in session.send(TURNS[0], max_new=max_new):
        pass
    return rows, ids, {"after_first_gb": after_first, "after_last_gb": full, "after_new_and_first_gb": memory()}


def by_engine(engine, rows, ids, sampling, max_new: int) -> list[dict]:
    """The same conversation without the chat: the same tokens fed per message, nothing done with the answer."""
    from engine.runtime.engine import run_to_end

    kv, out, at = engine.new_kv(), [], 0
    for r in rows:
        engine.before_turn(sampling is not None)
        t0 = time.perf_counter()
        g = run_to_end(engine.steps(ids[at : at + r["prompt_tokens"]], kv, max_new, sampling))
        dt, at = time.perf_counter() - t0, at + r["prompt_tokens"]
        n = len(g.tokens) - (g.tokens[-1] in engine.stop_ids)
        if g.tokens[:n] != ids[at : at + n] or len(g.tokens) != r["tokens"]:
            raise AssertionError("the chat and the engine said different things")
        at += len(g.tokens) - 1                             # the last token is fed with the next message, if at all
        out.append({"tokens": len(g.tokens), "first_token_s": g.ttft_s, "tokens_per_s": (len(g.tokens) - 1) / (dt - g.ttft_s) if len(g.tokens) > 1 else None})
    return out


def ms(rows) -> float:
    """Mean ms per token over all answers together."""
    n = [(r["tokens"] - 1, (r["tokens"] - 1) / r["tokens_per_s"]) for r in rows if r["tokens_per_s"]]
    return 1e3 * sum(t for _, t in n) / sum(k for k, _ in n)


def main() -> None:
    from transformers import AutoTokenizer

    from chat.cli import only_one
    from chat.session import ChatSession
    from engine.runtime.profiles import FOOTPRINT, FastEngine
    from engine.runtime.sampling import Sampling

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--memory", choices=("large", "small"), required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=200)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = only_one()                                       # held until the process ends
    if lock is None:
        raise SystemExit("a chat is running")
    guard = dict(max_footprint=int(FOOTPRINT[a.memory] + 3e9), max_swap_growth=2**30)
    with MemWatch(**guard):
        x = FastEngine(memory=a.memory)
    path = Path(x.eng.spec.path)
    tok, gc = AutoTokenizer.from_pretrained(str(path)), json.loads((path / "generation_config.json").read_text())
    result = {**run_manifest(), "args": vars(a), "ac_power": on_ac_power(), "runs": []}
    for name in ("greedy", "drawn"):
        s = Sampling(0.0 if name == "greedy" else gc["temperature"], gc["top_p"], gc["top_k"], (0,))
        rows = ids = None
        for rnd in range(a.rounds + 1):                     # round 0 fills the cache and gives the tokens
            for who in ("chat",) if rnd == 0 else ("chat", "engine") if rnd % 2 == 0 else ("engine", "chat"):
                with MemWatch(**guard) as w:
                    if who == "chat":
                        session = ChatSession(x, tok, sampling=s)
                        drawn = None if s.temperature == 0 else session.sampling
                        got, all_ids, mem = by_session(session, a.max_new)
                        if ids is not None and all_ids != ids:
                            raise AssertionError("another conversation than in the first round")
                        rows, ids = got, all_ids
                    else:
                        got, mem = by_engine(x, rows, ids, drawn, a.max_new), {}
                m = w.summary()
                r = {"sampling": name, "round": rnd, "who": who, "setup": x.arm, "size": x.size, "ms_per_token": ms(got), "first_token_s": float(np.median([g["first_token_s"] for g in got])),
                     "tokens": sum(g["tokens"] for g in got), "context": len(ids), "peak_gb": m.peak_footprint / 1e9, "swap_mb": m.swap_delta / 1e6, "memory": mem, "answers": got}
                result["runs"].append(r)
                print({k: v if not isinstance(v, float) else round(v, 2) for k, v in r.items() if k != "answers"}, flush=True)
                (out / f"{a.memory}.json").write_text(json.dumps(result, indent=1))
                if name == "greedy" and rnd == 0 and who == "chat":
                    (out / f"{a.memory}.txt").write_text(tok.decode(ids))
        for who in ("chat", "engine"):
            print(name, who, f"{np.mean([r['ms_per_token'] for r in result['runs'] if r['sampling'] == name and r['who'] == who and r['round']]):.1f} ms per token")
    x.close()


if __name__ == "__main__":
    main()
