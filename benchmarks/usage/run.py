"""Flint goes through the user's own prompts, whole conversations included. HEAVY: full checkpoint.

    python -m benchmarks.usage.run --out runs/usage/first          # writes results.jsonl after every answer and answers.md; restart to continue

Runs through the chat's own session and engine (chat/session.py). Tokens are drawn with the checkpoint's recommended settings unless --greedy.
The engine setup does not change the answers: every setup gives the same tokens."""

from __future__ import annotations

import argparse
import fcntl
import json
import time
import zlib
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx

from engine.common.memwatch import MemWatch
from engine.common.sysinfo import on_ac_power, run_manifest


def converse(session, turns: list[str], *, max_new: int | None = None):
    """One conversation. Yields a record per answer."""
    from chat.session import ContextFull, Done, Text

    for text in turns:
        said = {"thinking": "", "answer": ""}
        try:
            for e in session.send(text, max_new=max_new):
                if isinstance(e, Text):
                    said[e.kind] += e.text
        except ContextFull as e:
            yield {"error": str(e)}
            return
        assert isinstance(e, Done)
        s = e.stats
        yield {"prompt_tokens": s["prompt_tokens"], "tokens": s["tokens"], "thinking_tokens": s["thinking_tokens"], "finished": e.reason == "end", "ttft_s": s["first_token_s"],
               "ms_per_token": 1e3 / s["tokens_per_s"] if s["tokens_per_s"] else None, "seconds": s["seconds"], "context": s["context"],
               "thinking": said["thinking"].strip(), "answer": said["answer"].strip()}


@contextmanager
def turn_of(path: str | None):
    """Holds the lock file (same kind as lockf's) for one conversation, so that other GPU work can run in between."""
    if path is None:
        yield
        return
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    time.sleep(1.0)                 # whoever waits gets it first


def write_answers(rows: list[dict], suite: list[dict], path: Path) -> None:
    by, lines = {(r["id"], r["turn"]): r for r in rows}, ["# Answers to the usage tests", ""]
    for c in suite:
        for n, t in enumerate(c["turns"], 1):
            r = by.get((c["id"], n))
            if r is None:
                continue
            lines += [f"## {c['id']}, message {n}", "", "**Prompt**", "", t["user"], "", "**Answer**", "", r.get("answer") or f"*({r.get('error') or 'no answer'})*", ""]
            if "tokens" in r:
                lines += [f"*{r['tokens']} tokens, {r['thinking_tokens']} of them thinking, {r['seconds']:.0f} s{'' if r['finished'] else ', CUT OFF at the limit'}*", ""]
            lines += [f"- {'pass' if k['ok'] else 'FAIL'}: {k['kind']} {k['detail']}" for k in r.get("checks", [])] + ([f"- look for: {t['expect']}"] if t["expect"] else []) + [""]
    path.write_text("\n".join(lines))


def main() -> None:
    from transformers import AutoTokenizer

    from benchmarks.usage import checks
    from benchmarks.usage.suite import OUT
    from chat.cli import only_one
    from chat.session import ChatSession
    from engine.runtime.profiles import FOOTPRINT, FastEngine
    from engine.runtime.sampling import Sampling

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--suite", default=str(OUT / "suite.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--memory", choices=("large", "small"), default="large")
    ap.add_argument("--max-new", type=int, help="per answer, thinking included (default: no limit)")
    ap.add_argument("--max-context", type=int, default=32_768)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lock", help="lock file to hold during the loading and each conversation, and to release in between")
    a = ap.parse_args()
    suite, out = [json.loads(l) for l in open(a.suite)], Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    only = only_one()                                       # held until the process ends
    if only is None:
        raise SystemExit("a chat is running")
    f = out / "results.jsonl"
    rows = [json.loads(l) for l in open(f)] if f.exists() else []
    rows = [r for r in rows if "id" in r]
    done = {c["id"] for c in suite if sum(r["id"] == c["id"] for r in rows) == len(c["turns"]) or any(r["id"] == c["id"] and r.get("error") for r in rows)}
    rows = [r for r in rows if r["id"] in done]              # a half-finished conversation starts again
    guard = dict(max_footprint=int(FOOTPRINT[a.memory] + 3e9), max_swap_growth=2**30)
    with turn_of(a.lock), MemWatch(**guard):
        x = FastEngine(a.config, memory=a.memory, sampled=not a.greedy)
    path = Path(x.eng.spec.path)
    tok, g = AutoTokenizer.from_pretrained(str(path)), json.loads((path / "generation_config.json").read_text())
    with open(f, "w") as w:
        w.write(json.dumps({"type": "header", **run_manifest(), "args": vars(a), "model": x.x.cfg["model"], "ac_power": on_ac_power()}) + "\n")
        w.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        w.flush()
        for c in suite:
            if c["id"] in done:
                continue
            s = Sampling(0.0 if a.greedy else g["temperature"], g["top_p"], g["top_k"], (a.seed, zlib.crc32(c["id"].encode())))
            with turn_of(a.lock), MemWatch(**guard) as m:
                chat = ChatSession(x, tok, sampling=s, max_context=a.max_context)
                for n, r in enumerate(converse(chat, [t["user"] for t in c["turns"]], max_new=a.max_new), 1):
                    r = {"id": c["id"], "turn": n, **r, "checks": checks.run(c["turns"][n - 1]["checks"], r.get("answer", ""))}
                    rows.append(r)
                    w.write(json.dumps(r, ensure_ascii=False) + "\n")
                    w.flush()
                    write_answers(rows, suite, out / "answers.md")
                    print(c["id"], n, r.get("error") or f"{r['tokens']} tokens ({r['thinking_tokens']} thinking) {r['seconds']:.0f} s, {r['ms_per_token'] or 0:.1f} ms/token, "
                          f"{'finished' if r['finished'] else 'CUT OFF'}, checks {[k['ok'] for k in r['checks']]}", flush=True)
            chat = None
            mx.clear_cache()
            q = m.summary()
            print(f"  memory: peak {q.peak_footprint / 1e9:.1f} GB, swap {q.swap_delta / 1e6:+.0f} MB", flush=True)
    ok = [k["ok"] for r in rows for k in r["checks"]]
    print(f"{len(rows)} answers, {sum(r.get('finished', False) for r in rows)} finished, automatic checks {sum(ok)} of {len(ok)} passed, engine: {x.describe()}")
    x.close()


if __name__ == "__main__":
    main()
