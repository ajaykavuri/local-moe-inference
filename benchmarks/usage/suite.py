"""Turns the user's own prompts into tests. The prompts are private: they, the checks and the answers stay in files that git ignores.

    python -m benchmarks.usage.suite            # .misc_prompts.txt + .leetcode_prompts.txt + runs/usage/checks.json -> runs/usage/suite.jsonl

Prompt files: conversations separated by a line `---`; inside one, a line that starts with `>>>` begins the user's next message.

checks.json: a list of {"match": text that occurs in the first message of exactly one conversation, "turns": {"1": {"checks": [...], "expect": "..."}}}.
`checks` are decided by a program (benchmarks/usage/checks.py), `expect` says what a reader should look for."""

from __future__ import annotations

import json
import re

from engine.common.sysinfo import REPO_ROOT

FILES = {"misc": REPO_ROOT / ".misc_prompts.txt", "leetcode": REPO_ROOT / ".leetcode_prompts.txt"}
OUT = REPO_ROOT / "runs/usage"


def parse(text: str, source: str) -> list[dict]:
    out = []
    for block in re.split(r"^---[ \t]*$", text.replace("\r\n", "\n"), flags=re.M):
        turns = [t.strip("\n").rstrip() for t in re.split(r"^>>>[ \t]*", block, flags=re.M)]
        if not any(turns):
            continue
        if not all(turns):
            raise ValueError(f"{source}: empty message in the conversation that starts with {block.strip()[:60]!r}")
        out.append({"id": f"{source}-{len(out):02d}", "source": source, "turns": [{"user": t, "checks": [], "expect": ""} for t in turns]})
    return out


def attach(suite: list[dict], checks: list[dict]) -> list[dict]:
    from benchmarks.usage.checks import KINDS

    for c in checks:
        hits = [s for s in suite if c["match"] in s["turns"][0]["user"]]
        if len(hits) != 1:
            raise ValueError(f"{c['match']!r} matches {len(hits)} conversations, not 1")
        for n, t in c["turns"].items():
            if not 1 <= int(n) <= len(hits[0]["turns"]):
                raise ValueError(f"{c['match']!r} has no message {n}")
            unknown = {k["kind"] for k in t.get("checks", [])} - set(KINDS)
            if unknown:
                raise ValueError(f"unknown checks {unknown}")
            hits[0]["turns"][int(n) - 1].update(t)
    return suite


def main() -> None:
    suite = [c for src, p in FILES.items() for c in parse(p.read_text(), src)]
    f = OUT / "checks.json"
    attach(suite, json.loads(f.read_text()) if f.exists() else [])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "suite.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in suite))
    turns = [t for c in suite for t in c["turns"]]
    print(f"{len(suite)} conversations, {len(turns)} messages; {sum(bool(t['checks']) for t in turns)} with automatic checks, "
          f"{sum(bool(t['expect']) for t in turns)} with notes for the reader")


if __name__ == "__main__":
    main()
