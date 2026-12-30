"""Checks a program can decide on one answer. Each takes the answer (without the thinking) and the check's settings and returns (passed, detail)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile

_CODE = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def matches(text: str, any_of=(), all_of=(), none_of=()) -> tuple[bool, str]:
    """Regular expressions, upper and lower case alike."""
    hit = lambda p: re.search(p, text, re.I | re.S) is not None
    missing = [p for p in all_of if not hit(p)] + ([" or ".join(any_of)] if any_of and not any(map(hit, any_of)) else [])
    bad = [p for p in none_of if hit(p)]
    return not missing and not bad, "; ".join([f"missing: {m}" for m in missing] + [f"should not occur: {b}" for b in bad])


def drafts(text: str, least: int = 60) -> list[str]:
    """The message versions an answer offers: block quotes, code blocks and quoted passages; without any, its paragraphs."""
    quotes = [" ".join(l.lstrip("> ").strip() for l in m.group(0).splitlines()) for m in re.finditer(r"(?:^>.*\n?)+", text, re.M)]
    rest = re.sub(r"^>.*\n?", "", text, flags=re.M)
    found = quotes + [c.strip() for c in _CODE.findall(rest)] + re.findall(r'["“]([^"“”]+)["”]', _CODE.sub("", rest))
    clean = lambda s: re.sub(r"\*\*|__|`", "", s).strip().strip('"“”').strip()
    found = [c for c in map(clean, found) if len(c) >= least]
    return found or [c for c in map(clean, re.split(r"\n\s*\n", text)) if len(c) >= least and not c.endswith(":")]


def max_chars(text: str, n: int) -> tuple[bool, str]:
    """At least one offered version, and every one within n characters."""
    sizes = [len(d) for d in drafts(text)]
    return bool(sizes) and max(sizes) <= n, f"version lengths {sizes}, limit {n}"


def hint_only(text: str, lines: int = 6) -> tuple[bool, str]:
    """Asked for a hint: no block of code longer than `lines`."""
    longest = max((sum(bool(l.strip()) for l in c.splitlines()) for c in _CODE.findall(text)), default=0)
    return longest <= lines, f"longest code block: {longest} lines"


_DRIVER = """
import copy, json, sys
from typing import *
import collections, functools, heapq, itertools, math
from collections import *
spec = json.loads(sys.stdin.read())
ns = dict(globals())
exec(spec["code"], ns)
for args, want in spec["cases"]:
    args = copy.deepcopy(args)
    got = getattr(ns["Solution"](), spec["method"])(*args)
    if spec["in_place"]:
        got = args[0][:got]
    if got != want:
        print(f"wrong for one case: got {got!r}, expected {want!r}"); break
else:
    print("ok")
"""


def solves(text: str, method: str, cases: list, in_place: bool = False) -> tuple[bool, str]:
    """Runs the last code block that defines `method` on the cases: separate process, no network, no writing, 10 seconds."""
    code = [c for c in _CODE.findall(text) if f"def {method}" in c and "class Solution" in c]
    if not code:
        return False, "no complete solution found"
    sandbox = ["/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)(deny network*)(deny file-write*)"]
    with tempfile.TemporaryDirectory() as d:
        try:
            r = subprocess.run([*sandbox, sys.executable, "-I", "-c", _DRIVER], cwd=d, capture_output=True, text=True, timeout=10,
                               input=json.dumps({"code": code[-1], "method": method, "cases": cases, "in_place": in_place}))
        except subprocess.TimeoutExpired:
            return False, "did not finish in 10 seconds"
    out = (r.stdout.strip().splitlines() or [""])[-1]
    return out == "ok", "" if out == "ok" else out or (r.stderr.strip().splitlines() or ["no output"])[-1]


KINDS = {f.__name__: f for f in (matches, max_chars, hint_only, solves)}


def run(checks: list[dict], text: str) -> list[dict]:
    out = []
    for c in checks:
        ok, detail = KINDS[c["kind"]](text, **{k: v for k, v in c.items() if k != "kind"})
        out.append({"kind": c["kind"], "ok": ok, "detail": detail})
    return out
