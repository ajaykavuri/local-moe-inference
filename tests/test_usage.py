"""The usage tests' own machinery, with invented prompts: reading prompt files, the automatic checks, token sampling, whole conversations."""

import mlx.core as mx
import numpy as np
import pytest

from benchmarks.usage import checks
from benchmarks.usage.suite import attach, parse
from engine.runtime.sampling import Sampling

pytestmark = pytest.mark.synthetic

TEXT = """first question
---
code:
    x = 1

why
>>> second message
>>>
def f():
    return a >>> b
---
"""


def test_parse_splits_conversations_and_messages():
    s = parse(TEXT, "x")
    assert [c["id"] for c in s] == ["x-00", "x-01"]
    assert [t["user"] for t in s[1]["turns"]] == ["code:\n    x = 1\n\nwhy", "second message", "def f():\n    return a >>> b"]
    with pytest.raises(ValueError):
        parse("a\n>>>\n>>> b", "x")


def test_checks_go_to_exactly_one_conversation():
    s = attach(parse(TEXT, "x"), [{"match": "why", "turns": {"2": {"checks": [{"kind": "hint_only"}], "expect": "e"}}}])
    assert s[1]["turns"][1]["checks"] == [{"kind": "hint_only"}] and not s[0]["turns"][0]["checks"]
    for bad in ({"match": "zzz", "turns": {}}, {"match": "why", "turns": {"4": {}}}, {"match": "why", "turns": {"1": {"checks": [{"kind": "nope"}]}}}):
        with pytest.raises(ValueError):
            attach(parse(TEXT, "x"), [bad])


def test_check_kinds():
    assert checks.matches("It is 122.", all_of=["122"], none_of=["maybe"])[0] and not checks.matches("no", any_of=["yes", "sure"])[0]
    short, long = "Hi Sam, " + "a" * 100, "Hi Sam, " + "a" * 300
    assert checks.max_chars(f'Here you go:\n\n"{short}"\n\nGood luck!', 200)[0]
    assert not checks.max_chars(f"Two versions:\n\n> {short}\n\nor\n\n> {long}", 200)[0]
    assert checks.max_chars(f"Try this:\n\n**{short}**", 200)[0] and not checks.max_chars("Sure!", 200)[0]
    code = "```python\nclass Solution:\n    def twice(self, x):\n        return %s\n```"
    assert not checks.hint_only("```\n" + "x\n" * 9 + "```")[0] and checks.hint_only("Think about `x`.\n```\nx\n```")[0]
    assert checks.solves("Sure\n" + code % "2 * x", "twice", [[[2], 4], [[0], 0]]) == (True, "")
    ok, why = checks.solves(code % "x", "twice", [[[2], 4]])
    assert not ok and "expected 4" in why
    assert not checks.solves(code % "open('f', 'w')", "twice", [[[2], 4]])[0] and not checks.solves("no code", "twice", [])[0]


def test_sampling():
    rng = np.random.default_rng(0)
    lg = mx.array(rng.normal(size=500).astype(np.float32) * 3)
    best = int(mx.argmax(lg).item())
    assert Sampling(0.0).pick(lg, 3) == best and Sampling(1.0, 1e-9, 20).pick(lg, 3) == best and Sampling(1.0, 1.0, 1).pick(lg, 3) == best
    s = Sampling(1.0, 0.95, 20, (7,))
    draws = [s.pick(lg, i) for i in range(4000)]
    assert draws[:50] == [s.pick(lg, i) for i in range(50)] != [Sampling(1.0, 0.95, 20, (8,)).pick(lg, i) for i in range(50)]
    x = np.sort(np.array(lg).astype(np.float64))[::-1][:20]
    p = np.exp(x - x[0]) / np.exp(x - x[0]).sum()
    n = int(np.searchsorted(np.cumsum(p), 0.95)) + 1
    assert len(set(draws)) <= n and abs(np.mean(np.array(draws) == best) - p[0] / p[:n].sum()) < 0.03


def test_a_conversation_becomes_records():
    from benchmarks.usage.run import converse
    from chat.session import ChatSession
    from tests.test_chat import END_THINK, THINK, Scripted, Tok

    s = ChatSession(Scripted([[THINK, 20, END_THINK, 30, 31, 1], [40, 41, 42, 43]]), Tok(), sampling=Sampling(0.0), max_context=30)
    r = list(converse(s, ["w9", "w8", "w10 " * 30], max_new=4096))
    assert (r[0]["thinking"], r[0]["answer"], r[0]["finished"], r[0]["thinking_tokens"]) == ("w20", "w30 w31", True, 3)
    assert not r[1]["finished"] and "limit" in r[2]["error"] and len(r) == 3
