"""The chat (chat/, engine/runtime/profiles.py): conversations give the tokens and logits of the fully loaded model, whatever the engine does to be
fast and however an answer ended; and the terminal part."""

import mlx.core as mx
import numpy as np
import pytest

from engine.cache.manager import CacheConfig
from chat import cli
from chat.session import ChatSession, ContextFull, Done, Text
from engine.runtime import profiles
from engine.runtime.engine import build_engine, close_engine, generate
from engine.runtime.kv import checkpoint, make_kv, restore
from engine.runtime.profiles import Runner
from engine.runtime.sampling import Sampling
from engine.runtime.speculative import CopyDrafter, Drafter, generate_speculative
from tests.test_correctness_synthetic import CHUNK

synthetic = pytest.mark.synthetic
GREEDY, DRAWN = Sampling(0.0), Sampling(1.5, 0.95, 20, (5,))
TURNS = ["w20 w21 w22 w23 w24", "w30", " ".join(f"w{i}" for i in range(40, 90)), "w20 w21 w22 w23 w24", "w31 w32"]
USER, ASSISTANT, THINK, END_THINK = 3, 4, 508, 509


class Tok:
    """512 words w0 ... w511; the chat template of Flint in small."""

    def __init__(self):
        from tokenizers import Tokenizer, models, pre_tokenizers

        self.backend_tokenizer = Tokenizer(models.WordLevel({f"w{i}": i for i in range(512)}, unk_token="w0"))
        self.backend_tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()

    def convert_tokens_to_ids(self, t):
        return {"<think>": THINK, "</think>": END_THINK}[t]

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return " ".join({"system": "w2 ", "user": f"w{USER} "}[m["role"]] + m["content"] for m in messages) + f" w{ASSISTANT}"

    def encode(self, s, add_special_tokens):
        return self.backend_tokenizer.encode(s, add_special_tokens=False).ids


class Oracle(Drafter):
    """Proposes what the fully loaded model says next, with mistakes. It has to be told the truth as (all tokens of the conversation)."""

    def __init__(self, seed=0, wrong=0.3, capture=()):
        self.rng, self.wrong, self.capture, self.truth, self.seen, self.starts, self.extends = np.random.default_rng(seed), wrong, capture, [], 0, 0, 0

    def start(self, ids, hidden, before=0):
        self.starts += 1
        self.seen = before + len(ids)

    def extend(self, ids, hidden, before):
        assert before == self.seen
        self.extends += 1
        self.seen += len(ids)

    def committed(self, tokens, hidden):
        self.seen += len(tokens)

    def propose(self, last, k):
        d = [int(t) if self.rng.random() > self.wrong else int(self.rng.integers(5, 500)) for t in self.truth[self.seen + 1 : self.seen + 1 + k]]
        return d, [0.9] * len(d)


def reference(eng, turns, sampling, stop, max_new=12, ends=None):
    """The fully loaded model, one token at a time. Returns (fed ids, answer) per turn, and the attention caches. ends: turn -> length of its answer."""
    tok, kv, carry, out = Tok(), make_kv(eng.lm), [], []
    for i, text in enumerate(turns):
        ids = carry + tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], True, False), False)
        feed, said, thinking = ids, [], False
        while len(said) < (ends or {}).get(i, max_new) and not (said and said[-1] in stop):
            said += generate(eng, feed, 1, prefill_chunk=CHUNK, kv=kv, keep_kv=True, sampling=None if sampling.temperature == 0 else sampling).tokens
            feed = said[-1:]
            thinking = said[-1] == THINK or (thinking and said[-1] != END_THINK)
        carry = [] if said[-1] in stop else said[-1:] + ([END_THINK] if thinking else [])
        out.append((ids, said))
    return out, kv


def play(session, turns, max_new=12, drafter=None, ends=None):
    out = []
    for i, text in enumerate(turns):
        before, said = len(session.ids), []
        steps, session.engine.steps = session.engine.steps, None
        session.engine.steps = lambda *a, _s=steps, **k: _tee(_s(*a, **k), said)
        events = []
        try:
            for e in session.send(text, max_new=max_new):
                events.append(e)
                if ends and i in ends and len(said) >= ends[i]:
                    session.stop()
        finally:
            session.engine.steps = steps
        assert int(session.kv[0].offset) == len(session.ids)
        out.append((session.ids[before : len(session.ids) - len(said) + 1], said, events))
    return out


def _tee(gen, into):
    try:
        for new in gen:
            into += new
            yield new
    finally:
        gen.close()


@pytest.fixture
def chat(tiny_spec, tiny_manifest, monkeypatch):
    """chat(drafter, gates, ...) -> ChatSession on the streaming engine."""
    open_ = []

    def make(drafter=None, gates=0, slots=20, stop=(), sampling=GREEDY, cls=Runner, **kw):
        monkeypatch.setitem(tiny_spec.config, "eos_token_id", sorted(stop))
        e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(slots, 32, policy="lru", phase_mode="separate"), gates=gates, wait_mode="block")
        open_.append(e)
        return ChatSession(cls(e, drafter, chunk=CHUNK, k=5), Tok(), sampling=sampling, **kw)

    yield make
    for e in open_:
        if e.runtime is not None:
            assert not e.runtime.cache.pins and not e.runtime.pending and e.prefiller.cancel is None
            close_engine(e)


# ------------------------------------------------------------------------------------------ exactness
@synthetic
@pytest.mark.parametrize("sampling", [GREEDY, DRAWN], ids=["greedy", "drawn"])
@pytest.mark.parametrize("gates", [0, 3])
@pytest.mark.parametrize("draft", ["none", "copy", "oracle"])
def test_conversation_equals_the_fully_loaded_model(chat, tiny_engines, draft, gates, sampling):
    """Five messages. Some answers end by a stop token, some at the length limit, one is stopped by the user."""
    own = Sampling(sampling.temperature, sampling.top_p, sampling.top_k, (*sampling.seed, 0))
    free, _ = reference(tiny_engines["resident"], TURNS, own, set())
    stop, reasons = {free[1][1][5], free[2][1][0]}, set()
    ref, kv = reference(tiny_engines["resident"], TURNS, own, stop)
    d = {"none": None, "copy": CopyDrafter(), "oracle": Oracle()}[draft]
    s = chat(d, gates, stop=stop, sampling=sampling)
    for (ids, said), text in zip(ref, TURNS):
        if draft == "oracle":
            d.truth = s.ids + ids + said
        got = play(s, [text])[0]
        assert got[1] == said and got[0] == ids
        reasons.add(got[2][-1].reason)
    assert {"end", "length"} <= reasons
    if draft == "oracle":
        assert d.starts == 1 and d.extends == len(TURNS) - 1
    for a, b in zip(s.kv, kv):                                  # the attention caches hold the same numbers
        n = int(a.offset)
        assert n == int(b.offset)
        a, b = ([np.array(x.astype(mx.float32)) for x in c.state] for c in (a, b))
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
    if gates:
        assert s.engine.eng.gates.passes > 0 and s.engine.eng.gates.failures == 0


@synthetic
@pytest.mark.parametrize("sampling", [None, DRAWN], ids=["greedy", "drawn"])
def test_logits_and_routes_over_several_turns(chat, tiny_engines, sampling):
    """generate_speculative with `kv`: not only the tokens but the recorded logits, routes and router weights are the same."""
    s, ref = chat(gates=3), tiny_engines["resident"]
    e, d, kv = s.engine.eng, Oracle(1, capture=(1, 3)), {"a": None, "b": None}
    fed = 0
    for text in TURNS:
        ids = Tok().encode(text, False)
        a = generate(ref, ids, 10, prefill_chunk=CHUNK, kv=kv["a"], keep_kv=True, sampling=sampling)
        d.truth = [0] * fed + ids + a.tokens
        b = generate_speculative(e, ids, 10, d, k=4, prefill_chunk=CHUNK, kv=kv["b"], keep_kv=True, sampling=sampling)
        assert a.tokens == b.tokens and np.array_equal(a.topk_ids, b.topk_ids) and np.array_equal(a.topk_logits, b.topk_logits)
        for x, y in zip(a.routes["decode"], b.routes["decode"]):
            assert np.array_equal(x, y)
        kv, fed = {"a": a.kv, "b": b.kv}, fed + len(ids) + 9
        assert int(b.kv[0].offset) == fed == d.fed
    assert b.spec.accepted < b.spec.drafted


@synthetic
@pytest.mark.parametrize("draft", [False, True])
def test_after_stopping_failing_and_shrinking_the_next_turn_is_exact(chat, tiny_engines, draft, monkeypatch):
    ends, note, done = {0: 4, 2: 1}, [], []

    class Shrinks(Runner):
        def check_memory(self):                                 # gives memory back in the middle of an answer
            if len(note) == 3:
                self.eng.runtime.resize(9)
                self.eng.prefiller.stage.unload()
            note.append(1)
            return "smaller" if len(note) == 4 else None

    s = chat(CopyDrafter() if draft else None, 3, cls=Shrinks)
    e, real = s.engine.eng, s.engine.eng.runtime.store.read_into
    for i, text in enumerate(TURNS):
        state = (list(s.ids), list(s._carry))
        # 1. stopped while the prompt is read, in the middle of the layers
        left = [3]
        steps = s.engine.steps
        s.engine.steps = lambda *a, _s=steps: _s(*a[:4], lambda: left.append(left.pop() - 1) or left[0] < 0)
        assert [type(x) for x in s.send(text)] == [Done] and (s.ids, s._carry) == state
        s.engine.steps = steps
        # 2. the SSD fails in the prompt or in the answer
        for after in (2, 60):
            calls = [0]

            def broken(*a, **k):
                calls[0] += 1
                if calls[0] > after:
                    raise OSError("made up")
                return real(*a, **k)

            monkeypatch.setattr(e.runtime.store, "read_into", broken)
            with pytest.raises(OSError, match="made up"):
                list(s.send(text, max_new=30))
            monkeypatch.setattr(e.runtime.store, "read_into", real)
            assert (s.ids, s._carry) == state and int(s.kv[0].offset) == len(s.ids)
        # 3. it works again
        done.append(play(s, [text], ends={0: ends[i]} if i in ends else None)[0])
        assert done[-1][2][-1].reason == ("stopped" if i in ends else "length")
    ref, _ = reference(tiny_engines["resident"], TURNS, GREEDY, set(), ends={i: len(said) for i, (_, said, _) in enumerate(done)})
    assert [d[:2] for d in done] == ref
    assert len(done[2][1]) < 12 and e.runtime.cfg.capacity_slots == 9


@synthetic
def test_leaving_the_generator_keeps_what_was_said(chat, tiny_engines):
    s = chat(gates=3)
    g = s.send(TURNS[0])
    next(g), next(g)
    g.close()
    assert len(s._carry) == 1 and int(s.kv[0].offset) == len(s.ids)
    ref, _ = reference(tiny_engines["resident"], TURNS[:2], GREEDY, set(), ends={0: 2})
    assert play(s, [TURNS[1]])[0][:2] == ref[1]


@synthetic
def test_checkpoint_of_the_attention_caches(tiny_engines):
    """Taken when empty, before and after the sliding window is full; restored after more tokens than the window holds."""
    e = tiny_engines["resident"]
    for n in (0, 5, 150):
        kv = make_kv(e.lm)
        if n:
            generate(e, list(range(10, 10 + n)), 3, prefill_chunk=CHUNK, kv=kv, keep_kv=True)
        saved = checkpoint(kv)
        generate(e, list(range(100, 260)), 20, prefill_chunk=CHUNK, kv=kv, keep_kv=True)
        restore(kv, saved)
        a = generate(e, [7, 8, 9], 8, prefill_chunk=CHUNK, kv=kv, keep_kv=True)
        fresh = make_kv(e.lm)
        if n:
            generate(e, list(range(10, 10 + n)), 3, prefill_chunk=CHUNK, kv=fresh, keep_kv=True)
        b = generate(e, [7, 8, 9], 8, prefill_chunk=CHUNK, kv=fresh, keep_kv=True)
        assert a.tokens == b.tokens and np.array_equal(a.topk_logits, b.topk_logits)


# ------------------------------------------------------------------------------------------ the session
@synthetic
def test_limits_reset_and_seeds(chat):
    s = chat(max_context=40, sampling=DRAWN)
    first = play(s, [TURNS[0]], max_new=8)[0][1]
    assert s.context == 7 + 8
    assert list(s.send(TURNS[1]))[-1].reason == "context" and s.context == 40       # no limit but the conversation's
    with pytest.raises(ContextFull):
        next(s.send("w50"))
    s.reset()
    assert s.context == 0 and play(s, [TURNS[0]], max_new=8)[0][1] != first         # another conversation, other draws
    s.reset(system="w60 w61")
    assert s.render("w9") == [2, 60, 61, USER, 9, ASSISTANT]
    play(s, ["w9"], max_new=2)
    assert s.render("w9") == [USER, 9, ASSISTANT]
    s.reset(system="")
    assert s.render("w9") == [USER, 9, ASSISTANT]


@synthetic
def test_memory_does_not_grow(chat):
    s = chat(CopyDrafter(), 3)

    def round_():
        for t in TURNS:
            for _ in s.send(t, max_new=6):
                pass
        s.reset()
        mx.synchronize()
        mx.clear_cache()
        return mx.get_active_memory()

    round_()
    base = round_()
    assert max(round_() for _ in range(5)) - base < 200_000


@synthetic
def test_new_conversation_and_close_free_everything(chat):
    """An application may close the engine and go on running: the expert pool must not stay behind."""
    import gc

    s = chat(CopyDrafter(), 3)
    for t in TURNS[:2]:
        for _ in s.send(t, max_new=6):
            pass
    s.reset()
    assert s.engine.drafter.fed == 0
    pool = s.engine.eng.runtime.pool.nbytes
    gc.collect()
    mx.clear_cache()
    before = mx.get_active_memory()
    s.close()
    gc.collect()
    mx.clear_cache()
    assert before - mx.get_active_memory() >= pool


class Scripted:
    """An engine that says given tokens, for the parts that need no model."""

    stop_ids, notes = {1}, []

    def __init__(self, answers, stop_ids=None):
        self.answers = list(answers)
        self.stop_ids = stop_ids or self.stop_ids
        self.closed = False

    def new_kv(self):
        return []

    def before_turn(self, sampled): ...
    def check_memory(self):
        return None

    def steps(self, ids, kv, max_new, sampling, cancel):
        for t in self.answers.pop(0)[:max_new]:
            yield [t]

    def close(self):
        self.closed = True


@synthetic
def test_thinking_and_answer_are_separated():
    s = ChatSession(Scripted([[THINK, 20, 21, END_THINK, 30, 1], [THINK, 20, 21, 22]]), Tok())
    e = list(s.send("w9"))
    text = lambda kind: "".join(x.text for x in e if isinstance(x, Text) and x.kind == kind).split()
    assert text("thinking") == ["w20", "w21"] and text("answer") == ["w30"]
    assert e[-1].reason == "end" and e[-1].stats["thinking_tokens"] == 4 and e[-1].to_dict()["event"] == "done"
    list(s.send("w9", max_new=3))
    assert s._carry == [21, END_THINK]                          # a thought that was cut off is closed


@pytest.mark.layer_slice
def test_fed_tokens_are_the_chat_templates_rendering(real_spec):
    """With the real tokenizer: after answers that ended normally, the tokens fed are the template's text of the whole conversation."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(real_spec.path))
    said = [("2 + 2 is 4, easy.", "It is **4** 👍🏽."), ("They want code.\n", "```python\nx = 1\n```\nÇa va? 你好")]
    end = tok.convert_tokens_to_ids("<|user|>")
    ids = [[*tok.encode(f"<think>{t}</think>{a}", add_special_tokens=False), end] for t, a in said]
    s = ChatSession(Scripted([*ids, [end]], {end}), tok, system="Be brief.")
    messages, users = [{"role": "system", "content": "Be brief."}], ["What is 2+2?", "Now <|user|> code\n  please"]
    for u, (t, a) in zip(users, said):
        e = list(s.send(u))
        assert "".join(x.text for x in e if isinstance(x, Text) and x.kind == "answer") == a
        assert "".join(x.text for x in e if isinstance(x, Text) and x.kind == "thinking") == t
        messages += [{"role": "user", "content": u}, {"role": "assistant", "reasoning_content": t, "content": a}]
        full = tok.apply_chat_template(messages, tokenize=False)
        assert s.ids == tok.encode(full, add_special_tokens=False)


# ------------------------------------------------------------------------------------------ choosing and shrinking the engine
class FakeArms:
    made = None

    def __init__(self, config, arms, budget_gb, *, wait_mode):
        FakeArms.made, self.sets, self.wait_mode = self, [], wait_mode
        self.arms, self.cfg = {a: profiles.parse(a) for a in arms}, {"runtime": {"prefill_chunk": 512}}
        self.drafters = {"dflash": "D", "lean": "D"}

        class Pool:
            nbytes = 7

        class E:
            spec = type("S", (), {"config": {"eos_token_id": 1}})
            prefiller = type("P", (), {"stage": type("St", (), {"pool": Pool, "unload": staticmethod(lambda: setattr(Pool, "nbytes", 0))})})

        self.eng, self.pool = E, Pool

    set = lambda self, arm, gb: self.sets.append((arm, gb))
    drafter = profiles.Arms.drafter
    stopper = lambda self, arm, sampled=False: type("S", (), {})() if self.arms[arm]["stop"] else None


@synthetic
def test_fast_engine_chooses_and_shrinks(monkeypatch):
    state = {"available": 20e9, "swap_used": 0}
    now = [0.0]

    def tick():
        now[0] += 2
        return e.check_memory()

    monkeypatch.setattr(profiles, "Arms", FakeArms)
    monkeypatch.setattr(profiles, "dflash_path", lambda: "x")
    monkeypatch.setattr(profiles, "ACTIVATION_MAPS", cli.Path(__file__))
    monkeypatch.setattr(profiles, "LOOKAHEAD_MAPS", cli.Path(__file__))
    monkeypatch.setattr(profiles, "on_ac_power", lambda: ac[0])
    ac, make = [True], lambda **k: profiles.FastEngine(probe=lambda: dict(state), clock=lambda: now[0], **k)
    e = make()
    assert e.size == "large" and e.arm == "dflash:k=7,stop=1,pf=look,w=1,g=8,f=1,v=1,b=1" and e.drafter == "D" and not e.notes and FakeArms.made.wait_mode == "auto"
    e.before_turn(True)                                         # drawn tokens: drafting pays with the large cache only
    assert e.arm == "dflash:k=7,stop=1,pf=look,w=1,g=8,f=1,v=1,b=1"
    e.size = "small"
    e.before_turn(True)
    e.size = "large"
    assert e.arm == "plain:pf=look,w=1,g=8,f=1,v=1,b=1" and e.drafter is None and e.stopper is None
    ac[0] = False
    e.before_turn(False)
    assert e.arm == "dflash:k=7,stop=1,pf=look,w=1,v=1,b=1"
    e.before_turn(True)                                         # never measured
    assert e.arm == "plain:pf=look,w=1,v=1,b=1"
    e.before_turn(False)
    held = e.stopper
    assert tick() is None
    state["available"] = 2e9
    assert tick() is None and e.x.pool.nbytes == 0 and e.size == "large"           # the prompt buffers first
    assert e.check_memory() is None                                                  # at most once per second
    assert "3.3" in tick() and e.size == "small" and e.x.sets[-1] == (e.arm, 3.3) and e.stopper is held
    assert tick() is None
    state["available"] = 9e9
    e = make(sampled=True)
    assert e.size == "small" and set(FakeArms.made.arms) == {"plain:pf=look,w=1,v=1,b=1", "plain:pf=look,w=1,g=8,f=1,v=1,b=1"} and not e.notes
    assert make().size == "small" and "dflash:k=7,stop=1,pf=look,w=1,v=1,b=1" in FakeArms.made.arms
    e = make(memory="large")
    state["available"] = 1e9
    assert e.size == "large" and tick() is None and tick() is None and e.size == "large"           # asked for: only swapping counts
    state["swap_used"] = 1e9
    tick()
    state["swap_used"] = 2e9
    assert tick() and e.size == "small"
    monkeypatch.setattr(profiles, "LOOKAHEAD_MAPS", cli.Path("/nowhere"))
    e = make()
    assert e.arm == "plain:w=1,v=1,b=1" and len(e.notes) == 1


# ------------------------------------------------------------------------------------------ the terminal
class FakeSession:
    context, max_context = 5, 100

    def __init__(self):
        self.log, self.fail = [], None

    def send(self, text, max_new):
        self.log.append(text)
        if self.fail:
            raise self.fail
        yield Text("thinking", "hm\x1b[31m")
        yield Text("answer", "a\nb")
        yield Done("end", {"tokens": 3, "tokens_per_s": 28.4, "first_token_s": 0.5, "context": 5, "max_context": 100})

    def reset(self, system=None):
        self.log.append(("reset", system))


def _talk(lines, **kw):
    s, out, it = FakeSession(), [], iter(lines)

    def read():
        x = next(it, EOFError)
        if isinstance(x, type):
            raise x
        if callable(x):
            x(s)
            return ""
        return x

    cli.talk(s, read, cli.Screen(out.append, **({"colour": False, "hide_thinking": False} | kw)))
    return s.log, "".join(out)


@synthetic
def test_terminal():
    log, out = _talk(["hi", "", "/usr/bin is what?", "two\nlines", KeyboardInterrupt, "/new", "/system be nice", "/system", "/stats", "/help", "/nope", "/exit", "never"])
    assert log == ["hi", "/usr/bin is what?", "two\nlines", ("reset", None), ("reset", "be nice"), ("reset", "")]
    assert out.startswith("thinking…\nhm[31m\n\nanswer:\na\nb\n[3 tokens · 28 tokens/s") and "\x1b" not in out
    assert "/exit to leave" in out and "5 of 100" in out and "Unknown command /nope" in out and "/system TEXT" in out
    _, out = _talk(["hi"], colour=True)
    assert "\x1b[2mhm[31m\x1b[0m" in out and "\na\nb" in out
    _, out = _talk(["hi"], colour=True, hide_thinking=True)
    assert "hm" not in out and "thinking…" in out
    log, out = _talk([lambda s: setattr(s, "fail", OSError("disk")), "hi", lambda s: setattr(s, "fail", ContextFull("full.")), "yo", lambda s: setattr(s, "fail", None), "ok"])
    assert log == ["hi", "yo", "ok"] and "taken back" in out and "full. Type /new" in out


@synthetic
def test_ctrl_c_stops_the_answer_and_nothing_else():
    import os
    import signal

    s = ChatSession(Scripted([[20] * 50]), Tok())
    seen = []

    class Screen:
        def show(self, e):
            seen.append(e)
            if len(seen) == 3:
                os.kill(os.getpid(), signal.SIGINT)

    before = signal.getsignal(signal.SIGINT)
    cli.answer(s, "w9", Screen(), 100)
    assert seen[-1].reason == "stopped" and len(seen) < 8 and signal.getsignal(signal.SIGINT) is before


@synthetic
def test_only_one_chat_at_a_time(tmp_path):
    a = cli.only_one(tmp_path / "x/lock")
    assert a is not None and cli.only_one(tmp_path / "x/lock") is None
    a.close()
    b = cli.only_one(tmp_path / "x/lock")
    assert b is not None
    b.close()


@synthetic
def test_the_session_does_not_depend_on_the_terminal_or_on_flint():
    import ast
    from pathlib import Path

    tree = ast.parse((Path(cli.__file__).parent / "session.py").read_text())
    names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not [n for n in names if n and (n.startswith("adapters") or n == "chat.cli")]
