"""The long-context case (S3.9) on flint-tiny: the prompt builder, continuing a conversation from its KV cache, and the
benchmark's reference comparison."""

import numpy as np
import pytest

from benchmarks.long_context import agreement, digest, run_session
from engine.cache.manager import CacheConfig
from engine.runtime.engine import build_engine, close_engine, generate
from engine.runtime.layerstream import LayerStreamer, stream_generate
from tests.test_correctness_synthetic import CHUNK, assert_same
from engine.traces.long_prompt import answer_found, build_case, turn2_ids

pytestmark = pytest.mark.synthetic


class WordTokenizer:
    """One token per whitespace-separated word, ids below the tiny model's vocabulary (so different words may collide)."""

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return f"<|user|> {messages[0]['content']} <|assistant|>"

    def encode(self, text, add_special_tokens=False):
        import zlib

        return [2 + zlib.crc32(w.encode()) % 500 for w in text.replace("<|", " <|").replace("|>", "|> ").split()]

    def decode(self, ids):
        return " ".join(map(str, ids))


@pytest.fixture(scope="module")
def case():
    return build_case(WordTokenizer(), 2000)


def test_case_is_deterministic_and_facts_sit_where_stated(case):
    again = build_case(WordTokenizer(), 2000)
    assert again == case and build_case(WordTokenizer(), 2000, seed=1)["ids"] != case["ids"]
    assert 1980 <= len(case["ids"]) <= 2000
    assert case["depths"] == pytest.approx([2.5 / 8, 6.5 / 8], abs=0.05)
    assert len({*case["answers"], *case["distractors"]}) == 8


def test_answer_found_needs_the_right_code(case):
    a, other = case["answers"][0], case["distractors"][0]
    assert answer_found(f"<think>{other}? no, {a}</think>{a}", case, 0)
    assert not answer_found(f"<think>{a}</think>{other}", case, 0)
    assert not answer_found(f"<think>x</think>{a} or {other}", case, 0)
    assert answer_found(f"<think>it is {a}", case, 0) and not answer_found("<think>hm", case, 0)


def test_turn2_does_not_repeat_the_end_of_turn_token(case):
    t = WordTokenizer()
    user = t.encode("<|user|>")[0]
    assert turn2_ids(t, case, user)[0] == user and turn2_ids(t, case, user)[1] != user
    assert turn2_ids(t, case, 1)[:2] == [1, user]


@pytest.mark.parametrize("order", ["chunk", "layer"])
@pytest.mark.parametrize("n1", [1, 30, 150], ids=["1-token-turn", "inside-window", "past-window"])
def test_continuing_a_conversation_is_bit_exact(tiny_spec, tiny_manifest, tiny_engines, order, n1):
    rng = np.random.default_rng(n1)
    turns = [rng.integers(2, 512, size=n).tolist() for n in (n1, 90, 1, 70)]
    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(20, 16, phase_mode="separate"), prefill_order=order)
    kv = {"ref": None, "got": None}
    pos = 0
    for t in turns:
        ref = generate(tiny_engines["resident"], t, 10, prefill_chunk=CHUNK, kv=kv["ref"], keep_kv=True)
        got = generate(e, t, 10, prefill_chunk=CHUNK, kv=kv["got"], keep_kv=True)
        assert_same(got, ref)
        assert got.routes["prefill"][0].tolist() == list(range(pos, pos + len(t)))
        assert got.routes["decode"][0].tolist() == list(range(pos + len(t), pos + len(t) + 9))
        pos += len(t) + 9                       # the last generated token is not fed until the next turn
        kv = {"ref": ref.kv, "got": got.kv}
    close_engine(e)


def test_continuing_equals_one_long_prompt_in_tokens(tiny_engines):
    """Sanity check of the conversation semantics: feeding A then B gives the same next token as feeding A+B. (Only the
    argmax: the chunk boundaries differ, so floating-point results may differ slightly.)"""
    rng = np.random.default_rng(9)
    a, b = rng.integers(2, 512, size=64).tolist(), rng.integers(2, 512, size=64).tolist()
    r1 = generate(tiny_engines["resident"], a, 1, prefill_chunk=CHUNK, keep_kv=True)
    r2 = generate(tiny_engines["resident"], b, 1, prefill_chunk=CHUNK, kv=r1.kv)
    assert r2.tokens == generate(tiny_engines["resident"], a + b, 1, prefill_chunk=CHUNK).tokens
    assert generate(tiny_engines["resident"], a, 1, prefill_chunk=CHUNK).kv is None


@pytest.mark.parametrize("order", ["chunk", "layer"])
def test_session_agrees_with_the_layer_streaming_reference(tiny_spec, tiny_manifest, case, order):
    ref = digest(stream_generate(LayerStreamer(tiny_spec), [case["ids"]], 12, prefill_chunk=CHUNK)[0])
    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(20, 16, phase_mode="separate"), prefill_order=order)
    r1, r2 = run_session(e, WordTokenizer(), case, ref, max_new=16, chunk=CHUNK, guard={}, record=True)
    ag = r1["agreement"]
    assert ag["compared"] == min(12, r1["new_tokens"]) and ag["first_divergence"] is None
    assert all(ag[k] for k in ("tokens_equal", "topk_logits_equal", "prefill_routes_equal", "decode_routes_equal"))
    assert r1["new_prompt_tokens"] == len(case["ids"]) and r2["new_prompt_tokens"] < 40, "turn 2 must reuse the KV cache"
    s = r2["memory_split"]
    assert s["kv"] > 0 and s["non_expert_weights"] > 0
    assert sum(s[k] for k in ("kv", "expert_pool", "expert_stage", "non_expert_weights", "runtime")) == s["peak_footprint"]
    # the comparison itself notices differences
    g = generate(e, case["ids"], 12, prefill_chunk=CHUNK)
    g.tokens[5] += 1
    g.routes["prefill"][1][0, 0, 0] += 1
    bad = agreement(ref, g)
    assert bad["first_divergence"] == 5 and not bad["tokens_equal"] and not bad["prefill_routes_equal"] and bad["decode_routes_equal"]
    close_engine(e)
