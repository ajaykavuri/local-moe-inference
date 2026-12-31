"""Input word vectors from the SSD (engine/runtime/word_vectors.py): the same bits as the full table, for every token and shape."""

import gc
import os
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from engine.cache.manager import CacheConfig
from engine.runtime.engine import build_engine, close_engine, generate
from engine.runtime.speculative import CopyDrafter, SelfDrafter, StallDrafter, generate_speculative
from engine.runtime.word_vectors import MANY, install
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same

pytestmark = pytest.mark.synthetic
V = 512


@pytest.fixture(scope="module")
def full(tiny_engines):
    return tiny_engines["resident"].lm.model.embed_tokens


def _vectors(spec, rows=24, **kw):
    return install(SimpleNamespace(model=SimpleNamespace()), spec, rows=rows, **kw)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()


def _check(v, spec):
    """The books agree with each other, and every row in RAM is the checkpoint's."""
    held = np.flatnonzero(v.slot)
    assert len(held) == len(v.token) - 1 == len(set(v.slot[held].tolist()))
    assert np.array_equal(v.token[v.slot[held]], held) and v.token[0] == -1
    for t, h in zip(v.info, v.host):
        with open(spec.path / t.shard, "rb") as f:
            f.seek(t.start)
            raw = np.frombuffer(f.read(t.nbytes), h.dtype).reshape(t.shape)
        assert np.array_equal(h[v.slot[held]], raw[held]) and not h[0].any()


@pytest.mark.parametrize("T", [1, 2, 7, 8, MANY + 1, 64, 300])
def test_same_bits_for_every_token(tiny_spec, full, T):
    v, rng = _vectors(tiny_spec), np.random.default_rng(T)
    for _ in range(3):
        p = rng.permutation(V)
        for s in range(0, V, T):
            x = mx.array(p[s : s + T][None])
            assert _same(v(x), full(x))
    x = mx.array(rng.integers(0, 40, (2, T)))            # repeated tokens, two rows
    assert _same(v(x), full(x))
    assert v.reads > V                                    # the table is far too small: rows were read again
    _check(v, tiny_spec)


def test_full_table_reads_nothing(tiny_spec, full):
    v = _vectors(tiny_spec, rows=10**6)
    x = mx.arange(V)[None]
    assert _same(v(x), full(x)) and _same(v.lazy(x), full(x)) and v.reads == 0
    assert v.saved < 0 < _vectors(tiny_spec).saved


def test_lazy_lookup_and_resident(tiny_spec, full):
    v = _vectors(tiny_spec, pinned=[300])
    for t in (400, 401, 402):
        v(mx.array([[t]]))
    held = np.flatnonzero(v.slot)
    assert {300, 400, 401, 402, *tiny_spec.config["eos_token_id"]} <= set(held.tolist())
    assert [v.resident(t) for t in range(V)] == np.isin(np.arange(V), held).tolist()
    score = mx.zeros((V,))
    for t in held:                                        # the token is still being computed when the look-up is queued
        assert _same(v.lazy(mx.argmax(score + 5 * (mx.arange(V) == int(t)))[None]), full(mx.array([int(t)])))
    absent = np.flatnonzero(v.slot == 0)
    assert not np.array(v.lazy(mx.array(absent)).astype(mx.float32)).any()


def test_pinned_and_latest_stay(tiny_spec):
    v, rng = _vectors(tiny_spec, rows=20, pinned=[511, 3]), np.random.default_rng(0)
    for _ in range(200):
        ask = rng.integers(0, V, int(rng.integers(1, 30)))
        v.rows(ask)
        assert v.resident(511) and v.resident(3)
        if len(set(ask.tolist())) <= 10:
            assert all(v.resident(t) for t in ask)
    _check(v, tiny_spec)


def test_wrong_arguments(tiny_spec):
    v = _vectors(tiny_spec)
    for bad in (-1, V):
        with pytest.raises(IndexError):
            v(mx.array([[bad]]))
    with pytest.raises(ValueError):
        _vectors(tiny_spec, rows=2, pinned=[5, 6])
    os.close(next(iter(v.fds.values())))
    try:
        absent = int(np.flatnonzero(v.slot == 0)[0])
        with pytest.raises(OSError):
            v(mx.array([[absent]]))                       # a failed read is an error, not a wrong vector
        assert not v.resident(absent)
    finally:
        v.fds.clear()


@pytest.mark.parametrize("rows, gates", [(12, 0), (12, 3), (200, 3)])
def test_engine_bit_exact(tiny_spec, tiny_manifest, tiny_engines, rows, gates):
    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(24, 32, policy="tinylfu", phase_mode="separate"), word_vectors=rows, gates=gates)
    try:
        for p in PROMPTS[:6]:
            ref = generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK)
            assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
            for d in (CopyDrafter(), SelfDrafter(e), *([] if gates else [StallDrafter(e)])):
                g = generate_speculative(e, p, NEW_TOKENS, d, k=4, prefill_chunk=CHUNK)
                assert_same(g, ref)
                assert np.array_equal(g.topk_logits, ref.topk_logits)
        assert e.lm.model.embed_tokens.reads > 0
        _check(e.lm.model.embed_tokens, tiny_spec)
    finally:
        close_engine(e)


def test_no_leaks(tiny_spec):
    def fds():
        return len(os.listdir("/dev/fd"))

    gc.collect()
    v, rng = _vectors(tiny_spec), np.random.default_rng(0)
    before, active = fds(), []
    for _ in range(300):
        mx.eval(v(mx.array(rng.integers(0, V, (1, 64)))))
        active.append(mx.get_active_memory())
    assert max(active[10:]) - min(active[10:]) < 2**16 and fds() == before
    for _ in range(5):
        w = _vectors(tiny_spec)
        mx.eval(w(mx.array([[1, 2, 3]])))
        del w
    gc.collect()
    assert fds() == before
    del v
    gc.collect()
    assert fds() < before
