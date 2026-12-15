"""Compressed KV caches (S3.4) on flint-tiny: sizes, reconstruction error, sliding window, order independence, scoring."""

import mlx.core as mx
import numpy as np
import pytest
from mlx_vlm.models.cache import KVCache, RotatingKVCache

from cache.manager import CacheConfig
from runtime.mlx.engine import build_engine, close_engine, generate, score
from runtime.mlx.kv import (PRESETS, CompressedKVCache, CompressedRotatingKVCache, KVConfig, _packed_attention, kv_nbytes, kv_scalars,
                             make_codec, make_kv)
from tests.test_correctness_synthetic import CHUNK, PROMPTS, assert_same

pytestmark = pytest.mark.synthetic
LOSSY = ["int8", "int4+swa", "tq4k3v", "tq3+swa"]       # every codec, with and without the sliding-window layers
BITS = {"affine:8:64": 8.5, "affine:4:32": 5.0, "affine:4:64": 4.5, "tq:4": 4.125, "tq:3": 3.125}     # at head_dim 128, metadata included


def _vectors(n=200, dim=128, seed=0):
    x = np.random.default_rng(seed).standard_normal((1, 4, n, dim)).astype(np.float32)
    return mx.array(x * np.linspace(0.1, 30, n)[None, None, :, None]).astype(mx.bfloat16)


@pytest.mark.parametrize("spec", sorted(BITS))
def test_codec_size_and_error(spec):
    c, x = make_codec(spec, 128), _vectors()
    codes, meta = c.encode(x)
    assert (codes.nbytes + meta.nbytes) * 8 / x.size == BITS[spec]
    y = c.decode(codes, meta, mx.bfloat16)
    assert y.dtype == mx.bfloat16 and y.shape == x.shape
    a, b = np.array(x.astype(mx.float32)), np.array(y.astype(mx.float32))
    err = np.linalg.norm(a - b, axis=-1) / np.linalg.norm(a, axis=-1)
    # a b-bit scalar quantizer that is optimal for Gaussian data has a relative error of 0.0975 (4 bits) and 0.186 (3 bits)
    assert err.mean() < {"affine:8:64": 0.01, "affine:4:32": 0.12, "affine:4:64": 0.12, "tq:4": 0.105, "tq:3": 0.20}[spec], err.mean()


@pytest.mark.parametrize("spec", sorted(BITS))
def test_each_token_is_encoded_on_its_own(spec):
    """So the stored context does not depend on how the prompt was cut into chunks, and slices of the store decode correctly."""
    c, x = make_codec(spec, 128), _vectors()
    whole = c.encode(x)
    parts = [c.encode(p) for p in (x[:, :, :1], x[:, :, 1:130], x[:, :, 130:])]
    for w, *ps in zip(whole, *parts):
        assert mx.array_equal(w, mx.concatenate(ps, axis=2)).item()
    cut = c.decode(*(w[:, :, 50:90] for w in whole), mx.bfloat16)
    assert mx.array_equal(cut, c.decode(*whole, mx.bfloat16)[:, :, 50:90]).item()


def test_zero_vector_and_bad_specs():
    for spec in BITS:
        c = make_codec(spec, 128)
        assert not np.array(c.decode(*c.encode(mx.zeros((1, 1, 2, 128), mx.bfloat16)), mx.float32)).any()
    for bad in ("int4", "affine:4", "tq", "affine:4:48"):
        with pytest.raises(ValueError):
            make_codec(bad, 128)


@pytest.mark.parametrize("spec", ["affine:4:32", "tq:4"])
@pytest.mark.parametrize("kind", ["full", "window"])
def test_cache_returns_the_decoded_form_of_what_upstream_would(spec, kind):
    """Same sequence of chunks and single tokens, past the window and the 256-step growth: the compressed cache must hold exactly
    the tokens the upstream cache holds, in the same order."""
    c = make_codec(spec, 128)
    make = (lambda cls: cls()) if kind == "full" else (lambda cls: cls(max_size=33, keep=0))
    base = KVCache if kind == "full" else RotatingKVCache
    up = make(base)
    mine = make(CompressedKVCache if kind == "full" else CompressedRotatingKVCache).set_codecs(c, c, make(base))
    x, at = _vectors(700), 0
    for n in [20, 1, 1, 64, 1, 1, 300] + [1] * 40 + [200, 1]:
        part = x[:, :, at : at + n]
        at += n
        k0, v0 = up.update_and_fetch(part, part * 2)
        k1, v1 = mine.update_and_fetch(part, part * 2)
        if isinstance(k1, tuple):
            assert n == 1 and kind == "full" and spec.startswith("tq")
            k1, v1 = c.decode(*k1, k0.dtype), c.decode(*v1, v0.dtype)
        assert k1.shape == k0.shape and mine.offset == up.offset
        written = min(n, k0.shape[2])
        if written > 1:     # after a chunk the newest tokens are last
            assert mx.array_equal(k1[:, :, -written:], c.decode(*c.encode(part[:, :, -written:]), k1.dtype)).item()
        assert mx.array_equal(k1, c.decode(*c.encode(k0), k1.dtype)).item()
        assert mx.array_equal(v1, c.decode(*c.encode(v0), v1.dtype)).item()


@pytest.mark.parametrize("spec", ["tq:3", "tq:4"])
@pytest.mark.parametrize("sinks", [False, True])
def test_packed_attention_equals_attention_on_decoded_data(spec, sinks):
    """The one-token path computes the same thing as decoding and calling MLX's kernel, up to float32 rounding."""
    rng = np.random.default_rng(1)
    c = make_codec(spec, 128)
    cache = CompressedKVCache().set_codecs(c, c, KVCache())
    k, v = (mx.array(rng.standard_normal((1, 4, 300, 128)), mx.float32) for _ in range(2))
    q = mx.array(rng.standard_normal((1, 32, 1, 128)) * 3, mx.float32)
    s = mx.array(rng.standard_normal(32) * 2, mx.float32) if sinks else None
    pk, pv = c.encode(k), c.encode(v)
    got = _packed_attention(q, pk, pv, cache, 128**-0.5, s)
    want = mx.fast.scaled_dot_product_attention(q, c.decode(*pk, mx.float32), c.decode(*pv, mx.float32), scale=128**-0.5, mask=None, sinks=s)
    assert got.shape == want.shape
    assert mx.abs(got - want).max().item() < 1e-4 * mx.abs(want).max().item() + 1e-5


def test_bf16_uses_the_upstream_objects_and_layer_types_are_separate(tiny_engines):
    lm = tiny_engines["resident"].lm
    assert [type(c) for c in make_kv(lm, "bf16")] == [type(c) for c in lm.make_cache()]
    win = [l.self_attn.window_size is not None for l in lm.model.layers]
    assert [type(c) for c in make_kv(lm, "int4")] == [RotatingKVCache if w else CompressedKVCache for w in win]
    assert [type(c) for c in make_kv(lm, "int4+swa")] == [CompressedRotatingKVCache if w else CompressedKVCache for w in win]
    with pytest.raises(ValueError, match="unknown KV preset"):
        make_kv(lm, "int5")


@pytest.mark.parametrize("name", LOSSY)
def test_layer_and_chunk_order_agree_and_memory_shrinks(tiny_spec, tiny_manifest, name):
    """Compression is lossy, the two prefill orders are still the same computation. Also continues a conversation."""
    cfg = CacheConfig(20, 16, phase_mode="separate")
    es = {o: build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=cfg, prefill_order=o, kv=name) for o in ("chunk", "layer")}
    base = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=cfg)
    p = PROMPTS[0] * 3 + PROMPTS[1] * 2 + list(range(2, 202))
    g = {o: generate(e, p, 12, prefill_chunk=CHUNK, keep_kv=True) for o, e in es.items()}
    assert_same(g["layer"], g["chunk"])
    b = generate(base, p, 12, prefill_chunk=CHUNK, keep_kv=True)
    assert g["layer"].kv_bytes < b.kv_bytes
    lm = base.lm
    assert kv_scalars(lm, g["layer"].kv) == kv_scalars(lm, b.kv) and kv_nbytes(b.kv) * 8 == 16 * kv_scalars(lm, b.kv)
    g2 = {o: generate(e, p[:90], 6, prefill_chunk=CHUNK, kv=g[o].kv) for o, e in es.items()}      # extends the caches in place
    assert_same(g2["layer"], g2["chunk"])
    for e in (*es.values(), base):
        close_engine(e)


def test_int8_stays_close_and_one_sided_configs_work(tiny_spec, tiny_manifest):
    ids = np.random.default_rng(4).integers(2, 512, size=300).tolist()
    nll = {}
    for name, kv in {"bf16": None, "int8": "int8+swa", "k-only": KVConfig(full_k="tq:4"), "v-only": KVConfig(full_v="tq:4")}.items():
        e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(20, 16, phase_mode="separate"), kv=kv)
        nll[name], _ = score(e, ids, prefill_chunk=CHUNK)
        close_engine(e)
    assert 0 < np.abs(nll["int8"] - nll["bf16"]).mean() < 0.05
    assert not np.array_equal(nll["k-only"], nll["v-only"])


@pytest.mark.parametrize("n", [2, 64, 65, 200])
def test_score_matches_resident_and_direct_logits(tiny_spec, tiny_manifest, tiny_engines, n):
    ids = np.random.default_rng(n).integers(2, 512, size=n).tolist()
    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(20, 16, phase_mode="separate"))
    nll, top = score(e, ids, prefill_chunk=CHUNK)
    r_nll, r_top = score(tiny_engines["resident"], ids, prefill_chunk=CHUNK)
    assert len(nll) == len(top) == n - 1 and np.array_equal(nll, r_nll) and np.array_equal(top, r_top)
    lm = tiny_engines["resident"].lm
    logits = lm(mx.array([ids[:CHUNK]]), cache=lm.make_cache()).logits[0].astype(mx.float32)
    lp = np.array(logits - mx.logsumexp(logits, axis=-1, keepdims=True))
    m = min(n, CHUNK) - 1
    np.testing.assert_allclose(nll[:m], -lp[np.arange(m), ids[1 : m + 1]], rtol=1e-4, atol=1e-4)
    assert e.prefiller.stage.state == ["free", "free"] and not e.runtime.cache.pins
    close_engine(e)


# ------------------------------------------------------------------------------- the quality benchmark (benchmarks/kv_quality.py)
def test_verdict_applies_the_committed_limits():
    import yaml

    from benchmarks.kv_quality import verdict
    from common.sysinfo import REPO_ROOT

    lim = yaml.safe_load((REPO_ROOT / "configs/tolerances.yaml").read_text())["kv_compression"]
    base = {"ppl": 10.0, "top1": 1.0, "correct": [True, True, False]}
    ok = {"ppl": 10.05, "top1": 0.98, "correct": [True, True, False]}
    assert verdict(ok, base, lim) == [] and verdict(base, base, lim) == []
    assert verdict({**ok, "correct": [True, True, True]}, base, lim) == []
    assert len(verdict({"ppl": 10.2, "top1": 0.9, "correct": [False, True, True]}, base, lim)) == 3, "a new right answer does not pay for a lost one"
    assert verdict({**ok, "ppl": float("nan")}, base, lim)


def test_quality_passes_run_and_bf16_equals_itself(tiny_spec, tiny_manifest, tiny_engines):
    from benchmarks.kv_quality import greedy, perplexity, retrieval
    from runtime.mlx.kv import resolve
    from tests.test_long_context import WordTokenizer
    from traces.long_prompt import build_case

    tok = WordTokenizer()
    case = build_case(tok, 2000)
    e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(20, 16, phase_mode="separate"))
    ids = np.random.default_rng(2).integers(2, 512, size=200).tolist()
    ref = generate(tiny_engines["resident"], ids[:50], 10, prefill_chunk=CHUNK)
    golden = {"x": {"prompt_ids": np.array(ids[:50]), "tokens": np.array(ref.tokens)}}
    ppl, kv = {}, {}
    for name in ("bf16", "tq3", "bf16"):
        e.kv = resolve(name)
        ppl.setdefault(name, []).append(perplexity(e, ids, CHUNK)[0]["ppl"])
        rows = retrieval(e, tok, case, max_new=4, chunk=CHUNK)
        assert sorted(r["warehouse"] for r in rows) == list(range(8)) and all(r["new_tokens"] <= 4 for r in rows)
        kv[name] = rows[0]["kv_bytes"]
        g = greedy(e, golden, CHUNK)
        assert name != "bf16" or g[0]["first_divergence"] is None
    assert ppl["bf16"][0] == ppl["bf16"][1] != ppl["tq3"][0], "switching the format and back leaves no trace"
    assert kv["tq3"] < kv["bf16"]
    close_engine(e)


@pytest.mark.parametrize("bits,group", [(8, 64), (4, 32), (4, 64)])
def test_affine_codec_is_as_accurate_as_its_scheme(bits, group):
    """Against a float64 NumPy implementation of the same scheme, on data whose groups sit far from zero (like real keys): plain
    mx.quantize on BF16 data made the error 27-39% larger on Flint's keys; choosing the codes for the rounded scale and offset brings it
    back to the scheme's own error, with the same BF16 storage and unpacking."""
    from benchmarks.kv_sensitivity import numpy_affine, rel_err
    from runtime.mlx.kv import AffineCodec

    rng = np.random.default_rng(3)
    x = mx.array(rng.standard_normal((1, 4, 512, 128)) + rng.uniform(-12, 12, (1, 4, 512, 1)), mx.bfloat16)
    xn = np.array(x.astype(mx.float32))
    ref = rel_err(numpy_affine(xn, bits, group), xn).mean()
    err = {m: rel_err(np.array(c.decode(*c.encode(x), mx.float32)), xn).mean()
           for m, c in (("exact", AffineCodec(128, bits, group)), ("plain", AffineCodec(128, bits, group, exact_meta=False)))}
    assert err["exact"] < 1.05 * ref + 2e-4, (err, ref)      # + BF16 rounding of the decoded values
    if bits == 8:
        assert err["plain"] > 1.2 * ref, "the test data must expose the BF16 metadata problem"
    c = AffineCodec(128, bits, group)
    codes, meta = c.encode(x)
    mq, _, _ = mx.quantize(x, group_size=group, bits=bits)
    assert codes.dtype == mq.dtype and codes.shape == mq.shape and meta.dtype == mx.bfloat16
    y = np.array(c.decode(codes, meta, mx.float32))
    s, b = np.split(np.array(meta.astype(mx.float32)), 2, axis=-1)
    assert (y.reshape(*y.shape[:-1], -1, group) >= b[..., None] - 1e-6).all(), "no code below the stored offset was clipped away"
