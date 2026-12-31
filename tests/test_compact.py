"""Compact experts (engine/storage/packer/compact.py, engine/runtime/compact.py): the files give the checkpoint back bit for bit, the GPU computes with them
as MLX does with the originals, and an engine on top of them cannot be told from any other."""

import json
import shutil

import mlx.core as mx
import numpy as np
import pytest

from engine.cache.manager import CacheConfig
from engine.runtime import compact as rc
from engine.runtime.cached import SlotPool, make_pool
from engine.runtime.engine import build_engine, close_engine, generate
from engine.runtime.speculative import generate_speculative
from engine.storage.io.store import ExpertStore, StoreIntegrityError
from engine.storage.packer.compact import BASE, PROJ, TABLE_MAX, CompactStore, build_compact, compact_out, compare, decode, encode
from tests.conftest import REPO
from tests.flint_tiny import TINY_CONFIG, build
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS
from tests.test_gated import FAST, _clean
from tests.test_speculative import Scripted, _same_logits


# ------------------------------------------------------------------ a tiny Flint whose experts are wide enough for MLX's fast kernel, as the real ones are
@pytest.fixture(scope="module")
def wide(tmp_path_factory):
    from engine.adapters.flint.spec import load_spec
    from engine.storage.manifest.build import build_manifest

    cfg = TINY_CONFIG | {"hidden_size": 512, "moe_intermediate_size": 512}
    spec = load_spec(build(tmp_path_factory.mktemp("flint-wide"), seed=1, config=cfg), "synthetic/flint-wide", "seed1")
    man = build_manifest(spec)
    out = tmp_path_factory.mktemp("compact")
    build_compact(man, spec.path, out, progress=None)
    return spec, man, out


@pytest.fixture(scope="module")
def refs(wide):
    e = build_engine(wide[0], "resident")
    return [generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK) for p in PROMPTS[:12]]


def _engine(wide, slots, **kw):
    spec, man, out = wide
    kw.setdefault("wait_mode", "block")
    return build_engine(spec, "cached", man, store=CompactStore(out, ckpt_path=spec.path, nocache=False),
                        cache_cfg=CacheConfig(slots, 32, policy="lru", phase_mode=kw.pop("phase_mode", "separate"), prefetch_slots=0), **kw)


# ------------------------------------------------------------------ the format
@pytest.mark.synthetic
def test_words_give_every_pair_back():
    """Usual pairs, off by one step, zero and huge scales, and arbitrary ones that have to go into the table."""
    rng = np.random.default_rng(0)
    s = (rng.normal(size=(6, 64, 32)) * 1e-2).astype(np.float32)
    s = (s.view(np.uint32) >> 16).astype(np.uint16)
    f = (s.astype(np.uint32) << 16).view(np.float32)
    z = ((f * rng.choice([-3, -4, -5], s.shape).astype(np.float32)).view(np.uint32) >> 16).astype(np.uint16)
    z = (z.astype(np.int32) + rng.integers(-2, 3, s.shape) * (rng.random(s.shape) < 0.3)).astype(np.uint16)
    odd = rng.random(s.shape) < 0.05
    s[odd], z[odd] = rng.integers(0, 2**16, odd.sum()), rng.integers(0, 2**16, odd.sum())
    s[2], z[2] = 0, 0
    table: list = [1, 2, 3]
    words, first = encode(s, z, table)
    assert first[0] == 3 and (np.diff(first.astype(int)) >= 0).all() and 100 < len(table) < s.size
    a, b = decode(words, first, np.array(table, np.uint32))
    assert np.array_equal(a, s) and np.array_equal(b, z)
    parts = rc.expand(mx.array(words), mx.array(np.array(table, np.uint32)), mx.array(first))
    keep = ~np.isnan((s.astype(np.uint32) << 16).view(np.float32)) & ~np.isnan((z.astype(np.uint32) << 16).view(np.float32))        # NaN bits may change on the way
    tiny = lambda u: (u & 0x7F80) == 0                                                                                     # the GPU flushes denormals
    keep &= ~(tiny(s) & ((s & 0x7F) > 0)) & ~(tiny(z) & ((z & 0x7F) > 0))
    for got, want in zip(parts, (s, z)):
        assert np.array_equal(np.array(got.view(mx.uint16))[keep], want[keep])


@pytest.mark.synthetic
def test_too_many_exceptions_are_refused():
    s, z = np.full((1, 128, 128), BASE + 5, np.uint16), np.full((1, 128, 128), 1, np.uint16)
    with pytest.raises(ValueError, match="do not fit"):
        encode(s, z, [])
    s, z = s[:, :64], z[:, :64]
    table: list = []
    words, first = encode(s, z, table)
    assert len(table) == TABLE_MAX and all(np.array_equal(a, b) for a, b in zip(decode(words, first, np.array(table, np.uint32)), (s, z)))


@pytest.mark.synthetic
def test_files_equal_the_checkpoint_and_damage_is_noticed(wide, tmp_path):
    spec, man, out = wide
    with CompactStore(out, ckpt_path=spec.path, verify="full") as s:
        assert compare(s, man, spec.path) == len(spec.moe_layers) * spec.num_experts
        assert s.nbytes % 16384 == 0 and s.nbytes < spec.expert_nbytes(spec.moe_layers[0]) + 16384
    d = tmp_path / "copy"
    shutil.copytree(out, d)
    m = json.loads((d / "manifest.json").read_text())
    f = next(iter(m["layers"].values()))["file"]
    raw = bytearray((d / f).read_bytes())
    raw[len(raw) // 3] ^= 1
    (d / f).write_bytes(raw)
    with pytest.raises(StoreIntegrityError, match="modified|sha256"):
        CompactStore(d, ckpt_path=spec.path)
    with CompactStore(d, ckpt_path=spec.path, verify="size") as s, pytest.raises(StoreIntegrityError, match="differs from the checkpoint"):
        compare(s, man, spec.path)
    (d / "tables.npz").write_bytes((d / "tables.npz").read_bytes() + b"x")
    with pytest.raises(StoreIntegrityError, match="tables"):
        CompactStore(d, ckpt_path=spec.path, verify="size")


# ------------------------------------------------------------------ the multiply
@pytest.mark.synthetic
def test_our_multiply_agrees_with_mlx():
    assert rc.agrees(((512, 32), (512, 32), (2048, 8)))          # the shapes of the real experts
    assert not rc.agrees(((128, 4), (128, 4), (256, 2)))         # shorter rows: MLX has another kernel


def _overwritten(rng, layers: int = 24) -> int:
    """A queue of layers, each behind a gate and each using the slot of the one before, which the host overwrites just before it opens the gate.
    How many layers computed with something else than the new bytes."""
    from engine.runtime.gated import _GATE, _PUBLISH, FLAG, IDS, OPEN, SLOTS, WORDS

    n, shapes = 9, {"gate_proj": (512, 32), "up_proj": (512, 32), "down_proj": (2048, 8)}
    parts, tables = {}, {p: mx.zeros((8,), mx.uint32) for p in PROJ}
    for p, (R, G) in shapes.items():
        parts |= {f"{p}.weight": mx.zeros((n, R, G * 6), mx.uint32), f"{p}.words": mx.full((n, R, G), 16_550 - BASE, mx.uint16), f"{p}.first": mx.zeros((n,), mx.uint32)}
    ctl = mx.zeros((layers * WORDS,), mx.uint32)
    x, share, ids = mx.array(rng.normal(size=(1, 1, 2048)).astype(np.float32)).astype(mx.bfloat16), mx.ones((1, 1, 1)), mx.zeros((1,), mx.uint32)
    mx.eval(parts, tables, ctl, x, share, ids)
    w, c, host = rc.CompactWeights(parts, tables, True), np.asarray(ctl).reshape(layers, WORDS), {p: np.asarray(parts[f"{p}.weight"]) for p in PROJ}
    new = [{p: rng.integers(0, 2**32, host[p].shape[1:], dtype=np.uint32) for p in PROJ} for _ in range(layers)]
    ys, dep = [], ids
    for j in range(layers):
        done = _PUBLISH[False](inputs=[dep, ctl, mx.array([j * WORDS + IDS, 1, 0], mx.uint32)], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.uint32])[0]
        slot = _GATE(inputs=[done, ctl, mx.array([j * WORDS, 1, 1, 4_000_000], mx.uint32)], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.uint32])[0]
        ys.append(w.mixed(x, slot.reshape(1, 1, 1), share))
        dep = ids + (ys[-1][0, 0, :1] != ys[-1][0, 0, :1]).astype(mx.uint32) * 0
    with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=1 << 20, MLX_MAX_OPS_PER_BUFFER=1 << 20):
        mx.async_eval(ys)
    for j in range(layers):
        while c[j, FLAG] != 1:
            pass
        for p in PROJ:
            host[p][0] = new[j][p]
        c[j, SLOTS], c[j, OPEN] = 1 << 16, 1
    mx.eval(ys)
    wrong = 0
    for j in range(layers):
        fresh = rc.CompactWeights({k: mx.array(np.broadcast_to(new[j][k[:-7]], (n, *new[j][k[:-7]].shape))) if k.endswith("weight") else v for k, v in parts.items()}, tables, True)
        wrong += not mx.array_equal(fresh.mixed(x, mx.zeros((1, 1, 1), mx.uint32), share).view(mx.uint16), ys[j].view(mx.uint16)).item()
    return wrong


@pytest.mark.synthetic
def test_no_old_bytes_from_an_overwritten_slot(monkeypatch):
    """Through ordinary pointers the GPU sometimes still finds the expert that was there before."""
    assert sum(_overwritten(np.random.default_rng(i)) for i in range(12)) == 0
    monkeypatch.setattr(rc, "COHERENT", rc.ORDINARY)
    rc._kernels.cache_clear()
    try:
        assert sum(_overwritten(np.random.default_rng(i)) for i in range(12)) > 0, "ordinary pointers are safe with this macOS: the coherent ones may be unnecessary"
    finally:
        monkeypatch.undo()
        rc._kernels.cache_clear()


@pytest.mark.synthetic
@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("slots", [8, 40])
def test_engine_bit_exact(wide, refs, slots, own):
    """Plain decoding, drafting with threaded gates, prompts of one and several chunks. own=False: MLX's kernels on expanded experts."""
    from engine.runtime.gated import GatedDecode

    e = _engine(wide, slots, **FAST)
    assert e.runtime.pool.own and e.prefiller.stage.pool.own
    e.runtime.pool.own = own
    try:
        for p, ref in zip(PROMPTS[:6], refs):
            _same_logits(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
        e.gates = GatedDecode(e.runtime, lead=4, threaded=True)
        for i, (p, ref) in enumerate(zip(PROMPTS[:12], refs)):
            d = Scripted(i)
            d.script(ref.tokens)
            _same_logits(generate_speculative(e, p, NEW_TOKENS, d, k=7, prefill_chunk=CHUNK, lean=True), ref)
            _clean(e)
        e.runtime.resize(slots + 10)
        _same_logits(generate(e, PROMPTS[0], NEW_TOKENS, prefill_chunk=CHUNK), refs[0])
        e.runtime.resize(slots)
        e.prefiller.stage.unload()
        _same_logits(generate(e, PROMPTS[1], NEW_TOKENS, prefill_chunk=CHUNK), refs[1])
    finally:
        close_engine(e)


@pytest.mark.synthetic
def test_chunk_order_and_large_calls_bit_exact(wide, refs):
    e = _engine(wide, 60, phase_mode="shared", prefill_order="chunk")
    try:
        for p, ref in zip(PROMPTS[:12], refs):
            _same_logits(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
        assert e.runtime.stats.compact_calls > 0 and e.runtime.stats.pool_calls > 0
    finally:
        close_engine(e)


@pytest.mark.synthetic
def test_pool_is_chosen_by_the_store(wide, tiny_spec, tiny_manifest):
    with CompactStore(wide[2]) as s:
        assert type(make_pool(s, 4)) is rc.CompactPool
    assert type(make_pool(ExpertStore(tiny_manifest, tiny_spec.path), 4)) is SlotPool


# ------------------------------------------------------------------ the real experts
def _real(real_spec):
    out = compact_out(REPO / "configs/flint.yaml")
    if not (out / "manifest.json").exists():
        pytest.skip("compact files not built (python -m engine.storage.packer.compact)")
    return CompactStore(out, ckpt_path=real_spec.path)


@pytest.mark.layer_slice
def test_real_files_equal_the_checkpoint(real_spec, real_manifest):
    """S6.2: all 12,032 experts, bit for bit."""
    with _real(real_spec) as s:
        assert s.nbytes == 78 * 16384
        assert compare(s, real_manifest, real_spec.path) == 12_032


@pytest.mark.layer_slice
def test_real_layers_compute_the_same(real_spec):
    """S6.2: every expert layer on recorded states, in passes of 1 to 8 tokens with their real routes and with every expert at least once, compact against
    the packed format and MLX's kernels; and the expanded form used for prompts."""
    from mlx_vlm.models.switch_layers import SwitchGLU

    from engine.runtime.cached import CacheRuntime
    from engine.storage.packer.pack import PackedStore, default_out

    traces = REPO / "runs/traces"
    if not (traces / "flint-b1c3058-router-inputs/math-011.npz").exists():
        pytest.skip("router inputs not recorded (python -m engine.traces.router_inputs)")
    X = np.concatenate([np.load(traces / f"flint-b1c3058-router-inputs/{r}.npz")["decode_x"][::4] for r in ("coding-001", "math-011")])
    I = np.concatenate([np.load(traces / f"flint-b1c3058/{r}.npz")["decode_experts"][::4] for r in ("coding-001", "math-011")]).astype(np.uint32)
    inner = SwitchGLU(2048, 512, 1)
    for p in PROJ:
        setattr(inner, p, getattr(inner, p).to_quantized(64, 3))
    inner.num_experts, values = 256, 0
    with _real(real_spec) as cs, PackedStore(default_out(REPO / "configs/flint.yaml"), ckpt_path=real_spec.path) as ps:
        a, b = SlotPool(ps, 256), make_pool(cs, 256)
        assert b.own
        for li, l in enumerate(real_spec.moe_layers):
            for e in range(256):
                ps.read_into(l, e, a.host, e)
                cs.read_into(l, e, b.host, e)
            w = a.weights()
            for p in PROJ:
                m = getattr(inner, p)
                m.weight, m.scales, m.biases = (w[f"{p}.{k}"] for k in ("weight", "scales", "biases"))
            full = b.stack(0, 256)
            assert all(mx.array_equal(full[r].view(mx.uint16), w[r].view(mx.uint16)).item() for r in w if not r.endswith("weight"))
            jobs = [(X[t : t + T, li], I[t : t + T, li]) for T in (1, 2, 3, 5, 8) for t in range(0, len(X) - T, 9)]
            jobs += [(X[np.arange(e, e + 8) % len(X), li], (np.arange(48).reshape(8, 6) + e).astype(np.uint32) % 256) for e in range(0, 256, 48)]
            for x, i in jobs:
                x, i = mx.array(x).view(mx.bfloat16)[None], mx.array(i)[None]
                y, z, share = inner(x, i), CacheRuntime.apply(None, b.weights(), x, i), mx.array(np.random.default_rng(l).dirichlet(np.ones(6), i.shape[:2]).astype(np.float32))
                assert mx.array_equal(y.view(mx.uint16), z.view(mx.uint16)).item(), l
                values += y.size
                y = (y.astype(mx.float32) * share[..., None]).sum(axis=-2).astype(mx.bfloat16)
                assert mx.array_equal(y.view(mx.uint16), b.weights().mixed(x, i, share).view(mx.uint16)).item(), l
    assert values > 40_000_000
