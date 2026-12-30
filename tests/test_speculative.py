"""Speculative decoding gives the bits of one-token decoding (S4.3)."""

import mlx.core as mx
import numpy as np
import pytest

from engine.cache.manager import CacheConfig
from engine.runtime.engine import build_engine, close_engine, generate
from engine.runtime.speculative import (CopyDrafter, Drafter, RowLinear, SelfDrafter, StallDrafter, Stopper, _moe, exact_rows, generate_speculative, install_row_linears,
                                     uninstall_row_linears)
from tests.test_activation import lens  # noqa: F401  (fixture)
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS, assert_same


class Scripted(Drafter):
    """Proposes the right continuation with some tokens replaced: every accepted length occurs."""

    def __init__(self, seed, p_wrong=0.25, capture=()):
        self.rng, self.p_wrong, self.capture, self.seen = np.random.default_rng(seed), p_wrong, capture, []

    def script(self, tokens):
        self.tokens, self.at = tokens, 1

    def start(self, prompt_ids, hidden):
        self.seen = [hidden]

    def committed(self, tokens, hidden):
        self.at += len(tokens)
        self.seen.append(hidden)

    def propose(self, last, k):
        d = [t if self.rng.random() > self.p_wrong else int(self.rng.integers(2, 512)) for t in self.tokens[self.at : self.at + k]]
        return d, [0.9] * len(d)


@pytest.fixture(scope="module")
def refs(tiny_engines):
    return [generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK) for p in PROMPTS]


def _engine(tiny_spec, tiny_manifest, slots=20, **kw):
    pf = kw.pop("prefetch_slots", 0)
    return build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(slots, 32, policy="tinylfu", phase_mode="separate", prefetch_slots=pf), **kw)


def _same_logits(a, b):
    assert_same(a, b)
    assert np.array_equal(a.topk_ids, b.topk_ids) and np.array_equal(a.topk_logits, b.topk_logits)


@pytest.mark.synthetic
@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("k, head_start", [(1, False), (4, False), (7, False), (1, True), (7, True)])
def test_bit_exact_for_every_accepted_length(tiny_spec, tiny_manifest, refs, lens, k, prefetch, head_start):  # noqa: F811
    kw = dict(predictor=lens, prefetch_m=3, prefetch_slots=24, wait_mode="block") if prefetch else dict(wait_mode="warm")
    e, seen = _engine(tiny_spec, tiny_manifest, **kw), set()
    try:
        for i, (p, ref) in enumerate(zip(PROMPTS, refs)):
            d = Scripted(i)
            d.script(ref.tokens)
            g = generate_speculative(e, p, NEW_TOKENS, d, k=k, prefill_chunk=CHUNK, head_start=head_start)
            _same_logits(g, ref)
            assert np.array_equal(g.routes["decode"][0], ref.routes["decode"][0])
            assert len(g.decode_step_s) == NEW_TOKENS - 1
            seen |= {(a, b) for a, b, *_ in g.spec.log}
            e.runtime.cache.check()
            assert not e.runtime.pending and not e.runtime.cache.pins
        assert {n for t, n in seen if t == k} == set(range(k + 1))
        if prefetch:
            assert e.runtime.cache.prefetch["used"] > 0
        # the engine is unchanged afterwards
        _same_logits(generate(e, PROMPTS[0], NEW_TOKENS, prefill_chunk=CHUNK), refs[0])
        assert not any(isinstance(m, RowLinear) for _, m in e.lm.named_modules())
    finally:
        close_engine(e)


@pytest.mark.synthetic
def test_captured_states_are_those_of_plain_decoding(tiny_spec, tiny_manifest, refs):
    """What a drafter is given: the outputs of its layers for every prompt token and every committed token, in order, whatever was rejected."""
    e, cap = _engine(tiny_spec, tiny_manifest), (1, 4)
    try:
        for i in (0, 3, 7, 11):
            p, out = PROMPTS[i], []
            for wrong in (1.0, 0.3):                       # everything rejected = one token at a time
                d = Scripted(i, wrong, cap)
                d.script(refs[i].tokens)
                generate_speculative(e, p, NEW_TOKENS, d, k=5, prefill_chunk=CHUNK)
                out.append(mx.concatenate(d.seen, axis=1))
            n = min(o.shape[1] for o in out)
            assert out[0].shape[1] == len(p) + NEW_TOKENS - 1 and out[0].shape[2] == 2 * 256
            assert mx.array_equal(out[0][:, :n], out[1][:, :n]).item()
    finally:
        close_engine(e)


@pytest.mark.synthetic
def test_self_and_copy_drafters(tiny_spec, tiny_manifest, refs):
    e = _engine(tiny_spec, tiny_manifest, slots=30)
    try:
        for make in (lambda: SelfDrafter(e), lambda: CopyDrafter(nmin=1, conf=(0, .5, .5, .5, .5)), Drafter):
            for p, ref in zip(PROMPTS[:12], refs):
                d = make()
                g = generate_speculative(e, p, NEW_TOKENS, d, k=3, prefill_chunk=CHUNK)
                _same_logits(g, ref)
                e.runtime.cache.check()
        d = SelfDrafter(e)
        generate_speculative(e, PROMPTS[0], 6, d, k=3, prefill_chunk=CHUNK)
        assert d.routes.shape[1:] == (len(tiny_spec.moe_layers), tiny_spec.top_k)
        assert "mlp" not in e.lm.model.layers[2].__dict__
    finally:
        close_engine(e)


@pytest.mark.synthetic
def test_failed_reads_and_flat_memory(tiny_spec, tiny_manifest, refs, lens):  # noqa: F811
    """A failing prefetch falls back to a demand read, a failing demand read leaves a clean engine, and repeated runs do not grow."""
    e = _engine(tiny_spec, tiny_manifest, predictor=lens, prefetch_m=3, prefetch_slots=24, wait_mode="block")
    io, real, n = e.runtime.io, e.runtime.io._run, {"demand": 0, "prefetch": 0}

    def flaky(layer, expert, slot, kind, t):            # counted per kind: how many reads are prefetches depends on timing
        n[kind] += 1
        if n[kind] % (29 if kind == "demand" else 37) == 0:
            raise OSError("injected")
        return real(layer, expert, slot, kind, t)

    try:
        io._run = flaky
        errors = 0
        for i in range(12):
            d = Scripted(i)
            d.script(refs[i].tokens)
            try:
                _same_logits(generate_speculative(e, PROMPTS[i], NEW_TOKENS, d, k=5, prefill_chunk=CHUNK), refs[i])
            except OSError:
                errors += 1
            assert not e.runtime.pending and not e.runtime.cache.pins and not RowLinear.on
        assert 0 < errors < 12 and n["prefetch"] > 37, (errors, n)
    finally:
        close_engine(e)
    e = _engine(tiny_spec, tiny_manifest)
    try:
        active = []
        for i in range(20):
            d = Scripted(i % 4)
            d.script(refs[i % 4].tokens)
            generate_speculative(e, PROMPTS[i % 4], NEW_TOKENS, d, k=5, prefill_chunk=CHUNK)
            del d
            active.append(mx.get_active_memory())
        assert max(active[8:]) - min(active[8:]) < 2**20, active
    finally:
        close_engine(e)


@pytest.mark.synthetic
def test_drafting_inside_the_stalls(tiny_spec, tiny_manifest, refs):
    """Drafts made from slots that may be overwritten meanwhile never reach the output, some of them are right, and nothing is left behind."""
    from tests.test_correctness_synthetic import FaultyStore

    e = _engine(tiny_spec, tiny_manifest, slots=60, wait_mode="warm")
    e.store = e.runtime.store = e.runtime.io.store = FaultyStore(tiny_manifest, tiny_spec.path, seed=3, nocache=False, p_reread=0, max_delay_s=0.004)
    d = StallDrafter(e, ahead=3, floor=0.0)
    try:
        for _ in range(2):
            for p, ref in zip(PROMPTS, refs):
                g = generate_speculative(e, p, NEW_TOKENS, d, k=3, prefill_chunk=CHUNK)
                _same_logits(g, ref)
                e.runtime.cache.check()
                assert e.runtime.filler is None and d.gen is None and not e.runtime.cache.pins
        assert d.pieces > 0 and d.kept > 0
        _same_logits(generate(e, PROMPTS[0], NEW_TOKENS, prefill_chunk=CHUNK), refs[0])
    finally:
        close_engine(e)


@pytest.mark.synthetic
def test_copy_drafter_copies_the_latest_match():
    d = CopyDrafter(nmax=3, nmin=2)
    d.start([1, 2, 3, 4, 5, 9, 2, 3, 7, 8, 6, 2], None)
    assert d.propose(3, 3)[0] == [7, 8, 6]
    d.committed([3, 1], None)
    assert d.propose(2, 4)[0] == [3, 4, 5, 9]
    assert d.propose(77, 4) == ([], [])


@pytest.mark.synthetic
def test_stopper_weighs_tokens_against_the_cost():
    flat, steep = Stopper([0, 10, 10, 10, 10]), Stopper([0, 10, 20, 30, 40])
    assert flat.pick([0.5, 0.5, 0.5]) == 3 and steep.pick([0.9, 0.9, 0.9]) == 0
    assert Stopper([0, 10, 14, 18, 22]).pick([0.95, 0.9, 0.05]) == 2


# ------------------------------------------------------------------ the claim behind it, on the real weights
@pytest.mark.layer_slice
@pytest.mark.parametrize("layer", [2, 21, 48])
def test_what_batching_changes_on_real_weights(real_spec, layer):
    """One layer at a time: RowLinear, router, experts, norms and the sum give one-row bits for 2-8 rows; the plain kernel does not."""
    from mlx_vlm.utils import load_model

    lm = load_model(real_spec.path, lazy=True).language_model
    b, rng = lm.model.layers[layer], np.random.default_rng(layer)
    x = mx.array(rng.normal(size=(1, 8, 2048)).astype(np.float32)).astype(mx.bfloat16)
    one = lambda f, x: mx.concatenate([f(x[:, j : j + 1]) for j in range(x.shape[1])], axis=1)
    a, m = b.self_attn, b.mlp
    lins = [(a.q_proj, x), (a.k_proj, x), (a.v_proj, x), (a.o_proj, mx.concatenate([x, x], -1)), (m.shared_expert, x), (lm.lm_head, x.astype(mx.float32))]
    want = [one(f, v) for f, v in lins]
    changed = sum(not mx.array_equal(f(v), w).item() for (f, v), w in zip(lins, want))
    mods = install_row_linears(lm)
    try:
        with exact_rows():
            for T in (2, 5, 8):
                for (f, v), w in zip(lins, want):
                    assert mx.array_equal(f(v[:, :T]), w[:, :T]).item()
    finally:
        uninstall_row_linears(mods)
    assert changed > 0, "the plain kernel no longer changes bits: RowLinear may be unnecessary with this MLX version"
    for T in (2, 5, 8):
        got = []
        _moe(m, x[:, :T], lambda l, i, w: got.append((i, w)))
        idx, w = got[0]
        for j in range(T):
            i1, w1 = m.route(x[:, j : j + 1])
            assert mx.array_equal(i1, idx[:, j : j + 1]).item() and mx.array_equal(w1, w[:, j : j + 1]).item()
            y1 = m.switch_mlp(x[:, j : j + 1], i1)
            assert mx.array_equal(y1, m.switch_mlp(x[:, :T], idx)[:, j : j + 1]).item()
        for f in (b.input_layernorm, b.post_attention_layernorm, lm.model.norm):
            assert mx.array_equal(f(x[:, :T]), one(f, x[:, :T])).item()


@pytest.mark.layer_slice
def test_routing_on_recorded_router_inputs(real_spec):
    """The router product rounds differently for 8 rows than for one in ~0.2% of real rows, too rare for random inputs to show it reliably:
    use recorded inputs that contain such rows (math-000 has 11; the one at token 110 gave it away)."""
    from mlx_vlm.utils import load_model

    from engine.common.sysinfo import REPO_ROOT

    f = REPO_ROOT / "runs/traces/flint-b1c3058-router-inputs/math-000.npz"
    if not f.exists():
        pytest.skip("router inputs not recorded (python -m engine.traces.router_inputs)")
    lm, bad = load_model(real_spec.path, lazy=True).language_model, 0
    with np.load(f) as z:
        X = z["decode_x"][:120]                     # BF16 bits, [tokens, layer position, d]
    for p, l in enumerate(real_spec.moe_layers):
        m = lm.model.layers[l].mlp
        for s in range(0, 120, 8):
            x = mx.array(X[s : s + 8, p]).view(mx.bfloat16)[None]
            got = []
            _moe(m, x, lambda _, i, w: got.append((i, w)))
            one = [m.route(x[:, j : j + 1]) for j in range(8)]
            assert mx.array_equal(got[0][0], mx.concatenate([i for i, _ in one], axis=1)).item()
            assert mx.array_equal(got[0][1], mx.concatenate([w for _, w in one], axis=1)).item()
            bad += int(mx.any(m.gate(x) != mx.concatenate([m.gate(x[:, j : j + 1]) for j in range(8)], axis=1)).item())
    assert bad > 0, "the router product no longer depends on the number of rows: `_moe` may be unnecessary with this MLX version"
