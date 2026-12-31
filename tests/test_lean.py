"""Less work between two passes: the output layer read once for several tokens (kernels.py), the lean draft model (lean.py), gates served by a thread of
their own (gated.py). None of it may change a bit of the output, and none may leave a thread or memory behind."""

import gc
import threading

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from engine.runtime.engine import BestLogits, close_engine, generate
from engine.runtime.kernels import fits, rows_once, same_bits, top_k
from engine.runtime.lean import LeanDrafter
from engine.runtime.sampling import Sampling
from engine.runtime.speculative import DFlashDrafter, generate_speculative
from tests.test_activation import lens  # noqa: F401  (fixture)
from tests.test_correctness_synthetic import CHUNK, NEW_TOKENS, PROMPTS
from tests.test_gated import FAST, _clean, _engine
from tests.test_lookahead import look  # noqa: F401  (fixture)
from tests.test_speculative import Scripted, _same_logits

WINDOW = 24


@pytest.fixture(scope="module")
def refs(tiny_engines):
    return [generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK) for p in PROMPTS]


# ------------------------------------------------------------------ kernels
@pytest.mark.synthetic
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_rows_once_gives_the_bits_of_single_rows(bits, dtype):
    mx.random.seed(bits)
    layer = nn.QuantizedLinear.from_linear(nn.Linear(1024, 2048, bias=False), 64, bits)
    layer.scales, layer.biases = layer.scales.astype(mx.bfloat16), layer.biases.astype(mx.bfloat16)
    x = (mx.random.normal((12, 1024)) * mx.exp(3 * mx.random.normal((12, 1)))).astype(dtype)
    one = mx.concatenate([layer(x[j : j + 1]) for j in range(12)])
    assert fits(layer) and same_bits(layer, dtype)
    for T in (1, 2, 3, 5, 8, 9, 12):
        assert mx.array_equal(rows_once(layer, x[:T]), one[:T]).item(), T


@pytest.mark.synthetic
def test_rows_once_refuses_what_it_does_not_cover():
    assert not same_bits(nn.QuantizedLinear.from_linear(nn.Linear(1024, 64, bias=True), 64, 4))
    assert not same_bits(nn.QuantizedLinear.from_linear(nn.Linear(256, 64, bias=False), 64, 4))         # MLX has another kernel for such short rows
    assert not same_bits(nn.QuantizedLinear.from_linear(nn.Linear(1024, 64, bias=False), 32, 4))


@pytest.mark.synthetic
@pytest.mark.parametrize("n", [40, 512, 513, 5000, 150_144])
def test_top_k(n):
    x = mx.random.normal((3, n), key=mx.random.key(n))
    got = np.sort(np.array(top_k(x, 16)), axis=1)
    assert np.array_equal(got, np.sort(np.argsort(-np.array(x), axis=1)[:, :16], axis=1))


@pytest.mark.synthetic
def test_best_logits_are_those_of_a_sort():
    x, b = mx.random.normal((300, 700)), BestLogits(8)
    for i in range(0, 300, 7):
        b.add(x[i : i + 7])
    ids, vals = b.rows()
    order = np.argsort(-np.array(x), axis=1)[:, :8]
    assert np.array_equal(ids, order) and np.array_equal(vals, np.take_along_axis(np.array(x), order, 1)) and not b.held


# ------------------------------------------------------------------ drawing tokens
@pytest.mark.synthetic
@pytest.mark.parametrize("s", [Sampling(seed=(3,)), Sampling(0.7, 0.8, 5, (4,)), Sampling(1.5, 1.0, 20, (5,)), Sampling(1.0, 0.9, 1, (6,))])
def test_drawing_from_the_best_logits_is_drawing_from_all(s):
    rng, right = np.random.default_rng(0), 0
    x = (rng.normal(size=(300, 4000)) * 3).astype(np.float32)
    x[::3] = np.round(x[::3])                                   # many equal logits, also at the edge of the best 20
    ids = np.array(top_k(mx.array(x), s.width))
    best = np.take_along_axis(x, ids, 1)
    guess = np.array(s.guess(mx.array(ids), mx.array(best), mx.array([s.number(i) for i in range(300)], mx.float32)))
    for i in range(300):
        want, got = s.pick(x[i], i), s.pick_from(ids[i], best[i], i, 4000)
        assert got in (None, want) and (got is not None or i % 3 == 0)
        assert s.pick(mx.array(x[i]), i) == want
        right += guess[i] == want
    assert right > 190                                          # the GPU's guess: ties are broken differently, everything else the same


# ------------------------------------------------------------------ the draft model
class TinyDFlash(DFlashDrafter):
    """A DFlash 2 with random weights, small enough for flint-tiny, whose window is shorter than the prompts."""

    def __init__(self, lm, seed=0):
        from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
        from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

        self.cfg = DFlash2Config.from_dict({
            "architectures": ["DFlash2DraftModel"], "attention_bias": False, "head_dim": 32, "hidden_act": "silu", "hidden_size": 256, "intermediate_size": 512,
            "is_causal": False, "layer_types": ["sliding_attention"] * 2, "max_position_embeddings": 4096, "max_window_layers": 2, "model_type": "qwen3",
            "num_attention_heads": 8, "num_hidden_layers": 2, "num_key_value_heads": 4, "num_target_layers": 6, "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "sliding_window": WINDOW, "tie_word_embeddings": False, "vocab_size": 512,
            "use_sliding_window": True, "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 3, "selector_rank": 32,
                                                          "selector_top_k": 16, "target_layer_ids": [1, 4]}})
        mx.random.seed(seed)
        self.m = DFlash2DraftModel(self.cfg)
        self.m.set_dtype(mx.bfloat16)
        self.m.embed_tokens, self.m.lm_head = lm.model.embed_tokens, lm.lm_head
        mx.eval(self.m.parameters())
        self.nbytes, self.capture, self.kmax = 0, (1, 4), 7


@pytest.mark.synthetic
@pytest.mark.parametrize("length", [5, 20, 60])
def test_lean_drafts_are_the_same_drafts(tiny_engines, length):
    """60 passes with every accepted length, the draft queued with the wrong tokens hidden or made afterwards, while the ring wraps several times: every
    draft is the one that DFlashDrafter makes from scratch from the states inside the window."""
    base = TinyDFlash(tiny_engines["resident"].lm)
    lean, rng, n = LeanDrafter(base, None), np.random.default_rng(length), length
    h = lambda T: mx.array(rng.normal(size=(1, T, 512)).astype(np.float32)).astype(mx.bfloat16)
    seen, last, queued, ties = h(length), 7, 0, 0
    lean.start([0] * length, seen[:, -(WINDOW - 1) :])
    for i in range(60):
        base.start([0] * n, seen[:, -(WINDOW - 1) :])
        queued += lean.queued is not None
        (a, pa), (b, pb) = base.propose(last, 7), lean.propose(last, 7)
        same = next((j for j in range(7) if a[j] != b[j]), 7)   # random weights have near-ties, which may go either way
        ties += same < 7
        assert np.allclose(pa[: same + 1], pb[: same + 1], atol=2e-2), i
        T = int(rng.integers(1, 9))
        acc = int(rng.integers(0, T))
        states, drafts = h(T), a[: T - 1]
        chosen = [int(t) for t in drafts[:acc]] + [int(t) for t in rng.integers(4, 512, T - acc)]
        if acc < T - 1 and chosen[acc] == drafts[acc]:
            chosen[acc] = (chosen[acc] + 1) % 512
        if i % 4:
            lean.queue(mx.array(chosen), drafts, states)
        if i % 7 == 6:
            lean.unqueue()                                      # that pass failed and was repeated
        lean.committed([last, *drafts[:acc]], states[:, : acc + 1])
        seen, last, n = mx.concatenate([seen, states[:, : acc + 1]], axis=1), chosen[acc], n + acc + 1
    assert ties < 8 and queued > 25 and len(lean.at) == WINDOW - 1 + 8 and n > 4 * WINDOW
    lean.close()


@pytest.mark.synthetic
def test_lean_drafter_follows_a_conversation(tiny_engines):
    """A second message, a queued draft that nobody asked for, a message longer than the window, and forgetting."""
    base = TinyDFlash(tiny_engines["resident"].lm)
    a, b = LeanDrafter(base, None), LeanDrafter(base, None)
    x = mx.random.normal((1, 23, 512)).astype(mx.bfloat16)
    a.start([0] * 10, x[:, :10])
    a.propose(5, 7)
    a.queue(mx.array([9, 9]), [9], x[:, 10:12])
    a.committed([5, 9], x[:, 10:12])
    a.stop()
    a.extend([0] * 5, x[:, 12:17], 12)
    b.start([0] * 17, x[:, :17])
    pa, pb = a.propose(8, 7), b.propose(8, 7)
    assert pa[0] == pb[0] and np.allclose(pa[1], pb[1], atol=2e-2)
    a.extend([0] * 40, x, 17)
    assert a.n + a.pending.shape[1] == 57 and a.K is None
    a.forget()
    assert a.K is None and a.pending is None and a.fed == 0


# ------------------------------------------------------------------ all of it in the engine
def _lean(d):
    """A scripted drafter that is also asked to queue: keeps what it was told, to compare it with what was committed."""
    d.told = None

    def queue(chosen, drafts, hidden):
        assert d.told is None
        d.told = chosen, list(drafts), hidden

    def committed(tokens, hidden, before=d.committed):
        if d.told is not None:
            (chosen, drafts, states), d.told = d.told, None
            assert list(tokens[1:]) == drafts[: len(tokens) - 1] and mx.array_equal(states[:, : len(tokens)], hidden).item()
        before(tokens, hidden)

    def unqueue():
        d.told = None

    d.queue, d.committed, d.unqueue = queue, committed, unqueue
    return d


@pytest.mark.synthetic
@pytest.mark.parametrize("slots", [8, 80])
@pytest.mark.parametrize("give_up", [False, True])
@pytest.mark.parametrize("lead, predict", [(1, False), (3, True), (8, True)])
def test_threaded_gates_bit_exact(tiny_spec, tiny_manifest, refs, look, slots, give_up, lead, predict):  # noqa: F811
    from engine.runtime.gated import GatedDecode

    e = _engine(tiny_spec, tiny_manifest, slots, 0, **FAST, **(dict(lookahead=look((0.0, 0.0))) if predict else {}))
    e.gates = GatedDecode(e.runtime, lead=lead, threaded=True)
    drive = e.gates.drive

    def flaky(*a, **kw):
        e.gates.spins = 0 if give_up and e.gates.passes % 2 else 2_000_000
        return drive(*a, **kw)

    e.gates.drive = flaky
    try:
        for i, (p, ref) in enumerate(zip(PROMPTS[:6], refs)):
            d = _lean(Scripted(i, capture=(1, 4)))
            d.script(ref.tokens)
            _same_logits(generate_speculative(e, p, NEW_TOKENS, d, k=7, prefill_chunk=CHUNK, lean=True), ref)
            _clean(e)
            _same_logits(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
            _clean(e)
        assert e.rows_once in (True, False) and e.gates.failures == (e.gates.passes // 2 if give_up else 0)
    finally:
        close_engine(e)


@pytest.mark.synthetic
@pytest.mark.parametrize("sampled", [False, True])
def test_whole_lean_setup(tiny_spec, tiny_manifest, refs, look, sampled):  # noqa: F811
    """The real drafter code on random weights: its drafts are poor, the output is right. Drawn tokens are the same with and without drafting."""
    from engine.runtime.gated import GatedDecode

    e = _engine(tiny_spec, tiny_manifest, 30, 0, **FAST, lookahead=look((0.0, 0.0)))
    e.gates = GatedDecode(e.runtime, lead=8, threaded=True)
    d = LeanDrafter(TinyDFlash(e.lm), None)
    s = Sampling(seed=(11,)) if sampled else None
    try:
        for p, ref in zip(PROMPTS[:8], refs):
            want = generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK, sampling=s) if sampled else ref
            _same_logits(generate_speculative(e, p, NEW_TOKENS, d, k=7, prefill_chunk=CHUNK, lean=True, sampling=s), want)
            _clean(e)
            assert d.queued is None
    finally:
        d.close()
        close_engine(e)


@pytest.mark.synthetic
@pytest.mark.parametrize("rows", [12, 60])
def test_lean_setup_with_word_vectors_on_the_ssd(tiny_spec, tiny_manifest, refs, look, rows):  # noqa: F811
    """Queued drafts look their first word up on the GPU. Drafts are those of the full table, whether the word was in RAM or not, and the output is right."""
    from engine.cache.manager import CacheConfig
    from engine.runtime.engine import build_engine
    from engine.runtime.gated import GatedDecode

    out = []
    for words in (0, rows):
        e = build_engine(tiny_spec, "cached", tiny_manifest, cache_cfg=CacheConfig(30, 32, policy="lru", phase_mode="separate", prefetch_slots=24), word_vectors=words,
                         lookahead=look((0.0, 0.0)), **FAST)
        e.gates = GatedDecode(e.runtime, lead=8, threaded=True)
        d, drafts, redone = LeanDrafter(TinyDFlash(e.lm), None), [], 0
        if words:
            e.lm.model.embed_tokens.pin([3])                    # the mask token
        propose, graph = d.propose, d._graph

        def count(*a, **kw):
            nonlocal redone
            redone += not kw.get("lazy", False)
            return graph(*a, **kw)

        d._graph, d.propose = count, lambda last, k: drafts.append(propose(last, k)) or drafts[-1]
        try:
            for p, ref in zip(PROMPTS[:8], refs):
                _same_logits(generate_speculative(e, p, NEW_TOKENS, d, k=5, prefill_chunk=CHUNK, lean=True), ref)
        finally:
            d.close()
            close_engine(e)
        out.append((drafts, redone))
    (a, first), (b, again) = out
    assert len(a) == len(b) and np.mean([x == y for (x, _), (y, _) in zip(a, b)]) > 0.95        # random weights have near-ties
    assert again > first + 5


@pytest.mark.synthetic
def test_errors_and_interrupts_leave_nothing_behind(tiny_spec, tiny_manifest, refs):
    """A failing read raises in the serving thread, an interrupt in the calling one: both reach the caller at once, and the next answer is right."""
    import time

    from engine.runtime.gated import GatedDecode

    before = threading.active_count()
    e = _engine(tiny_spec, tiny_manifest, 8, 0, **FAST)
    e.gates = GatedDecode(e.runtime, lead=4, threaded=True, spins=40_000_000)
    run, gate = e.runtime.io._run, e.gates._gate
    go = lambda: generate_speculative(e, PROMPTS[0], NEW_TOKENS, d, k=4, prefill_chunk=CHUNK, lean=True)

    def broken(*a):
        if e.gates.passes >= 3:
            raise OSError("injected")
        return run(*a)

    def interrupted(f):
        if e.gates.passes % 5 == 4 and f.layer == tiny_spec.moe_layers[2]:
            raise KeyboardInterrupt
        return gate(f)

    try:
        for what, error in ((broken, OSError), (interrupted, KeyboardInterrupt)):
            e.gates.passes = 0
            d = Scripted(0, capture=(1, 4))
            d.script(refs[0].tokens)
            e.runtime.io._run, e.gates._gate = (what, gate) if error is OSError else (run, what)
            t = time.perf_counter()
            with pytest.raises(error):
                go()
            assert time.perf_counter() - t < 3
            _clean(e)
            e.runtime.io._run, e.gates._gate = run, gate
            d = Scripted(0, capture=(1, 4))
            d.script(refs[0].tokens)
            _same_logits(go(), refs[0])
    finally:
        close_engine(e)
    assert threading.active_count() == before


@pytest.mark.synthetic
def test_memory_stays_flat(tiny_spec, tiny_manifest, look):  # noqa: F811
    from engine.runtime.gated import GatedDecode

    e = _engine(tiny_spec, tiny_manifest, 30, 0, **FAST, lookahead=look((0.0, 0.0)))
    e.gates = GatedDecode(e.runtime, lead=8, threaded=True)
    d, active = LeanDrafter(TinyDFlash(e.lm), None), []
    try:
        for i in range(20):
            generate_speculative(e, PROMPTS[i % 4], NEW_TOKENS, d, k=5, prefill_chunk=CHUNK, lean=True)
            d.forget()
            gc.collect()
            active.append(mx.get_active_memory())
        assert max(active[8:]) - min(active[8:]) < 2**20, active
    finally:
        d.close()
        close_engine(e)


# ------------------------------------------------------------------ on the real weights
@pytest.mark.layer_slice
def test_real_output_layer_read_once(real_spec):
    """Real last-layer states of a recorded answer, 1 to 8 at a time: the logits of single rows, bit for bit."""
    from mlx_vlm.utils import load_model

    from engine.common.sysinfo import REPO_ROOT

    f = REPO_ROOT / "runs/traces/flint-b1c3058-router-inputs/math-000.npz"
    if not f.exists():
        pytest.skip("router inputs not recorded (python -m engine.traces.router_inputs)")
    lm = load_model(real_spec.path, lazy=True).language_model
    with np.load(f) as z:
        x = lm.model.norm(mx.array(z["decode_x"][:72, -1]).view(mx.bfloat16)).astype(mx.float32)
    assert same_bits(lm.lm_head)
    one = mx.concatenate([lm.lm_head(x[j : j + 1]) for j in range(72)])
    mx.eval(one)
    for T in range(2, 9):
        for s in range(0, 72 - T, T):
            assert mx.array_equal(rows_once(lm.lm_head, x[s : s + T]), one[s : s + T]).item(), (T, s)
