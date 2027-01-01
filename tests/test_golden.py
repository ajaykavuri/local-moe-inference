"""S1.3c (T3, HEAVY: run only in an announced session): offloaded E1 vs committed E0 golden files.

    uv run pytest -m golden            # (addopts excludes golden by default)
"""

import json
from functools import partial

import numpy as np
import pytest

from benchmarks.golden import compare, golden_dir, load_golden, result_to_arrays
from engine.common.memwatch import MemWatch
from engine.common.sysinfo import REPO_ROOT

pytestmark = pytest.mark.golden
CONFIG = REPO_ROOT / "configs/flint.yaml"
GDIR = golden_dir(CONFIG)
MAX_FOOTPRINT = 8 * 2**30  # S1.3c: E1 at a <= 8 GB budget


def _ids():
    if not (GDIR / "manifest.json").exists():
        return []
    return sorted(json.loads((GDIR / "manifest.json").read_text())["requests"])


@pytest.fixture(scope="module")
def e1(real_spec, real_manifest):
    from engine.runtime.engine import build_engine

    # nocache=False: correctness does not need cold SSD reads, and page-cache hits make this faster.
    return build_engine(real_spec, "offload", real_manifest, nocache=False)


@pytest.fixture(scope="module")
def meta():
    return json.loads((GDIR / "manifest.json").read_text())


def test_golden_set_shape(meta):
    reqs = meta["requests"]
    assert len(reqs) >= 20
    assert sum(r["prefill_chunks"] > 1 for r in reqs.values()) >= 3
    assert meta["max_new_tokens"] >= 128
    assert meta["mem_total"]["swap_delta"] <= 64 * 2**20, "golden generation itself swapped"


def _fault_ids():
    """S1.4: >= 3 golden prompts under fault injection: the two shortest plus one multi-chunk prompt."""
    if not (GDIR / "manifest.json").exists():
        return []
    reqs = json.loads((GDIR / "manifest.json").read_text())["requests"]
    by_len = sorted(reqs, key=lambda r: reqs[r]["prompt_tokens"])
    multi = [r for r in by_len if reqs[r]["prefill_chunks"] > 1]
    return by_len[:2] + multi[:1]


@pytest.mark.parametrize("rid", _fault_ids())
def test_e1_fault_injection_matches_golden(real_spec, real_manifest, meta, rid):
    from engine.runtime.engine import build_engine, generate
    from tests.test_correctness_synthetic import FaultyStore

    eng = build_engine(real_spec, "offload", real_manifest, nocache=False)
    eng.store = eng.residency.store = FaultyStore(real_manifest, real_spec.path, seed=11, nocache=False,
                                                  p_reread=0.2, max_delay_s=0.001)
    g = load_golden(GDIR / f"{rid}.npz")
    out = generate(eng, g["prompt_ids"].tolist(), meta["max_new_tokens"], prefill_chunk=meta["prefill_chunk"],
                   topk=meta["topk_logits"])
    assert not compare(g, result_to_arrays(out))
    assert eng.store.rereads > 100


@pytest.mark.parametrize("rid", _ids())
def test_e1_matches_golden(e1, meta, rid):
    from engine.runtime.engine import generate

    g = load_golden(GDIR / f"{rid}.npz")
    with MemWatch(max_footprint=MAX_FOOTPRINT) as w:
        out = generate(e1, g["prompt_ids"].tolist(), meta["max_new_tokens"], prefill_chunk=meta["prefill_chunk"],
                       topk=meta["topk_logits"])
    errs = compare(g, result_to_arrays(out))
    assert not errs, errs
    assert w.summary().peak_footprint <= MAX_FOOTPRINT


# ----------------------------------------------------------------------------- Sprint 2 (cached engine)
# S2.2: persistent cache at >= 2 byte budgets, shared and phase-separated; S2.8: packed store;
# S2.6: prefetch enabled. Each config runs all golden prompts with one engine whose cache persists
# across them (the realistic case: later prompts start with a warm, partly polluted cache).
CACHED = {
    "0gb-e1-packed": dict(budget_gb=0.0, policy="lru", phase_mode="shared", packed=True, prefetch=None),
    "2gb-shared-lru-extents": dict(budget_gb=2.0, policy="lru", phase_mode="shared", packed=False, prefetch=None),
    "6gb-separate-tinylfu-packed": dict(budget_gb=6.0, policy="tinylfu", phase_mode="separate", packed=True, prefetch=None),
    "4gb-separate-lru-prefetch-packed": dict(budget_gb=4.0, policy="lru", phase_mode="separate", packed=True,
                                             prefetch="combined"),
    # S3.1 / S3.10: layer-major prefill, double-buffered reads, read-ahead for every prompt length
    "3gb-layer-major-prefill-packed": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch=None,
                                           prefill_order="layer", prefill_ahead_min_tokens=0),
    # S3.3: reads submitted early from the activation predictor, on top of layer-major prefill
    "3gb-activation-prefetch-packed": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch="activation",
                                           prefill_order="layer", prefill_ahead_min_tokens=129),
    # S4.3: speculative decoding; verified tokens must equal one-token decoding bit for bit. "copy" needs no extra model, so it runs anywhere
    "3gb-speculative-copy-activation-packed": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch="activation",
                                                   prefill_order="layer", prefill_ahead_min_tokens=129, draft="copy"),
    "3gb-speculative-dflash-activation-packed": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch="activation",
                                                     prefill_order="layer", prefill_ahead_min_tokens=129, draft="dflash"),
    # reads for two layers ahead, two readers, sorted queue (off by default in the engine)
    "3gb-look-ahead-packed": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch="look-ahead",
                                  prefill_order="layer", prefill_ahead_min_tokens=129),
    # S4.4: the draft model on the fastest engine of Sprint 4 (look-ahead prefetch, three cheaper waits), drafting while the next reads run
    "3gb-speculative-dflash-look-ahead-packed": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch="look-ahead",
                                                     prefill_order="layer", prefill_ahead_min_tokens=129, draft="dflash", head_start=True,
                                                     decode=dict(warm_queue=True, decode_buffer_mb=1 << 20, decode_switch_us=20)),
    # S4.4: Flint drafts with its cached experts inside the SSD waits; without prefetch, where the waits are long
    "3gb-speculative-stall-packed": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch=None,
                                         prefill_order="layer", prefill_ahead_min_tokens=129, draft="stall"),
    # the GPU waits for the host inside a kernel (engine/runtime/gated.py), without and with drafts, at both benchmark sizes
    "3gb-gated-look-ahead-packed": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch="look-ahead",
                                        prefill_order="layer", prefill_ahead_min_tokens=129,
                                        decode=dict(gates=3, warm_queue=True, decode_buffer_mb=1 << 20, decode_switch_us=20)),
    "8gb-gated-speculative-dflash-look-ahead-packed": dict(budget_gb=8.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch="look-ahead",
                                                           prefill_order="layer", prefill_ahead_min_tokens=129, draft="dflash",
                                                           decode=dict(gates=3, warm_queue=True, decode_buffer_mb=1 << 20, decode_switch_us=20)),
    # S6.1: less work between two passes (lean.py, gates with a thread of their own), with and without drafts
    "8gb-lean-speculative-packed": dict(budget_gb=8.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch="look-ahead", prefill_order="layer",
                                        prefill_ahead_min_tokens=129, draft="lean",
                                        decode=dict(gates=8, lean=True, warm_queue=True, decode_buffer_mb=1 << 20, decode_switch_us=20)),
    "3gb-lean-packed": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch="look-ahead", prefill_order="layer",
                            prefill_ahead_min_tokens=129, decode=dict(gates=8, lean=True, warm_queue=True, decode_buffer_mb=1 << 20, decode_switch_us=20)),
    # S6.2: compact experts (storage/packer/compact.py) and their own multiply, at both chat sizes, and with MLX's kernels in the one path that never uses gates
    "8gb-lean-speculative-compact": dict(budget_gb=8.3, policy="tinylfu", phase_mode="separate", packed=True, form="compact", prefetch="look-ahead",
                                         prefill_order="layer", prefill_ahead_min_tokens=129, draft="lean",
                                         decode=dict(gates=8, lean=True, warm_queue=True, decode_buffer_mb=1 << 20, decode_switch_us=20)),
    # S6.8: everything the chat uses: also word vectors on the SSD and prompts in rows lent by the cache
    "8gb-everything": dict(budget_gb=8.3, policy="tinylfu", phase_mode="separate", packed=True, form="compact", prefetch="look-ahead",
                           prefill_order="layer", prefill_ahead_min_tokens=129, draft="lean", idle_memory=True,
                           decode=dict(gates=8, lean=True, warm_queue=True, decode_buffer_mb=1 << 20, decode_switch_us=20)),
    "3gb-everything": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, form="compact", prefetch="look-ahead",
                                         prefill_order="layer", prefill_ahead_min_tokens=129, draft="lean", idle_memory=True,
                                         decode=dict(gates=8, lean=True, warm_queue=True, decode_buffer_mb=1 << 20, decode_switch_us=20)),
    "3gb-look-ahead-compact": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, form="compact", prefetch="look-ahead",
                                   prefill_order="layer", prefill_ahead_min_tokens=129),
    # Sprint 4: rolling speculation with every decode-loop option on; at this size guesses are both right and wrong within a token
    "3gb-rolling-speculation-packed": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch="activation",
                                           prefill_order="layer", prefill_ahead_min_tokens=129,
                                           decode=dict(speculate="always", warm_queue=True, decode_buffer_mb=1 << 20, decode_switch_us=20)),
    # S3.5: the adaptive budget, driven by a scripted memory reading so that the cache grows and shrinks every few tokens whatever
    # the machine's real state is (resizes happen between decode steps and before prompts)
    "adaptive-scripted-resizes-packed": dict(budget_gb=3.3, policy="tinylfu", phase_mode="separate", packed=True, prefetch=None,
                                             prefill_order="layer", prefill_ahead_min_tokens=129, scripted_budget=True),
}


@pytest.fixture(scope="module", params=sorted(CACHED))
def cached_engine(request, real_spec, real_manifest):
    from benchmarks.run import trained_predictor
    from engine.cache.manager import CacheConfig
    from engine.runtime.engine import build_engine, close_engine
    from engine.storage.packer.compact import compact_out, open_experts
    from engine.storage.packer.pack import default_out

    c = CACHED[request.param]
    nb = real_spec.expert_nbytes(real_spec.moe_layers[0])
    kw = {}
    if c["packed"]:
        form = c.get("form", "packed")
        if not ((compact_out if form == "compact" else default_out)(CONFIG) / "manifest.json").exists():
            pytest.skip(f"expert files not built (python -m engine.storage.packer.{'compact' if form == 'compact' else 'pack'})")
        kw["store"] = open_experts(CONFIG, real_spec.path, form)
        nb = kw["store"].nbytes
    if c["prefetch"] == "activation":
        from engine.runtime.profiles import ACTIVATION_MAPS
        from engine.prefetch.activation import EnginePredictor

        if not ACTIVATION_MAPS.exists():
            pytest.skip("predictor not trained (python -m engine.traces.router_inputs, then python -m engine.prefetch.activation_eval)")
        kw["predictor"] = EnginePredictor.load(ACTIVATION_MAPS)
    elif c["prefetch"] == "look-ahead":
        from engine.runtime.profiles import LOOKAHEAD_MAPS
        from engine.prefetch.activation import LookaheadPredictor

        if not LOOKAHEAD_MAPS.exists():
            pytest.skip("maps not trained (python -m engine.traces.router_inputs, then python -m engine.prefetch.lookahead_eval)")
        kw["lookahead"] = LookaheadPredictor.load(LOOKAHEAD_MAPS, cuts=(0.4, 0.6), m=6, top_k=real_spec.top_k)
        kw["lookahead_readers"] = 2
    elif c["prefetch"]:
        kw["predictor"], _ = trained_predictor(CONFIG, c["prefetch"], real_spec)
    kw["prefill_order"] = c.get("prefill_order", "chunk")     # the Sprint 2 configurations keep covering the chunk order
    if kw["prefill_order"] == "layer":
        from engine.traces.popularity import prefill_popularity

        kw |= dict(prefill_ahead_min_tokens=c["prefill_ahead_min_tokens"], prefill_hot=prefill_popularity())
    idle = c.get("idle_memory", False)
    if idle:
        kw["word_vectors"] = 4096
    cfg = CacheConfig(int(c["budget_gb"] * 1e9 // nb) + 512 * idle, 256, policy=c["policy"], phase_mode=c["phase_mode"],
                      prefetch_slots=16 if c["prefetch"] else 0)
    # nocache: reading through the OS file cache grows it by GBs next to a wired multi-GB pool (H2.1 saw swap grow here)
    eng = build_engine(real_spec, "cached", real_manifest, nocache=True, cache_cfg=cfg, prefetch_m=8, wait_mode="warm", **kw, **c.get("decode", {}))
    if idle:
        eng.prefiller.borrow(True)
    if c.get("scripted_budget"):
        from engine.runtime.budget import BudgetConfig, BudgetManager

        eng.budget = BudgetManager(eng, BudgetConfig(min_bytes=int(1.0e9), max_bytes=int(4.0e9), grow_after_s=0, cooldown_s=0),
                                   probe=_ScriptedMemory(), clock=_ScriptedMemory.clock)
    eng.golden_cfg, eng.drafter = c, None
    if c.get("draft") == "copy":
        from engine.runtime.speculative import CopyDrafter

        eng.drafter = CopyDrafter()
    elif c.get("draft") == "stall":
        from engine.runtime.speculative import StallDrafter

        eng.drafter = StallDrafter(eng)
    elif c.get("draft") in ("dflash", "lean"):
        from engine.runtime.profiles import dflash_path
        from engine.runtime.lean import LeanDrafter
        from engine.runtime.speculative import DFlashDrafter

        try:
            eng.drafter = DFlashDrafter(eng.lm, dflash_path())
            eng.drafter = LeanDrafter(eng.drafter) if c["draft"] == "lean" else eng.drafter
            if idle:
                eng.lm.model.embed_tokens.pin([eng.drafter.cfg.mask_token_id])
        except FileNotFoundError:                       # huggingface_hub's LocalEntryNotFoundError is one
            close_engine(eng)
            pytest.skip("draft model not downloaded (incoai/Flint-DFlash2)")
    yield eng
    if eng.drafter is not None:
        eng.drafter.close()
    close_engine(eng)


class _ScriptedMemory:
    """Available memory alternates between "short" and "plenty" every 7 ticks: the cache shrinks and grows over and over."""

    ticks = 0

    def __call__(self):
        _ScriptedMemory.ticks += 1
        avail = 0.5e9 if (self.ticks // 7) % 2 == 0 else 9e9
        return {"available": avail, "pressure": 1, "swap_used": 0, "kernel_free_pct": 50, "footprint": 0}

    @staticmethod
    def clock():
        return float(_ScriptedMemory.ticks)


@pytest.mark.parametrize("rid", _ids())
def test_cached_matches_golden(cached_engine, meta, rid):
    from engine.runtime.engine import generate

    c = cached_engine.golden_cfg
    limit = int((max(c["budget_gb"], 4.0 if c.get("scripted_budget") else 0) * 1e9 + 300 * 1.4e6) + 4 * 2**30)
    g = load_golden(GDIR / f"{rid}.npz")
    if c.get("draft"):
        from engine.runtime.speculative import generate_speculative

        limit += 2**30                                  # the draft model
        run = partial(generate_speculative, drafter=cached_engine.drafter, k=7, head_start=c.get("head_start", False), lean=c["draft"] == "lean")
    else:
        run = generate
    with MemWatch(max_footprint=limit, max_swap_growth=2**30) as w:
        out = run(cached_engine, g["prompt_ids"].tolist(), meta["max_new_tokens"],
                  prefill_chunk=meta["prefill_chunk"], topk=meta["topk_logits"])
    errs = compare(g, result_to_arrays(out))
    assert not errs, errs
    rt = cached_engine.runtime
    assert not rt.cache.pins and not rt.pending and not rt.lent
    if c.get("draft") in ("dflash", "lean"):
        assert out.spec.accepted > 0
    if c.get("draft") == "lean":
        assert cached_engine.rows_once
    if c.get("draft") == "stall":
        assert cached_engine.drafter.pieces > 0
    if "gates" in c.get("decode", {}):
        assert cached_engine.gates.passes > 0 and cached_engine.gates.failures == 0
    if "speculate" in c.get("decode", {}):
        assert 0 < rt.stats.spec_hits < rt.stats.spec_layers
    if c.get("scripted_budget"):
        assert rt.stats.resizes > 0
        assert 1.0e9 - rt.pool.expert_nbytes <= rt.cfg.capacity_slots * rt.pool.expert_nbytes <= 4.0e9
    assert w.summary().peak_footprint <= limit
