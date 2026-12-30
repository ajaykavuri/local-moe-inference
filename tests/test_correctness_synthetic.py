"""S1.3a and S1.4 (synthetic half): offloaded E1 is bit-exact with fully resident execution on
flint-tiny, including multi-chunk prefill past the sliding window, and under injected faults."""

import time

import numpy as np
import pytest

from engine.runtime.engine import build_engine, generate
from engine.storage.io.store import ExpertStore

pytestmark = pytest.mark.synthetic

N_PROMPTS = 50
NEW_TOKENS = 24
CHUNK = 64


def _prompts():
    rng = np.random.default_rng(1234)
    out = []
    for i in range(N_PROMPTS):
        n = int(rng.choice([5, 20, 40, 63, 64, 65, 100, 150, 200]))  # 65+ => multi-chunk; 33+ => past window
        out.append(rng.integers(2, 512, size=n).tolist())
    return out


PROMPTS = _prompts()


def assert_same(a, b):
    assert a.tokens == b.tokens
    for ph in ("prefill", "decode"):
        pa, ea, wa = a.routes[ph]
        pb, eb, wb = b.routes[ph]
        assert np.array_equal(pa, pb), ph
        assert np.array_equal(ea, eb), f"{ph} router selections differ"
        assert np.array_equal(wa, wb), f"{ph} router weights differ"
    assert np.array_equal(a.topk_ids, b.topk_ids)
    assert np.array_equal(a.topk_logits, b.topk_logits)


@pytest.fixture(scope="module")
def references(tiny_engines):
    return [generate(tiny_engines["resident"], p, NEW_TOKENS, prefill_chunk=CHUNK) for p in PROMPTS]


def test_prompt_mix_covers_multichunk():
    assert sum(len(p) > CHUNK for p in PROMPTS) >= 10
    assert N_PROMPTS >= 50


def test_e1_bit_exact(tiny_engines, references):
    e1 = tiny_engines["offload"]
    for p, ref in zip(PROMPTS, references):
        assert_same(generate(e1, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)


def test_e0max_bit_exact(tiny_spec, tiny_manifest, references):
    budget = 23 * tiny_spec.expert_nbytes(tiny_spec.moe_layers[0])   # partial fill
    e = build_engine(tiny_spec, "offload-fill", tiny_manifest, budget_bytes=budget)
    for p, ref in zip(PROMPTS[:15], references[:15]):
        assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
    assert e.stats.hits > 0 and e.residency.used <= budget


class FaultyStore(ExpertStore):
    """Random read latency plus forced re-reads into a scribbled buffer (S1.4)."""

    def __init__(self, *a, seed=0, p_reread=0.3, max_delay_s=0.002, **kw):
        super().__init__(*a, **kw)
        self.rng = np.random.default_rng(seed)
        self.p_reread, self.max_delay_s = p_reread, max_delay_s
        self.rereads = 0

    def read_into(self, layer, expert, bufs, row):
        time.sleep(self.rng.random() * self.max_delay_s)
        if self.rng.random() < self.p_reread:
            super().read_into(layer, expert, bufs, row)
            for b in bufs.values():
                flat = b[row].view(np.uint8).reshape(-1)
                assert np.shares_memory(flat, b)
                flat[:] = self.rng.integers(0, 256, flat.size, dtype=np.uint8)
            self.rereads += 1
        return super().read_into(layer, expert, bufs, row)


def test_fault_injection_bit_exact(tiny_spec, tiny_manifest, references):
    e = build_engine(tiny_spec, "offload", tiny_manifest)
    e.store = FaultyStore(tiny_manifest, tiny_spec.path, seed=7)
    e.residency.store = e.store
    for p, ref in zip(PROMPTS[:12], references[:12]):
        assert_same(generate(e, p, NEW_TOKENS, prefill_chunk=CHUNK), ref)
    assert e.store.rereads > 20
