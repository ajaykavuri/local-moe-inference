"""SSD-offloaded routed experts for mlx-vlm's Flint (spec §4, §6).

Correctness contract (G4): the native router's indices are authoritative. This module only
changes WHERE expert weights come from. The routed computation itself is mlx-vlm's own
`SwitchGLU.__call__`, run over a compact slot tensor with remapped indices.

Bit-exactness rule (verified in tests/test_slot_exactness.py): the inner SwitchGLU keeps
`num_experts == <full expert count>` while its projections hold only the slot tensors.
mlx-vlm then applies its expert-partitioning guard and gather_qmm picks the same kernel as
the full [E, ...] stack. With num_experts == n_slots, prefill chunks of 16–170 rows over few
experts select a different kernel and diverge.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from engine.storage.io.store import ExpertStore

ROLE_BF16 = np.dtype(np.uint16)


@dataclass
class OffloadStats:
    calls: int = 0
    experts_requested: int = 0     # sum over calls of unique experts needed
    hits: int = 0
    misses: int = 0
    bytes_read: int = 0
    syscall_ns: int = 0
    materialize_ns: int = 0
    sync_ns: int = 0               # time blocked waiting for router indices (graph eval up to the router)
    per_phase: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def to_mx(buf: np.ndarray) -> mx.array:
    a = mx.array(buf)
    return a.view(mx.bfloat16) if buf.dtype == ROLE_BF16 else a


class Residency:
    """Policy for which materialized experts stay in unified memory between calls."""

    def __init__(self, store: ExpertStore, stats: OffloadStats):
        self.store = store
        self.stats = stats

    def resident_bytes(self) -> int:
        return 0

    def fetch(self, layer: int, experts: np.ndarray) -> dict[str, mx.array]:
        """role -> mx.array [len(experts), ...] with row i holding experts[i]. Evaluated."""
        raise NotImplementedError

    def _read(self, layer: int, experts) -> dict[str, mx.array]:
        bufs, rs = self.store.read_experts(layer, experts)
        t0 = time.perf_counter_ns()
        out = {r: to_mx(b) for r, b in bufs.items()}
        mx.eval(list(out.values()))
        self.stats.materialize_ns += time.perf_counter_ns() - t0
        self.stats.bytes_read += rs.bytes
        self.stats.syscall_ns += rs.syscall_ns
        return out


class NoCache(Residency):
    """E1: every call demand-reads every selected expert; nothing persists."""

    def fetch(self, layer, experts):
        self.stats.misses += len(experts)
        return self._read(layer, experts)


class FillUntilBudget(Residency):
    """E0-max hook for Sprint 1: admit experts until `budget_bytes`, never evict.
    (Real replacement/admission policies arrive in Sprint 2.)"""

    def __init__(self, store, stats, budget_bytes: int):
        super().__init__(store, stats)
        self.budget = budget_bytes
        self.used = 0
        self.cache: dict[tuple[int, int], dict[str, mx.array]] = {}

    def resident_bytes(self) -> int:
        return self.used

    def fetch(self, layer, experts):
        experts = [int(e) for e in experts]
        missing = [e for e in experts if (layer, e) not in self.cache]
        self.stats.hits += len(experts) - len(missing)
        self.stats.misses += len(missing)
        fresh = self._read(layer, missing) if missing else {}
        per_expert: dict[int, dict[str, mx.array]] = {}
        nb = self.store.expert_nbytes[layer]
        for i, e in enumerate(missing):
            row = {r: mx.contiguous(a[i : i + 1]) for r, a in fresh.items()}
            per_expert[e] = row
            if self.used + nb <= self.budget:
                self.cache[(layer, e)] = row
                self.used += nb
        roles = self.store.roles
        rows = [self.cache.get((layer, e)) or per_expert[e] for e in experts]
        out = {r: mx.concatenate([row[r] for row in rows], axis=0) for r in roles}
        mx.eval(list(out.values()))
        return out


class OffloadedSwitchGLU(nn.Module):
    def __init__(self, layer_id: int, residency: Residency, num_experts: int, input_dims: int,
                 hidden_dims: int, quant: dict[str, dict], phase_ref: dict):
        super().__init__()
        from mlx_vlm.models.switch_layers import SwitchGLU

        inner = SwitchGLU(input_dims, hidden_dims, 1)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            q = quant[proj]
            setattr(inner, proj, getattr(inner, proj).to_quantized(q["group_size"], q["bits"], q.get("mode", "affine")))
        inner.num_experts = num_experts  # keep the FULL count: see module docstring
        inner.freeze()
        self._inner = inner
        self._placeholder = {p: {k: getattr(inner, p)[k] for k in ("weight", "scales", "biases")}
                             for p in ("gate_proj", "up_proj", "down_proj")}
        self._layer = layer_id
        self._residency = residency
        self._E = num_experts
        self._phase = phase_ref

    def __call__(self, x, indices, *args, **kwargs):
        st = self._residency.stats
        t0 = time.perf_counter_ns()
        ids = np.array(indices)  # sync: router output must be on host to know what to load
        st.sync_ns += time.perf_counter_ns() - t0
        uniq = np.unique(ids)
        st.calls += 1
        st.experts_requested += len(uniq)
        ph = st.per_phase.setdefault(self._phase.get("phase", "?"), {"calls": 0, "experts": 0})
        ph["calls"] += 1
        ph["experts"] += len(uniq)

        w = self._residency.fetch(self._layer, uniq)
        lut = np.zeros(self._E, dtype=ids.dtype)
        lut[uniq] = np.arange(len(uniq), dtype=ids.dtype)
        slot_idx = mx.array(lut[ids])

        try:
            for p in ("gate_proj", "up_proj", "down_proj"):
                lin = getattr(self._inner, p)
                lin.weight, lin.scales, lin.biases = w[f"{p}.weight"], w[f"{p}.scales"], w[f"{p}.biases"]
            return self._inner(x, slot_idx, *args, **kwargs)
        finally:
            # The lazy graph now references the slot arrays; drop OUR references (also on error) so
            # they are freed as soon as this layer is evaluated. Otherwise every layer would pin its
            # last slot set: up to 47 x 350 MB after a prefill chunk.
            for p, kv in self._placeholder.items():
                lin = getattr(self._inner, p)
                lin.weight, lin.scales, lin.biases = kv["weight"], kv["scales"], kv["biases"]
            del w
