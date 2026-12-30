"""Layer streaming over the UNMODIFIED upstream mlx-vlm Flint model.

Only one window of layers is materialized at a time; everything else stays as lazy
`mx.load` arrays (0 bytes until evaluated). Used for
  * T2 layer-slice tests: resident window vs the same window with OffloadedSwitchGLU, and
  * E0-ref: a reference generator that needs ~one layer of RAM. Several prompts are advanced
    layer-major so each layer is read from SSD once per step for all of them.

Every prompt keeps batch size 1 and its own caches, so kernels match a normal E0 run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from engine.adapters.flint.spec import FlintSpec


class LayerStreamer:
    def __init__(self, spec: FlintSpec):
        from mlx_vlm.utils import load_model

        from engine.runtime.engine import DEFAULT_MLX_CACHE_LIMIT

        mx.set_cache_limit(DEFAULT_MLX_CACHE_LIMIT)  # layer buffers vary in size: cap the allocator cache
        self.spec = spec
        self.lm = load_model(spec.path, lazy=True).language_model
        # Resident: embeddings, final norm, lm_head (~0.5 GB). Layers stay lazy.
        mx.eval(self.lm.model.embed_tokens.parameters(), self.lm.model.norm.parameters(), self.lm.lm_head.parameters())
        self.load_s = 0.0
        self.loads = 0

    @property
    def layers(self):
        return self.lm.model.layers

    def materialize(self, ids) -> None:
        t0 = time.perf_counter()
        mx.eval([self.layers[i].parameters() for i in ids])
        self.load_s += time.perf_counter() - t0
        self.loads += len(ids)

    def release(self, ids) -> None:
        """Re-bind each layer's parameters to FRESH lazy arrays so the evaluated ones are freed."""
        shards = {self.spec.tensors[n].shard for i in ids for n in self.spec.tensors if n.startswith(f"model.layers.{i}.")}
        fresh = {}
        for s in shards:
            fresh.update(mx.load(str(self.spec.path / s)))
        for i in ids:
            pre = f"model.layers.{i}."
            self.layers[i].load_weights([(k[len(pre):], v) for k, v in fresh.items() if k.startswith(pre)], strict=False)
        del fresh
        mx.clear_cache()

    def run_layer(self, i: int, x: mx.array, cache) -> mx.array:
        from mlx_vlm.models.base import create_attention_mask

        layer = self.layers[i]
        mask = create_attention_mask(x, cache, window_size=layer.self_attn.window_size)
        return layer(x, mask, cache)

    def embed(self, ids) -> mx.array:
        return self.lm.model.embed_tokens(mx.array([list(ids)]))

    def logits_last(self, h) -> mx.array:
        h = self.lm.model.norm(h)
        return self.lm.lm_head(h[:, -1:, :].astype(mx.float32))[0, -1]


class StreamRouteHook:
    """Per-prompt route capture while several prompts share the same layer modules.
    Must be uninstalled (or used as a context manager) so hooks never stack across calls."""

    def __init__(self, lm, layer_ids):
        from engine.runtime.routing import install_route_hook

        self.current = None
        self.pending: dict = {}
        self._lm, self._layers = lm, list(layer_ids)
        install_route_hook(lm, self._layers, self._on_route, self)

    def _on_route(self, layer, idx, w):
        self.pending.setdefault(self.current, {})[layer] = (idx, w)

    def uninstall(self) -> None:
        from engine.runtime.routing import uninstall_route_hook

        uninstall_route_hook(self._lm, self._layers, self)
        self.pending.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.uninstall()
        return False

    def take(self, key, layer_ids) -> tuple[np.ndarray, np.ndarray]:
        d = self.pending.pop(key)
        idx = np.stack([np.array(d[l][0])[0] for l in layer_ids], axis=1)
        w = np.stack([np.array(d[l][1].astype(mx.float32))[0] for l in layer_ids], axis=1)
        o = np.argsort(idx, axis=-1, kind="stable")
        return np.take_along_axis(idx, o, -1).astype(np.int16), np.take_along_axis(w, o, -1).astype(np.float32)


@dataclass
class _PromptState:
    ids: list[int]
    cache: list
    tokens: list = field(default_factory=list)
    topk_ids: list = field(default_factory=list)
    topk_logits: list = field(default_factory=list)
    routes: dict = field(default_factory=lambda: {"prefill": [], "decode": []})


def stream_generate(st: LayerStreamer, prompts: list[list[int]], max_new_tokens: int, *, prefill_chunk: int = 512,
                    topk: int = 8, progress=None) -> list[dict]:
    """E0-ref: greedy generation for several prompts, one layer resident at a time."""
    with StreamRouteHook(st.lm, st.spec.moe_layers) as hook:
        return _stream_generate(st, hook, prompts, max_new_tokens, prefill_chunk, topk, progress)


def _stream_generate(st, hook, prompts, max_new_tokens, prefill_chunk, topk, progress) -> list[dict]:
    spec = st.spec
    moe = spec.moe_layers
    states = [_PromptState(list(p), st.lm.make_cache()) for p in prompts]

    def forward(step_inputs: list[list[mx.array]], phase: str, starts: list[list[int]]):
        """step_inputs[p] = list of hidden inputs (one per forward call) for prompt p."""
        xs = [[x for x in seq] for seq in step_inputs]
        per_layer_routes = {}
        for i in range(spec.num_layers):
            st.materialize([i])
            for p, s in enumerate(states):
                for c in range(len(xs[p])):
                    hook.current = (p, c)
                    xs[p][c] = st.run_layer(i, xs[p][c], s.cache[i])
                    mx.eval(xs[p][c], s.cache[i].state)
            st.release([i])
        for p, s in enumerate(states):
            for c in range(len(xs[p])):
                e, w = hook.take((p, c), moe)
                s.routes[phase].append((starts[p][c], e, w))
        return xs

    def emit(s: _PromptState, h):
        lv = st.logits_last(h)
        part = mx.argpartition(-lv, kth=topk - 1)[:topk]
        vals = lv[part]
        o = mx.argsort(-vals)
        nxt = mx.argmax(lv)
        mx.eval(nxt, part, vals, o)
        s.tokens.append(int(nxt.item()))
        s.topk_ids.append(np.array(part[o]))
        s.topk_logits.append(np.array(vals[o]))

    # Prefill (same chunking as engine/runtime/engine.generate).
    inputs, starts = [], []
    for s in states:
        cs = list(range(0, len(s.ids), prefill_chunk))
        starts.append(cs)
        inputs.append([st.embed(s.ids[c : c + prefill_chunk]) for c in cs])
    outs = forward(inputs, "prefill", starts)
    for s, o in zip(states, outs):
        emit(s, o[-1])
    for t in range(max_new_tokens - 1):
        pos = [len(s.ids) + t for s in states]
        outs = forward([[st.embed([s.tokens[-1]])] for s in states], "decode", [[p] for p in pos])
        for s, o in zip(states, outs):
            emit(s, o[0])
        if progress:
            progress(t + 1, max_new_tokens)

    results = []
    for s in states:
        r = {"prompt_ids": s.ids, "tokens": s.tokens, "topk_ids": np.stack(s.topk_ids), "topk_logits": np.stack(s.topk_logits)}
        for ph in ("prefill", "decode"):
            rows = s.routes[ph]
            r[f"{ph}_positions"] = np.concatenate([st0 + np.arange(len(e)) for st0, e, _ in rows]).astype(np.int32)
            r[f"{ph}_experts"] = np.concatenate([e for _, e, _ in rows])
            r[f"{ph}_weights"] = np.concatenate([w for _, _, w in rows])
        results.append(r)
    return results
