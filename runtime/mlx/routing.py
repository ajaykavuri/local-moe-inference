"""Records the native router's selections without altering them (G4).

Wraps each MoE block's `route()`; the wrapper returns exactly what the original returned.
Arrays are kept lazy and only pulled to host when the generate loop flushes a step, so the
recorder adds no extra synchronization in fully resident (E0) runs.

Hooks MUST be removed after use (`uninstall`, or use as a context manager): engines are reused
across requests, and re-wrapping on every request would build an ever-deeper wrapper chain that
keeps every old recorder (and its arrays) alive.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

_ATTR = "_route_hook_owner"


def install_route_hook(lm, layers, callback, owner) -> None:
    """Instance-level `route` override on each MoE block; refuses to stack hooks."""
    for l in layers:
        block = lm.model.layers[l].mlp
        if getattr(block, _ATTR, None) is not None:
            raise RuntimeError(f"layer {l} already has a route hook installed by {getattr(block, _ATTR)!r}")
        orig = type(block).route.__get__(block)

        def route(x, _orig=orig, _l=l):
            idx, w = _orig(x)
            callback(_l, idx, w)
            return idx, w

        block.route = route
        setattr(block, _ATTR, owner)


def uninstall_route_hook(lm, layers, owner) -> None:
    for l in layers:
        block = lm.model.layers[l].mlp
        if getattr(block, _ATTR, None) is owner:
            del block.route          # fall back to the class method
            setattr(block, _ATTR, None)


def route_hook_installed(lm, layer: int) -> bool:
    return "route" in lm.model.layers[layer].mlp.__dict__


class RouteRecorder:
    def __init__(self, moe_layers: list[int]):
        self.moe_layers = list(moe_layers)
        self._pending: dict[int, tuple[mx.array, mx.array]] = {}
        self.steps: list[dict] = []   # one entry per forward call (prefill chunk or decode token)
        self._lm = None

    def _on_route(self, layer, idx, w):
        self._pending[layer] = (idx, w)

    def install(self, lm) -> "RouteRecorder":
        install_route_hook(lm, self.moe_layers, self._on_route, self)
        self._lm = lm
        return self

    def uninstall(self) -> None:
        if self._lm is not None:
            uninstall_route_hook(self._lm, self.moe_layers, self)
            self._lm = None
        self._pending.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.uninstall()
        return False

    def flush(self, phase: str, start_pos: int, n: int | None = None) -> None:
        """Call after the forward has been evaluated. n: record its first n tokens only (the rest were rejected drafts)."""
        self._append(self._pending, phase, start_pos)
        if n is not None:
            self.steps[-1] |= {k: self.steps[-1][k][:n] for k in ("experts", "weights")}
        self._pending.clear()

    def add_step(self, routes: dict, phase: str, start_pos: int) -> None:
        """Record one forward step from `routes` (layer -> (indices, weights)) instead of from what the
        hook saw last: layer-major prefill visits all chunks of a layer before the next layer."""
        self._append(routes, phase, start_pos)

    def discard_pending(self) -> None:
        self._pending.clear()

    def _append(self, routes: dict, phase: str, start_pos: int) -> None:
        if set(routes) != set(self.moe_layers):
            raise RuntimeError(f"route hook saw layers {sorted(routes)} != MoE layers")
        idx = [routes[l][0] for l in self.moe_layers]
        w = [routes[l][1] for l in self.moe_layers]
        idx_np = np.stack([np.array(a)[0] for a in idx], axis=1)          # [L, n_moe, k]
        w_np = np.stack([np.array(a.astype(mx.float32))[0] for a in w], axis=1)
        order = np.argsort(idx_np, axis=-1, kind="stable")
        self.steps.append({
            "phase": phase,
            "start_pos": start_pos,
            "experts": np.take_along_axis(idx_np, order, -1).astype(np.int16),   # sorted sets
            "weights": np.take_along_axis(w_np, order, -1).astype(np.float32),
        })

    def stacked(self, phase: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(positions [N], experts [N, n_moe, k], weights [N, n_moe, k]) for one phase."""
        sel = [s for s in self.steps if s["phase"] == phase]
        if not sel:
            return np.zeros((0,), np.int32), np.zeros((0, len(self.moe_layers), 0), np.int16), np.zeros((0,), np.float32)
        pos = np.concatenate([s["start_pos"] + np.arange(len(s["experts"])) for s in sel]).astype(np.int32)
        return pos, np.concatenate([s["experts"] for s in sel]), np.concatenate([s["weights"] for s in sel])
