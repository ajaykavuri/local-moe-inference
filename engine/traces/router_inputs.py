"""Router inputs for the activation-aware predictor (Sprint 3 item 2, S3.3).

    python -m engine.traces.router_inputs            # HEAVY: full checkpoint, ~15-25 min, ~4.5 GB on disk

Re-runs every traced request and saves what each MoE layer's router saw (the normed hidden state, BF16 bits as uint16):
`decode_x` [decode tokens, MoE layers, hidden] and `prefill_x` for the last `--prompt-tokens` prompt tokens (at most one chunk).
Every route is compared with the stored trace; a mismatch stops the run, so rows line up with `decode_experts` one to one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from engine.common.sysinfo import REPO_ROOT


class _Tap:
    """Stands in for a block's `gate`: same output, remembers its input."""

    def __init__(self, gate, layer: int, owner: "RouterInputs"):
        self.gate, self.layer, self.owner = gate, layer, owner

    def __call__(self, x):
        self.owner.saw(self.layer, x)
        return self.gate(x)


class RouterInputs:
    """Context manager; collects the router inputs of ONE request at a time (`take`)."""

    def __init__(self, eng, prompt_tokens: int = 128):
        self.eng, self.n, self.layers = eng, prompt_tokens, list(eng.spec.moe_layers)
        self.clear()

    def clear(self) -> None:
        self.prefill, self.decode = {}, {l: [] for l in self.layers}

    def saw(self, layer: int, x) -> None:
        x = x.view(mx.uint16)
        if self.eng.phase["phase"] == "decode":
            self.decode[layer].append(x[0, -1])
        else:                                        # chunks arrive in order, so the last chunk's rows remain
            self.prefill[layer] = mx.contiguous(x[0, -self.n:])

    def __enter__(self):
        self.gates = {l: self.eng.lm.model.layers[l].mlp.gate for l in self.layers}
        for l, g in self.gates.items():
            object.__setattr__(self.eng.lm.model.layers[l].mlp, "gate", _Tap(g, l, self))
        return self

    def __exit__(self, *exc):
        for l, g in self.gates.items():
            mlp = self.eng.lm.model.layers[l].mlp
            mlp.__dict__.pop("gate", None)
            mlp.gate = g
        self.clear()
        return False

    def take(self) -> tuple[np.ndarray, np.ndarray]:
        pre = np.stack([np.array(self.prefill[l]) for l in self.layers], axis=1)
        rows = [mx.stack(self.decode[l]) if self.decode[l] else mx.zeros((0, pre.shape[-1]), mx.uint16) for l in self.layers]
        dec = np.stack([np.array(r) for r in rows], axis=1)
        self.clear()
        return pre, dec


def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    return (a.astype(np.uint32) << 16).view(np.float32)


def hidden_dir(config) -> Path:
    from engine.traces.collect import dataset_dir

    d = dataset_dir(config)
    return d.with_name(d.name + "-router-inputs")


def main() -> None:
    from transformers import AutoTokenizer

    from engine.adapters.flint.spec import load_model_config, spec_from_config
    from benchmarks.run import tuned_policy_kw
    from engine.cache.manager import CacheConfig
    from engine.common.memwatch import MemWatch
    from engine.runtime.budget import BudgetManager
    from engine.runtime.engine import build_engine, close_engine, generate
    from engine.storage.manifest.build import manifest_path_from_config
    from engine.storage.packer.pack import PackedStore, default_out
    from engine.traces.collect import dataset_dir
    from engine.traces.popularity import prefill_popularity
    from engine.traces.prompts import load_suite, render

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--prompt-tokens", type=int, default=128)
    ap.add_argument("--max-new", type=int, default=128)
    a = ap.parse_args()
    cfg, spec = load_model_config(a.config), spec_from_config(a.config)
    traces, out = dataset_dir(a.config), hidden_dir(a.config)
    out.mkdir(parents=True, exist_ok=True)
    nb = spec.expert_nbytes(spec.moe_layers[0])
    tok = AutoTokenizer.from_pretrained(str(spec.path))
    eng = build_engine(spec, "cached", json.loads(manifest_path_from_config(a.config).read_text()), wait_mode="warm",
                       store=PackedStore(default_out(a.config), ckpt_path=spec.path, nocache=True), prefill_hot=prefill_popularity(),
                       cache_cfg=CacheConfig(int(3.3e9 // nb), 256, policy="tinylfu", phase_mode="separate",
                                             policy_kw=tuned_policy_kw("tinylfu", 3.3)))
    eng.budget = BudgetManager(eng)
    try:
        with RouterInputs(eng, a.prompt_tokens) as tap:
            for r in load_suite():
                f = out / f"{r['id']}.npz"
                if f.exists():
                    continue
                ids = render(tok, r)
                with MemWatch(max_footprint=17 * 2**30, max_swap_growth=2**30) as w:
                    g = generate(eng, ids, a.max_new, prefill_chunk=cfg["runtime"]["prefill_chunk"])
                    pre, dec = tap.take()
                with np.load(traces / f"{r['id']}.npz") as z:
                    for ph in ("prefill", "decode"):
                        if not np.array_equal(z[f"{ph}_experts"], g.routes[ph][1]):
                            raise SystemExit(f"{r['id']}: {ph} routes differ from the stored trace")
                    assert len(dec) == len(z["decode_experts"])
                tmp = f.with_suffix(".tmp.npz")
                np.savez(tmp, prefill_x=pre, decode_x=dec)
                tmp.rename(f)
                m = w.summary()
                print(f"{r['id']:28s} p={len(ids):5d} kept={len(pre):3d} d={len(dec):4d} cache={eng.budget.cache_bytes / 1e9:.1f}GB "
                      f"tpot={np.median(g.decode_step_s) * 1e3:.0f}ms swapΔ={m.swap_delta / 2**20:+.0f}MB", flush=True)
    finally:
        close_engine(eng)
    print(f"router inputs of {len(list(out.glob('*.npz')))} requests in {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
