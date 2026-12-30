"""Expert popularity in prompts: orders the read-ahead of layer-major prefill (engine/runtime/prefill.py).

    python -m engine.traces.popularity      # route traces (TRAIN split only) -> configs/prefill_hot.npy

The table is committed, because the traces it comes from are not.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from engine.common.sysinfo import REPO_ROOT

PATH = REPO_ROOT / "configs/prefill_hot.npy"


def build(config) -> np.ndarray:
    """[n_moe, E] uint16: in how many train-split prompts each expert was selected."""
    from engine.cache.sim import load
    from engine.traces.collect import dataset_dir

    ds = load(dataset_dir(config))
    hot = np.zeros((len(ds.moe_layers), ds.num_experts), np.uint16)
    for t in ds.traces.values():
        if t.split == "train":
            for i in range(len(ds.moe_layers)):
                hot[i, np.unique(t.prefill[:, i])] += 1
    return hot


def prefill_popularity(path: Path = PATH) -> np.ndarray:
    return np.load(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    a = ap.parse_args()
    hot = build(a.config)
    np.save(PATH, hot)
    print(f"wrote {PATH.relative_to(REPO_ROOT)}: {hot.shape}, {hot.nbytes / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
