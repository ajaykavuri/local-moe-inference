"""Pick each policy's parameters per byte budget on the VAL split (simulator), so engine runs and
reports use settings never fitted on test data.

    python -m engine.cache.tune --budgets-gb 0.83 3.3 8.3     # -> configs/cache_tuned.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine.cache.manager import CacheConfig
from engine.cache.sim import load, replay, slots_for, workload
from engine.common.sysinfo import REPO_ROOT

ACCESSES_PER_TOKEN = 282          # 47 MoE layers x top-6 (decay is per access event)
GRID = {
    "lru": [{}],
    "2q": [{"kin": k} for k in (0.03, 0.1, 0.25, 0.5, 0.75)],
    "lrfu": [{"lam": round(0.5 ** (1 / (h * ACCESSES_PER_TOKEN)), 8)} for h in (1, 2, 4, 8, 16, 32)],
    "lfu": [{"half_life": h * ACCESSES_PER_TOKEN} for h in (1, 2, 4, 8, 16, 32)],
    "tinylfu": [{"sample_factor": s} for s in (1, 2, 5, 10, 20)],
}


def tune(ds, budgets_gb, expert_bytes, ring_slots=256, phase_mode="shared") -> dict:
    reqs = workload(ds, "val")
    out = {}
    for b in budgets_gb:
        n = slots_for(b * 1e9, expert_bytes)
        out[str(b)] = {}
        for pol, grid in GRID.items():
            scored = []
            for kw in grid:
                r = replay(ds, CacheConfig(n, ring_slots, policy=pol, policy_kw=kw, phase_mode=phase_mode), reqs)
                scored.append((r["total"]["hit_rate"], r["stats"]["decode"]["hit_rate"], kw))
            best = max(scored, key=lambda x: (x[0], x[1]))
            out[str(b)][pol] = {"policy_kw": best[2], "val_total_hit": best[0], "val_decode_hit": best[1]}
            print(f"{b:5.2f} GB {pol:8s} {best[2]}  val total hit {best[0]:.3f} decode {best[1]:.3f}", flush=True)
    return out


def main() -> None:
    from engine.traces.collect import dataset_dir

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--budgets-gb", type=float, nargs="+", default=[0.83, 3.3, 8.3])
    ap.add_argument("--expert-bytes", type=int, default=1_376_256)
    ap.add_argument("--out", default=str(REPO_ROOT / "configs/cache_tuned.json"))
    a = ap.parse_args()
    ds = load(dataset_dir(a.config))
    res = {"objective": "total hit rate (prefill+decode) on the val split, shared cache", "budgets": tune(ds, a.budgets_gb, a.expert_bytes)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
