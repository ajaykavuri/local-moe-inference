"""Read-to-ready microbenchmark (S1.5): price the in-place 9-extent layout.

For a random sample of (layer, expert):
  * extents   : the store's normal path, 9 preadv()s at the expert's real offsets
  * coalesced : ONE preadv() of the same byte count (what a packed per-expert store would do)
  * materialize: numpy buffers -> evaluated mx.arrays (the "ready" half of read-to-ready)
Cold = checkpoint evicted from the OS page cache before the run and F_NOCACHE reads.

    python -m benchmarks.latency.expert_read --n 400 --out runs/expert_read.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from adapters.flint.spec import spec_from_config
from common.pagecache import evict_checkpoint
from common.sysinfo import run_manifest
from runtime.mlx.offload import to_mx
from storage.io.store import ExpertStore
from storage.manifest.build import manifest_path_from_config


def pct(xs, q):
    return float(np.percentile(np.asarray(xs) / 1e6, q))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = spec_from_config(a.config)
    man = json.loads(manifest_path_from_config(a.config).read_text())
    rng = np.random.default_rng(a.seed)
    # Distinct samples so a coalesced read never re-hits bytes an extent read just pulled in.
    keys = list({(int(l), int(e)) for l, e in zip(rng.choice(spec.moe_layers, 4 * a.n), rng.integers(0, 256, 4 * a.n))})
    rng.shuffle(keys)
    ext_keys, coal_keys = keys[: a.n], keys[a.n : 2 * a.n]
    res = {"run": run_manifest(), "n": a.n, "expert_bytes": spec.expert_nbytes(spec.moe_layers[0])}
    for cache in ("cold", "warm"):
        st = ExpertStore(man, spec.path, nocache=(cache == "cold"))
        if cache == "cold":
            evict_checkpoint(spec.path)
        else:  # warm: pre-read the sampled experts so they sit in the page cache
            for l, e in ext_keys + coal_keys:
                st.read_expert(l, e)
                st.coalesced_read_ns(l, e)
        ext, coal, mat = [], [], []
        for (l, e), (l2, e2) in zip(ext_keys, coal_keys):
            bufs, rs = st.read_experts(l, [e])
            ext.append(rs.syscall_ns)
            t0 = time.perf_counter_ns()
            arrs = [to_mx(b) for b in bufs.values()]
            mx.eval(arrs)
            mat.append(time.perf_counter_ns() - t0)
            got, ns = st.coalesced_read_ns(l2, e2)
            assert got == res["expert_bytes"]
            coal.append(ns)
        st.close()
        nb = res["expert_bytes"]
        res[cache] = {
            name: {"p50_ms": pct(v, 50), "p95_ms": pct(v, 95), "mean_ms": float(np.mean(v) / 1e6),
                   "GBps_at_mean": nb / (np.mean(v) / 1e9) / 1e9}
            for name, v in (("extents_9", ext), ("coalesced_1", coal), ("materialize", mat))
        }
        print(cache, json.dumps(res[cache], indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
