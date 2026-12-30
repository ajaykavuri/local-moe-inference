"""Expert reads against queue depth, from the packed store into slot memory, GPU kept warm as in decode.

    python -m benchmarks.latency.queue_depth --out reports/data/lookahead/queue_depth.json

steady: q threads read random experts back to back      -> latency per read, throughput at queue depth q
burst:  n reads submitted at once to an idle SSD, then an idle gap -> when the 1st .. nth finished (what a decode layer does without look-ahead)
Every expert is read at most once and the files are evicted from the page cache first.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from adapters.flint.spec import spec_from_config
from benchmarks.latency.expert_read import evict_packed
from common.memwatch import MemWatch
from common.sysinfo import run_manifest
from runtime.mlx.cached import SlotPool
from storage.io.aio import IOPool
from storage.packer.pack import PackedStore, default_out

DEPTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
BURSTS = (1, 2, 3, 4, 6, 8, 12, 16, 24)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    ap.add_argument("--reads", type=int, default=480, help="per queue depth")
    ap.add_argument("--bursts", type=int, default=40, help="per burst size")
    ap.add_argument("--gap-ms", type=float, default=0.6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = spec_from_config(a.config)
    d = default_out(a.config)
    store = PackedStore(d, ckpt_path=spec.path, nocache=True)
    pool = SlotPool(store, 64)
    evict_packed(d)
    rng = np.random.default_rng(0)
    keys = [(spec.moe_layers[i // spec.num_experts], i % spec.num_experts) for i in rng.permutation(len(spec.moe_layers) * spec.num_experts)]
    warm = mx.ones((256, 256), dtype=mx.float32)

    def poll(done):
        while not done():
            mx.eval(warm @ warm)

    nb, res = pool.expert_nbytes, {"run": run_manifest(), "expert_bytes": pool.expert_nbytes, "steady": {}, "burst": {}}
    with MemWatch(max_footprint=4 * 10**9, max_swap_growth=2**30):
        for q in DEPTHS:
            todo, lat, lock = [keys.pop() for _ in range(a.reads)], [], threading.Lock()

            def worker(slot):
                while True:
                    with lock:
                        if not todo:
                            return
                        l, e = todo.pop()
                    t = time.perf_counter_ns()
                    store.read_into(l, e, pool.host, slot)
                    lat.append(time.perf_counter_ns() - t)

            th = [threading.Thread(target=worker, args=(i,)) for i in range(q)]
            t0 = time.perf_counter_ns()
            for t in th:
                t.start()
            poll(lambda: not any(t.is_alive() for t in th))
            dt = time.perf_counter_ns() - t0
            res["steady"][q] = {"read_ms_p50": float(np.median(lat) / 1e6), "read_ms_p95": float(np.percentile(lat, 95) / 1e6),
                                "GBps": a.reads * nb / dt, "ms_per_expert": dt / 1e6 / a.reads}
            print("steady", q, res["steady"][q], flush=True)
        with IOPool(store, pool.host, workers=32) as io:
            for n in BURSTS:
                ends, firsts = [], []
                for _ in range(a.bursts):
                    t0 = time.perf_counter_ns()
                    futs = [io.submit(l, e, s, "demand") for s, (l, e) in enumerate(keys.pop() for _ in range(n))]
                    poll(lambda: all(f.done() for f in futs))
                    r = sorted(f.result().end_ns - t0 for f in futs)
                    ends.append(r)
                    firsts.append(time.perf_counter_ns() - t0)
                    t1 = time.perf_counter_ns() + a.gap_ms * 1e6
                    poll(lambda: time.perf_counter_ns() > t1)
                res["burst"][n] = {"finish_ms_p50": (np.median(ends, axis=0) / 1e6).tolist(), "seen_ms_p50": float(np.median(firsts) / 1e6),
                                   "seen_ms_mean": float(np.mean(firsts) / 1e6), "GBps": n * nb / float(np.median(firsts))}
                print("burst", n, {k: np.round(v, 2).tolist() for k, v in res["burst"][n].items()}, flush=True)
    store.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
