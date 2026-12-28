"""Memory-pressure workload (Sprint 3 item 5): another process that takes memory and gives it back on a schedule.

    python -m benchmarks.memory.pressure --schedule 0:0 20:4 80:4 100:0 --log runs/pressure.jsonl

`--schedule` lists (seconds: GB held) points; between points the amount moves linearly, in 256 MB chunks. The chunks are filled with
random bytes, so macOS cannot compress them away, and every page is written again every `--touch-period` seconds, like an app that
uses its memory: an allocation written once and then left alone is the first thing macOS swaps out, which would make swap growth
measure the workload rather than its effect on everything else (E15, first session). Its own resident size is logged next to what
it holds. Safety: everything is freed
when the schedule ends, on SIGTERM / SIGINT, if `--max-gb` would be exceeded, or if system swap grows by more than `--max-swap-growth-gb`
since the start (the run is then logged as aborted).
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time

import numpy as np

CHUNK = 256 * 2**20


def parse(points: list[str]) -> list[tuple[float, float]]:
    out = sorted((float(t), float(g)) for t, g in (p.split(":") for p in points))
    if not out or out[0][0] != 0:
        raise ValueError("the schedule must start at time 0")
    return out


def target_at(schedule, t: float) -> float:
    if t >= schedule[-1][0]:
        return schedule[-1][1]
    for (t0, g0), (t1, g1) in zip(schedule, schedule[1:]):
        if t0 <= t < t1:
            return g0 + (g1 - g0) * (t - t0) / (t1 - t0)
    return schedule[0][1]


def main(argv=None) -> int:
    import os

    from common.sysinfo import memory_pressure_level, proc_mem, swap_used_bytes, sysctl_int
    from runtime.mlx.budget import SystemProbe

    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", nargs="+", required=True)
    ap.add_argument("--max-gb", type=float, default=10.0)
    ap.add_argument("--max-swap-growth-gb", type=float, default=2.0)
    ap.add_argument("--log", required=True)
    ap.add_argument("--tick", type=float, default=0.25)
    ap.add_argument("--touch-period", type=float, default=1.0, help="seconds to rewrite one byte of every page held (0: never)")
    a = ap.parse_args(argv)
    sched = parse(a.schedule)
    if max(g for _, g in sched) > a.max_gb:
        raise SystemExit(f"schedule exceeds --max-gb {a.max_gb}")
    held: list[np.ndarray] = []
    rng = np.random.default_rng(0)
    stop = {"why": None}

    def on_signal(sig, frame):
        stop["why"] = f"signal {sig}"

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    probe, swap0, t0, last = SystemProbe(), swap_used_bytes(), time.monotonic(), -1.0
    page = sysctl_int("vm.pagesize")
    touch_at, touch_value = 0.0, 0
    with open(a.log, "w") as f:
        def log(**kw):
            s = probe()
            f.write(json.dumps({"t": time.monotonic() - t0, "held_bytes": len(held) * CHUNK, "available": s["available"],
                                "pressure": s["pressure"], "swap_used": s["swap_used"], "resident_bytes": proc_mem(os.getpid()).rss,
                                **kw}) + "\n")
            f.flush()

        log(event="start", schedule=sched)
        while stop["why"] is None:
            t = time.monotonic() - t0
            if t > sched[-1][0] and sched[-1][1] == 0:
                stop["why"] = "schedule finished"
                break
            want = int(target_at(sched, t) * 1e9 // CHUNK)
            while len(held) < want and stop["why"] is None:
                c = rng.integers(0, 256, CHUNK, dtype=np.uint8)       # incompressible; every page written
                held.append(c)
                if swap_used_bytes() - swap0 > a.max_swap_growth_gb * 1e9:
                    stop["why"] = "swap growth limit"
            while len(held) > want:
                held.pop()
            if a.touch_period > 0 and held:
                # spread the rewrite of every page over the period: a share of the chunks per tick
                n = max(1, round(len(held) * a.tick / a.touch_period))
                touch_value = (touch_value + 1) % 256
                for i in range(n):
                    held[(int(touch_at) + i) % len(held)][::page] = touch_value
                touch_at = (touch_at + n) % len(held)
            if t - last >= 1.0:
                last = t
                log(event="sample")
            time.sleep(a.tick)
        held.clear()
        log(event="end", why=stop["why"], pressure_now=memory_pressure_level())
    return 0 if stop["why"] in ("schedule finished", "signal 15", "signal 2") else 1


if __name__ == "__main__":
    sys.exit(main())
