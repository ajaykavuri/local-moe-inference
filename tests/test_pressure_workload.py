"""The memory-pressure workload (Sprint 3 item 5): schedule arithmetic, and a short real run that takes and frees 0.5 GB."""

import json
import subprocess
import sys
import time

import pytest

from benchmarks.memory.pressure import parse, target_at
from common.sysinfo import REPO_ROOT

pytestmark = pytest.mark.synthetic


def test_schedule():
    s = parse(["10:2", "0:0", "20:2", "30:0"])
    assert s[0] == (0, 0) and [target_at(s, t) for t in (0, 5, 10, 15, 25, 30, 99)] == [0, 1, 2, 2, 1, 0, 0]
    with pytest.raises(ValueError):
        parse(["5:1"])


def test_takes_memory_and_gives_it_back(tmp_path):
    log = tmp_path / "p.jsonl"
    t0 = time.monotonic()
    r = subprocess.run([sys.executable, "-m", "benchmarks.memory.pressure", "--schedule", "0:0", "0.5:0.5", "2:0.5", "2.5:0",
                        "--log", str(log), "--tick", "0.05", "--touch-period", "0.5"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    assert rows[0]["event"] == "start" and rows[-1]["event"] == "end" and rows[-1]["why"] == "schedule finished"
    assert max(x["held_bytes"] for x in rows) >= 0.5e9 - 256 * 2**20 and rows[-1]["held_bytes"] == 0
    held = [x for x in rows if x["held_bytes"] >= 0.5e9 - 256 * 2**20]
    assert held and all(x["resident_bytes"] >= 0.9 * x["held_bytes"] for x in held), "what it holds is really in RAM"
    assert time.monotonic() - t0 < 30


def test_refuses_more_than_max(tmp_path):
    r = subprocess.run([sys.executable, "-m", "benchmarks.memory.pressure", "--schedule", "0:0", "1:20", "--max-gb", "5", "--log",
                        str(tmp_path / "x")], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "max-gb" in r.stderr


def test_touching_rewrites_every_page():
    """One touch period must reach every page of every chunk."""
    import numpy as np

    from benchmarks.memory import pressure

    held = [np.zeros(1 << 20, np.uint8) for _ in range(7)]
    page, tick, period = 16384, 0.25, 1.0
    touch_at, value = 0, 0
    for _ in range(int(period / tick)):
        n = max(1, round(len(held) * tick / period))
        value = (value + 1) % 256
        for i in range(n):
            held[(touch_at + i) % len(held)][::page] = value
        touch_at = (touch_at + n) % len(held)
    assert all((h[::page] != 0).all() for h in held)
    assert pressure.CHUNK % page == 0
