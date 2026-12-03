"""macOS system probes: memory footprint, swap, pressure, wired limit, run manifest.

All probes use sysctl / libproc through ctypes so they are cheap enough to sample
from a background thread during inference.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)

REPO_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- sysctl
def _sysctl_raw(name: str, size: int = 256) -> bytes:
    buf = ctypes.create_string_buffer(size)
    n = ctypes.c_size_t(size)
    if _libc.sysctlbyname(name.encode(), buf, ctypes.byref(n), None, 0) != 0:
        raise OSError(ctypes.get_errno(), f"sysctlbyname({name}) failed")
    return buf.raw[: n.value]


def sysctl_int(name: str) -> int:
    raw = _sysctl_raw(name, 8)
    return int.from_bytes(raw, "little", signed=False)


def sysctl_str(name: str) -> str:
    return _sysctl_raw(name, 512).rstrip(b"\0").decode()


class _XswUsage(ctypes.Structure):
    _fields_ = [
        ("xsu_total", ctypes.c_uint64),
        ("xsu_avail", ctypes.c_uint64),
        ("xsu_used", ctypes.c_uint64),
        ("xsu_pagesize", ctypes.c_uint32),
        ("xsu_encrypted", ctypes.c_bool),
    ]


def swap_used_bytes() -> int:
    u = _XswUsage()
    n = ctypes.c_size_t(ctypes.sizeof(u))
    if _libc.sysctlbyname(b"vm.swapusage", ctypes.byref(u), ctypes.byref(n), None, 0) != 0:
        raise OSError(ctypes.get_errno(), "vm.swapusage")
    return int(u.xsu_used)


PRESSURE_NAMES = {1: "normal", 2: "warn", 4: "critical"}


def memory_pressure_level() -> int:
    """1 = normal, 2 = warn, 4 = critical (kern.memorystatus_vm_pressure_level)."""
    return sysctl_int("kern.memorystatus_vm_pressure_level")


def wired_limit_mb() -> int:
    """iogpu.wired_limit_mb; 0 means the macOS default (~75% of RAM)."""
    try:
        return sysctl_int("iogpu.wired_limit_mb")
    except OSError:
        return -1


# --------------------------------------------------------------------------- per-process
class _RusageInfoV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (n, ctypes.c_uint64)
        for n in (
            "ri_user_time ri_system_time ri_pkg_idle_wkups ri_interrupt_wkups ri_pageins "
            "ri_wired_size ri_resident_size ri_phys_footprint ri_proc_start_abstime "
            "ri_proc_exit_abstime ri_child_user_time ri_child_system_time "
            "ri_child_pkg_idle_wkups ri_child_interrupt_wkups ri_child_pageins "
            "ri_child_elapsed_abstime ri_diskio_bytesread ri_diskio_byteswritten "
            "ri_cpu_time_qos_default ri_cpu_time_qos_maintenance ri_cpu_time_qos_background "
            "ri_cpu_time_qos_utility ri_cpu_time_qos_legacy ri_cpu_time_qos_user_initiated "
            "ri_cpu_time_qos_user_interactive ri_billed_system_time ri_serviced_system_time "
            "ri_logical_writes ri_lifetime_max_phys_footprint ri_instructions ri_cycles "
            "ri_billed_energy ri_serviced_energy ri_interval_max_phys_footprint ri_runnable_time"
        ).split()
    ]


_RUSAGE_INFO_V4 = 4


@dataclass
class ProcMem:
    rss: int                    # resident set size (bytes)
    phys_footprint: int         # what Activity Monitor calls "Memory"; includes Metal buffers
    lifetime_max_footprint: int # peak phys_footprint since process start
    diskio_bytesread: int       # bytes this process actually read from disk (page-cache hits excluded)


def proc_mem(pid: int | None = None) -> ProcMem:
    info = _RusageInfoV4()
    rc = _libproc.proc_pid_rusage(os.getpid() if pid is None else pid, _RUSAGE_INFO_V4, ctypes.byref(info))
    if rc != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    return ProcMem(
        rss=int(info.ri_resident_size),
        phys_footprint=int(info.ri_phys_footprint),
        lifetime_max_footprint=int(info.ri_lifetime_max_phys_footprint),
        diskio_bytesread=int(info.ri_diskio_bytesread),
    )


# --------------------------------------------------------------------------- run manifest
def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def git_state() -> dict:
    sha = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    diff = _git("diff", "HEAD") if sha else ""
    return {
        "sha": sha or "uncommitted",
        "dirty": bool(status),
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest()[:16] if diff else "",
    }


def _version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return ""


def hardware() -> dict:
    return {
        "model": sysctl_str("hw.model"),
        "chip": sysctl_str("machdep.cpu.brand_string"),
        "memsize_bytes": sysctl_int("hw.memsize"),
        "macos": platform.mac_ver()[0],
        "wired_limit_mb": wired_limit_mb(),
    }


def run_manifest(**extra) -> dict:
    """Everything G2 requires a benchmark/golden artifact to carry."""
    return {
        "hardware": hardware(),
        "git": git_state(),
        "versions": {p: _version(p) for p in ("mlx", "mlx-metal", "mlx-vlm", "numpy", "transformers")},
        "python": platform.python_version(),
        "swap_used_bytes_at_start": swap_used_bytes(),
        "memory_pressure_at_start": PRESSURE_NAMES.get(memory_pressure_level(), "unknown"),
        **extra,
    }


if __name__ == "__main__":
    print(json.dumps({**run_manifest(), "proc": asdict(proc_mem())}, indent=1))


def on_ac_power() -> bool:
    """True when the Mac runs on its charger (desktops always do). Unknown counts as battery."""
    import subprocess

    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "'AC Power'" in out
