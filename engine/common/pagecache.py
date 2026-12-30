"""Evict a file's pages from the macOS unified buffer cache without root.

msync(MS_INVALIDATE|MS_SYNC) on a read-only MAP_SHARED mapping drops the clean cached pages for
that range (measured: re-read falls from ~8 GB/s warm back to ~3.7 GB/s SSD speed). Used to
produce honest COLD-cache benchmark runs (`sudo purge` is not available to the harness).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
_libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
PROT_READ, MAP_SHARED, MS_INVALIDATE, MS_SYNC = 0x1, 0x1, 0x2, 0x10
_MAP_FAILED = ctypes.c_void_p(-1).value
WINDOW = 1 << 30


def evict_range(path: str | Path, start: int, nbytes: int) -> None:
    """Evict the cached pages covering [start, start+nbytes) of one file."""
    page = os.sysconf("SC_PAGE_SIZE")
    lo = (start // page) * page
    fd = os.open(path, os.O_RDONLY)
    try:
        hi = min(start + nbytes, os.fstat(fd).st_size)
        for off in range(lo, hi, WINDOW):
            n = min(WINDOW, hi - off)
            p = _libc.mmap(None, n, PROT_READ, MAP_SHARED, fd, off)
            if p in (None, _MAP_FAILED):
                raise OSError(ctypes.get_errno(), f"mmap {path}@{off}")
            try:
                if _libc.msync(p, n, MS_INVALIDATE | MS_SYNC) != 0:
                    raise OSError(ctypes.get_errno(), f"msync {path}@{off}")
            finally:
                _libc.munmap(p, n)
    finally:
        os.close(fd)


def evict_file(path: str | Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        for off in range(0, size, WINDOW):
            n = min(WINDOW, size - off)
            p = _libc.mmap(None, n, PROT_READ, MAP_SHARED, fd, off)
            if p in (None, _MAP_FAILED):
                raise OSError(ctypes.get_errno(), f"mmap {path}@{off}")
            try:
                if _libc.msync(p, n, MS_INVALIDATE | MS_SYNC) != 0:
                    raise OSError(ctypes.get_errno(), f"msync {path}@{off}")
            finally:
                _libc.munmap(p, n)
    finally:
        os.close(fd)


def evict_checkpoint(ckpt: str | Path) -> None:
    for p in sorted(Path(ckpt).glob("*.safetensors")):
        evict_file(p)
