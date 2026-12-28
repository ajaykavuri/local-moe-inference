"""GPU energy from the chip's own counter, without sudo (Sprint 4 item 6).

    with EnergyMeter() as m: ...
    m.gpu_joules, m.seconds      # whole machine, not this process

On macOS 27 the CPU, Neural Engine and DRAM counters of the same group always read 0 without root, so they are not offered: those need
`sudo powermetrics` (scripts/h4_power.sh).

Reads the "Energy Model" group of IOReport, the source `powermetrics` uses. IOReport is a private macOS library: the names can change with a
macOS release, and the values are Apple's model of the chip, not a measurement at the wall. SSD, display and power supply are not included."""

from __future__ import annotations

import ctypes
import ctypes.util
import time

_UNIT = {"mJ": 1e-3, "uJ": 1e-6, "nJ": 1e-9, "J": 1.0}


def _libs():
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
    io = ctypes.CDLL("/usr/lib/libIOReport.dylib")
    p, i32, i64, u64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64
    for lib, name, res, args in (
        (cf, "CFStringCreateWithCString", p, [p, ctypes.c_char_p, ctypes.c_uint32]), (cf, "CFStringGetCString", ctypes.c_bool, [p, ctypes.c_char_p, i64, ctypes.c_uint32]),
        (cf, "CFDictionaryGetValue", p, [p, p]), (cf, "CFArrayGetCount", i64, [p]), (cf, "CFArrayGetValueAtIndex", p, [p, i64]), (cf, "CFRelease", None, [p]),
        (io, "IOReportCopyChannelsInGroup", p, [p, p, u64, u64, u64]), (io, "IOReportCreateSubscription", p, [p, p, ctypes.POINTER(p), u64, p]),
        (io, "IOReportCreateSamples", p, [p, p, p]), (io, "IOReportCreateSamplesDelta", p, [p, p, p]), (io, "IOReportChannelGetChannelName", p, [p]),
        (io, "IOReportChannelGetUnitLabel", p, [p]), (io, "IOReportSimpleGetIntegerValue", i64, [p, i32])):
        f = getattr(lib, name)
        f.restype, f.argtypes = res, args
    return cf, io


class EnergyMeter:
    def __init__(self):
        self.cf, self.io = _libs()
        g = self._str("Energy Model")
        self.ch = self.io.IOReportCopyChannelsInGroup(g, None, 0, 0, 0)
        self.cf.CFRelease(g)
        self.sub_ch = ctypes.c_void_p()
        self.sub = self.io.IOReportCreateSubscription(None, self.ch, ctypes.byref(self.sub_ch), 0, None) if self.ch else None
        if not self.sub:
            raise RuntimeError("the energy counters are not available on this macOS version")
        self._key = self._str("IOReportChannels")

    def _str(self, s):
        return self.cf.CFStringCreateWithCString(None, s.encode(), 0x08000100)

    def _py(self, ref) -> str:
        b = ctypes.create_string_buffer(256)
        return b.value.decode() if ref and self.cf.CFStringGetCString(ref, b, 256, 0x08000100) else ""

    def sample(self):
        return self.io.IOReportCreateSamples(self.sub, self.sub_ch, None)

    def channels(self, a, b) -> dict:
        """Every counter's joules between two samples. Releases both."""
        d = self.io.IOReportCreateSamplesDelta(a, b, None)
        arr, out = self.cf.CFDictionaryGetValue(d, self._key), {}
        for i in range(self.cf.CFArrayGetCount(arr)):
            c = self.cf.CFArrayGetValueAtIndex(arr, i)
            unit = self._py(self.io.IOReportChannelGetUnitLabel(c)).strip()
            if unit in _UNIT:
                name = self._py(self.io.IOReportChannelGetChannelName(c))
                out[name] = out.get(name, 0.0) + self.io.IOReportSimpleGetIntegerValue(c, 0) * _UNIT[unit]
        for r in (a, b, d):
            self.cf.CFRelease(r)
        return out

    def __enter__(self):
        self.t0, self._a = time.perf_counter(), self.sample()
        return self

    def __exit__(self, *exc):
        ch, self.seconds = self.channels(self._a, self.sample()), time.perf_counter() - self.t0
        self.gpu_joules = ch["GPU Energy"]
