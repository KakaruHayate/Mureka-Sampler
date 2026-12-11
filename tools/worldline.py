#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Thin ctypes wrapper around OpenUtau's Worldline vocoder (worldline.dll/.so).

OpenUtau (MIT) ships the Worldline C++ library as a prebuilt native library in
`runtimes/<rid>/native/worldline.dll`.  It is WORLD analysis/synthesis driven by
an explicit F0 contour: CheapTrick spectral envelope + aperiodicity, resynthesis
with time-stretch and F0 replacement.  Because the spectral envelope is kept,
formants do not move when the note is transposed or stretched -- this is the
"worldline 粗处理" used to build a reference take that is exactly as long as the
target.

The library is not vendored here; point `WORLDLINE_DLL` at it, or keep an
OpenUtau checkout under `_research/OpenUtau` (the research clone we used).
"""
import ctypes
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))


class AnalysisConfig(ctypes.Structure):
    _fields_ = [("fs", ctypes.c_int), ("hop_size", ctypes.c_int),
                ("fft_size", ctypes.c_int), ("f0_floor", ctypes.c_float),
                ("frame_ms", ctypes.c_double)]


def find_dll():
    cands = []
    env = os.environ.get("WORLDLINE_DLL")
    if env:
        cands.append(env)
    cands += [
        os.path.join(HERE, "worldline", "worldline.dll"),
        os.path.join(HERE, "worldline", "libworldline.so"),
        os.path.join(ROOT, "_research", "OpenUtau", "runtimes", "win-x64", "native", "worldline.dll"),
        os.path.join(ROOT, "_research", "OpenUtau", "runtimes", "linux-x64", "native", "libworldline.so"),
    ]
    for p in cands:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "worldline native library not found; set WORLDLINE_DLL (see module docstring)")


def _pd(a):
    return np.ascontiguousarray(a, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _pf(a):
    return np.ascontiguousarray(a, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class Worldline:
    """WORLD analysis / resynthesis with an explicit target F0."""

    def __init__(self, path=None):
        d = ctypes.CDLL(os.path.abspath(path or find_dll()))
        d.F0FrameCount.restype = ctypes.c_int
        d.F0FrameCount.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int]
        d.F0.restype = ctypes.c_int
        d.F0.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                         ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        d.InitAnalysisConfig.restype = None
        d.InitAnalysisConfig.argtypes = [ctypes.POINTER(AnalysisConfig), ctypes.c_int,
                                         ctypes.c_int, ctypes.c_int]
        d.WorldAnalysisF0In.restype = None
        d.WorldAnalysisF0In.argtypes = [ctypes.POINTER(AnalysisConfig),
                                        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_double),
                                        ctypes.POINTER(ctypes.c_double)]
        d.WorldSynthesisSampleCount.restype = ctypes.c_int
        d.WorldSynthesisSampleCount.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_int]
        d.WorldSynthesis.restype = ctypes.c_int
        d.WorldSynthesis.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int,
                                     ctypes.POINTER(ctypes.c_double), ctypes.c_bool, ctypes.c_int,
                                     ctypes.POINTER(ctypes.c_double), ctypes.c_bool, ctypes.c_int,
                                     ctypes.c_double, ctypes.c_int,
                                     ctypes.POINTER(ctypes.c_double),
                                     ctypes.POINTER(ctypes.c_double),
                                     ctypes.POINTER(ctypes.c_double),
                                     ctypes.POINTER(ctypes.c_double),
                                     ctypes.POINTER(ctypes.c_double)]
        self.d = d

    # ------------------------------------------------------------------ design
    @staticmethod
    def design(fs):
        hop = max(1, int(round(fs * 0.005)))       # 5 ms hop
        fft = 1024 if fs <= 32000 else 2048        # ~43 ms window
        return fft, hop

    # ---------------------------------------------------------------- analysis
    def analyze(self, samples, fs):
        fft, hop = self.design(fs)
        frame_ms = hop * 1000.0 / fs
        x = np.ascontiguousarray(samples, dtype=np.float32)
        cfg = AnalysisConfig()
        self.d.InitAnalysisConfig(ctypes.byref(cfg), fs, hop, fft)
        nf = self.d.F0FrameCount(len(x), fs, frame_ms, 1)      # 1 = harvest
        f0 = np.zeros(max(1, nf), dtype=np.float64)
        nf = self.d.F0(_pf(x), len(x), fs, frame_ms, 1, _pd(f0))
        f0 = f0[:nf]
        bins = fft // 2 + 1
        sp = np.zeros(nf * bins, dtype=np.float64)
        ap = np.zeros(nf * bins, dtype=np.float64)
        self.d.WorldAnalysisF0In(ctypes.byref(cfg), _pf(x), len(x), _pd(f0), nf,
                                 _pd(sp), _pd(ap))
        return f0, sp.reshape(nf, bins), ap.reshape(nf, bins), frame_ms, fft, hop

    # -------------------------------------------------------------- synthesis
    def synthesize(self, f0, sp, ap, fs, frame_ms, fft):
        nf = len(f0)
        n = self.d.WorldSynthesisSampleCount(nf, frame_ms, fs)
        y = np.zeros(max(1, n), dtype=np.float64)
        # gender / tension / breathiness / voicing are per-frame arrays.
        half = np.full(nf, 0.5, dtype=np.float64)
        voic = np.full(nf, 1.0, dtype=np.float64)
        self.d.WorldSynthesis(_pd(f0), nf, _pd(sp), False, sp.shape[1], _pd(ap), False, fft,
                              frame_ms, fs, _pd(y), _pd(half), _pd(half), _pd(half), _pd(voic))
        return y[:n].astype(np.float32)

    # ---------------------------------------------------------------- reshape
    def resynthesize(self, samples, fs, target_samples, target_hz=None, target_f0=None):
        """Analyze `samples` and resynthesize with a new length (and F0).

        Length is enforced exactly: the WORLD output is trimmed or zero-padded to
        `target_samples`.  Formants stay put because only F0 and the frame count
        change.
        """
        f0, sp, ap, frame_ms, fft, hop = self.analyze(samples, fs)
        target_samples = int(target_samples)
        nf = max(2, int(np.ceil((target_samples - 1) / float(hop))) + 1)
        idx = np.clip(np.round(np.linspace(0, len(f0) - 1, nf)).astype(int), 0, len(f0) - 1)
        sp2, ap2 = sp[idx], ap[idx]
        if target_f0 is not None:
            tf = np.asarray(target_f0, dtype=np.float64)
            f0t = np.interp(np.linspace(0, 1, nf), np.linspace(0, 1, len(tf)), tf)
        else:
            hz = float(target_hz) if target_hz else float(np.median(f0[f0 > 0]) or 200.0)
            f0t = np.full(nf, hz, dtype=np.float64)
        y = self.synthesize(f0t, sp2, ap2, fs, frame_ms, fft)
        if len(y) >= target_samples:
            y = y[:target_samples].copy()
        else:
            y = np.concatenate([y, np.zeros(target_samples - len(y), dtype=np.float32)])
        # de-click both edges (the mid part has no vanishing frames needed:
        # Worldline's own edge frames already settle)
        fo = min(len(y), int(0.003 * fs))
        if fo:
            y[:fo] *= np.linspace(0.0, 1.0, fo, dtype=np.float32)
            y[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
        return y.astype(np.float32)
