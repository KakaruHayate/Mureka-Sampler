#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""BS.1770 loudness measurement / normalization for sampler output.

We follow Kakaruhayate/LoudnessProcess (MIT) for the measurement and limiter
math: ITU-R BS.1770-4 K-weighting, gated integrated loudness (LKFS), oversampled
true-peak detection and a look-ahead true-peak limiter.  The dataset-level
pitch-dependent gain of that tool is not needed here -- a reference take is a
single item, so we need only a constant gain + a true-peak limiter.

Why: the sampler's reference ("prompt") has to sit at the loudness the backend
was trained on.  The official SoulX example prompt measures -20.7 LUFS; our own
prompt used to be peak-normalized to about -14 LUFS (and each syllable was
individually RMS-normalized, which flattened the dynamics).  Normalizing the
finished prompt to the reference loudness in one go keeps the dynamics of the
samples and puts the model in-distribution.
"""
import math

import numpy as np
from scipy.signal import lfilter, resample_poly
from scipy.ndimage import minimum_filter1d

__all__ = ["k_weight", "integrated_loudness", "lufs", "true_peak_db",
           "true_peak_limit", "normalize", "read_wav", "write_wav16"]


# ------------------------------------------------------------------------ I/O
def read_wav(path):
    """Minimal RIFF reader: PCM8/16/24/32, IEEE float32, WAVE_FORMAT_EXTENSIBLE."""
    raw = open(path, "rb").read()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("not a wav: %s" % path)
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4]
        sz = int.from_bytes(raw[pos + 4:pos + 8], "little")
        body = raw[pos + 8:pos + 8 + sz]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            data = body
        pos += 8 + sz + (sz & 1)
    if fmt is None or data is None:
        raise ValueError("bad wav: %s" % path)
    tag = int.from_bytes(fmt[0:2], "little")
    ch = int.from_bytes(fmt[2:4], "little")
    sr = int.from_bytes(fmt[4:8], "little")
    bits = int.from_bytes(fmt[14:16], "little")
    if tag == 0xFFFE and len(fmt) >= 26:
        tag = int.from_bytes(fmt[24:26], "little")
    if tag == 3 and bits == 32:
        x = np.frombuffer(data, dtype="<f4").astype(np.float64)
    elif tag == 1 and bits == 16:
        x = np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0
    elif tag == 1 and bits == 24:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - (1 << 24), v)
        x = v.astype(np.float64) / 8388608.0
    elif tag == 1 and bits == 32:
        x = np.frombuffer(data, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError("unsupported wav fmt tag=%d bits=%d" % (tag, bits))
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return sr, x


def write_wav16(path, fs, x):
    import wave
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes((x * 32767.0).astype("<i2").tobytes())


# ------------------------------------------------------------------ K-weighting
def _k_weighting_coeffs(fs):
    """Stage-1 high shelf + stage-2 RLB high-pass (BS.1770-4), any sample rate."""
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = np.tan(np.pi * f0 / fs)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b1 = np.array([(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0,
                   (Vh - Vb * K / Q + K * K) / a0])
    a1 = np.array([1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0])
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = np.tan(np.pi * f0 / fs)
    d = 1.0 + K / Q + K * K
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, 2.0 * (K * K - 1.0) / d, (1.0 - K / Q + K * K) / d])
    return (b1, a1), (b2, a2)


def k_weight(x, fs):
    (b1, a1), (b2, a2) = _k_weighting_coeffs(fs)
    return lfilter(b2, a2, lfilter(b1, a1, x))


def _blocks(z_ms, block, hop):
    n = len(z_ms)
    if n < block:
        return np.array([z_ms.mean()]) if n else np.array([])
    nblk = 1 + (n - block) // hop
    c = np.concatenate(([0.0], np.cumsum(z_ms)))
    idx = np.arange(nblk) * hop
    return (c[idx + block] - c[idx]) / block


def _lufs_of_ms(ms):
    return -0.691 + 10.0 * np.log10(np.maximum(ms, 1e-30))


def integrated_loudness(z_ms, fs):
    """Gated integrated loudness (LKFS) per BS.1770-4."""
    ms = _blocks(z_ms, int(round(0.400 * fs)), int(round(0.100 * fs)))
    if ms.size == 0:
        return -np.inf
    l = _lufs_of_ms(ms)
    keep = l > -70.0
    if not keep.any():
        return -np.inf
    rel = _lufs_of_ms(ms[keep].mean()) - 10.0
    keep2 = keep & (l > rel)
    if not keep2.any():
        return -np.inf
    return float(_lufs_of_ms(ms[keep2].mean()))


def lufs(x, fs):
    """Integrated loudness of a waveform (mono or channels are averaged)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    z = k_weight(x, fs)
    return integrated_loudness(z * z, fs)


# ------------------------------------------------------------------- true peak
def true_peak_db(x, fs, oversample=4, block=1 << 18):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return -np.inf
    ov, peak = 4096, 0.0
    for s0 in range(0, n, block):
        s1 = min(n, s0 + block)
        a, b = max(0, s0 - ov), min(n, s1 + ov)
        y = resample_poly(x[a:b], oversample, 1)
        h = ov * oversample
        seg = y[h:len(y) - h] if len(y) > 2 * h else y
        if seg.size:
            peak = max(peak, float(np.max(np.abs(seg))))
    return 20.0 * np.log10(max(peak, 1e-12))


def true_peak_limit(x, fs, ceiling_db=-2.0, lookahead=0.012, release=0.200,
                    oversample=4):
    """Look-ahead true-peak limiter (gain computed oversampled, applied at fs)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x, 0.0
    mono = x if x.ndim == 1 else x.max(axis=1)
    ceil = 10 ** (ceiling_db / 20.0)
    y = np.abs(resample_poly(mono, oversample, 1))
    g_req = np.minimum(1.0, ceil / np.maximum(y, 1e-12))
    if g_req.min() >= 1.0:
        return x, 0.0
    la = max(1, int(round(lookahead * fs * oversample)))
    g_min = minimum_filter1d(g_req, size=2 * la + 1, mode="nearest")
    a = math.exp(-1.0 / max(1.0, release * fs * oversample))
    g_rel = lfilter([1 - a], [1, -a], g_min, zi=[a * g_min[0]])[0]
    g = np.minimum(g_min, g_rel)
    n = len(mono)
    m = len(g) // oversample
    if m == 0:
        return x, 0.0
    g_base = g[:m * oversample].reshape(m, oversample).min(axis=1)
    if m < n:
        g_base = np.concatenate([g_base, np.full(n - m, g_base[-1])])
    g_apply = g_base[:n]
    out = x * (g_apply[:, None] if x.ndim > 1 else g_apply)
    return out, 20.0 * math.log10(max(float(g_apply.min()), 1e-9))


# --------------------------------------------------------------- normalization
def normalize(x, fs, target_lufs=-20.7, tp_max=-2.0, no_limiter=False):
    """Constant-gain normalization to target LKFS + true-peak limiter.

    Returns (signal, info) where info has measured/after loudness, applied gain
    and the limiter's worst gain reduction (dB).
    """
    x = np.asarray(x, dtype=np.float64)
    measured = lufs(x, fs)
    if not np.isfinite(measured):
        return x.astype(np.float32), {"measured_lufs": measured, "gain_db": 0.0}
    gain_db = float(target_lufs - measured)
    y = x * (10.0 ** (gain_db / 20.0))
    lim_db = 0.0
    if not no_limiter:
        y, lim_db = true_peak_limit(y, fs, ceiling_db=tp_max)
    info = {"measured_lufs": round(float(measured), 2),
            "gain_db": round(gain_db, 2),
            "limiter_db": round(float(lim_db), 2),
            "out_lufs": round(float(lufs(y, fs)), 2),
            "out_tp_db": round(float(true_peak_db(y, fs)), 2)}
    return y.astype(np.float32), info
