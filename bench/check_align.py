# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Measure the true sample offset between our iSTFT and the reference vocoder.

Same mel into both vocoders, then FFT cross-correlation (not the broken slice scan used
earlier) to find the lag and the cosine at that lag. A non-zero lag means the trim offset
in our overlap-add is wrong, not just the output length.
"""
import os

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUT = os.path.join(ROOT, "build", "bench")


def load(n):
    d, _ = sf.read(os.path.join(OUT, n + ".wav"), dtype="float32")
    return d.astype(np.float64)


def xcorr_lag(a, b, max_lag=20000):
    """positive lag => b is delayed relative to a."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b) + 2 * max_lag)))
    fa = np.fft.rfft(a, n)
    fb = np.fft.rfft(b, n)
    cc = np.fft.irfft(fa * np.conj(fb), n)
    cc = np.concatenate((cc[-(max_lag + 1):], cc[:max_lag + 1]))
    lags = np.arange(-max_lag, max_lag + 1)
    k = int(np.argmax(cc))
    return int(lags[k]), float(cc[k] / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def cos_at(a, b, lag):
    """cosine with b shifted by `lag` (b delayed => start b later)."""
    if lag >= 0:
        a2, b2 = a, b[lag:]
    else:
        a2, b2 = a[-lag:], b
    n = min(len(a2), len(b2))
    a2, b2 = a2[:n], b2[:n]
    return float(np.dot(a2, b2) / (np.linalg.norm(a2) * np.linalg.norm(b2) + 1e-30))


for tag in ("mel_on", "mel_off"):
    pa = os.path.join(OUT, "ggmlvoc_full_%s.wav" % tag)
    pb = os.path.join(OUT, "torchvoc_%s.wav" % tag)
    if not (os.path.exists(pa) and os.path.exists(pb)):
        print("skip", tag)
        continue
    a, b = load("ggmlvoc_full_" + tag), load("torchvoc_" + tag)
    lag, pk = xcorr_lag(a, b)
    print("%-8s ours=%d torch=%d  delta=%d (%.2f hops)" % (tag, len(a), len(b), len(a) - len(b),
                                                           (len(a) - len(b)) / 480))
    print("         best lag=%d samples (%.2f hops)  raw_cos=%.5f  aligned_cos=%.6f"
          % (lag, lag / 480, cos_at(a, b, 0), cos_at(a, b, lag)))
