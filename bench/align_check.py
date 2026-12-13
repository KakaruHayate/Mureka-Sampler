# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Sanity + lag-aligned comparison for the same-mel vocoder check.

Our vocoder emits one frame fewer for the same input (T-1 vs T frames), so a plain
elementwise cosine can collapse if the two are also offset. Cross-correlate to find
the lag, and check the aligned cosine. Also verifies that the --mel-in path
reproduces the benchmark output (same mel, same vocoder -> should be ~1.0).
"""
import os

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUT = os.path.join(ROOT, "build", "bench")


def load(n):
    d, _ = sf.read(os.path.join(OUT, n + ".wav"), dtype="float32")
    return d


def wcos(x, y):
    n = min(len(x), len(y))
    return float(np.dot(x[:n], y[:n]) / (np.linalg.norm(x[:n]) * np.linalg.norm(y[:n]) + 1e-30))


def best_lag(x, y, max_lag=4096):
    """Return (lag, cosine at that lag). Positive lag means y is delayed."""
    n = min(len(x), len(y)) - max_lag
    a = x[:n]
    res = []
    for lag in range(-max_lag, max_lag + 1, 1):
        b = y[max_lag + lag: max_lag + lag + n] if lag >= 0 else y[max_lag + lag: max_lag + lag + n]
        if len(b) != n:
            continue
        res.append((lag, float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))))
    return max(res, key=lambda t: t[1])


# 1. same mel + same vocoder should reproduce the benchmark wav
for name, ref in [("mel_on", "out_ggml_cache_on"), ("mel_off", "out_ggml_cache_off")]:
    a = load("ggmlvoc_full_" + name)
    b = load(ref)
    print("%-8s our voc via --mel-in vs benchmark wav: len %d/%d  cos=%.6f"
          % (name, len(a), len(b), wcos(a, b)))

# 2. same mel, two vocoders: aligned and unaligned
for name in ["mel_on", "mel_off"]:
    a = load("ggmlvoc_full_" + name)
    b = load("torchvoc_" + name)
    lag, c = best_lag(a, b)
    print("%-8s our voc vs torch voc: len %d/%d  raw_cos=%.5f  best_lag=%d  aligned_cos=%.6f"
          % (name, len(a), len(b), wcos(a, b), lag, c))
