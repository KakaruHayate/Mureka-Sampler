# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Characterise the cache-on mel error: systematic bias or localized glitches?

The cached path measurably quiets the output (waveform rms 0.077 vs 0.092 through
the reference vocoder). A uniform scale would point at a missing normalisation in
the cached path; per-frame spikes would point at the TaylorSeer extrapolation.
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUT = os.path.join(ROOT, "build", "bench")
T, N = 2548, 128

on = np.fromfile(OUT + r"\mel_on.f32", dtype=np.float32).reshape(T, N)
off = np.fromfile(OUT + r"\mel_off.f32", dtype=np.float32).reshape(T, N)
d = on - off

print("global   on: mean %+.4f std %.4f | off: mean %+.4f std %.4f"
      % (on.mean(), on.std(), off.mean(), off.std()))
print("delta    mean %+.4f std %.4f  (mean/std = %+.3f => systematic bias)"
      % (d.mean(), d.std(), d.mean() / d.std()))

# per-frame bias: does it drift over the 32 steps' worth of frames?
fr = d.mean(axis=1)
print("\nper-frame mean delta: min %+.4f  p25 %+.4f  p50 %+.4f  p75 %+.4f  max %+.4f"
      % (fr.min(), np.percentile(fr, 25), np.percentile(fr, 50), np.percentile(fr, 75), fr.max()))

# how much of the total error is the uniform offset vs the residual?
resid = d - d.mean()
print("total L2 %d  uniform-offset L2 %d  residual L2 %d  => offset share %.1f%%"
      % (np.linalg.norm(d), np.linalg.norm(np.full_like(d, d.mean())), np.linalg.norm(resid),
         100 * np.linalg.norm(np.full_like(d, d.mean())) / np.linalg.norm(d)))

# localized spikes
mag = np.abs(d).max(axis=1)
print("\nper-frame max|delta|: p50 %.3f  p90 %.3f  p99 %.3f  max %.3f" %
      tuple(float(np.percentile(mag, p)) for p in (50, 90, 99, 100)))
print("frames with max|delta| > 0.5: %d / %d (%.1f%%)"
      % ((mag > 0.5).sum(), T, 100.0 * (mag > 0.5).mean()))

# is the drift grouped in time (e.g. right after a full step)?
print("\nper-frame mean delta, first/last 10 frames:")
print("  first:", np.round(fr[:10], 3))
print("  last :", np.round(fr[-10:], 3))
