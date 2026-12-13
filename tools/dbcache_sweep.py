# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Sweep DBCache parameters and report hit rate vs quality.

Quality is measured against a no-cache 32-step mel (the sampler's direct output),
so the number is about the cache alone, not the vocoder. Hit counts are
deterministic for a given noise file; only the timings wobble.
"""
import argparse
import itertools
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "build", "svs", "svs_cli.exe")
MODEL = os.path.join(ROOT, "models", "svs-f16.guq.gguf")
REF = os.path.join(ROOT, "build", "ref2")
OUT = os.path.join(ROOT, "build", "sweep")

BASE = [
    "--model", MODEL,
    "--phoneset", os.path.join(REF, "phone_set.json"),
    "--prompt-meta", os.path.join(REF, "prompt_meta.json"),
    "--target-meta", os.path.join(REF, "target_meta.json"),
    "--prompt-wav", os.path.join(REF, "prompt_24k.wav"),
    "--backend", "Vulkan0",
    "--stage", "denoise",
    "--noise", os.path.join(REF, "noise.npy"),
    "--steps", "32",
    "--cfg", "3",
]

HITS = re.compile(r"full=(\d+) cached=(\d+)")
TIMING = re.compile(r"denoise: \d+ steps in ([\d.]+) ms")


def run(extra, mel_path, log_path):
    args = [EXE] + BASE + extra + ["--out-mel", mel_path]
    r = subprocess.run(args, capture_output=True, text=True, errors="replace")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(r.stdout)
        f.write(r.stderr)
    if r.returncode != 0:
        raise SystemExit("run failed: %s\n%s" % (" ".join(extra),
                                                 (r.stdout + r.stderr)[-2000:]))
    m = HITS.search(r.stdout)
    full, cached = (int(m.group(1)), int(m.group(2))) if m else (-1, -1)
    tm = TIMING.search(r.stdout)
    ms = float(tm.group(1)) if tm else float("nan")
    return full, cached, ms


def cosine(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def grid(s, cast):
    return [cast(x) for x in s.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-mel", default=os.path.join(OUT, "ref_nocache.f32"))
    ap.add_argument("--thresholds", default="0.15")
    ap.add_argument("--maxcont", default="3")
    ap.add_argument("--warmups", default="4")
    ap.add_argument("--fns", default="2")
    ap.add_argument("--accums", default="0")
    ap.add_argument("--downsamples", default="4")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)

    if not os.path.exists(a.ref_mel):
        print("== building no-cache reference ==", flush=True)
        run([], a.ref_mel, os.path.join(OUT, "ref.log"))
    ref = np.fromfile(a.ref_mel, dtype=np.float32)
    print("reference mel: %d floats" % ref.size, flush=True)

    rows = []
    for th, mc, wu, fn, acc, ds in itertools.product(
            grid(a.thresholds, float), grid(a.maxcont, int), grid(a.warmups, int),
            grid(a.fns, int), grid(a.accums, float), grid(a.downsamples, int)):
        tag = "t%.2f_mc%d_wu%d_fn%d_a%.3f_ds%d" % (th, mc, wu, fn, acc, ds)
        mel_path = os.path.join(OUT, tag + ".f32")
        full, cached, ms = run(
            ["--cache", "--cache-threshold", "%.4f" % th,
             "--cache-max-cont", str(mc), "--cache-warmup", str(wu),
             "--cache-fn", str(fn), "--cache-max-accum", "%.4f" % acc,
             "--cache-downsample", str(ds)],
            mel_path, os.path.join(OUT, tag + ".log"))
        gen = np.fromfile(mel_path, dtype=np.float32)
        cos = cosine(gen, ref) if gen.size == ref.size else float("nan")
        hit = 100.0 * cached / max(1, full + cached)
        rows.append((th, mc, wu, fn, acc, ds, hit, cos, ms))
        print("  thr=%.2f mc=%-3d acc=%.3f ds=%d wu=%d fn=%d  hits=%5.1f%%  cos=%.6f  %6.0f ms"
              % (th, mc, acc, ds, wu, fn, hit, cos, ms), flush=True)

    print("\n== sorted by hit rate ==")
    print("%6s %5s %6s %4s %8s %11s %9s" % ("thr", "mc", "accum", "ds", "hits%", "cosine", "ms"))
    for r in sorted(rows, key=lambda x: -x[6]):
        print("%6.2f %5d %6.3f %4d %7.1f%% %11.7f %9.0f"
              % (r[0], r[1], r[4], r[5], r[6], r[7], r[8]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
