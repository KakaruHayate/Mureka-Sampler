#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Normalize sampler output / prompt audio to a target loudness (BS.1770).

The inference service returns float WAV without any level handling; the model's
output level follows the prompt.  This tool does the one thing the sampler needs
at the very end: a constant gain to the target integrated loudness plus a
true-peak limiter (same measurement/limiter as Kakaruhayate/LoudnessProcess).

Usage:
    python tools/normalize_loudness.py --in out/song.wav --out out/song_norm.wav \
        --target-lufs -16 --tp-max -1.5
    python tools/normalize_loudness.py --glob "out/phase2/demo/audio/*.wav" \
        --out-dir out/phase2/demo/audio_norm --target-lufs -16
"""
import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loudness  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--in", dest="single", help="one input wav")
    src.add_argument("--glob", help="glob pattern (recursive with **)")
    ap.add_argument("--out", help="output path (single input)")
    ap.add_argument("--out-dir", help="output directory (glob input)")
    ap.add_argument("--target-lufs", type=float, default=-16.0)
    ap.add_argument("--tp-max", type=float, default=-1.5)
    ap.add_argument("--no-limiter", action="store_true")
    args = ap.parse_args(argv)

    if args.single:
        jobs = [(args.single, args.out or (os.path.splitext(args.single)[0] + "_norm.wav"))]
    else:
        files = sorted(glob.glob(args.glob, recursive=True))
        if not args.out_dir:
            raise SystemExit("--glob needs --out-dir")
        os.makedirs(args.out_dir, exist_ok=True)
        jobs = [(f, os.path.join(args.out_dir, os.path.basename(f))) for f in files]

    for src_path, dst_path in jobs:
        sr, x = loudness.read_wav(src_path)
        y, info = loudness.normalize(x, sr, target_lufs=args.target_lufs,
                                     tp_max=args.tp_max, no_limiter=args.no_limiter)
        os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
        loudness.write_wav16(dst_path, sr, y)
        print("%-48s -> %-40s  %s LUFS -> %.1f LUFS  TP %.1f  limiter %.1f dB"
              % (os.path.basename(src_path), os.path.basename(dst_path),
                 info.get("measured_lufs"), info.get("out_lufs"),
                 info.get("out_tp_db", 0.0), info.get("limiter_db", 0.0)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
