# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Does gsv.cpp's skip-first-step trick help? Compare skip 0/1 with cache on and off.

Baseline is skip=0 without cache. All runs share the tianchi prompt + music target and
the same noise, so differences are attributable to the sampling change alone.

Metrics (see bench/dbcache_sweep2.py for why):
  mel_cos   generated mel vs the baseline. Scale-invariant.
  wav_mel   log-mel cosine of the two waveforms. Phase-insensitive -> perceptual proxy.
  wav_cos   raw waveform cosine. Phase-sensitive, pessimistic; recorded for completeness.
"""
import os
import re
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "build", "svs", "svs_cli.exe")
MODEL = os.path.join(ROOT, "models", "svs-f16c.guq.gguf")
REF = os.path.join(ROOT, "build", "ref2_new")
OUT = os.path.join(ROOT, "build", "skip")

BASE = ["--model", MODEL,
        "--phoneset", os.path.join(REF, "phone_set.json"),
        "--prompt-meta", os.path.join(REF, "prompt_meta.json"),
        "--target-meta", os.path.join(REF, "target_meta.json"),
        "--prompt-wav", os.path.join(REF, "prompt_24k.wav"),
        "--backend", "Vulkan0", "--stage", "full",
        "--noise", os.path.join(REF, "noise.npy"),
        "--steps", "32", "--cfg", "3"]

HITS = re.compile(r"full=(\d+) cached=(\d+)")
DN = re.compile(r"denoise: \d+ steps in ([\d.]+) ms")
_MEL = torchaudio.transforms.MelSpectrogram(sample_rate=24000, n_fft=1920, hop_length=480,
                                            n_mels=128, power=2.0)


def cos(a, b):
    n = min(len(a), len(b))
    a = a[:n].astype(np.float64); b = b[:n].astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def logmel(x):
    return torch.log(_MEL(torch.from_numpy(np.ascontiguousarray(x.astype(np.float32)))
                          .unsqueeze(0)).clamp(min=1e-8)).numpy().ravel()


def run(tag, extra):
    mel_p = os.path.join(OUT, tag + ".f32")
    wav_p = os.path.join(OUT, tag + ".wav")
    r = subprocess.run([EXE] + BASE + extra + ["--out-mel", mel_p, "--out", wav_p],
                       capture_output=True, text=True, errors="replace")
    open(os.path.join(OUT, tag + ".log"), "w", encoding="utf-8").write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit("failed %s:\n%s" % (tag, (r.stdout + r.stderr)[-2000:]))
    h = HITS.search(r.stdout); d = DN.search(r.stdout)
    full, cached = (int(h.group(1)), int(h.group(2))) if h else (0, 0)
    return {"mel": np.fromfile(mel_p, dtype=np.float32),
            "wav": sf.read(wav_p, dtype="float32")[0],
            "hit": 100.0 * cached / max(1, full + cached) if full else 0.0,
            "dn": float(d.group(1)) if d else float("nan")}


def main():
    os.makedirs(OUT, exist_ok=True)
    cfgs = [
        ("skip0_nocache", []),
        ("skip1_nocache", ["--skip-steps", "1"]),
        ("skip0_cache", ["--cache"]),
        ("skip1_cache", ["--skip-steps", "1", "--cache"]),
    ]
    res = {}
    for tag, extra in cfgs:
        res[tag] = run(tag, extra)
        r = res[tag]
        print("  %-14s denoise=%6.0f ms  hits=%5.1f%%  samples=%d"
              % (tag, r["dn"], r["hit"], len(r["wav"])), flush=True)

    b = res["skip0_nocache"]
    bl = logmel(b["wav"])
    print("\n%-14s %10s %11s %10s %9s %8s"
          % ("config", "mel_cos", "wav_mel", "wav_cos", "denoise", "hits%"))
    for tag, _ in cfgs:
        r = res[tag]
        print("%-14s %10.7f %11.6f %10.5f %8.0f %7.1f"
              % (tag, cos(r["mel"], b["mel"]), cos(logmel(r["wav"]), bl),
                 cos(r["wav"], b["wav"]), r["dn"], r["hit"]))
    print("\n(denoise for skip=1 still reports 32 steps, but 1 of them is not evaluated)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
