# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""DBCache sweep against the corrected reference setup, with perceptual metrics.

Rebuilt after the iSTFT/frame-count fixes: the old sweep compared against build/ref2,
whose dumps were one frame too long, and it judged quality by mel cosine alone.

Metrics reported per configuration:
  mel_cos   cosine of the generated mel against the no-cache run (scale-invariant, so a
            uniform loudness change does not count against it -- which is right, since
            DBCache's slight level drop is known to be inaudible)
  wav_cos   raw waveform cosine -- phase-sensitive and pessimistic; recorded for
            completeness only
  wav_mel   cosine of the log-mel spectrogram of the two waveforms. Phase-insensitive,
            so this is the closest thing here to a perceptual measure.

One `--stage full` run per configuration yields both the mel and the wav.

Run with the venv python (needs torch/torchaudio for the log-mel):
  build\\venv-soulx\\Scripts\\python.exe bench\\dbcache_sweep2.py
"""
import argparse
import itertools
import json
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
OUT = os.path.join(ROOT, "build", "sweep2")

BASE = [
    "--model", MODEL,
    "--phoneset", os.path.join(REF, "phone_set.json"),
    "--prompt-meta", os.path.join(REF, "prompt_meta.json"),
    "--target-meta", os.path.join(REF, "target_meta.json"),
    "--prompt-wav", os.path.join(REF, "prompt_24k.wav"),
    "--backend", "Vulkan0",
    "--stage", "full",
    "--noise", os.path.join(REF, "noise.npy"),
    "--steps", "32",
    "--cfg", "3",
]

HITS = re.compile(r"full=(\d+) cached=(\d+)")
TIMING = re.compile(r"denoise: \d+ steps in ([\d.]+) ms")

_MEL = torchaudio.transforms.MelSpectrogram(sample_rate=24000, n_fft=1920, hop_length=480,
                                            n_mels=128, power=2.0)


def cos(a, b):
    n = min(len(a), len(b))
    a = a[:n].astype(np.float64); b = b[:n].astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def logmel(x):
    m = _MEL(torch.from_numpy(np.ascontiguousarray(x.astype(np.float32))).unsqueeze(0))
    return torch.log(m.clamp(min=1e-8)).numpy().ravel()


def run(tag, extra):
    mel_p = os.path.join(OUT, tag + ".f32")
    wav_p = os.path.join(OUT, tag + ".wav")
    log_p = os.path.join(OUT, tag + ".log")
    r = subprocess.run([EXE] + BASE + extra + ["--out-mel", mel_p, "--out", wav_p],
                       capture_output=True, text=True, errors="replace")
    open(log_p, "w", encoding="utf-8").write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit("failed %s:\n%s" % (tag, (r.stdout + r.stderr)[-2000:]))
    m = np.fromfile(mel_p, dtype=np.float32)
    w = sf.read(wav_p, dtype="float32")[0]
    hit = HITS.search(r.stdout)
    full, cached = (int(hit.group(1)), int(hit.group(2))) if hit else (0, 0)
    tm = TIMING.search(r.stdout)
    return {
        "mel": m, "wav": w,
        "hit_pct": 100.0 * cached / max(1, full + cached) if full else 0.0,
        "denoise_ms": float(tm.group(1)) if tm else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accums", default="0.05,0.10,0.15,0.20")
    ap.add_argument("--maxcont", default="12")
    ap.add_argument("--out", default=os.path.join(OUT, "results.json"))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    print("== baseline: no cache ==", flush=True)
    base = run("nocache", [])
    base_mel, base_wav = base["mel"], base["wav"]
    base_lm = logmel(base_wav)
    print("   frames=%d  samples=%d  denoise=%.0f ms"
          % (len(base_mel) // 128, len(base_wav), base["denoise_ms"]), flush=True)

    rows = []
    for acc, mc in itertools.product([float(x) for x in a.accums.split(",")],
                                     [int(x) for x in a.maxcont.split(",")]):
        tag = "acc%.3f_mc%d" % (acc, mc)
        d = run(tag, ["--cache", "--cache-max-accum", "%.4f" % acc,
                      "--cache-max-cont", str(mc)])
        r = {
            "accum": acc, "maxcont": mc,
            "hit_pct": d["hit_pct"],
            "mel_cos": cos(d["mel"], base_mel),
            "wav_cos": cos(d["wav"], base_wav),
            "wav_mel": cos(logmel(d["wav"]), base_lm),
            "denoise_ms": d["denoise_ms"],
        }
        rows.append(r)
        print("  accum=%.2f mc=%-3d hits=%5.1f%%  mel_cos=%.7f  wav_mel=%.6f  wav_cos=%.5f  %6.0f ms"
              % (acc, mc, r["hit_pct"], r["mel_cos"], r["wav_mel"], r["wav_cos"], r["denoise_ms"]),
              flush=True)

    print("\n%6s %5s %8s %12s %10s %9s %9s"
          % ("accum", "mc", "hits%", "mel_cos", "wav_mel", "wav_cos", "denoise"))
    for r in sorted(rows, key=lambda x: -x["hit_pct"]):
        print("%6.2f %5d %7.1f%% %12.7f %10.6f %9.5f %8.0f"
              % (r["accum"], r["maxcont"], r["hit_pct"], r["mel_cos"], r["wav_mel"],
                 r["wav_cos"], r["denoise_ms"]))
    json.dump({"nocache": {"frames": len(base_mel) // 128, "samples": len(base_wav),
                           "denoise_ms": base["denoise_ms"]}, "rows": rows},
              open(a.out, "w"), indent=2)
    print("\nwrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
