# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Is skip-first-step "cleaner"? Measure distance to a high-step reference.

mel_cos against the 32-step baseline only says the outputs differ, not which is better.
Use a 64-step run (no skip, 2x the integration) as pseudo-ground-truth and see which of
the 32-step variants lands closer to it. Timings are interleaved over 2 rounds because
this box throttles under sustained load and the sequential ordering was misleading.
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
        "--noise", os.path.join(REF, "noise.npy"), "--cfg", "3"]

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


def run(tag, extra, dump=True):
    mel_p = os.path.join(OUT, tag + ".f32")
    wav_p = os.path.join(OUT, tag + ".wav")
    r = subprocess.run([EXE] + BASE + extra + ["--out-mel", mel_p, "--out", wav_p],
                       capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        raise SystemExit("failed %s:\n%s" % (tag, (r.stdout + r.stderr)[-2000:]))
    d = DN.search(r.stdout)
    return {"mel": np.fromfile(mel_p, dtype=np.float32),
            "wav": sf.read(wav_p, dtype="float32")[0],
            "dn": float(d.group(1)) if d else float("nan")}


def main():
    os.makedirs(OUT, exist_ok=True)
    print("== pseudo-ground-truth: 64 steps, no skip, no cache ==", flush=True)
    truth = run("truth64", ["--steps", "64"])
    tl = logmel(truth["wav"])
    print("   denoise %.0f ms" % truth["dn"], flush=True)

    cfgs = [("s32_skip0", ["--steps", "32"]),
            ("s32_skip1", ["--steps", "32", "--skip-steps", "1"]),
            ("s33_skip1", ["--steps", "33", "--skip-steps", "1"]),   # same compute as s32_skip0
            ("s64_skip1", ["--steps", "64", "--skip-steps", "1"])]

    # timing: interleave 2 rounds
    print("\n== timings (interleaved, 2 rounds) ==\n", flush=True)
    times = {t: [] for t, _ in cfgs}
    for rnd in range(2):
        for tag, extra in cfgs:
            d = run(tag, extra, dump=(rnd == 0))
            times[tag].append(d["dn"])
            if rnd == 0:
                globals()["res_" + tag] = d
            print("  round%d %-10s denoise=%6.0f ms" % (rnd, tag, d["dn"]), flush=True)

    print("\n%-11s %12s %11s %10s %9s"
          % ("config", "mel_vs_truth", "wavmel_truth", "denoise", "vs 32/0"))
    base_dn = min(times["s32_skip0"])
    for tag, _ in cfgs:
        d = globals()["res_" + tag]
        print("%-11s %12.7f %11.6f %8.0f ms %8.2fx"
              % (tag, cos(d["mel"], truth["mel"]), cos(logmel(d["wav"]), tl),
                 min(times[tag]), base_dn / min(times[tag])))
    print("\ncloser to the 64-step truth = better. compare rows s32_skip0 vs s32_skip1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
