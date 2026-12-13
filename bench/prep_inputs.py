# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Decode the official SoulX-Singer example prompt to the 24 kHz mono wav our CLI reads."""
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The SoulX-Singer checkout is external: it holds the weights and the example assets
# this repository does not redistribute. Point SOULX_SINGER_DIR at it.
REPO = os.environ.get("SOULX_SINGER_DIR", "")
if not REPO:
    raise SystemExit("set SOULX_SINGER_DIR to a SoulX-Singer checkout")
OUT = os.path.join(ROOT, "build", "bench")
os.makedirs(OUT, exist_ok=True)


def load_audio(path, sr=24000):
    data = sf.read(path, always_2d=True, dtype="float32")
    x = data[0]
    x = torch.from_numpy(x.T)  # (ch, n)
    if x.shape[0] > 1:
        x = x.mean(dim=0, keepdim=True)
    if int(data[1]) != sr:
        x = torchaudio.functional.resample(x, int(data[1]), sr)
    return x[0].numpy()


def main():
    src = os.path.join(REPO, "example", "audio", "zh_prompt.mp3")
    dst = os.path.join(OUT, "zh_prompt_24k.wav")
    y = load_audio(src)
    sf.write(dst, y, 24000, subtype="FLOAT")
    print("prompt src sr/dur:", sf.info(src).samplerate, sf.info(src).duration)
    print("wrote", dst, "samples", len(y), "dur %.3f s" % (len(y) / 24000))

    import json
    tgt = json.load(open(os.path.join(REPO, "example", "audio", "music.json"), encoding="utf-8"))
    gen_len = tgt[-1]["time"][1] / 1000.0
    print("target dur (from music.json): %.3f s" % gen_len)
    print("TOTAL audio for 1x RTF: %.3f s" % (len(y) / 24000 + gen_len))


if __name__ == "__main__":
    main()
