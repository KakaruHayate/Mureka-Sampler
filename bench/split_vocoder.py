# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Decisive vocoder-vs-mel split for the cache on/off difference.

mel_on and mel_off are our DiT outputs from the SAME noise, so any difference
between them is purely the cache's doing. Vocoding both with the REFERENCE (torch)
vocoder removes our vocoder from the loop:

  * torch_voc(mel_on) vs torch_voc(mel_off) ~= our vocoder's on/off difference
        -> the mel (DiT/cache) is responsible, not the vocoder
  * big gap between the two vocoders on the SAME mel
        -> our vocoder is the problem

Lengths are trimmed to the common minimum before comparing (our vocoder emits one
frame fewer for the same input, and the two paths can differ by a partial frame).
"""
import os
import sys

import numpy as np
import soundfile as sf
import torch

# The SoulX-Singer checkout is external: it holds the weights and the example assets
# this repository does not redistribute. Point SOULX_SINGER_DIR at it.
REPO = os.environ.get("SOULX_SINGER_DIR", "")
if not REPO:
    raise SystemExit("set SOULX_SINGER_DIR to a SoulX-Singer checkout")
OUT = os.path.join(ROOT, "build", "bench")
sys.path.insert(0, REPO)

from soulxsinger.models.soulxsinger import SoulXSinger           # noqa: E402
from soulxsinger.utils.file_utils import load_config             # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

T, N_MELS = 2548, 128


def wcos(x, y):
    n = min(len(x), len(y))
    return float(np.dot(x[:n], y[:n]) / (np.linalg.norm(x[:n]) * np.linalg.norm(y[:n]) + 1e-30))


def build(cfg):
    m = SoulXSinger(cfg).to("cuda")
    ck = torch.load(os.path.join(REPO, "pretrained_models", "SoulX-Singer", "model.pt"),
                    weights_only=False, map_location="cpu")
    m.load_state_dict(ck["state_dict"], strict=True)
    m.half(); m.mel.float(); m.eval(); m.to("cuda")
    return m


def main():
    cfg = load_config(os.path.join(REPO, "soulxsinger", "config", "soulxsinger.yaml"))
    model = build(cfg)
    dt = next(model.vocoder.parameters()).dtype
    print("torch model loaded", flush=True)

    outs = {}
    for name in ["mel_on", "mel_off"]:
        a = np.fromfile(os.path.join(OUT, name + ".f32"), dtype=np.float32).reshape(T, N_MELS)
        x = torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(0).transpose(1, 2).to("cuda").to(dt)
        with torch.no_grad():
            y = model.vocoder(x).float().squeeze().cpu().numpy()
        p = os.path.join(OUT, "torchvoc_%s.wav" % name)
        sf.write(p, y, 24000, subtype="FLOAT")
        outs["torch_" + name] = y
        print("  torch voc(%s): %d samples (%.3f s) peak %.4f rms %.4f"
              % (name, len(y), len(y) / 24000, abs(y).max(), (y ** 2).mean() ** 0.5), flush=True)

    for name in ["mel_on", "mel_off"]:
        p = os.path.join(OUT, "ggmlvoc_full_%s.wav" % name)
        if os.path.exists(p):
            outs["ggml_" + name] = sf.read(p, dtype="float32")[0]

    print("\n-- cache on/off through the REFERENCE vocoder (pure mel difference) --")
    if "torch_mel_on" in outs and "torch_mel_off" in outs:
        print("  wave_cos=%.5f" % wcos(outs["torch_mel_on"], outs["torch_mel_off"]))
    print("\n-- our vocoder on the same two mels (benchmark wavs) --")
    on = sf.read(os.path.join(OUT, "out_ggml_cache_on.wav"), dtype="float32")[0]
    off = sf.read(os.path.join(OUT, "out_ggml_cache_off.wav"), dtype="float32")[0]
    print("  wave_cos=%.5f" % wcos(on, off))

    print("\n-- same mel, our vocoder vs reference vocoder --")
    for name in ["mel_on", "mel_off"]:
        k = "ggml_" + name
        if k in outs:
            print("  %-8s wave_cos=%.5f  (len %d vs %d)"
                  % (name, wcos(outs["torch_" + name], outs[k]),
                     len(outs["torch_" + name]), len(outs[k])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
