# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""2x2 cross-vocode: {ggml mel, torch mel} x {torch vocoder, ggml vocoder}.

The cache-on/off distinction is dropped here: the question is only whether the
audible difference comes from the mel (DiT) or from the ggml vocoder.

  mel_torch.npy  - reference DiT output (2547 frames), dumped by swap_mel_torch.py
  mel_ggml.npy   - our DiT output (the full 2548 frames, trimmed to 2547 to match)

Then compare all four waveforms: if ggml_voc(x) ~ torch_voc(x) for the same x, the
vocoder is faithful and any remaining difference is in the mel.
"""
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The SoulX-Singer checkout is external: it holds the weights and the example assets
# this repository does not redistribute. Point SOULX_SINGER_DIR at it.
REPO = os.environ.get("SOULX_SINGER_DIR", "")
if not REPO:
    raise SystemExit("set SOULX_SINGER_DIR to a SoulX-Singer checkout")
OUT = os.path.join(ROOT, "build", "bench")
EXE = os.path.join(ROOT, "build", "svs", "svs_cli.exe")
MODEL = os.path.join(ROOT, "models", "svs-f16c.guq.gguf")
sys.path.insert(0, REPO)

from soulxsinger.models.soulxsinger import SoulXSinger           # noqa: E402
from soulxsinger.utils.file_utils import load_config             # noqa: E402

T_FRAMES = 2548
N_MELS = 128


def cos(x, y):
    n = min(len(x), len(y))
    x, y = x[:n].astype(np.float64), y[:n].astype(np.float64)
    return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))


def build(cfg):
    model = SoulXSinger(cfg).to("cuda")
    ck = torch.load(os.path.join(REPO, "pretrained_models", "SoulX-Singer", "model.pt"),
                    weights_only=False, map_location="cpu")
    model.load_state_dict(ck["state_dict"], strict=True)
    model.half()
    model.mel.float()
    model.eval()
    model.to("cuda")
    return model


def ggml_vocode(mel_npy, wav_out):
    SX = REPO
    args = [EXE,
            "--model", MODEL,
            "--phoneset", os.path.join(SX, "soulxsinger", "utils", "phoneme", "phone_set.json"),
            "--prompt-meta", os.path.join(SX, "example", "audio", "zh_prompt.json"),
            "--target-meta", os.path.join(SX, "example", "audio", "music.json"),
            "--prompt-wav", os.path.join(OUT, "zh_prompt_24k.wav"),
            "--backend", "Vulkan0", "--stage", "full",
            "--noise", os.path.join(ROOT, "build", "ref2", "noise.npy"),
            "--steps", "2", "--cfg", "3",
            "--mel-in", mel_npy, "--out", wav_out]
    r = subprocess.run(args, capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        raise SystemExit("ggml vocode failed:\n" + (r.stdout + r.stderr)[-2500:])
    return r.stdout


def main():
    mt = np.load(os.path.join(OUT, "mel_torch.npy"))
    T = mt.shape[0]
    raw = np.fromfile(os.path.join(OUT, "mel_on.f32"), dtype=np.float32).reshape(T_FRAMES, N_MELS)
    mg = raw[:T]
    np.save(os.path.join(OUT, "mel_ggml.npy"), np.ascontiguousarray(mg))
    print("mel_torch %s   mel_ggml %s   (ours dumped %d frames, trimmed)" % (mt.shape, mg.shape, T_FRAMES))
    print("mel cos=%.6f max_abs=%.4f  rms_ratio=%.4f"
          % (cos(mt.ravel(), mg.ravel()), np.abs(mt - mg).max(),
             (mg ** 2).mean() ** 0.5 / (mt ** 2).mean() ** 0.5))

    # ---- torch vocoder ----
    cfg = load_config(os.path.join(REPO, "soulxsinger", "config", "soulxsinger.yaml"))
    model = build(cfg)
    print("torch model loaded", flush=True)
    dt = next(model.vocoder.parameters()).dtype
    for name, m in [("mel_torch", mt), ("mel_ggml", mg)]:
        x = torch.from_numpy(np.ascontiguousarray(m)).unsqueeze(0).transpose(1, 2).to("cuda").to(dt)
        with torch.no_grad():
            y = model.vocoder(x).float()
        w = y.squeeze().cpu().numpy()
        sf.write(os.path.join(OUT, "torchvoc_%s.wav" % name), w, 24000, subtype="FLOAT")
        print("  torch voc(%s) -> %.3f s peak %.4f rms %.4f" % (name, len(w) / 24000, abs(w).max(),
                                                               (w ** 2).mean() ** 0.5), flush=True)

    # ---- ggml vocoder ----
    for name in ["mel_torch", "mel_ggml"]:
        ggml_vocode(os.path.join(OUT, "%s.npy" % name), os.path.join(OUT, "ggmlvoc_%s.wav" % name))
        print("  ggml voc(%s) done" % name, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
