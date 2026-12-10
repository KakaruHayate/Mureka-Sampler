# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Is our iSTFT output length correct, or one hop short?

Observed earlier: for the same mel, our vocoder returned 1222560 samples and torch's
returned 1223040 -- exactly one hop (480) apart. torch.istft with center=True on T
frames yields (T-1)*hop samples. This checks both sides against that rule for several
T, so an off-by-one cannot hide.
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
HOP = 480
N_MELS = 128
sys.path.insert(0, REPO)

from soulxsinger.models.soulxsinger import SoulXSinger           # noqa: E402
from soulxsinger.utils.file_utils import load_config             # noqa: E402


def build(cfg):
    m = SoulXSinger(cfg).to("cuda")
    ck = torch.load(os.path.join(REPO, "pretrained_models", "SoulX-Singer", "model.pt"),
                    weights_only=False, map_location="cpu")
    m.load_state_dict(ck["state_dict"], strict=True)
    m.half(); m.mel.float(); m.eval(); m.to("cuda")
    return m


def ggml_vocode(mel, tag):
    p = os.path.join(OUT, "len_%s.npy" % tag)
    np.save(p, np.ascontiguousarray(mel.astype(np.float32)))
    wav = os.path.join(OUT, "len_%s.wav" % tag)
    SX = REPO
    r = subprocess.run([EXE, "--model", MODEL,
                        "--phoneset", os.path.join(SX, "soulxsinger", "utils", "phoneme", "phone_set.json"),
                        "--prompt-meta", os.path.join(SX, "example", "audio", "zh_prompt.json"),
                        "--target-meta", os.path.join(SX, "example", "audio", "music.json"),
                        "--prompt-wav", os.path.join(OUT, "zh_prompt_24k.wav"),
                        "--backend", "Vulkan0", "--stage", "full",
                        "--noise", os.path.join(ROOT, "build", "ref2", "noise.npy"),
                        "--steps", "2", "--cfg", "3",
                        "--mel-in", p, "--out", wav],
                       capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        raise SystemExit("ggml vocode failed:\n" + (r.stdout + r.stderr)[-2000:])
    return sf.read(wav, dtype="float32")[0]


def main():
    cfg = load_config(os.path.join(REPO, "soulxsinger", "config", "soulxsinger.yaml"))
    model = build(cfg)
    dt = next(model.vocoder.parameters()).dtype

    # a real mel from our own DiT output
    full = np.fromfile(os.path.join(OUT, "mel_on.f32"), dtype=np.float32).reshape(-1, N_MELS)
    print("mel_on frames:", full.shape[0])

    print("\n%6s %10s %10s %10s %10s" % ("T", "ours", "torch", "(T-1)*hop", "ours-torch"))
    for T in (256, 1024, 2548):
        mel = full[:T]
        ours = ggml_vocode(mel, "T%d" % T)
        x = torch.from_numpy(np.ascontiguousarray(mel)).unsqueeze(0).transpose(1, 2).to("cuda").to(dt)
        with torch.no_grad():
            th = model.vocoder(x).float().squeeze().cpu().numpy()
        expect = (T - 1) * HOP
        print("%6d %10d %10d %10d %10d" % (T, len(ours), len(th), expect, len(ours) - len(th)))
        if len(ours) != expect:
            print("        ^ ours deviates from (T-1)*hop by %d samples (%.2f hops)"
                  % (len(ours) - expect, (len(ours) - expect) / HOP))
    return 0


if __name__ == "__main__":
    sys.exit(main())
