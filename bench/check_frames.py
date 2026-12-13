# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Print the reference's frame counts so the 2547-vs-2548 question is settled by data.

Hooks CFMDecoder.reverse_diffusion and records cond/prompt shapes plus the returned
mel length, then reports what the vocoder receives.
"""
import copy
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

# The SoulX-Singer checkout is external: it holds the weights and the example assets
# this repository does not redistribute. Point SOULX_SINGER_DIR at it.
REPO = os.environ.get("SOULX_SINGER_DIR", "")
if not REPO:
    raise SystemExit("set SOULX_SINGER_DIR to a SoulX-Singer checkout")
sys.path.insert(0, REPO)

from soulxsinger.models.soulxsinger import SoulXSinger           # noqa: E402
from soulxsinger.utils.data_processor import DataProcessor       # noqa: E402
from soulxsinger.utils.file_utils import load_config             # noqa: E402
import soulxsinger.utils.data_processor as _dpmod                # noqa: E402


def _load_wav_sf(path, sample_rate):
    data, fs = sf.read(path, always_2d=True, dtype="float32")
    w = torch.from_numpy(data.T)
    if fs != sample_rate:
        w = torchaudio.functional.resample(w, fs, sample_rate)
    if w.shape[0] > 1:
        w = w.mean(dim=0, keepdim=True)
    return w


_dpmod.load_wav = _load_wav_sf


def main():
    cfg = load_config(os.path.join(REPO, "soulxsinger", "config", "soulxsinger.yaml"))
    m = SoulXSinger(cfg).to("cuda")
    ck = torch.load(os.path.join(REPO, "pretrained_models", "SoulX-Singer", "model.pt"),
                    weights_only=False, map_location="cpu")
    m.load_state_dict(ck["state_dict"], strict=True)
    m.half(); m.mel.float(); m.eval().to("cuda")

    dp = DataProcessor(hop_size=cfg.audio.hop_size, sample_rate=cfg.audio.sample_rate,
                       phoneset_path=os.path.join(REPO, "soulxsinger", "utils", "phoneme", "phone_set.json"),
                       device="cuda")
    pmeta = json.load(open(os.path.join(REPO, "example", "audio", "zh_prompt.json"), encoding="utf-8"))[0]
    tmeta = json.load(open(os.path.join(REPO, "example", "audio", "music.json"), encoding="utf-8"))[0]
    pwav = os.path.join(REPO, "example", "audio", "zh_prompt.mp3")
    prompt = dp.process(pmeta, pwav)
    target = dp.process(copy.deepcopy(tmeta), None)

    print("prompt mel2note frames :", prompt["mel2note"].shape)
    print("target mel2note frames :", target["mel2note"].shape)
    print("prompt waveform samples:", prompt["waveform"].shape)
    print("prompt mel (front end) :", m.mel(prompt["waveform"].float()).shape)

    import soulxsinger.models.modules.flow_matching as fm
    orig = fm.FlowMatchingTransformer.reverse_diffusion

    def grab(self, cond, prompt_, *a, **kw):
        r = orig(self, cond, prompt_, *a, **kw)
        print("reverse_diffusion: cond=%s prompt=%s -> out=%s"
              % (tuple(cond.shape), tuple(prompt_.shape), tuple(r.shape)))
        return r

    fm.FlowMatchingTransformer.reverse_diffusion = grab

    with torch.no_grad():
        audio = m.infer({"prompt": prompt, "target": target}, auto_shift=True, pitch_shift=0,
                        n_steps=2, cfg=cfg.infer.cfg, control="score", use_fp16=True)
    fm.FlowMatchingTransformer.reverse_diffusion = orig
    print("audio samples:", audio.shape, "=", audio.shape[-1] / 24000.0, "s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
