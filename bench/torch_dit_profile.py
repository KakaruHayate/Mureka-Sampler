# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Where does torch's DiT step time actually go?

We beat torch by 4x on the DiT but lose 3x on the vocoder. Answering why needs the
per-operator split inside one torch diffusion step -- the vocoder has no attention and
no step loop, so if torch's DiT is dominated by something other than matmul, that is
the explanation.

Usage: python bench\\torch_dit_profile.py
"""
import copy
import json
import os
import sys

import torch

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
import soundfile as sf                                           # noqa: E402
import torchaudio                                                # noqa: E402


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
    model = SoulXSinger(cfg).to("cuda")
    ck = torch.load(os.path.join(REPO, "pretrained_models", "SoulX-Singer", "model.pt"),
                    weights_only=False, map_location="cpu")
    model.load_state_dict(ck["state_dict"], strict=True)
    model.half()
    model.mel.float()
    model.eval().to("cuda")

    dp = DataProcessor(hop_size=cfg.audio.hop_size, sample_rate=cfg.audio.sample_rate,
                       phoneset_path=os.path.join(REPO, "soulxsinger", "utils", "phoneme", "phone_set.json"),
                       device="cuda")
    pmeta = json.load(open(os.path.join(REPO, "example", "audio", "zh_prompt.json"), encoding="utf-8"))[0]
    tmeta = json.load(open(os.path.join(REPO, "example", "audio", "music.json"), encoding="utf-8"))[0]
    prompt = dp.process(pmeta, os.path.join(REPO, "example", "audio", "zh_prompt.mp3"))
    target = dp.process(copy.deepcopy(tmeta), None)

    meta = {"prompt": prompt, "target": target}

    # warm up once
    with torch.no_grad():
        model.infer(meta, auto_shift=True, pitch_shift=0, n_steps=2,
                    cfg=cfg.infer.cfg, control="score", use_fp16=True)
    torch.cuda.synchronize()

    from torch.profiler import profile, ProfilerActivity
    with torch.no_grad():
        with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
            model.infer(meta, auto_shift=True, pitch_shift=0, n_steps=32,
                        cfg=cfg.infer.cfg, control="score", use_fp16=True)
        torch.cuda.synchronize()

    print("\n=== top CUDA kernels by self time (32-step DiT + 1 vocoder pass) ===")
    rows = []
    for evt in prof.key_averages():
        t = getattr(evt, "self_device_time_total", 0) or 0
        if t > 0:
            rows.append((t, evt.key, evt.count))
    rows.sort(reverse=True)
    total = sum(r[0] for r in rows)
    print("%-10s %10s %8s  %s" % ("ms", "share", "calls", "kernel"))
    for us, key, cnt in rows[:18]:
        print("%-10.1f %9.1f%% %8d  %s" % (us / 1000.0, 100 * us / total, cnt, key[:78]))
    print("%-10.1f %9.1f%% %8s  TOTAL" % (total / 1000.0, 100.0, ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
