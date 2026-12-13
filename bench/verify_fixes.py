# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""End-to-end check after the two fixes: our pipeline vs the reference, no stale dumps.

ref2/conditioning.npy (2869 rows) and ref2/mel.npy (2548 frames) were produced while the
frame count was one too high, so they can no longer be used as references. Instead run
the reference once on the official example, save its wav, run ours without --mel-in, and
compare lengths and waveform directly.
"""
import copy
import json
import os
import subprocess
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
    prompt = dp.process(pmeta, os.path.join(REPO, "example", "audio", "zh_prompt.mp3"))
    target = dp.process(copy.deepcopy(tmeta), None)
    print("reference target mel2note frames:", target["mel2note"].shape[1])

    with torch.no_grad():
        audio = m.infer({"prompt": prompt, "target": target}, auto_shift=True, pitch_shift=0,
                        n_steps=32, cfg=cfg.infer.cfg, control="score", use_fp16=True)
    th = audio.squeeze().float().cpu().numpy()
    sf.write(os.path.join(OUT, "verify_torch.wav"), th, 24000, subtype="FLOAT")
    print("torch wav samples:", len(th))

    # ours: full pipeline, no --mel-in so we generate our own mel
    SX = REPO
    r = subprocess.run([os.path.join(ROOT, "build", "svs", "svs_cli.exe"),
                        "--model", os.path.join(ROOT, "models", "svs-f16c.guq.gguf"),
                        "--phoneset", os.path.join(SX, "soulxsinger", "utils", "phoneme", "phone_set.json"),
                        "--prompt-meta", os.path.join(SX, "example", "audio", "zh_prompt.json"),
                        "--target-meta", os.path.join(SX, "example", "audio", "music.json"),
                        "--prompt-wav", os.path.join(OUT, "zh_prompt_24k.wav"),
                        "--backend", "Vulkan0", "--stage", "full",
                        "--noise", os.path.join(ROOT, "build", "ref2", "noise.npy"),
                        "--steps", "32", "--cfg", "3", "--cache",
                        "--out", os.path.join(OUT, "verify_ours.wav")],
                       capture_output=True, text=True, errors="replace")
    for ln in r.stdout.splitlines():
        if any(k in ln for k in ("frames=", "vocos:", "dbcache:")):
            print("  ", ln)
    if r.returncode != 0:
        raise SystemExit((r.stdout + r.stderr)[-2000:])

    ours = sf.read(os.path.join(OUT, "verify_ours.wav"), dtype="float32")[0]
    n = min(len(ours), len(th))
    a, b = ours[:n].astype(np.float64), th[:n].astype(np.float64)
    print("\nlength  ours=%d  torch=%d  delta=%d" % (len(ours), len(th), len(ours) - len(th)))
    print("waveform cosine (first %d samples): %.6f" % (n, float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
