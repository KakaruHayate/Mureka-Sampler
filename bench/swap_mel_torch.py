# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Cross-vocode: run the SAME mel through both vocoders.

Purpose: the cache-on vs cache-off outputs sound different. Both used the same
(ggml) vocoder, so either the mel really differs audibly, or the vocoder amplifies
tiny mel differences, or the ggml vocoder is itself off. Feeding one mel vector to
both vocoders separates those.

Inputs: mel_on.f32 / mel_off.f32 (ggml DiT output, normalized mel space) plus
mel_torch.npy produced here from the reference model.
Outputs: torchvoc_<name>.wav; the ggml side is run by bench/swap_mel_ggml.py.
"""
import argparse
import copy
import json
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
from soulxsinger.utils.data_processor import DataProcessor       # noqa: E402
from soulxsinger.utils.file_utils import load_config             # noqa: E402

import soulxsinger.utils.data_processor as _dpmod                # noqa: E402
import torchaudio                                                # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

T_FRAMES = 2548
N_MELS = 128


def _load_wav_sf(path, sample_rate):
    data, fs = sf.read(path, always_2d=True, dtype="float32")
    w = torch.from_numpy(data.T)
    if fs != sample_rate:
        w = torchaudio.functional.resample(w, fs, sample_rate)
    if w.shape[0] > 1:
        w = w.mean(dim=0, keepdim=True)
    return w


_dpmod.load_wav = _load_wav_sf


def build(model_path, cfg, fp16):
    model = SoulXSinger(cfg).to("cuda")
    ck = torch.load(model_path, weights_only=False, map_location="cpu")
    model.load_state_dict(ck["state_dict"], strict=True)
    if fp16:
        model.half()
        model.mel.float()
    model.eval()
    model.to("cuda")
    return model


def load_raw(path, t=T_FRAMES):
    a = np.fromfile(path, dtype=np.float32)
    assert a.size == t * N_MELS, (path, a.size)
    return a.reshape(t, N_MELS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-mel", action="store_true", help="also produce mel_torch.npy")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    cfg = load_config(os.path.join(REPO, "soulxsinger", "config", "soulxsinger.yaml"))
    model = build(os.path.join(REPO, "pretrained_models", "SoulX-Singer", "model.pt"), cfg, True)
    print("model loaded", flush=True)

    # ---- capture the reference's own generated mel ------------------------
    if a.dump_mel or not os.path.exists(os.path.join(OUT, "mel_torch.npy")):
        import soulxsinger.models.modules.decoder as _dec
        cap = {}
        orig = _dec.CFMDecoder.reverse_diffusion

        def grab(self, *ar, **kw):
            r = orig(self, *ar, **kw)
            cap["mel"] = r.detach()
            return r

        _dec.CFMDecoder.reverse_diffusion = grab
        dp = DataProcessor(hop_size=cfg.audio.hop_size, sample_rate=cfg.audio.sample_rate,
                           phoneset_path=os.path.join(REPO, "soulxsinger", "utils", "phoneme", "phone_set.json"),
                           device="cuda")
        pmeta = json.load(open(os.path.join(REPO, "example", "audio", "zh_prompt.json"), encoding="utf-8"))[0]
        tmeta = json.load(open(os.path.join(REPO, "example", "audio", "music.json"), encoding="utf-8"))[0]
        prompt_data = dp.process(pmeta, os.path.join(REPO, "example", "audio", "zh_prompt.mp3"))
        with torch.no_grad():
            model.infer({"prompt": prompt_data, "target": dp.process(copy.deepcopy(tmeta), None)},
                        auto_shift=True, pitch_shift=0, n_steps=cfg.infer.n_steps,
                        cfg=cfg.infer.cfg, control="score", use_fp16=True)
        _dec.CFMDecoder.reverse_diffusion = orig
        mt = cap["mel"].float().cpu().numpy().squeeze(0)      # (T, 128)
        np.save(os.path.join(OUT, "mel_torch.npy"), mt)
        print("mel_torch", mt.shape, "dtype", mt.dtype, flush=True)
    else:
        mt = np.load(os.path.join(OUT, "mel_torch.npy"))

    mels = {"mel_torch": mt,
            "mel_on": load_raw(os.path.join(OUT, "mel_on.f32")),
            "mel_off": load_raw(os.path.join(OUT, "mel_off.f32"))}

    cos = lambda x, y: float(np.dot(x.ravel(), y.ravel()) /
                             (np.linalg.norm(x) * np.linalg.norm(y)))
    print("\nmel-level comparison (torch vocoder input space):")
    for k, v in mels.items():
        if k != "mel_torch":
            print("  %-9s vs mel_torch: cos=%.6f max_abs=%.4f" % (k, cos(v, mt), np.abs(v - mt).max()))
    print("  mel_on  vs mel_off: cos=%.6f max_abs=%.4f" % (cos(mels["mel_on"], mels["mel_off"]),
                                                           np.abs(mels["mel_on"] - mels["mel_off"]).max()))

    # ---- vocode every mel with the reference vocoder ----------------------
    print("\ntorch vocoder:")
    for name, m in mels.items():
        x = torch.from_numpy(np.ascontiguousarray(m)).unsqueeze(0)      # (1,T,128)
        x = x.transpose(1, 2).to("cuda")                               # (1,128,T)
        dt = next(model.vocoder.parameters()).dtype
        with torch.no_grad():
            y = model.vocoder(x.to(dt)).float()
        w = y.squeeze().cpu().numpy()
        p = os.path.join(OUT, "torchvoc_%s.wav" % name)
        sf.write(p, w, 24000, subtype="FLOAT")
        print("  %-10s -> %s  %.3f s  peak %.4f rms %.4f" % (name, os.path.basename(p), len(w) / 24000,
                                                             abs(w).max(), (w ** 2).mean() ** 0.5), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
