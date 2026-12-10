# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Three-way vocoder check on ONE mel, to settle where the 0.98 comes from.

Legs: official torch Vocoder, tools/ref_svs.py Vocos, our ggml runtime ('--mel-in').
All three get build/ref2_new/mel.npy, so any pair below 0.999 identifies the odd one out.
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
OUT = os.path.join(ROOT, "build")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from soulxsinger.models.soulxsinger import SoulXSinger           # noqa: E402
from soulxsinger.utils.file_utils import load_config             # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REF = os.path.join(OUT, "ref2_new")


def cos(a, b):
    n = min(len(a), len(b))
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    mel = np.load(os.path.join(REF, "mel.npy")).astype(np.float32)
    print("mel frames:", mel.shape)

    # leg 1: official torch vocoder
    cfg = load_config(os.path.join(REPO, "soulxsinger", "config", "soulxsinger.yaml"))
    m = SoulXSinger(cfg).to("cuda")
    ck = torch.load(os.path.join(REPO, "pretrained_models", "SoulX-Singer", "model.pt"),
                    weights_only=False, map_location="cpu")
    m.load_state_dict(ck["state_dict"], strict=True)
    m.half(); m.mel.float(); m.eval().to("cuda")
    dt = next(m.vocoder.parameters()).dtype
    x = torch.from_numpy(np.ascontiguousarray(mel)).unsqueeze(0).transpose(1, 2).to("cuda").to(dt)
    with torch.no_grad():
        off = m.vocoder(x).float().squeeze().cpu().numpy()
    sf.write(os.path.join(OUT, "tri_official.wav"), off, 24000, subtype="FLOAT")

    # leg 2: tools/ref_svs.py Vocos (pure torch reimplementation)
    import ref_svs
    sd = torch.load(os.path.join(REPO, "pretrained_models", "SoulX-Singer", "model.pt"),
                    map_location="cpu", weights_only=False)["state_dict"]
    rs = ref_svs.Vocos(sd)
    with torch.no_grad():
        # ref_svs.Vocos takes [mels, frames] (2-D), see its call site in ref_svs.main:
        #   vocos(xt[0].transpose(0, 1))
        rsw = rs(torch.from_numpy(np.ascontiguousarray(mel.T))).squeeze().numpy()
    sf.write(os.path.join(OUT, "tri_refsvs.wav"), rsw, 24000, subtype="FLOAT")

    # leg 3: ours (already produced by the isolated --mel-in run)
    ours = sf.read(os.path.join(OUT, "iso_ours.wav"), dtype="float32")[0]

    print("len  official=%d  ref_svs=%d  ours=%d" % (len(off), len(rsw), len(ours)))
    print("official vs ref_svs : %.6f" % cos(off, rsw))
    print("official vs ours    : %.6f" % cos(off, ours))
    print("ref_svs  vs ours    : %.6f" % cos(rsw, ours))
    for nm, w in [("official", off), ("ref_svs", rsw), ("ours", ours)]:
        print("  %-9s rms %.5f  peak %.4f" % (nm, (w.astype(np.float64) ** 2).mean() ** 0.5, abs(w).max()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
