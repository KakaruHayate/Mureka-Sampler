# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Compare the 2x2 cross-vocode outputs.

Key rows:
  same mel, two vocoders  -> is the ggml vocoder faithful?
  same vocoder, two mels  -> how much of the audible difference is the mel alone?
Also reports a mel-domain (spectral) cosine, since waveform cosine is phase-sensitive
for a generative vocoder.
"""
import os
import numpy as np
import soundfile as sf
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    d, sr = sf.read(os.path.join(ROOT, "build", "bench", "%s.wav") % name, dtype="float32")
    return d


def wcos(x, y):
    n = min(len(x), len(y))
    return float(np.dot(x[:n], y[:n]) / (np.linalg.norm(x[:n]) * np.linalg.norm(y[:n]) + 1e-30))


def melcos(x, y):
    """mel-spectrogram cosine: compare 128-bin log-mel of the two waveforms."""
    import torchaudio
    n = min(len(x), len(y))
    x = torch.from_numpy(x[:n]).unsqueeze(0)
    y = torch.from_numpy(y[:n]).unsqueeze(0)
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=24000, n_fft=1920, hop_length=480,
                                               n_mels=128, power=2.0)
    a = torch.log(mel(x).clamp(min=1e-8)).squeeze().numpy().ravel()
    b = torch.log(mel(y).clamp(min=1e-8)).squeeze().numpy().ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


names = ["torchvoc_mel_torch", "torchvoc_mel_ggml", "ggmlvoc_mel_torch", "ggmlvoc_mel_ggml"]
w = {n: load(n) for n in names}
for n in names:
    d = w[n]
    print("%-24s %.3f s  peak %.4f  rms %.4f" % (n, len(d) / 24000, abs(d).max(), (d ** 2).mean() ** 0.5))

print("\n-- same mel, two vocoders (is the ggml vocoder faithful?) --")
for mel in ["mel_torch", "mel_ggml"]:
    a, b = w["torchvoc_" + mel], w["ggmlvoc_" + mel]
    print("  %-9s torch_voc vs ggml_voc : wave_cos=%.5f  mel_cos=%.5f" % (mel, wcos(a, b), melcos(a, b)))

print("\n-- same vocoder, two mels (how bad is the DiT difference alone?) --")
for voc in ["torchvoc", "ggmlvoc"]:
    a, b = w[voc + "_mel_torch"], w[voc + "_mel_ggml"]
    print("  %-9s mel_torch vs mel_ggml: wave_cos=%.5f  mel_cos=%.5f" % (voc, wcos(a, b), melcos(a, b)))

print("\n-- fully crossed --")
print("  torch_voc(torch mel) vs ggml_voc(ggml mel): wave_cos=%.5f  mel_cos=%.5f"
      % (wcos(w["torchvoc_mel_torch"], w["ggmlvoc_mel_ggml"]),
         melcos(w["torchvoc_mel_torch"], w["ggmlvoc_mel_ggml"])))
