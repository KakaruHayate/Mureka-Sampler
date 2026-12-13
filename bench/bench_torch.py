# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""PyTorch (fp16) benchmark for the official SoulX-Singer example.

Mirrors cli/inference.py's single-segment path (example/infer.sh uses zh_prompt.mp3
+ music.json) and additionally times each stage by wrapping the modules, so the
numbers are comparable with the ggml build. Peak VRAM comes from torch's allocator
plus nvidia-smi process sampling.

Run with the conda env that has CUDA torch:
    python bench\\bench_torch.py --reps 3
"""
import argparse
import copy
import json
import os
import statistics
import subprocess
import sys
import threading
import time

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

from omegaconf import OmegaConf          # noqa: E402
from soulxsinger.models.soulxsinger import SoulXSinger           # noqa: E402
from soulxsinger.utils.data_processor import DataProcessor       # noqa: E402
from soulxsinger.utils.file_utils import load_config             # noqa: E402

# This box's torchcodec DLLs do not match its torch/FFmpeg, so torchaudio.load
# fails at import time. Decode with soundfile instead; the semantics of
# audio_utils.load_wav (resample then mono-mean) are reproduced exactly.
import soulxsinger.utils.data_processor as _dpmod            # noqa: E402
import torchaudio                                            # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_wav_sf(path, sample_rate):
    data, fs = sf.read(path, always_2d=True, dtype="float32")
    w = torch.from_numpy(data.T)
    if fs != sample_rate:
        w = torchaudio.functional.resample(w, fs, sample_rate)
    if w.shape[0] > 1:
        w = w.mean(dim=0, keepdim=True)
    return w


_dpmod.load_wav = _load_wav_sf

COND_MODULES = ["note_pitch_encoder", "note_type_encoder", "note_text_encoder",
                "preflow", "expand_states", "f0_encoder"]


def gpu_mem_mb():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout.strip().split("\n")[0]
        return int(o)
    except Exception:
        return None


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop = False

    def run(self):
        while not self.stop:
            m = gpu_mem_mb()
            if m:
                self.peak = max(self.peak, m)
            time.sleep(0.05)


class Timed:
    """Wrap a callable, accumulate GPU-synchronised wall time under `bucket`."""

    def __init__(self, fn, bucket, acc):
        self.fn, self.bucket, self.acc = fn, bucket, acc

    def __call__(self, *a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = self.fn(*a, **k)
        torch.cuda.synchronize()
        self.acc[self.bucket] = self.acc.get(self.bucket, 0.0) + (time.perf_counter() - t)
        return r


def build(model_path, cfg, fp16):
    model = SoulXSinger(cfg).to("cuda")
    ck = torch.load(model_path, weights_only=False, map_location="cpu")
    model.load_state_dict(ck["state_dict"], strict=True)
    if fp16:
        model.half()
        model.mel.float()          # reference keeps the mel front end in fp32
    model.eval()
    model.to("cuda")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--fp16", dest="fp16", action="store_true", default=True)
    ap.add_argument("--fp32", dest="fp16", action="store_false")
    ap.add_argument("--out", default=os.path.join(OUT, "torch_results.json"))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    cfg = load_config(os.path.join(REPO, "soulxsinger", "config", "soulxsinger.yaml"))
    model_path = os.path.join(REPO, "pretrained_models", "SoulX-Singer", "model.pt")

    base_vram = gpu_mem_mb() or 0
    s = Sampler()
    s.start()
    t_load0 = time.perf_counter()
    model = build(model_path, cfg, a.fp16)
    load_s = time.perf_counter() - t_load0
    torch.cuda.reset_peak_memory_stats()
    print("model loaded in %.2f s (fp16=%s)" % (load_s, a.fp16), flush=True)

    dp = DataProcessor(hop_size=cfg.audio.hop_size, sample_rate=cfg.audio.sample_rate,
                       phoneset_path=os.path.join(REPO, "soulxsinger", "utils", "phoneme", "phone_set.json"),
                       device="cuda")
    pmeta = json.load(open(os.path.join(REPO, "example", "audio", "zh_prompt.json"), encoding="utf-8"))[0]
    tmeta = json.load(open(os.path.join(REPO, "example", "audio", "music.json"), encoding="utf-8"))[0]
    pwav = os.path.join(REPO, "example", "audio", "zh_prompt.mp3")

    t0 = time.perf_counter()
    prompt_data = dp.process(pmeta, pwav)
    prompt_s = time.perf_counter() - t0

    # Stage timing without touching the model structure: forward hooks for the
    # nn.Modules, a class-level wrapper for the bound reverse_diffusion method.
    # conditioning is derived (everything between mel and denoise: encoders +
    # preflow + expand_states + f0_encoder).
    import soulxsinger.models.modules.decoder as _dec
    _orig_rd = _dec.CFMDecoder.reverse_diffusion
    acc = {}

    def _timed_rd(self, *ar, **kw):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = _orig_rd(self, *ar, **kw)
        torch.cuda.synchronize()
        acc["denoise"] = acc.get("denoise", 0.0) + (time.perf_counter() - t)
        return r

    _dec.CFMDecoder.reverse_diffusion = _timed_rd

    def _hook(bucket):
        def pre(mod, inp):
            acc[bucket + "_t"] = time.perf_counter()

        def post(mod, inp, out):
            acc[bucket] = acc.get(bucket, 0.0) + (time.perf_counter() - acc.pop(bucket + "_t"))

        return pre, post

    handles = []
    pre, post = _hook("mel")
    handles.append(model.mel.register_forward_pre_hook(pre))
    handles.append(model.mel.register_forward_hook(post))
    pre, post = _hook("vocos")
    handles.append(model.vocoder.register_forward_pre_hook(pre))
    handles.append(model.vocoder.register_forward_hook(post))

    runs = []
    for rep in range(a.reps + 1):          # first is warmup
        acc.clear()
        t = time.perf_counter()
        tgt = dp.process(copy.deepcopy(tmeta), None)   # process() mutates the dict
        tgt_ms = (time.perf_counter() - t) * 1e3
        t_inf = time.perf_counter()
        with torch.no_grad():
            audio = model.infer({"prompt": prompt_data, "target": tgt},
                                auto_shift=True, pitch_shift=0,
                                n_steps=cfg.infer.n_steps, cfg=cfg.infer.cfg,
                                control="score", use_fp16=a.fp16)
        torch.cuda.synchronize()
        total_s = time.perf_counter() - t
        mel_ms = acc.get("mel", 0.0) * 1e3
        den_ms = acc.get("denoise", 0.0) * 1e3
        voc_ms = acc.get("vocos", 0.0) * 1e3
        cond_ms = max(0.0, total_s * 1e3 - tgt_ms - mel_ms - den_ms - voc_ms)

        audio_np = audio.squeeze().float().cpu().numpy()
        if rep > 0:
            d = {"total_s": total_s, "target_prep_ms": tgt_ms, "mel_ms": mel_ms,
                 "conditioning_ms": cond_ms, "denoise_ms": den_ms, "vocos_ms": voc_ms,
                 "out_samples": int(audio_np.shape[0])}
            runs.append(d)
            print("  rep%d: total %.2fs prep %.0f mel %.0f cond %.0f denoise %.0f vocos %.0f"
                  % (rep - 1, total_s, d["target_prep_ms"], d["mel_ms"], d["conditioning_ms"],
                     d["denoise_ms"], d["vocos_ms"]), flush=True)
        if rep == 1:
            sf.write(os.path.join(OUT, "torch_fp16.wav"), audio_np, 24000, subtype="FLOAT")

    for h in handles:
        h.remove()
    _dec.CFMDecoder.reverse_diffusion = _orig_rd

    s.stop = True
    s.join()
    peak_torch = torch.cuda.max_memory_allocated() / 2**20
    peak_torch_res = torch.cuda.max_memory_reserved() / 2**20

    med = lambda k: statistics.median([r[k] for r in runs])
    prompt_dur = prompt_data["waveform"].shape[-1] / cfg.audio.sample_rate
    out_dur = runs[0]["out_samples"] / cfg.audio.sample_rate
    total_audio = prompt_dur + out_dur
    wall = med("total_s") + prompt_s + load_s   # end-to-end incl. load, as ggml's total does

    res = {
        "runs": len(runs),
        "fp16": a.fp16,
        "load_s": load_s,
        "prompt_process_s": prompt_s,
        "target_prep_ms": med("target_prep_ms"),
        "mel_ms": med("mel_ms"),
        "conditioning_ms": med("conditioning_ms"),
        "denoise_ms": med("denoise_ms"),
        "vocos_ms": med("vocos_ms"),
        "total_s": med("total_s"),
        "wall_s": wall,
        "vram_peak_mb": s.peak,
        "vram_base_mb": base_vram,
        "vram_torch_alloc_mb": peak_torch,
        "vram_torch_reserved_mb": peak_torch_res,
        "out_dur_s": out_dur,
        "prompt_dur_s": prompt_dur,
        "audio_total_s": total_audio,
        "rtf": wall / total_audio,
        "speedup_x": total_audio / wall,
        "steps": cfg.infer.n_steps,
        "cfg": cfg.infer.cfg,
    }
    print(json.dumps(res, indent=2))
    json.dump(res, open(a.out, "w"), indent=2)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
