#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""SoulX-Singer SVS reference dumper.

Reproduces the upstream SVS inference path with torch/numpy only (no
transformers / diffusers), so it can run in a minimal environment and emit
stage-by-stage tensors for parity checks against the ggml runtime.

Stages emitted:
  score      parsed + BOW/EOW-expanded score tensors (per metadata segment)
  mel        reference mel (normalized), time-major [frames, 128]
  preflow    score conditioning after ConvNeXtV2 preflow + f0 embedding
  denoise    final generated mel (given fixed noise), time-major [frames, 128]
  waveform   vocoded audio

Usage:
  python ref_svs.py --checkpoint model.pt --phoneset phone_set.json \
      --prompt-meta ref.json --target-meta tgt.json --prompt-wav ref.wav \
      --out-dir build/ref --stage all [--steps 32] [--cfg 3] [--shift 0] [--control score]
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

SR = 24000
HOP = 480
N_FFT = 1920
WIN = 1920
N_MELS = 128
FMIN = 0.0
FMAX = 12000.0
MEL_MEAN = -4.92
MEL_VAR = 8.14
SIGMA = 1e-5
RESCALE_CFG = 0.75


# ----------------------------------------------------------------------------
# score processing (mirrors soulxsinger/utils/data_processor.py)
# ----------------------------------------------------------------------------
def load_phone_map(path):
    with open(path, "r", encoding="utf-8") as f:
        phoneset = json.load(f)
    return {ph: idx for idx, ph in enumerate(phoneset)}


def merge_phoneme(meta):
    duration = [float(x) for x in meta["duration"].split()]
    phoneme = [str(x).replace("<AP>", "<SP>") for x in meta["phoneme"].split()]
    note_pitch = [int(x) for x in meta["note_pitch"].split()]
    note_type = [int(x) if phoneme[i] != "<SP>" else 1
                 for i, x in enumerate(meta["note_type"].split())]
    merged = []
    for i in range(len(phoneme)):
        if (i > 0 and phoneme[i] == phoneme[i - 1] == "<SP>"
                and note_type[i] == note_type[i - 1]
                and note_pitch[i] == note_pitch[i - 1]):
            merged[-1][1] += duration[i]
        else:
            merged.append([phoneme[i], duration[i], note_pitch[i], note_type[i]])
    meta["phoneme"] = [x[0] for x in merged]
    meta["duration"] = [x[1] for x in merged]
    meta["note_pitch"] = [x[2] for x in merged]
    meta["note_type"] = [x[3] for x in merged]
    return meta


def preprocess_score(note_duration, phonemes, note_pitch, note_type, phone2idx):
    # Python's sum() over floats is a plain accumulation up to 3.11 and compensated in
    # 3.12+, which flips int() by one frame on some inputs. Accumulate explicitly so this
    # tool always reproduces the reference environment (Python 3.10).
    dur_total = 0.0
    for d in note_duration:
        dur_total += d
    duration = dur_total * SR / HOP
    mel2note = torch.zeros(int(duration), dtype=torch.long)
    ph_locations = []
    new_phonemes = []
    dur_sum = 0.0
    note2origin = []
    for ph_idx in range(len(phonemes)):
        dur = int(np.round(dur_sum * SR / HOP))
        dur = min(dur, len(mel2note) - 1)
        new_phonemes.append("<BOW>")
        note2origin.append(ph_idx)
        if phonemes[ph_idx][:3] == "en_":
            en_phs = ["en_" + x for x in phonemes[ph_idx][3:].split("-")] + ["<SEP>"]
            ph_locations.append([dur, max(1, len(en_phs))])
            new_phonemes.extend(en_phs)
            note2origin.extend([ph_idx] * len(en_phs))
        else:
            ph_locations.append([dur, 1])
            new_phonemes.append(phonemes[ph_idx])
            note2origin.append(ph_idx)
        new_phonemes.append("<EOW>")
        note2origin.append(ph_idx)
        dur_sum += note_duration[ph_idx]

    ph_idx = 1
    for idx, (i, j) in enumerate(ph_locations):
        next_start = ph_locations[idx + 1][0] if idx < len(ph_locations) - 1 else len(mel2note)
        if i >= len(mel2note) or i + j > len(mel2note):
            break
        if i < len(mel2note) and mel2note[i] > 0:
            while i < len(mel2note) and mel2note[i] > 0:
                i += 1
        mel2note[i] = ph_idx
        k = i + 1
        while k + j < next_start:
            mel2note[k:k + j] = torch.arange(ph_idx, ph_idx + j) + 1
            k += j
        mel2note[next_start - 1] = ph_idx + j + 1
        ph_idx += j + 2

    new_phonemes = ["<PAD>"] + new_phonemes
    new_note_pitch = [0] + [note_pitch[k] for k in note2origin]
    new_note_type = [1] + [note_type[k] for k in note2origin]
    return {
        "phoneme": torch.tensor([phone2idx[x] for x in new_phonemes]).unsqueeze(0),
        "note_pitch": torch.tensor(new_note_pitch).unsqueeze(0),
        "note_type": torch.tensor(new_note_type).unsqueeze(0),
        "mel2note": mel2note.clone().unsqueeze(0),
    }


def process_meta(meta, phone2idx):
    meta = merge_phoneme(dict(meta))
    item = preprocess_score(meta["duration"], meta["phoneme"],
                            meta["note_pitch"], meta["note_type"], phone2idx)
    f0 = [float(x) for x in meta.get("f0", "").split()]
    n_mel = item["mel2note"].shape[1]
    min_frame = min(n_mel, len(f0)) if len(f0) > 0 else n_mel
    item["f0"] = (torch.tensor(f0)[:min_frame].unsqueeze(0).float()
                  if len(f0) > 0 else None)
    item["mel2note"] = item["mel2note"][:, :min_frame]
    item["frames"] = min_frame
    return item


# ----------------------------------------------------------------------------
# mel frontend (mirrors soulxsinger/models/modules/mel_transform.py)
# ----------------------------------------------------------------------------
def mel_spectrogram(wav, mel_basis, hann_window):
    """wav: [1, T] float32 -> [frames, 128] normalized."""
    y = F.pad(wav.unsqueeze(1), (int((N_FFT - HOP) / 2), int((N_FFT - HOP) / 2)),
              mode="reflect").squeeze(1)
    spec = torch.stft(y, N_FFT, hop_length=HOP, win_length=WIN,
                      window=hann_window, center=False, pad_mode="reflect",
                      normalized=False, onesided=True, return_complex=True)
    spec = torch.view_as_real(spec)
    spec = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
    spec = torch.matmul(mel_basis, spec)
    spec = torch.log(torch.clamp(spec, min=1e-5))
    return spec


def normalize_mel(mel_tc):
    """[128, frames] -> [frames, 128] normalized."""
    if mel_tc.dim() == 3:
        mel_tc = mel_tc.squeeze(0) if mel_tc.shape[0] == 1 else mel_tc[0]
    x = mel_tc.transpose(0, 1)
    return (x - MEL_MEAN) / math.sqrt(MEL_VAR)


# ----------------------------------------------------------------------------
# conditioning (mirrors soulxsinger.py)
# ----------------------------------------------------------------------------
def f0_to_coarse(f0, f0_bin=361, f0_min=32.7031956625, f0_shift=0):
    uv = f0 <= 0
    f0_safe = torch.maximum(f0, torch.tensor(f0_min))
    cents = 1200 * torch.log2(f0_safe / f0_min)
    coarse = torch.round(cents / 20 + 1).long()
    coarse = torch.clamp(coarse, min=1, max=f0_bin - 1)
    coarse[uv] = 0
    if f0_shift != 0:
        voiced = coarse > 0
        if voiced.any():
            coarse[voiced] = torch.clamp(coarse[voiced] + f0_shift, 1, f0_bin - 1)
    return coarse


class ConvNeXtV2Block(torch.nn.Module):
    def __init__(self, dim, inter, sd, prefix):
        super().__init__()
        self.dwconv_w = sd[prefix + ".dwconv.weight"]
        self.dwconv_b = sd[prefix + ".dwconv.bias"]
        self.ln_w = sd[prefix + ".norm.weight"]
        self.ln_b = sd[prefix + ".norm.bias"]
        self.pw1_w = sd[prefix + ".pwconv1.weight"]
        self.pw1_b = sd[prefix + ".pwconv1.bias"]
        self.gamma = sd[prefix + ".grn.gamma"]
        self.beta = sd[prefix + ".grn.beta"]
        self.pw2_w = sd[prefix + ".pwconv2.weight"]
        self.pw2_b = sd[prefix + ".pwconv2.bias"]

    def forward(self, x):
        residual = x
        y = x.transpose(1, 2)
        y = F.conv1d(y, self.dwconv_w, self.dwconv_b, padding=3, groups=y.shape[1])
        y = y.transpose(1, 2)
        y = F.layer_norm(y, (y.shape[-1],), self.ln_w, self.ln_b, eps=1e-6)
        y = F.linear(y, self.pw1_w, self.pw1_b)
        y = F.gelu(y)
        gx = torch.norm(y, p=2, dim=1, keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        y = self.gamma * (y * nx) + self.beta + y
        y = F.linear(y, self.pw2_w, self.pw2_b)
        return residual + y


# ----------------------------------------------------------------------------
# DiT (mirrors soulxsinger/models/modules/llama.py + flow_matching.py)
# ----------------------------------------------------------------------------
def sinusoidal_pos_emb(t, dim):
    half = dim // 2
    emb = math.log(10000) / (half - 1)
    emb = torch.exp(torch.arange(half, dtype=torch.float32) * -emb)
    emb = t[:, None] * emb[None, :] * 1.0
    return torch.cat((emb.sin(), emb.cos()), dim=-1)


def adaptive_rms_norm(x, cond_emb, w, b, eps=1e-6):
    var = x.float().pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    weight = F.linear(cond_emb, w, b)
    if weight.dim() == 2:
        weight = weight.unsqueeze(1)
    return weight * x


def rope_neox(x, theta=10000.0):
    """x: [B, heads, T, head_dim] -> rotated."""
    b, h, t, d = x.shape
    half = d // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(t, dtype=torch.float32)
    ang = pos[:, None] * freqs[None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half], x[..., half:]
    cos = cos[None, None]
    sin = sin[None, None]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class DiffLlama(torch.nn.Module):
    def __init__(self, sd, layers, hidden, heads, mel_dim, prefix="cfm_decoder.model.diff_estimator."):
        super().__init__()
        self.sd = sd
        self.layers = layers
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.mel_dim = mel_dim
        self.prefix = prefix

    def _get(self, name):
        return self.sd[self.prefix + name]

    def mlp(self, x, p0, p2, act="silu"):
        x = F.linear(x, self._get(p0 + ".weight"), self._get(p0 + ".bias"))
        x = F.silu(x) if act == "silu" else F.gelu(x)
        return F.linear(x, self._get(p2 + ".weight"), self._get(p2 + ".bias"))

    def forward(self, x, t, cond, x_mask):
        b, seq, _ = x.shape
        cond_emb = self.mlp(cond, "cond_mlp.0", "cond_mlp.2")
        x = self.mlp(x, "mel_mlp.0", "mel_mlp.2")
        dt = sinusoidal_pos_emb(t, self.hidden)
        dt = self.mlp(dt, "diff_step_mlp.0", "diff_step_mlp.2")
        h = x + cond_emb

        mask = x_mask[:, None, None, :].float()
        mask = (1.0 - mask) * torch.finfo(torch.float32).min

        for li in range(self.layers):
            p = f"layers.{li}."
            res = h
            y = adaptive_rms_norm(h, dt,
                                  self._get(p + "input_layernorm.to_weight.weight"),
                                  self._get(p + "input_layernorm.to_weight.bias"))
            q = F.linear(y, self._get(p + "self_attn.q_proj.weight"))
            k = F.linear(y, self._get(p + "self_attn.k_proj.weight"))
            v = F.linear(y, self._get(p + "self_attn.v_proj.weight"))
            q = q.view(b, seq, self.heads, self.head_dim).transpose(1, 2)
            k = k.view(b, seq, self.heads, self.head_dim).transpose(1, 2)
            v = v.view(b, seq, self.heads, self.head_dim).transpose(1, 2)
            q = rope_neox(q)
            k = rope_neox(k)
            att = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            att = att + mask
            att = torch.softmax(att, dim=-1)
            y = att @ v
            y = y.transpose(1, 2).reshape(b, seq, self.hidden)
            y = F.linear(y, self._get(p + "self_attn.o_proj.weight"))
            h = res + y

            res = h
            y = adaptive_rms_norm(h, dt,
                                  self._get(p + "post_attention_layernorm.to_weight.weight"),
                                  self._get(p + "post_attention_layernorm.to_weight.bias"))
            gate = F.linear(y, self._get(p + "mlp.gate_proj.weight"))
            up = F.linear(y, self._get(p + "mlp.up_proj.weight"))
            y = F.silu(gate) * up
            y = F.linear(y, self._get(p + "mlp.down_proj.weight"))
            h = res + y

        h = adaptive_rms_norm(h, dt,
                              self._get("norm.to_weight.weight"),
                              self._get("norm.to_weight.bias"))
        return self.mlp(h, "mel_out_mlp.0", "mel_out_mlp.2")


class Vocos(torch.nn.Module):
    def __init__(self, sd, prefix="vocoder.model."):
        super().__init__()
        self.sd = sd
        self.prefix = prefix

    def _get(self, name):
        return self.sd[self.prefix + name]

    def forward(self, mel_ct):
        """mel_ct: [128, frames] normalized -> [1, samples]."""
        x = mel_ct.unsqueeze(0)
        x = F.conv1d(x, self._get("backbone.embed.weight"), self._get("backbone.embed.bias"), padding=3)
        x = x.transpose(1, 2)
        x = F.layer_norm(x, (x.shape[-1],), self._get("backbone.norm.weight"),
                         self._get("backbone.norm.bias"), eps=1e-6)
        i = 0
        while (self.prefix + f"backbone.convnext.{i}.dwconv.weight") in self.sd:
            p = self.prefix + f"backbone.convnext.{i}."
            res = x
            y = x.transpose(1, 2)
            y = F.conv1d(y, self.sd[p + "dwconv.weight"], self.sd[p + "dwconv.bias"],
                         padding=3, groups=y.shape[1])
            y = y.transpose(1, 2)
            y = F.layer_norm(y, (y.shape[-1],), self.sd[p + "norm.weight"], self.sd[p + "norm.bias"], eps=1e-6)
            y = F.linear(y, self.sd[p + "pwconv1.weight"], self.sd[p + "pwconv1.bias"])
            y = F.gelu(y)
            y = F.linear(y, self.sd[p + "pwconv2.weight"], self.sd[p + "pwconv2.bias"])
            y = y * self.sd[p + "gamma"].view(1, 1, -1)
            x = res + y
            i += 1
        x = F.layer_norm(x, (x.shape[-1],), self._get("backbone.final_layer_norm.weight"),
                         self._get("backbone.final_layer_norm.bias"), eps=1e-6)
        out = F.linear(x, self._get("head.out.weight"), self._get("head.out.bias"))
        n_bins = N_FFT // 2 + 1
        mag, phase = out[..., :n_bins], out[..., n_bins:]
        mag = torch.exp(torch.clamp(mag, max=100.0))
        real = mag * torch.cos(phase)
        imag = mag * torch.sin(phase)
        spec = torch.complex(real, imag).transpose(1, 2)  # [1, n_bins, frames]
        window = self._get("head.istft.window")
        # Official ISTFT uses padding="same", not torch.istft's "center":
        #   pad = (win - hop)//2 ; output_size = (T-1)*hop + win ; trim pad both ends
        # -> T*hop samples (center=True would give (T-1)*hop, 20 ms short).
        ifft = torch.fft.irfft(spec, N_FFT, dim=1, norm="backward")
        ifft = ifft * window[None, :, None]
        T = spec.shape[-1]
        pad = (WIN - HOP) // 2
        out_size = (T - 1) * HOP + WIN
        y = torch.nn.functional.fold(ifft, output_size=(1, out_size),
                                     kernel_size=(1, WIN), stride=(1, HOP))[:, 0, 0, pad:-pad]
        wsq = window.square().expand(1, T, -1).transpose(1, 2)
        env = torch.nn.functional.fold(wsq, output_size=(1, out_size),
                                       kernel_size=(1, WIN), stride=(1, HOP)).squeeze()[pad:-pad]
        audio = (y / env)
        return audio


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--phoneset", required=True)
    ap.add_argument("--prompt-meta", required=True)
    ap.add_argument("--target-meta", required=True)
    ap.add_argument("--prompt-wav", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", default="all",
                    choices=["all", "score", "mel", "preflow", "denoise", "vocode"])
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--shift", type=int, default=0)
    ap.add_argument("--control", default="score", choices=["score", "melody"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--noise", default=None, help="optional .npy noise [frames,128]")
    ap.add_argument("--segment", type=int, default=0)
    ap.add_argument("--vel-steps", type=int, default=0,
                    help="if >0, also dump the raw velocity field at these step indices")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    sd = {k: v.float() for k, v in sd.items()}
    phone2idx = load_phone_map(args.phoneset)

    with open(args.prompt_meta, "r", encoding="utf-8") as f:
        prompt_meta = json.load(f)[0]
    with open(args.target_meta, "r", encoding="utf-8") as f:
        target_meta = json.load(f)[args.segment]

    def save(name, arr):
        a = np.asarray(arr, dtype=np.float32)
        p = os.path.join(args.out_dir, name + ".npy")
        np.save(p, a)
        print(f"[ref] {name}: {a.shape} -> {p}")

    def save_i32(name, arr):
        a = np.asarray(arr, dtype=np.int32)
        p = os.path.join(args.out_dir, name + ".npy")
        np.save(p, a)
        print(f"[ref] {name}: {a.shape} -> {p}")

    prompt = process_meta(prompt_meta, phone2idx)
    target = process_meta(target_meta, phone2idx)

    save_i32("prompt_phoneme", prompt["phoneme"][0].numpy())
    save_i32("prompt_note_pitch", prompt["note_pitch"][0].numpy())
    save_i32("prompt_note_type", prompt["note_type"][0].numpy())
    save_i32("prompt_mel2note", prompt["mel2note"][0].numpy())
    save_i32("target_phoneme", target["phoneme"][0].numpy())
    save_i32("target_note_pitch", target["note_pitch"][0].numpy())
    save_i32("target_note_type", target["note_type"][0].numpy())
    save_i32("target_mel2note", target["mel2note"][0].numpy())
    print(f"[ref] prompt notes={prompt['phoneme'].shape[1]} frames={prompt['frames']}")
    print(f"[ref] target notes={target['phoneme'].shape[1]} frames={target['frames']}")
    if args.stage == "score":
        return

    # ---- reference mel ----
    import soundfile as sf
    wav, sr = sf.read(args.prompt_wav, dtype="float32", always_2d=True)
    if sr != SR:
        raise SystemExit(f"reference wav must be {SR} Hz, got {sr}")
    wav = torch.from_numpy(wav[:, 0]).unsqueeze(0)
    p_frames = prompt["frames"]
    wav = wav[:, : p_frames * HOP]
    mel_basis = sd["mel.model.mel_basis"]
    hann = sd["mel.model.hann_window"]
    pt_mel_tc = mel_spectrogram(wav, mel_basis, hann)  # [128, frames]
    pt_mel = normalize_mel(pt_mel_tc)                  # [frames, 128]
    if pt_mel.shape[0] != p_frames:
        pt_mel = pt_mel[:p_frames]
    save("reference_mel", pt_mel.numpy())
    if args.stage == "mel":
        return

    # ---- conditioning ----
    # NOTE: preflow runs over the note axis with a depthwise conv, so the
    # prompt and target note sequences MUST be processed separately. Running
    # them concatenated would let the conv see cross-boundary context and
    # shifts every frame by the padding at the joint.
    melody = args.control == "melody"

    def run_preflow(note_text, note_pitch, note_type):
        x = (F.embedding(note_text, sd["note_text_encoder.weight"])
             + F.embedding(note_pitch, sd["note_pitch_encoder.weight"])
             + F.embedding(note_type, sd["note_type_encoder.weight"]))
        for i in range(4):
            x = ConvNeXtV2Block(512, 1024, sd, f"preflow.{i}")(x)
        return x

    def shift_pitch(p):
        if melody:
            return torch.zeros_like(p)
        q = p.clone()
        q[q > 0] = q[q > 0] + args.shift
        return torch.clamp(q, 0, 255)

    feat_pt = run_preflow(prompt["phoneme"], shift_pitch(prompt["note_pitch"]),
                          prompt["note_type"])
    feat_gt = run_preflow(target["phoneme"], shift_pitch(target["note_pitch"]),
                          target["note_type"])

    # soulxsinger.py:121-153 -- the two control modes use exactly one pitch channel:
    #   melody -> f0 is used (note_pitch is zeroed by shift_pitch)
    #   score  -> note_pitch is used; gt_f0/pt_f0 are set to None, which becomes zeros
    # Keep the mel2note length for the zeros so `len_prompt_mel` and the frame count
    # stay the same (the length of f0 still truncates frames in preprocessing).
    if melody:
        pt_f0 = prompt["f0"] if prompt["f0"] is not None else torch.zeros_like(prompt["mel2note"]).float()
        gt_f0 = target["f0"] if target["f0"] is not None else torch.zeros_like(target["mel2note"]).float()
    else:
        pt_f0 = torch.zeros_like(prompt["mel2note"]).float()
        gt_f0 = torch.zeros_like(target["mel2note"]).float()
    len_prompt_mel = pt_f0.shape[1]

    f0_coarse_pt = f0_to_coarse(pt_f0)
    f0_coarse_gt = f0_to_coarse(gt_f0, f0_shift=args.shift * 5)

    exp_pt = torch.gather(feat_pt, 1, prompt["mel2note"][..., None].expand(-1, -1, feat_pt.shape[-1]))
    exp_pt = exp_pt + F.embedding(f0_coarse_pt, sd["f0_encoder.weight"])
    exp_gt = torch.gather(feat_gt, 1, target["mel2note"][..., None].expand(-1, -1, feat_gt.shape[-1]))
    exp_gt = exp_gt + F.embedding(f0_coarse_gt, sd["f0_encoder.weight"])
    expanded = torch.cat([exp_pt, exp_gt], 1)

    save("conditioning", expanded[0].numpy())
    if args.stage == "preflow":
        return

    # ---- denoise ----
    diffusion_cond = F.linear(expanded, sd["cfm_decoder.model.cond_emb.weight"],
                              sd["cfm_decoder.model.cond_emb.bias"])
    pt_decoder_inp = diffusion_cond[:, :len_prompt_mel, :]
    gt_decoder_inp = diffusion_cond[:, len_prompt_mel:, :]

    dit = DiffLlama(sd, layers=22, hidden=1024, heads=16, mel_dim=128)
    prompt_len = pt_mel.shape[0]
    target_len = gt_decoder_inp.shape[1]
    cond_full = torch.cat([pt_decoder_inp, gt_decoder_inp], 1)

    if args.noise:
        z = torch.from_numpy(np.load(args.noise)).float().unsqueeze(0)
        if z.shape[1] != target_len:
            raise SystemExit(f"noise frames {z.shape[1]} != target frames {target_len}")
    else:
        g = torch.Generator().manual_seed(args.seed)
        z = torch.randn((1, target_len, 128), generator=g)

    xt = z
    h = 1.0 / args.steps
    xt_mask_full = torch.ones((1, prompt_len + target_len))
    x_mask_tgt = torch.ones((1, target_len))
    for i in range(args.steps):
        t = torch.full((1,), (i + 0.5) * h)
        flow_pred = dit(torch.cat([pt_mel.unsqueeze(0), xt], 1), t, cond_full, xt_mask_full)
        flow_pred = flow_pred[:, prompt_len:, :]
        if args.vel_steps and i < args.vel_steps:
            save(f"vel_cond_{i}", flow_pred[0].numpy())
            uncond_raw = dit(xt, t, torch.zeros_like(gt_decoder_inp), x_mask_tgt)
            save(f"vel_uncond_{i}", uncond_raw[0].numpy())
            save(f"xt_{i}", xt[0].numpy())
        if args.cfg > 0:
            uncond = dit(xt, t, torch.zeros_like(gt_decoder_inp), x_mask_tgt)
            pos_std = flow_pred.std()
            guided = flow_pred + args.cfg * (flow_pred - uncond)
            rescaled = guided * pos_std / guided.std()
            flow_pred = RESCALE_CFG * rescaled + (1 - RESCALE_CFG) * guided
        xt = xt + flow_pred * h

    save("mel", xt[0].numpy())
    save("noise", z[0].numpy())
    if args.stage == "denoise":
        return

    # ---- vocode ----
    vocos = Vocos(sd)
    audio = vocos(xt[0].transpose(0, 1))
    save("waveform", audio[0].numpy())
    sf.write(os.path.join(args.out_dir, "waveform.wav"), audio[0].numpy(), SR, subtype="FLOAT")


if __name__ == "__main__":
    main()
