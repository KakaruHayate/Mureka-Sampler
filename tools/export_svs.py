#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Export a SoulX-Singer SVS checkpoint to the svs runtime weight container.

Only the DiT (cfm_decoder), score conditioner (preflow / embeddings) and Vocos
are exported. External preprocessing models are not part of the package.

Container format (little-endian):
    magic   "SVSW"            4 bytes
    version uint32            = 1
    count   uint32            number of tensors
    config  json length uint32 + json bytes (padded to 8)
    per tensor:
        name length uint32 + name bytes (padded to 8)
        ndim uint32, dtype uint32 (0=f32, 1=f16)
        dims[ndim] int64      ggml order: ne[0] is the fastest-varying axis
        data offset uint64    absolute, 8-byte aligned
        nbytes uint64
    data blob

ggml ne order vs PyTorch shape: PyTorch [out, in] linear weight becomes
ggml [in, out] (ne0=in, ne1=out), i.e. dims are reversed. Conv1d weights
[out, in, k] become [k, in, out]. No transposition of the payload itself is
needed because reversing the dims tuple of a contiguous row-major buffer
already yields the ggml layout.

Usage:
  python export_svs.py --checkpoint model.pt --out svs_model.bin [--dtype f32|f16]
"""
import argparse
import json
import re
import struct
import sys

import numpy as np
import torch

F32, F16, Q8 = 0, 1, 2

# Tensors that stay F32 in every export: read on the host, never uploaded.
HOST_F32 = {"mel.mel_basis"}

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_writer import (  # noqa: E402
    write_gguf, GGML_F32, GGML_F16, GGML_Q8_0,
    T_STRING, T_INT32, T_FLOAT32, T_BOOL, T_UINT32,
)

DIT = "cfm_decoder.model.diff_estimator."
VOC = "vocoder.model."
CONV = "cfm_decoder.model."


def pack_group(prefix, sd, has_grn):
    """ConvNeXt block tensors in ggml order.

    preflow blocks carry a GRN (grn.gamma / grn.beta); Vocos blocks do not.
    """
    out = []
    out.append((f"{prefix}.dwconv.weight", sd[f"{prefix}.dwconv.weight"]))
    out.append((f"{prefix}.dwconv.bias", sd[f"{prefix}.dwconv.bias"]))
    out.append((f"{prefix}.norm.weight", sd[f"{prefix}.norm.weight"]))
    out.append((f"{prefix}.norm.bias", sd[f"{prefix}.norm.bias"]))
    out.append((f"{prefix}.pwconv1.weight", sd[f"{prefix}.pwconv1.weight"]))
    out.append((f"{prefix}.pwconv1.bias", sd[f"{prefix}.pwconv1.bias"]))
    if has_grn:
        out.append((f"{prefix}.grn.gamma", sd[f"{prefix}.grn.gamma"].reshape(-1)))
        out.append((f"{prefix}.grn.beta", sd[f"{prefix}.grn.beta"].reshape(-1)))
    out.append((f"{prefix}.pwconv2.weight", sd[f"{prefix}.pwconv2.weight"]))
    out.append((f"{prefix}.pwconv2.bias", sd[f"{prefix}.pwconv2.bias"]))
    return out


def collect(sd):
    """Return ordered list of (name, torch.Tensor)."""
    items = []

    def add(name, t):
        items.append((name, t))

    # ---- mel frontend ----
    add("mel.mel_basis", sd["mel.model.mel_basis"])
    add("mel.hann_window", sd["mel.model.hann_window"])

    # ---- score conditioner ----
    add("score.note_text_encoder.weight", sd["note_text_encoder.weight"])
    add("score.note_pitch_encoder.weight", sd["note_pitch_encoder.weight"])
    add("score.note_type_encoder.weight", sd["note_type_encoder.weight"])
    add("score.f0_encoder.weight", sd["f0_encoder.weight"])
    for i in range(4):
        for suffix, t in pack_group(f"preflow.{i}", sd, True):
            add("score." + suffix, t)

    # ---- condition projection ----
    add("cond.cond_emb.weight", sd[CONV + "cond_emb.weight"])
    add("cond.cond_emb.bias", sd[CONV + "cond_emb.bias"])

    # ---- DiT ----
    add("dit.diff_step_mlp.0.weight", sd[DIT + "diff_step_mlp.0.weight"])
    add("dit.diff_step_mlp.0.bias", sd[DIT + "diff_step_mlp.0.bias"])
    add("dit.diff_step_mlp.2.weight", sd[DIT + "diff_step_mlp.2.weight"])
    add("dit.diff_step_mlp.2.bias", sd[DIT + "diff_step_mlp.2.bias"])
    add("dit.cond_mlp.0.weight", sd[DIT + "cond_mlp.0.weight"])
    add("dit.cond_mlp.0.bias", sd[DIT + "cond_mlp.0.bias"])
    add("dit.cond_mlp.2.weight", sd[DIT + "cond_mlp.2.weight"])
    add("dit.cond_mlp.2.bias", sd[DIT + "cond_mlp.2.bias"])
    add("dit.mel_mlp.0.weight", sd[DIT + "mel_mlp.0.weight"])
    add("dit.mel_mlp.0.bias", sd[DIT + "mel_mlp.0.bias"])
    add("dit.mel_mlp.2.weight", sd[DIT + "mel_mlp.2.weight"])
    add("dit.mel_mlp.2.bias", sd[DIT + "mel_mlp.2.bias"])
    add("dit.mel_out_mlp.0.weight", sd[DIT + "mel_out_mlp.0.weight"])
    add("dit.mel_out_mlp.0.bias", sd[DIT + "mel_out_mlp.0.bias"])
    add("dit.mel_out_mlp.2.weight", sd[DIT + "mel_out_mlp.2.weight"])
    add("dit.mel_out_mlp.2.bias", sd[DIT + "mel_out_mlp.2.bias"])
    add("dit.norm.to_weight.weight", sd[DIT + "norm.to_weight.weight"])
    add("dit.norm.to_weight.bias", sd[DIT + "norm.to_weight.bias"])

    layers = 0
    while f"{DIT}layers.{layers}.mlp.gate_proj.weight" in sd:
        p = f"{DIT}layers.{layers}."
        lp = f"dit.layers.{layers}."
        # q/k/v merged into one {kHidden, 3*kHidden} weight: one matmul per layer
        # instead of three (the layer input is read once, and two kernel launches
        # per layer disappear). Row order is q, k, v, which is the order the
        # runtime slices out of the fused {3*kHidden, n} output.
        add(lp + "self_attn.qkv_proj.weight",
            torch.cat([sd[p + "self_attn.q_proj.weight"],
                       sd[p + "self_attn.k_proj.weight"],
                       sd[p + "self_attn.v_proj.weight"]], dim=0))
        add(lp + "self_attn.o_proj.weight", sd[p + "self_attn.o_proj.weight"])
        # gate and up are merged into ONE {kHidden, 2*kFfn} weight so the runtime
        # does a single matmul and feeds it straight to ggml_swiglu, which halves
        # ne0 into gate|up. torch.cat(dim=0) on (kFfn, kHidden) puts gate's rows
        # first, which is what the GLU kernel expects; this is byte-identical to
        # tools/repack_svsw.py --gate-up, kept for already-exported files.
        add(lp + "mlp.gate_up_proj.weight",
            torch.cat([sd[p + "mlp.gate_proj.weight"], sd[p + "mlp.up_proj.weight"]], dim=0))
        add(lp + "mlp.down_proj.weight", sd[p + "mlp.down_proj.weight"])
        add(lp + "input_layernorm.to_weight.weight", sd[p + "input_layernorm.to_weight.weight"])
        add(lp + "input_layernorm.to_weight.bias", sd[p + "input_layernorm.to_weight.bias"])
        add(lp + "post_attention_layernorm.to_weight.weight",
            sd[p + "post_attention_layernorm.to_weight.weight"])
        add(lp + "post_attention_layernorm.to_weight.bias",
            sd[p + "post_attention_layernorm.to_weight.bias"])
        layers += 1

    # ---- Vocos ----
    add("vocos.backbone.embed.weight", sd[VOC + "backbone.embed.weight"])
    add("vocos.backbone.embed.bias", sd[VOC + "backbone.embed.bias"])
    add("vocos.backbone.norm.weight", sd[VOC + "backbone.norm.weight"])
    add("vocos.backbone.norm.bias", sd[VOC + "backbone.norm.bias"])
    i = 0
    while f"{VOC}backbone.convnext.{i}.dwconv.weight" in sd:
        # pack_group keeps the full source prefix; strip it so the runtime's
        # "vocos.backbone.convnext.N.*" lookup matches.
        for suffix, t in pack_group(f"{VOC}backbone.convnext.{i}", sd, False):
            add("vocos." + suffix[len(VOC):], t)
        add(f"vocos.backbone.convnext.{i}.gamma",
            sd[f"{VOC}backbone.convnext.{i}.gamma"])
        i += 1
    add("vocos.backbone.final_layer_norm.weight", sd[VOC + "backbone.final_layer_norm.weight"])
    add("vocos.backbone.final_layer_norm.bias", sd[VOC + "backbone.final_layer_norm.bias"])
    add("vocos.head.out.weight", sd[VOC + "head.out.weight"])
    add("vocos.head.out.bias", sd[VOC + "head.out.bias"])
    add("vocos.head.istft.window", sd[VOC + "head.istft.window"])

    return items, layers


def pad8(b):
    return b + b"\x00" * ((8 - len(b) % 8) % 8)


def quantize_q8_0(a):
    """Quantize a float32 array to ggml Q8_0 blocks.

    ggml layout: block_q8_0 = { fp16 d; int8 qs[32] }  -> 34 bytes per 32 values.
    Reference (ggml-quants.c quantize_row_q8_0_ref):
        d  = amax / 127
        id = 1/d  (0 when d == 0)
        qs = roundf(x * id)      # roundf = half away from zero, not half-to-even
    Blocks run along ne0, i.e. the LAST torch dimension, which is contiguous in
    both layouts, so a flat reshape is correct.
    """
    flat = a.reshape(-1, 32)
    amax = np.abs(flat).max(axis=1)
    d = amax / 127.0
    id_ = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0)
    scaled = flat * id_[:, None]
    # roundf semantics: half away from zero
    q = np.trunc(scaled + np.copysign(0.5, scaled)).clip(-128, 127).astype(np.int8)
    dh = d.astype(np.float16)
    out = np.empty((flat.shape[0], 34), dtype=np.uint8)
    out[:, 0:2] = dh.view(np.uint8).reshape(-1, 2)
    out[:, 2:34] = q.view(np.uint8)
    return out.tobytes()


# Weights worth quantizing: 2-D matmul operands whose ne0 (last torch dim) is a
# multiple of 32. Everything else (norms, biases, conv kernels, embedding
# tables used by get_rows, the istft window) stays F16/F32.
Q8_PATTERNS = [
    r"^dit\.layers\.\d+\.self_attn\.[qkvo]_proj\.weight$",
    r"^dit\.layers\.\d+\.mlp\.(gate|up|down)_proj\.weight$",
    r"^dit\.(mel_mlp|mel_out_mlp|cond_mlp|diff_step_mlp)\.(0|2)\.weight$",
    r"^cond\.cond_emb\.weight$",
    r"^vocos\.backbone\.convnext\.\d+\.pwconv[12]\.weight$",
    r"^vocos\.head\.out\.weight$",
]


def q8_eligible(name, a):
    if a.ndim != 2:
        return False
    if a.shape[-1] % 32 != 0:
        return False
    return any(re.match(p, name) for p in Q8_PATTERNS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="f16", choices=["f32", "f16", "q8"],
                    help="f16 is the shipping format (and the only one we build a "
                         "GGUF from); f32 is for parity debugging, q8 is opt-in")
    args = ap.parse_args()

    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    items, layers = collect(sd)

    config = {
        "layers": layers,
        "hidden": 1024,
        "intermediate": 4096,
        "heads": 16,
        "mel_dim": 128,
        "cond_dim": 512,
        "sample_rate": 24000,
        "hop": 480,
        "n_fft": 1920,
        "num_mels": 128,
        "mel_mean": -4.92,
        "mel_var": 8.14,
        "vocos_blocks": sum(1 for n, _ in items if n.endswith(".gamma") and n.startswith("vocos.")),
    }

    entries = []
    blobs = []
    offset = 0
    total = 0
    for name, t in items:
        a = t.detach().cpu().float().contiguous().numpy()
        dtype = F32
        quantized = False
        if args.dtype == "q8" and q8_eligible(name, a):
            data = quantize_q8_0(a)
            dtype = Q8
            quantized = True
        elif args.dtype in ("f16", "q8"):
            # Tensors the HOST consumes must stay F32: they never go to the GPU, so
            # F16 storage buys nothing and only adds error. The mel filterbank is
            # the one that matters -- the reference builds the mel spectrogram from
            # an F32 filterbank, and rounding it costs 1.6e-4 of max_abs in the mel
            # (vs 1.3e-4 with an F32 basis).
            host_f32 = name in HOST_F32
            if not host_f32 and a.ndim >= 2 and a.size >= 4096:
                a = a.astype(np.float16)
                dtype = F16
        if not quantized:
            data = a.tobytes()
        nbytes = len(data)
        entries.append({
            "name": name,
            "ndim": a.ndim,
            "dtype": dtype,
            "dims": list(reversed(a.shape)),   # ggml ne order
            "offset": offset,
            "nbytes": nbytes,
        })
        blobs.append(pad8(data))
        offset += len(pad8(data))
        total += nbytes

    if args.out.lower().endswith(".gguf"):
        gguf_t = {F32: GGML_F32, F16: GGML_F16, Q8: GGML_Q8_0}
        kvs = [
            ("general.architecture", T_STRING, "svs"),
            ("general.name", T_STRING, "soulx-singer-svs"),
            ("general.file_type", T_UINT32, 1 if args.dtype == "f16" else 0),
            ("general.alignment", T_UINT32, 32),
        ]
        for k, v in config.items():
            if isinstance(v, bool):
                kvs.append(("svs." + k, T_BOOL, v))
            elif isinstance(v, int):
                kvs.append(("svs." + k, T_INT32, v))
            elif isinstance(v, float):
                kvs.append(("svs." + k, T_FLOAT32, v))
            else:
                kvs.append(("svs." + k, T_STRING, str(v)))
        tensors = [(e["name"], gguf_t[e["dtype"]], list(e["dims"]), b[:e["nbytes"]])
                   for e, b in zip(entries, blobs)]
        hb, db = write_gguf(args.out, kvs, tensors)
        print(f"[export] {args.out}")
        print(f"[export] gguf header={hb} data={db} total={hb + db} tensors={len(tensors)}")
        print(f"[export] payload={total / 1e6:.1f} MB, dtype={args.dtype}")
        return

    header = bytearray()
    header += b"SVSW"
    header += struct.pack("<II", 1, len(entries))
    cfg = json.dumps(config).encode()
    header += struct.pack("<I", len(cfg))
    header += pad8(cfg)
    for e in entries:
        nb = e["name"].encode()
        header += struct.pack("<I", len(nb))
        header += pad8(nb)
        header += struct.pack("<II", e["ndim"], e["dtype"])
        for d in e["dims"]:
            header += struct.pack("<q", d)
        header += struct.pack("<QQ", e["offset"], e["nbytes"])

    base = len(header)
    with open(args.out, "wb") as f:
        f.write(header)
        # data offsets are relative to the start of the data section
        for b in blobs:
            f.write(b)

    print(f"[export] {args.out}")
    print(f"[export] header={base} bytes, data={offset} bytes, total={base + offset} bytes")
    print(f"[export] tensors={len(entries)}, layers={layers}, vocos_blocks={config['vocos_blocks']}")
    print(f"[export] payload={total / 1e6:.1f} MB, dtype={args.dtype}")


if __name__ == "__main__":
    main()

