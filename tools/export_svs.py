#!/usr/bin/env python3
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
import struct
import sys

import numpy as np
import torch

F32, F16 = 0, 1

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
        add(lp + "self_attn.q_proj.weight", sd[p + "self_attn.q_proj.weight"])
        add(lp + "self_attn.k_proj.weight", sd[p + "self_attn.k_proj.weight"])
        add(lp + "self_attn.v_proj.weight", sd[p + "self_attn.v_proj.weight"])
        add(lp + "self_attn.o_proj.weight", sd[p + "self_attn.o_proj.weight"])
        # gate_proj is the gate half; up_proj is the up half. The runtime
        # splits them again, so keep them separate and correctly ordered.
        add(lp + "mlp.gate_proj.weight", sd[p + "mlp.gate_proj.weight"])
        add(lp + "mlp.up_proj.weight", sd[p + "mlp.up_proj.weight"])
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="f32", choices=["f32", "f16"])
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
        if args.dtype == "f16":
            # keep 1-D / tiny tensors in f32: norms, biases, mel basis, window
            if a.ndim >= 2 and a.size >= 4096:
                a = a.astype(np.float16)
                dtype = F16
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
