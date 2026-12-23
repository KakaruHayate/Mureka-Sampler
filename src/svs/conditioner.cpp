// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// SoulX-Singer SVS runtime -- score conditioner (preflow).
//
// IMPORTANT (graph-optimisation note): everything in this file is invariant
// across the diffusion steps. It is computed ONCE per request and its result
// is fed to the DiT as a persistent tensor. Nothing here may be placed inside
// the per-step DiT graph.
#include <cstdint>
#include <string>
#include <vector>
#include "conditioning.h"

#include "dwconv.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace svs {

namespace {

// ConvNeXt block on [T, C] (ggml ne = {C, T}).
//   dwconv(k=7, groups=C) -> LayerNorm -> pwconv1 -> GELU -> [GRN] -> pwconv2 -> (+residual)
ggml_tensor * convnext_block(ggml_context * ctx, ggml_tensor * x, const Model & m, const std::string & p,
                             int64_t C, int64_t H, bool has_grn,
                             ggml_tensor ** dbg_dw = nullptr, ggml_tensor ** dbg_ln = nullptr) {
    ggml_tensor * residual = x;

    // depthwise conv over the note axis; input {T, C}, kernel {K, 1, C}
    ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, x));           // {T, C}
    // Direct shift-MAC instead of im2col + batched mat-vec; see dwconv.h. Uses the
    // tap-major {C, K} table rather than the stored {K, 1, C} kernel.
    ggml_tensor * y  = dwconv_direct(ctx, m.dw.get(p + ".dwconv.weight"), xt, 3);  // {T, C}
    ggml_tensor * b  = m.w.get(p + ".dwconv.bias");                     // {C}
    y = ggml_add(ctx, y, ggml_reshape_2d(ctx, b, 1, C));
    y = ggml_cont(ctx, ggml_transpose(ctx, y));                          // {C, T}
    if (dbg_dw) { *dbg_dw = ggml_cont(ctx, y); ggml_set_output(*dbg_dw); }

    // LayerNorm over ne0 = C
    y = ggml_norm(ctx, y, 1e-6f);
    y = ggml_mul(ctx, y, m.w.get(p + ".norm.weight"));
    y = ggml_add(ctx, y, m.w.get(p + ".norm.bias"));
    if (dbg_ln) { *dbg_ln = ggml_cont(ctx, y); ggml_set_output(*dbg_ln); }

    // pwconv1: {C, T} x {C, H} -> {H, T}
    ggml_tensor * h = ggml_mul_mat(ctx, m.w.get(p + ".pwconv1.weight"), y);
    h = ggml_add(ctx, h, m.w.get(p + ".pwconv1.bias"));

    if (has_grn) {
        // reference: act = GELU (exact erf), then GRN over the note axis.
        //   h is {H, T} with T = notes; torch.norm(x, p=2, dim=1) reduces T.
        //   ggml_sum_rows / ggml_mean reduce ne0, so transpose to make the
        //   wanted axis the ne0 axis.
        h = ggml_gelu_erf(ctx, h);
        ggml_tensor * sq   = ggml_sqr(ctx, h);                             // {H, T}
        ggml_tensor * st   = ggml_cont(ctx, ggml_transpose(ctx, sq));       // {T, H}
        ggml_tensor * gx   = ggml_sqrt(ctx, ggml_sum_rows(ctx, st));        // {1, H} per-channel norm
        ggml_tensor * gxt  = ggml_cont(ctx, ggml_transpose(ctx, gx));       // {H, 1}
        ggml_tensor * mean = ggml_mean(ctx, gxt);                           // {1, 1} mean over channels
        ggml_tensor * nx   = ggml_div(ctx, gx, ggml_scale_bias(ctx, mean, 1.0f, 1e-6f));  // {1, H}
        ggml_tensor * nxh  = ggml_reshape_2d(ctx, nx, H, 1);                // {H, 1}
        ggml_tensor * gamma = ggml_reshape_2d(ctx, m.w.get(p + ".grn.gamma"), H, 1);
        ggml_tensor * beta  = ggml_reshape_2d(ctx, m.w.get(p + ".grn.beta"),  H, 1);
        ggml_tensor * scaled = ggml_mul(ctx, ggml_mul(ctx, h, ggml_repeat(ctx, nxh, h)),
                                        ggml_repeat(ctx, gamma, h));
        scaled = ggml_add(ctx, scaled, ggml_repeat(ctx, beta, h));
        h = ggml_add(ctx, h, scaled);
    } else {
        h = ggml_gelu_erf(ctx, h);
    }

    // pwconv2: {H, T} x {H, C} -> {C, T}
    ggml_tensor * o = ggml_mul_mat(ctx, m.w.get(p + ".pwconv2.weight"), h);
    o = ggml_add(ctx, o, m.w.get(p + ".pwconv2.bias"));

    return ggml_add(ctx, residual, o);
}

} // namespace

Conditioner::~Conditioner() {
    if (alloc) ggml_gallocr_free(alloc);
    if (buf) ggml_backend_buffer_free(buf);
    if (ctx) ggml_free(ctx);
}

void Conditioner::build(int64_t n_notes, int64_t n_frames) {
    if (ctx && notes == n_notes && frames == n_frames) return;
    if (alloc) { ggml_gallocr_free(alloc); alloc = nullptr; }
    if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
    if (ctx) { ggml_free(ctx); ctx = nullptr; }

    notes  = n_notes;
    frames = n_frames;

    ggml_init_params ip{};
    ip.mem_size   = 64ull << 20;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ctx = ggml_init(ip);
    if (!ctx) throw std::runtime_error("svs: conditioner ggml_init failed");

    in_text   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_notes);
    in_pitch  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_notes);
    in_type   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_notes);
    in_frames = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_frames);
    in_f0     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_frames);
    for (auto * t : {in_text, in_pitch, in_type, in_frames, in_f0}) ggml_set_input(t);

    // embeddings -> {512, notes}
    ggml_tensor * x = ggml_get_rows(ctx, model->note_text,  in_text);
    x = ggml_add(ctx, x, ggml_get_rows(ctx, model->note_pitch, in_pitch));
    x = ggml_add(ctx, x, ggml_get_rows(ctx, model->note_type,  in_type));

    // preflow: 4 ConvNeXtV2 blocks over the note axis, {512, notes}
    ggml_tensor * dbg = nullptr;
    for (int i = 0; i < 4; ++i) {
        const bool probe0 = (i == 0) && !dbg_path.empty();
        x = convnext_block(ctx, x, *model, "score.preflow." + std::to_string(i), kCondDim, 2 * kCondDim, true,
                           probe0 ? &dbg_dw : nullptr, probe0 ? &dbg_ln : nullptr);
        if (!dbg_path.empty()) {
            dbg_blocks[i] = ggml_cont(ctx, x);
            ggml_set_output(dbg_blocks[i]);
        }
    }

    // expand to mel frames: gather rows by mel2note -> {512, frames}
    ggml_tensor * expanded = ggml_get_rows(ctx, x, in_frames);

    // add f0 embedding
    expanded = ggml_add(ctx, expanded, ggml_get_rows(ctx, model->f0_emb, in_f0));

    out = ggml_cont(ctx, expanded);
    ggml_set_output(out);

    graph = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(graph, out);

    if (!dbg_path.empty()) {
        for (int i = 0; i < 4; ++i) ggml_build_forward_expand(graph, dbg_blocks[i]);
        if (dbg_dw) ggml_build_forward_expand(graph, dbg_dw);
        if (dbg_ln) ggml_build_forward_expand(graph, dbg_ln);
    }

    buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) throw std::runtime_error("svs: conditioner buffer alloc failed");
    alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!alloc || !ggml_gallocr_alloc_graph(alloc, graph))
        throw std::runtime_error("svs: conditioner graph alloc failed");
}

std::vector<float> Conditioner::run(const Score & score, int pitch_shift, bool melody) {
    build(static_cast<int64_t>(score.phonemes.size()), score.frames);

    // Exactly ONE pitch channel is live, mirroring soulxsinger.py:121-153:
    //   melody -> f0 is the pitch input;  note_pitch is set to None (zeros)
    //   score  -> note_pitch is the pitch input; f0 is set to None, i.e. zeros
    // Previously score mode fed BOTH channels (meta f0 still went into f0_encoder),
    // so a score meta that carried f0 mixed two pitch signals and was not the
    // reference behaviour. The f0 *values* are ignored in score mode, but the f0
    // *length* still truncates the frame count in build_score() -- upstream
    // data_processor.process() does that regardless of control.
    std::vector<int32_t> pitch = score.pitches;
    if (melody) {
        std::fill(pitch.begin(), pitch.end(), 0);
    } else {
        for (auto & p : pitch) if (p > 0) p = std::clamp(p + pitch_shift, 0, 255);
    }

    ggml_backend_tensor_set(in_text,   score.phonemes.data(), 0, score.phonemes.size() * sizeof(int32_t));
    ggml_backend_tensor_set(in_pitch,  pitch.data(),         0, pitch.size() * sizeof(int32_t));
    ggml_backend_tensor_set(in_type,   score.types.data(),   0, score.types.size() * sizeof(int32_t));
    ggml_backend_tensor_set(in_frames, score.mel2note.data(), 0, score.mel2note.size() * sizeof(int32_t));

    std::vector<int32_t> f0_bins(static_cast<size_t>(score.frames), 0);
    if (melody) {
        for (int64_t i = 0; i < score.frames; ++i)
            f0_bins[static_cast<size_t>(i)] = f0_to_coarse(score.f0[static_cast<size_t>(i)], pitch_shift * 5);
    }
    ggml_backend_tensor_set(in_f0, f0_bins.data(), 0, f0_bins.size() * sizeof(int32_t));

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("svs: conditioner compute failed");

    std::vector<float> result(static_cast<size_t>(score.frames) * kCondDim);
    ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));

    if (!dbg_path.empty() && !dbg_written) {
        dbg_written = true;
        const size_t n = static_cast<size_t>(score.phonemes.size()) * kCondDim;
        auto dump = [&](ggml_tensor * t, const char * suffix) {
            if (!t) return;
            std::vector<float> blk(n);
            ggml_backend_tensor_get(t, blk.data(), 0, n * sizeof(float));
            std::string p = dbg_path + suffix;
            FILE * f = std::fopen(p.c_str(), "wb");
            if (f) { std::fwrite(blk.data(), 4, n, f); std::fclose(f); }
        };
        for (int i = 0; i < 4; ++i) dump(dbg_blocks[i], (".b" + std::to_string(i)).c_str());
        dump(dbg_dw, ".dw");
        dump(dbg_ln, ".ln");
        std::printf("[svs] wrote probes to %s.{dw,ln,b0..b3} (%zu floats each)\n", dbg_path.c_str(), n);
    }
    return result;
}

} // namespace svs
