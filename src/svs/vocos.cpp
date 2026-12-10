// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// SoulX-Singer SVS runtime -- Vocos vocoder.
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "vocos.h"

#include "dwconv.h"

#include "ggml-backend.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace svs {

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

// Vocos ConvNeXt block (no GRN):
//   dwconv(k=7, groups=C) -> LayerNorm -> pwconv1 -> GELU -> pwconv2 -> *gamma -> (+residual)
ggml_tensor * convnext_block(ggml_context * ctx, ggml_tensor * x, const Model & m,
                             const std::string & p, int64_t C, int64_t H,
                             ggml_tensor ** dbg_dw = nullptr, ggml_tensor ** dbg_ln = nullptr) {
    ggml_tensor * residual = x;
    ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, x));             // {T, C}
    // Direct shift-MAC instead of im2col + batched mat-vec; see dwconv.h.
    ggml_tensor * y  = dwconv_direct(ctx, m.dw.get(p + ".dwconv.weight"), xt, 3);
    y = ggml_add(ctx, y, ggml_reshape_2d(ctx, m.w.get(p + ".dwconv.bias"), 1, C));
    y = ggml_cont(ctx, ggml_transpose(ctx, y));                             // {C, T}
    if (dbg_dw) { *dbg_dw = ggml_cont(ctx, y); ggml_set_output(*dbg_dw); }

    y = ggml_norm(ctx, y, 1e-6f);
    y = ggml_mul(ctx, y, m.w.get(p + ".norm.weight"));
    y = ggml_add(ctx, y, m.w.get(p + ".norm.bias"));
    if (dbg_ln) { *dbg_ln = ggml_cont(ctx, y); ggml_set_output(*dbg_ln); }

    ggml_tensor * h = ggml_mul_mat(ctx, m.w.get(p + ".pwconv1.weight"), y);
    h = ggml_add(ctx, h, m.w.get(p + ".pwconv1.bias"));
    h = ggml_gelu_erf(ctx, h);

    ggml_tensor * o = ggml_mul_mat(ctx, m.w.get(p + ".pwconv2.weight"), h);
    o = ggml_add(ctx, o, m.w.get(p + ".pwconv2.bias"));
    o = ggml_mul(ctx, o, ggml_repeat(ctx, m.w.get(p + ".gamma"), o));
    return ggml_add(ctx, residual, o);
}

} // namespace

struct Vocos::Impl {
    ggml_backend_t backend = nullptr;
    const Model & model;
    ggml_context * ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * in = nullptr, * out = nullptr;
    // GPU iSTFT: constant inverse-DFT matrix with the window folded in, plus the
    // {kNFft, T} windowed frame output of the graph.
    ggml_context * wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    ggml_tensor * istft_w = nullptr;
    ggml_tensor * frames_out = nullptr;
    std::vector<float> win_host;
    // optional probe tensors for parity checks (block 0 internals)
    ggml_tensor * dbg_embed = nullptr, * dbg_dw = nullptr, * dbg_ln = nullptr;
    bool probe = false;
    int64_t frames = 0;

    Impl(ggml_backend_t b, const Model & m) : backend(b), model(m) {}
    ~Impl() {
        if (alloc) ggml_gallocr_free(alloc);
        if (ctx) ggml_free(ctx);
        if (wbuf) ggml_backend_buffer_free(wbuf);
        if (wctx) ggml_free(wctx);
    }

    // Read the iSTFT window out of the model and build the constant matrix.
    //   y[i] = sum_b ( Wa[i][b]*re_b + Wb[i][b]*im_b )
    // with Wa = win[i]*s*cos(2*pi*i*b/n), Wb = -win[i]*s*sin(2*pi*i*b/n), and
    // s = 1/n for the DC bin (b=0) and the Nyquist bin (b=n/2), 2/n otherwise --
    // that factor of two is the Hermitian extension (bins 1..n/2-1 each stand
    // in for a mirrored conjugate pair).
    void build_istft_weight() {
        if (istft_w) return;
        const int64_t n = kNFft, bins = kNFft / 2 + 1;
        ggml_tensor * wsrc = model.w.get("vocos.head.istft.window");
        win_host.assign(static_cast<size_t>(n), 0.0f);
        std::vector<uint8_t> tmp(ggml_nbytes(wsrc));
        ggml_backend_tensor_get(wsrc, tmp.data(), 0, tmp.size());
        if (wsrc->type == GGML_TYPE_F16) {
            const ggml_fp16_t * h = reinterpret_cast<const ggml_fp16_t *>(tmp.data());
            for (int64_t i = 0; i < n; ++i) win_host[static_cast<size_t>(i)] = ggml_fp16_to_fp32(h[i]);
        } else {
            std::memcpy(win_host.data(), tmp.data(), win_host.size() * sizeof(float));
        }

        ggml_init_params ip{};
        ip.mem_size   = ggml_tensor_overhead() * 4 + 1024;
        ip.mem_buffer = nullptr;
        ip.no_alloc   = true;
        wctx = ggml_init(ip);
        if (!wctx) throw std::runtime_error("svs: istft weight ctx alloc failed");
        // F16: the matmul is 18.8 GFLOP and an F32 operand runs it at 256 GFLOPS
        // (73 ms) versus ~7 TFLOPS for the F16 path used by every other weight in
        // the graph. Measured accuracy is identical either way (waveform cosine
        // 0.99992430), so the F32 alignment this replaced bought nothing.
        istft_w = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, 2 * bins, n);
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        if (!wbuf) throw std::runtime_error("svs: istft weight buffer alloc failed");

        // The angle only depends on (i*b) mod n, so precompute n cos/sin pairs
        // instead of calling trig 2*n*bins times (that was 150 ms of the build).
        std::vector<float> ct(static_cast<size_t>(n)), st(static_cast<size_t>(n));
        for (int64_t k = 0; k < n; ++k) {
            const double a = 2.0 * M_PI * static_cast<double>(k) / static_cast<double>(n);
            ct[static_cast<size_t>(k)] = static_cast<float>(std::cos(a));
            st[static_cast<size_t>(k)] = static_cast<float>(std::sin(a));
        }
        std::vector<float> wf(static_cast<size_t>(n) * 2 * bins);
        for (int64_t i = 0; i < n; ++i) {
            const double w = static_cast<double>(win_host[static_cast<size_t>(i)]);
            // k = (i*b) mod n via recurrence: i < n, so one conditional subtract
            // is enough and it avoids an int64 modulo per element.
            size_t k = 0;
            const size_t ki = static_cast<size_t>(i);
            for (int64_t b = 0; b < bins; ++b) {
                const double s = (b == 0 || b == bins - 1) ? 1.0 / static_cast<double>(n)
                                                           : 2.0 / static_cast<double>(n);
                wf[static_cast<size_t>(i) * 2 * bins + static_cast<size_t>(b)] =
                    static_cast<float>(w * s * static_cast<double>(ct[k]));
                wf[static_cast<size_t>(i) * 2 * bins + static_cast<size_t>(bins) + static_cast<size_t>(b)] =
                    static_cast<float>(-w * s * static_cast<double>(st[k]));
                k += ki;
                if (k >= static_cast<size_t>(n)) k -= static_cast<size_t>(n);
            }
        }
        std::vector<ggml_fp16_t> wh(wf.size());
        ggml_fp32_to_fp16_row(wf.data(), wh.data(), static_cast<int64_t>(wh.size()));
        ggml_backend_tensor_set(istft_w, wh.data(), 0, wh.size() * sizeof(ggml_fp16_t));
    }

    void build(int64_t T) {
        if (ctx && frames == T) return;
        if (alloc) { ggml_gallocr_free(alloc); alloc = nullptr; }
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
        frames = T;

        ggml_init_params ip{};
        ip.mem_size   = 512ull << 20;
        ip.mem_buffer = nullptr;
        ip.no_alloc   = true;
        ctx = ggml_init(ip);
        if (!ctx) throw std::runtime_error("svs: vocos ggml_init failed");

        in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kNumMels, T);
        ggml_set_input(in);

        // embed conv: {128, T} -> conv1d -> {T, 1024} -> transpose -> {1024, T}
        ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, in));         // {T, 128}
        ggml_tensor * x  = ggml_conv_1d(ctx, model.w.get("vocos.backbone.embed.weight"), xt, 1, 3, 1);
        x = ggml_add(ctx, x, ggml_reshape_2d(ctx, model.w.get("vocos.backbone.embed.bias"), 1, kHidden));
        x = ggml_cont(ctx, ggml_transpose(ctx, x));                          // {1024, T}
        if (probe) { dbg_embed = ggml_cont(ctx, x); ggml_set_output(dbg_embed); }

        x = ggml_norm(ctx, x, 1e-6f);
        x = ggml_mul(ctx, x, model.w.get("vocos.backbone.norm.weight"));
        x = ggml_add(ctx, x, model.w.get("vocos.backbone.norm.bias"));

        for (int64_t i = 0; i < 30; ++i) {
            const std::string p = "vocos.backbone.convnext." + std::to_string(i);
            if (i == 0 && probe) {
                x = convnext_block(ctx, x, model, p, kHidden, kInterm, &dbg_dw, &dbg_ln);
            } else {
                x = convnext_block(ctx, x, model, p, kHidden, kInterm);
            }
        }

        x = ggml_norm(ctx, x, 1e-6f);
        x = ggml_mul(ctx, x, model.w.get("vocos.backbone.final_layer_norm.weight"));
        x = ggml_add(ctx, x, model.w.get("vocos.backbone.final_layer_norm.bias"));

        out = ggml_mul_mat(ctx, model.w.get("vocos.head.out.weight"), x);
        out = ggml_add(ctx, out, model.w.get("vocos.head.out.bias"));        // {1922, T}
        ggml_set_output(out);

        // ---- iSTFT on the GPU: one matmul for the whole inverse DFT ----
        build_istft_weight();
        {
            const int64_t bins = kNFft / 2 + 1;
            ggml_tensor * logmag = ggml_view_2d(ctx, out, bins, T, out->nb[1], 0);
            ggml_tensor * phase  = ggml_view_2d(ctx, out, bins, T, out->nb[1],
                                                static_cast<size_t>(bins) * sizeof(float));
            ggml_tensor * mag = ggml_exp(ctx, ggml_clamp(ctx, logmag, -100.0f, 100.0f));
            ggml_tensor * re  = ggml_cont(ctx, ggml_mul(ctx, mag, ggml_cos(ctx, phase)));
            ggml_tensor * im  = ggml_cont(ctx, ggml_mul(ctx, mag, ggml_sin(ctx, phase)));
            ggml_tensor * xc  = ggml_concat(ctx, re, im, 0);                  // {2*bins, T}
            frames_out = ggml_mul_mat(ctx, istft_w, xc);                      // {kNFft, T}
            ggml_set_output(frames_out);
        }

        graph = ggml_new_graph_custom(ctx, 16384, false);
        ggml_build_forward_expand(graph, out);
        if (frames_out) ggml_build_forward_expand(graph, frames_out);
        if (probe) {
            for (auto * t : {dbg_embed, dbg_dw, dbg_ln}) if (t) ggml_build_forward_expand(graph, t);
        }
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!alloc || !ggml_gallocr_alloc_graph(alloc, graph))
            throw std::runtime_error("svs: vocos graph alloc failed");
    }
};

Vocos::Vocos(ggml_backend_t backend, const Model & model)
    : impl_(std::make_unique<Impl>(backend, model)) {}
Vocos::~Vocos() = default;

std::vector<float> Vocos::decode(const std::vector<float> & mel, int64_t frames,
                                std::vector<float> * spec_out,
                                std::vector<std::vector<float>> * probe) {
    Impl & s = *impl_;
    if (static_cast<int64_t>(mel.size()) != frames * kNumMels)
        throw std::runtime_error("svs: vocos mel size mismatch");
    s.probe = probe != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    s.build(frames);
    const auto t1 = std::chrono::steady_clock::now();

    ggml_backend_tensor_set(s.in, mel.data(), 0, mel.size() * sizeof(float));
    if (ggml_backend_graph_compute(s.backend, s.graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("svs: vocos compute failed");
    const auto t2 = std::chrono::steady_clock::now();

    const int64_t bins = kNFft / 2 + 1;      // 961
    std::vector<float> spec;
    if (spec_out || probe) {
        spec.resize(static_cast<size_t>(frames) * 2 * bins);
        ggml_backend_tensor_get(s.out, spec.data(), 0, spec.size() * sizeof(float));
    }
    const auto t3 = std::chrono::steady_clock::now();

    if (spec_out) *spec_out = spec;
    if (probe) {
        const size_t n = static_cast<size_t>(frames) * kHidden;
        for (auto * t : {s.dbg_embed, s.dbg_dw, s.dbg_ln}) {
            if (!t) { probe->push_back({}); continue; }
            std::vector<float> v(n);
            ggml_backend_tensor_get(t, v.data(), 0, n * sizeof(float));
            probe->push_back(std::move(v));
        }
    }

    // ---- iSTFT (host) ----
    // head output per frame: [log-mag(961) | phase(961)]
    // The reference ISTFT uses padding="same", not torch.istft's "center":
    //   pad = (win_length - hop_length)/2                      = 720
    //   output_size = (frames-1)*hop + win_length
    //   then trim `pad` from both ends  =>  frames*hop samples
    // Frame f starts at f*hop in the overlap-add buffer. The mel front end reflects by
    // the same (nfft-hop)/2, so buffer index `pad` is original sample 0 and trimming
    // `pad` is what keeps the two aligned.
    const int64_t n = kNFft, hop = kHop;
    const int64_t pad = (n - hop) / 2;
    const int64_t total = (frames - 1) * hop + n;
    std::vector<float> audio(static_cast<size_t>(total), 0.0f);
    std::vector<float> win(static_cast<size_t>(n));
    {
        std::vector<uint8_t> tmp(ggml_nbytes(s.model.w.get("vocos.head.istft.window")));
        ggml_backend_tensor_get(s.model.w.get("vocos.head.istft.window"), tmp.data(), 0, tmp.size());
        if (s.model.w.get("vocos.head.istft.window")->type == GGML_TYPE_F16) {
            ggml_fp16_t * w = reinterpret_cast<ggml_fp16_t *>(tmp.data());
            for (int64_t i = 0; i < n; ++i) win[static_cast<size_t>(i)] = ggml_fp16_to_fp32(w[i]);
        } else {
            std::memcpy(win.data(), tmp.data(), win.size() * sizeof(float));
        }
    }
    std::vector<float> env(static_cast<size_t>(total), 0.0f);

    // The inverse DFT already ran in the graph (one matmul with the window
    // folded in), so all that is left is the overlap-add. env[] accumulates the
    // squared window for the final normalisation.
    std::vector<float> yfr(static_cast<size_t>(n) * static_cast<size_t>(frames));
    ggml_backend_tensor_get(s.frames_out, yfr.data(), 0, yfr.size() * sizeof(float));
    for (int64_t f = 0; f < frames; ++f) {
        const size_t base = static_cast<size_t>(f) * hop;
        const float * col = yfr.data() + static_cast<size_t>(f) * n;
        for (int64_t i = 0; i < n; ++i) {
            const size_t at = base + static_cast<size_t>(i);
            if (at >= audio.size()) break;
            const float w = win[static_cast<size_t>(i)];
            audio[at] += col[static_cast<size_t>(i)];
            env[at]   += w * w;
        }
    }
    for (size_t i = 0; i < audio.size(); ++i)
        if (env[i] > 1e-8f) audio[i] /= env[i];

    // padding="same": trim `pad` from both ends, which leaves exactly frames*hop.
    std::vector<float> out(audio.begin() + pad, audio.end() - pad);
    if (std::getenv("SVS_VOCOS_PROF")) {
        const auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto t4 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[vocos-prof] build=%.1f compute=%.1f spec_get=%.1f istft=%.1f ms\n",
                     ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4));
    }
    return out;
}

} // namespace svs
