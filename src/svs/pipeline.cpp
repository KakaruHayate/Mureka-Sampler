// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include "pipeline.h"

#include "port.h"

#include "dit.h"
#include "ggml-backend.h"
#include "vocos.h"
#include "wavio.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace svs {

namespace {

double ms_since(const std::chrono::steady_clock::time_point & a) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
}

// Deterministic standard-normal noise, so a request without external noise is still
// reproducible from its seed. Matches the CLI's generator.
std::vector<float> make_noise(uint64_t seed, size_t n) {
    std::vector<float> out(n);
    uint64_t s = seed ? seed : 1;
    for (auto & v : out) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const float u = static_cast<float>((s >> 11) & 0xFFFFFF) / 16777216.0f;
        const float u2 = static_cast<float>((s >> 31) & 0xFFFFFF) / 16777216.0f;
        v = std::sqrt(-2.0f * std::log(u + 1e-12f)) * std::cos(6.283185307f * u2);
    }
    return out;
}

} // namespace

Pipeline::Pipeline(const std::string & model_path, const std::string & phoneset_path,
                   const std::string & backend_name, bool disable_coopmat2)
    : backend_name_(backend_name), model_path_(model_path), phoneset_path_(phoneset_path) {
    if (disable_coopmat2) set_env("GGML_VK_DISABLE_COOPMAT2", "1");
    const auto t0 = std::chrono::steady_clock::now();
    backend_ = ggml_backend_init_by_name(backend_name.c_str(), nullptr);
    if (!backend_) {
        std::string avail;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i)
            avail += std::string(" ") + ggml_backend_dev_name(ggml_backend_dev_get(i));
        throw std::runtime_error("cannot init backend '" + backend_name + "'; available:" + avail);
    }
    model_ = load_model(model_path, backend_);
    build_modulation_bank(*model_, backend_);
    build_dw_bank(*model_, backend_);
    phones_ = parse_phoneset(phoneset_path);
    load_ms_ = ms_since(t0);
}

Pipeline::~Pipeline() {
    model_.reset();
    if (backend_) ggml_backend_free(backend_);
}

size_t Pipeline::tensor_count() const {
    return model_ ? model_->w.all().size() : 0;
}

SynthResult Pipeline::synthesize(const std::string & prompt_wav,
                                 const std::string & prompt_meta,
                                 const std::string & target_meta,
                                 const SynthParams & params,
                                 const std::vector<float> * noise) {
    if (params.steps < 1) throw std::runtime_error("params.steps must be >= 1");
    if (params.skip_steps < 0 || params.skip_steps >= params.steps)
        throw std::runtime_error("params.skip_steps must be in [0, steps)");

    const auto t_all = std::chrono::steady_clock::now();
    SynthResult res;

    // ---- score ----
    const auto psegs = parse_metadata_file(prompt_meta);
    const auto tsegs = parse_metadata_file(target_meta);
    if (psegs.empty()) throw std::runtime_error("prompt metadata has no segments");
    if (tsegs.empty()) throw std::runtime_error("target metadata has no segments");
    const Score ps = build_score(psegs.front(), phones_);
    const Score ts = build_score(tsegs.front(), phones_);
    res.prompt_frames = ps.frames;
    res.target_frames = ts.frames;

    // ---- reference mel (prompt) ----
    auto wav = load_wav_mono_24k(prompt_wav);
    const int64_t need = ps.frames * kHop;
    if (static_cast<int64_t>(wav.size()) < need) {
        throw std::runtime_error("prompt audio is shorter than its metadata claims (" +
                                 std::to_string(wav.size()) + " < " + std::to_string(need) +
                                 " samples)");
    }
    wav.resize(static_cast<size_t>(need));
    MelFrontend mel{model_.get()};
    auto ref_mel = mel.compute(wav);
    if (static_cast<int64_t>(ref_mel.size()) != ps.frames * kNumMels)
        throw std::runtime_error("mel frame count does not match the score");

    // ---- conditioning ----
    auto t_ph = std::chrono::steady_clock::now();
    Conditioner cond;
    cond.backend = backend_;
    cond.model = model_.get();
    const bool melody = params.control == "melody";
    // Score mode shifts both segments' note_pitch (upstream soulxsinger.py:175-176);
    // melody mode shifts only the target f0.
    auto pc = cond.run(ps, melody ? 0 : params.shift, melody);
    auto tc = cond.run(ts, params.shift, melody);
    pc.insert(pc.end(), tc.begin(), tc.end());
    res.t_conditioning_ms = ms_since(t_ph);

    // ---- denoise ----
    DitOptions opt;
    opt.steps = params.steps;
    opt.skip_steps = params.skip_steps;
    opt.guidance = params.cfg;
    opt.cache = params.cache;
    opt.fn_blocks = params.cache_fn_blocks;
    opt.warmup_steps = params.cache_warmup;
    opt.residual_threshold = params.cache_threshold;
    opt.max_continuous_cached = params.cache_max_continuous;
    opt.cache_downsample = params.cache_downsample;
    opt.cache_max_accum = params.cache_max_accum;
    opt.f16_attn = true;
    opt.uncond_reuse = 0;

    Dit dit(backend_, *model_, opt);
    dit.prepare(pc, ps.frames, ts.frames, ref_mel);

    const size_t lane_n = static_cast<size_t>(ts.frames) * static_cast<size_t>(kMelDim);
    std::vector<float> noise_buf;
    if (noise) {
        if (noise->size() != lane_n)
            throw std::runtime_error("noise has " + std::to_string(noise->size()) +
                                     " values, expected " + std::to_string(lane_n));
        noise_buf = *noise;
    } else {
        noise_buf = make_noise(params.seed, lane_n);
    }

    auto t_dn = std::chrono::steady_clock::now();
    DitStats stats;
    auto gen = dit.sample(noise_buf, &stats);
    res.t_denoise_ms = ms_since(t_dn);
    res.full_steps = stats.full_steps;
    res.cached_steps = stats.cached_steps;

    // ---- vocoder ----
    auto t_vc = std::chrono::steady_clock::now();
    Vocos vocos(backend_, *model_);
    res.wav = vocos.decode(gen, ts.frames);
    res.t_vocoder_ms = ms_since(t_vc);

    if (res.wav.size() != static_cast<size_t>(ts.frames) * static_cast<size_t>(kHop))
        throw std::runtime_error("vocoder produced " + std::to_string(res.wav.size()) +
                                 " samples, expected frames*hop");
    res.mel = std::move(gen);
    res.mel_frames = ts.frames;
    res.sample_rate = kSampleRate;
    res.t_total_ms = ms_since(t_all);
    return res;
}

} // namespace svs
