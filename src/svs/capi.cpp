// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// C ABI surface (include/svs_capi.h) over the resident Pipeline. Keep every rule in
// docs/API.md intact here: JSON in / JSON out, no exception escapes, strings owned by
// the library until svs_free_string, and request paths confined to the configured root.
#include <cstdint>
#include <stdexcept>
#include <utility>
#include "svs_capi.h"

#include "json.h"
#include "pipeline.h"
#include "wavio.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr const char * kApi = "svs/v1";

struct Handle {
    std::unique_ptr<svs::Pipeline> pipeline;
    std::mutex mutex;                 // one synthesize at a time
    fs::path root;
    bool allow_absolute = false;
    bool deterministic = false;
    std::string backend;
    std::string model_path;
    std::string phoneset_path;
};

char * dup_string(const std::string & s) {
    char * p = static_cast<char *>(std::malloc(s.size() + 1));
    if (!p) return nullptr;
    std::memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    return p;
}

svs::Json error_json(const char * code, const std::string & message) {
    svs::Json j = svs::Json::object();
    j.set("ok", svs::Json::boolean(false));
    svs::Json e = svs::Json::object();
    e.set("code", svs::Json::str(code));
    e.set("message", svs::Json::str(message));
    j.set("error", std::move(e));
    return j;
}

// Resolves a request-supplied path against the configured root and refuses anything
// that escapes it. This is part of the contract (docs/API.md section 6), not a detail:
// without it the API would be an arbitrary-file-read primitive.
bool resolve_path(const Handle & h, const std::string & in, bool must_exist,
                  fs::path * out, std::string * err) {
    if (in.empty()) { *err = "empty path"; return false; }
    fs::path p(in);
    if (p.is_absolute() && !h.allow_absolute) {
        *err = "absolute paths are disabled; use a path relative to the service root";
        return false;
    }
    if (!p.is_absolute()) p = h.root / p;

    std::error_code ec;
    fs::path canon = fs::weakly_canonical(p, ec);
    if (ec) { *err = "cannot resolve path: " + ec.message(); return false; }

    const fs::path root_canon = fs::weakly_canonical(h.root, ec);
    if (ec) { *err = "cannot resolve service root: " + ec.message(); return false; }

    // Prefix match on whole components, so /root/ab does not admit /root/abc.
    auto ri = root_canon.begin();
    auto ci = canon.begin();
    for (; ri != root_canon.end(); ++ri, ++ci) {
        if (ci == canon.end() || *ri != *ci) {
            *err = "path escapes the service root";
            return false;
        }
    }
    if (must_exist && !fs::exists(canon, ec)) { *err = "no such file"; return false; }
    *out = canon;
    return true;
}

// Reads a whole noise file as float32. Raw little-endian is the contract; a .npy
// float32 array is also accepted so the repository's own dumps work unchanged.
// Row-major [frames,128] is expected; a Fortran-order (frames,128) array is transposed.
bool read_noise_all(const fs::path & path, std::vector<float> * out, std::string * err) {
    FILE * f = std::fopen(path.string().c_str(), "rb");
    if (!f) { *err = "cannot open noise file"; return false; }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) { std::fclose(f); *err = "empty noise file"; return false; }
    std::vector<unsigned char> raw(static_cast<size_t>(sz));
    const size_t got = std::fread(raw.data(), 1, raw.size(), f);
    std::fclose(f);
    if (got != raw.size()) { *err = "short read on noise file"; return false; }

    size_t off = 0;
    bool fortran = false;
    if (raw.size() > 10 && std::memcmp(raw.data(), "\x93NUMPY", 6) == 0) {
        uint16_t hlen = 0;
        std::memcpy(&hlen, raw.data() + 8, 2);
        off = 10u + hlen;
        if (off > raw.size()) { *err = "corrupt npy header"; return false; }
        const std::string hdr(reinterpret_cast<const char *>(raw.data() + 10), hlen);
        fortran = hdr.find("'fortran_order': True") != std::string::npos;
    }
    const size_t n = (raw.size() - off) / sizeof(float);
    out->resize(n);
    std::memcpy(out->data(), raw.data() + off, n * sizeof(float));
    if (fortran && n % 128 == 0) {
        const size_t frames = n / 128;
        std::vector<float> rm(n);
        for (size_t t = 0; t < frames; ++t)
            for (size_t c = 0; c < 128; ++c) rm[t * 128 + c] = (*out)[c * frames + t];
        out->swap(rm);
    }
    return true;
}

void write_raw_f32(const fs::path & path, const std::vector<float> & v) {
    FILE * f = std::fopen(path.string().c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path.string());
    std::fwrite(v.data(), sizeof(float), v.size(), f);
    std::fclose(f);
}

svs::Json manifest_json() {
    svs::Json j = svs::Json::object();
    j.set("service", svs::Json::str("mureka-sampler/svs"));
    j.set("api", svs::Json::str(kApi));
    j.set("abi_version", svs::Json::num(SVS_ABI_VERSION));

    svs::Json caps = svs::Json::object();
    caps.set("cache", svs::Json::boolean(true));
    caps.set("noise_in", svs::Json::boolean(true));
    caps.set("mel_out", svs::Json::boolean(true));
    caps.set("skip_steps", svs::Json::boolean(true));
    caps.set("path_sandbox", svs::Json::boolean(true));
    svs::Json controls = svs::Json::array();
    controls.push(svs::Json::str("score"));
    controls.push(svs::Json::str("melody"));
    caps.set("control", std::move(controls));
    j.set("capabilities", std::move(caps));
    return j;
}

} // namespace

// ---------------------------------------------------------------------------
// Exported symbols
// ---------------------------------------------------------------------------
extern "C" {

uint32_t svs_abi_version(void) { return SVS_ABI_VERSION; }

char * svs_manifest(void) { return dup_string(manifest_json().dump()); }

void svs_free_string(char * s) { std::free(s); }

void * svs_open(const char * config_json, char ** err) {
    if (err) *err = nullptr;
    const auto fail = [&](const char * code, const std::string & msg) -> void * {
        if (err) *err = dup_string(error_json(code, msg).dump());
        return nullptr;
    };
    if (!config_json) return fail("invalid_request", "config_json is required");

    std::string perr;
    svs::Json cfg = svs::Json::parse(config_json, &perr);
    if (!cfg.is_object()) return fail("invalid_json", perr.empty() ? "config must be an object" : perr);

    std::string model, phoneset;
    if (!cfg.get_string("model", &model) || model.empty())
        return fail("invalid_request", "config.model is required");
    if (!cfg.get_string("phoneset", &phoneset) || phoneset.empty())
        return fail("invalid_request", "config.phoneset is required");

    auto h = std::make_unique<Handle>();
    std::error_code ec;
    h->root = fs::current_path(ec);
    std::string root;
    if (cfg.get_string("root", &root) && !root.empty()) {
        h->root = fs::path(root);
        if (!fs::exists(h->root, ec)) return fail("invalid_request", "config.root does not exist");
    }
    cfg.get_bool("allow_absolute", &h->allow_absolute);
    h->backend = "Vulkan0";
    cfg.get_string("backend", &h->backend);
    // `deterministic` asks for bit-reproducibility, which the tensor-core matmul path
    // cannot promise (its reduction order drifts between runs). The conservative path
    // is bit-exact, so the two map to the same switch.
    bool disable_coopmat2 = false;
    cfg.get_bool("disable_coopmat2", &disable_coopmat2);
    bool deterministic = false;
    cfg.get_bool("deterministic", &deterministic);
    if (deterministic) disable_coopmat2 = true;
    h->deterministic = deterministic || disable_coopmat2;

    fs::path mp, pp;
    std::string rerr;
    if (!resolve_path(*h, model, true, &mp, &rerr)) return fail("path_denied", "model: " + rerr);
    if (!resolve_path(*h, phoneset, true, &pp, &rerr)) return fail("path_denied", "phoneset: " + rerr);

    try {
        h->pipeline = std::make_unique<svs::Pipeline>(mp.string(), pp.string(), h->backend,
                                                      disable_coopmat2);
    } catch (const std::exception & e) {
        return fail("internal", e.what());
    }
    h->model_path = mp.string();
    h->phoneset_path = pp.string();
    return h.release();
}

void svs_close(void * handle) {
    delete static_cast<Handle *>(handle);
}

char * svs_synthesize(void * handle, const char * request_json) {
    const auto reply = [](const svs::Json & j) { return dup_string(j.dump()); };
    if (!handle) return reply(error_json("invalid_request", "handle is NULL"));
    if (!request_json) return reply(error_json("invalid_request", "request_json is NULL"));
    auto * h = static_cast<Handle *>(handle);

    std::lock_guard<std::mutex> lock(h->mutex);
    try {
        std::string perr;
        svs::Json req = svs::Json::parse(request_json, &perr);
        if (!req.is_object())
            return reply(error_json("invalid_json", perr.empty() ? "request must be an object" : perr));

        const std::string api = req["api"].as_string();
        if (api != kApi)
            return reply(error_json("unsupported_api", "expected api='" + std::string(kApi) + "'"));

        // --- required inputs ---
        std::string prompt_audio, prompt_meta, target_meta, out_wav, out_mel;
        if (!req["prompt"].get_string("audio", &prompt_audio) || prompt_audio.empty())
            return reply(error_json("invalid_request", "prompt.audio is required"));
        if (!req["prompt"].get_string("meta", &prompt_meta) || prompt_meta.empty())
            return reply(error_json("invalid_request", "prompt.meta is required"));
        if (!req["target"].get_string("meta", &target_meta) || target_meta.empty())
            return reply(error_json("invalid_request", "target.meta is required"));
        if (!req["output"].get_string("wav", &out_wav) || out_wav.empty())
            return reply(error_json("invalid_request", "output.wav is required"));
        req["output"].get_string("mel", &out_mel);

        fs::path pa, pm, tm, ow, om;
        std::string rerr;
        if (!resolve_path(*h, prompt_audio, true, &pa, &rerr)) return reply(error_json("path_denied", "prompt.audio: " + rerr));
        if (!resolve_path(*h, prompt_meta, true, &pm, &rerr)) return reply(error_json("path_denied", "prompt.meta: " + rerr));
        if (!resolve_path(*h, target_meta, true, &tm, &rerr)) return reply(error_json("path_denied", "target.meta: " + rerr));
        // outputs need not exist, but their directory must, and must stay inside root
        if (!resolve_path(*h, out_wav, false, &ow, &rerr)) return reply(error_json("path_denied", "output.wav: " + rerr));
        if (!out_mel.empty() && !resolve_path(*h, out_mel, false, &om, &rerr))
            return reply(error_json("path_denied", "output.mel: " + rerr));

        // --- params ---
        svs::SynthParams par;
        const svs::Json & pj = req["params"];
        int64_t iv = 0;
        double dv = 0.0;
        bool bv = false;
        if (pj.get_int("steps", &iv)) par.steps = iv;
        if (pj.get_number("cfg", &dv)) par.cfg = static_cast<float>(dv);
        pj.get_string("control", &par.control);
        if (pj.get_int("shift", &iv)) par.shift = static_cast<int>(iv);
        if (pj.get_int("skip_steps", &iv)) par.skip_steps = iv;
        if (pj.get_bool("cache", &bv)) par.cache = bv;
        if (pj.get_number("cache_max_accum", &dv)) par.cache_max_accum = static_cast<float>(dv);
        if (pj.get_int("cache_fn_blocks", &iv)) par.cache_fn_blocks = iv;
        if (pj.get_int("cache_warmup", &iv)) par.cache_warmup = iv;
        if (pj.get_number("cache_threshold", &dv)) par.cache_threshold = static_cast<float>(dv);
        if (pj.get_int("cache_max_continuous", &iv)) par.cache_max_continuous = iv;
        if (pj.get_int("seed", &iv)) par.seed = static_cast<uint64_t>(iv);

        if (par.control != "score" && par.control != "melody")
            return reply(error_json("invalid_request", "params.control must be 'score' or 'melody'"));
        if (par.steps < 1) return reply(error_json("invalid_request", "params.steps must be >= 1"));
        if (par.skip_steps < 0 || par.skip_steps >= par.steps)
            return reply(error_json("invalid_request", "params.skip_steps must be in [0, steps)"));

        // --- optional noise ---
        std::vector<float> noise_buf;
        const std::vector<float> * noise = nullptr;
        std::string noise_path;
        if (req["noise"].get_string("path", &noise_path) && !noise_path.empty()) {
            fs::path np;
            if (!resolve_path(*h, noise_path, true, &np, &rerr))
                return reply(error_json("path_denied", "noise.path: " + rerr));
            std::string nerr;
            if (!read_noise_all(np, &noise_buf, &nerr))
                return reply(error_json("invalid_request", "noise.path: " + nerr));
            noise = &noise_buf;
        }

        // --- run ---
        svs::SynthResult r;
        try {
            r = h->pipeline->synthesize(pa.string(), pm.string(), tm.string(), par, noise);
        } catch (const std::exception & e) {
            return reply(error_json("internal", e.what()));
        }

        if (noise && noise->size() != static_cast<size_t>(r.target_frames) * 128)
            return reply(error_json("invalid_request",
                                    "noise has " + std::to_string(noise->size()) + " values, expected " +
                                    std::to_string(r.target_frames * 128)));

        try {
            svs::write_wav(ow.string(), r.wav, r.sample_rate);
            if (!out_mel.empty()) write_raw_f32(om, r.mel);
        } catch (const std::exception & e) {
            return reply(error_json("internal", e.what()));
        }

        svs::Json res = svs::Json::object();
        {
            svs::Json w = svs::Json::object();
            w.set("path", svs::Json::str(out_wav));
            w.set("samples", svs::Json::num(static_cast<double>(r.wav.size())));
            w.set("sample_rate", svs::Json::num(r.sample_rate));
            w.set("duration_s", svs::Json::num(static_cast<double>(r.wav.size()) / r.sample_rate));
            res.set("wav", std::move(w));
        }
        if (!out_mel.empty()) {
            svs::Json m = svs::Json::object();
            m.set("path", svs::Json::str(out_mel));
            m.set("frames", svs::Json::num(static_cast<double>(r.mel_frames)));
            m.set("dims", svs::Json::num(128));
            res.set("mel", std::move(m));
        }
        {
            svs::Json fr = svs::Json::object();
            fr.set("prompt", svs::Json::num(static_cast<double>(r.prompt_frames)));
            fr.set("target", svs::Json::num(static_cast<double>(r.target_frames)));
            res.set("frames", std::move(fr));
        }
        {
            svs::Json t = svs::Json::object();
            t.set("conditioning", svs::Json::num(r.t_conditioning_ms));
            t.set("denoise", svs::Json::num(r.t_denoise_ms));
            t.set("vocoder", svs::Json::num(r.t_vocoder_ms));
            t.set("total", svs::Json::num(r.t_total_ms));
            res.set("timings_ms", std::move(t));
        }
        if (par.cache) {
            svs::Json accel = svs::Json::object();
            svs::Json c = svs::Json::object();
            const int64_t tot = r.full_steps + r.cached_steps;
            c.set("enabled", svs::Json::boolean(true));
            c.set("full_steps", svs::Json::num(static_cast<double>(r.full_steps)));
            c.set("cached_steps", svs::Json::num(static_cast<double>(r.cached_steps)));
            c.set("hit_rate", svs::Json::num(tot ? static_cast<double>(r.cached_steps) / static_cast<double>(tot) : 0.0));
            accel.set("cache", std::move(c));
            res.set("accel", std::move(accel));
        }
        {
            // 1x means the wall clock equals prompt + generated audio duration.
            const double audio_s = (static_cast<double>(r.prompt_frames) + static_cast<double>(r.target_frames)) *
                                   (static_cast<double>(svs::kHop) / svs::kSampleRate);
            res.set("realtime_factor", svs::Json::num(r.t_total_ms > 0.0 ? audio_s / (r.t_total_ms / 1000.0) : 0.0));
        }

        svs::Json out = svs::Json::object();
        out.set("ok", svs::Json::boolean(true));
        out.set("api", svs::Json::str(kApi));
        out.set("result", std::move(res));
        return reply(out);
    } catch (const std::exception & e) {
        return reply(error_json("internal", e.what()));
    }
}

} // extern "C"
