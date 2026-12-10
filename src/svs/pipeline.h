// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Resident synthesis pipeline: model + phoneset loaded once, any number of requests
// afterwards. This is the piece that makes the service worth running as a daemon --
// loading the model costs ~2.2 s and backend init ~1.0 s, which a one-shot CLI pays
// on every invocation.
//
// Per-request objects (Dit, Vocos, Conditioner) are still constructed fresh: their
// graphs depend on the frame count, so caching them would mean invalidating on shape
// changes. ggml keeps compiled shaders for a shape across requests in the process, so
// the second request with the same shape is already cheaper.
#pragma once

#include "conditioning.h"
#include "model.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace svs {

struct SynthParams {
    int64_t steps = 32;
    float cfg = 3.0f;
    std::string control = "score";     // "score" | "melody"
    int shift = 0;
    int64_t skip_steps = 0;

    // DBCache FnB0 + TaylorSeer(1). `cache` is advisory: an implementation may ignore it.
    bool cache = false;
    int64_t cache_fn_blocks = 2;
    int64_t cache_warmup = 4;
    float cache_threshold = 0.15f;
    int64_t cache_max_continuous = 12;
    int64_t cache_downsample = 1;
    float cache_max_accum = 0.10f;

    uint64_t seed = 2026;              // used when no external noise is supplied
};

struct SynthResult {
    std::vector<float> wav;
    int sample_rate = kSampleRate;

    std::vector<float> mel;            // only when requested
    int64_t mel_frames = 0;

    int64_t prompt_frames = 0;
    int64_t target_frames = 0;

    double t_conditioning_ms = 0.0;
    double t_denoise_ms = 0.0;
    double t_vocoder_ms = 0.0;
    double t_total_ms = 0.0;

    int64_t full_steps = 0;
    int64_t cached_steps = 0;
};

class Pipeline {
  public:
    // Inits the backend and loads the model. Throws on failure.
    Pipeline(const std::string & model_path, const std::string & phoneset_path,
             const std::string & backend_name, bool disable_coopmat2);
    ~Pipeline();

    Pipeline(const Pipeline &) = delete;
    Pipeline & operator=(const Pipeline &) = delete;

    // prompt/target metadata are the upstream SoulX-Singer JSON files; the prompt audio
    // may be any sample rate / channel count and is normalised to 24 kHz mono.
    // `noise` may be null (a seeded generator is used) or target_frames*128 values.
    SynthResult synthesize(const std::string & prompt_wav,
                           const std::string & prompt_meta,
                           const std::string & target_meta,
                           const SynthParams & params,
                           const std::vector<float> * noise);

    const std::string & backend_name() const { return backend_name_; }
    const std::string & model_path() const { return model_path_; }
    size_t tensor_count() const;
    const std::map<std::string, int32_t> & phones() const { return phones_; }

  private:
    ggml_backend_t backend_ = nullptr;
    std::shared_ptr<Model> model_;
    std::map<std::string, int32_t> phones_;
    std::string backend_name_, model_path_, phoneset_path_;
    double load_ms_ = 0.0;
};

} // namespace svs
