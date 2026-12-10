// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// SoulX-Singer SVS runtime -- minimal, ggml v0.19.0 based.
//
// Scope: DiT (22-layer DiffLlama) + Vocos vocoder only. No external
// preprocessing models (separation / ASR / pitch extraction / SVC).
#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace svs {

constexpr int kSampleRate = 24000;
constexpr int kHop        = 480;
constexpr int kNFft       = 1920;
constexpr int kWin        = 1920;
constexpr int kNumMels    = 128;
constexpr float kMelMean  = -4.92f;
constexpr float kMelVar   = 8.14f;

constexpr int kLayers     = 22;
constexpr int kHidden     = 1024;
constexpr int kInterm     = 4096;
constexpr int kHeads      = 16;
constexpr int kHeadDim    = kHidden / kHeads;
constexpr int kMelDim     = 128;
constexpr int kCondDim    = 512;   // preflow output width
constexpr int kVocab      = 3000;
constexpr int kF0Bin      = 361;

// ---------------------------------------------------------------------------
// Score: parsed metadata for one segment (prompt or target).
// ---------------------------------------------------------------------------
struct Score {
    std::vector<int32_t> phonemes;     // <PAD> + <BOW> ph* <EOW> ...
    std::vector<int32_t> pitches;
    std::vector<int32_t> types;
    std::vector<int32_t> mel2note;     // per mel frame -> phoneme index
    std::vector<float>   f0;           // per mel frame, Hz, 0 = unvoiced
    int64_t frames = 0;
};

// ---------------------------------------------------------------------------
// Tensor store: name -> ggml tensor (weights, host-backed).
// ---------------------------------------------------------------------------
class TensorStore {
  public:
    void add(const std::string & name, ggml_tensor * t) { tensors_[name] = t; }
    ggml_tensor * get(const std::string & name) const;
    bool has(const std::string & name) const { return tensors_.count(name) != 0; }
    const std::map<std::string, ggml_tensor *> & all() const { return tensors_; }
  private:
    std::map<std::string, ggml_tensor *> tensors_;
};

// ---------------------------------------------------------------------------
// Model: all weights of one SVS checkpoint.
// ---------------------------------------------------------------------------
struct Model {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    TensorStore w;

    // mel frontend
    ggml_tensor * mel_basis = nullptr;   // [961, 128]
    ggml_tensor * hann      = nullptr;   // [1920]

    // score conditioner
    ggml_tensor * note_text  = nullptr;  // [512, 3000]
    ggml_tensor * note_pitch = nullptr;  // [512, 256]
    ggml_tensor * note_type  = nullptr;  // [512, 256]
    ggml_tensor * f0_emb     = nullptr;  // [512, 361]
    ggml_tensor * preflow[4] = {};       // packed, see loader

    // Modulation bank: the 44 AdaRMSNorm scale projections (22 layers x
    // {input, post_attention}) packed into ONE matrix so the per-step cost is
    // a single GEMM instead of 44. Layout: {1024, 44*1024} with row block i
    // holding layer i/2's input (i even) or post_attention (i odd) weights.
    // Built by build_modulation_bank() after the weights are uploaded.
    ggml_tensor * mod_bank_w = nullptr;  // {1024, 44*1024}
    ggml_tensor * mod_bank_b = nullptr;  // {44*1024}
    ggml_context * bank_ctx = nullptr;
    ggml_backend_buffer_t bank_buf = nullptr;

    // Depthwise-conv tap tables. ggml stores a depthwise kernel as {K, 1, C}, where
    // the C taps of one channel are strided by K, so a single tap is not a
    // contiguous slice. dwconv_direct() needs one contiguous K-vector per tap, so
    // every *.dwconv.weight is transposed to {C, K} once at load (same layout as
    // gsv.cpp). Keyed by the original weight name.
    TensorStore dw;
    ggml_context * dw_ctx = nullptr;
    ggml_backend_buffer_t dw_buf = nullptr;

    ~Model();
};

// Pack the per-layer AdaRMSNorm projections into one modulation bank.
// Must be called after load_model(); creates a second backend buffer.
void build_modulation_bank(Model & model, ggml_backend_t backend);
void build_dw_bank(Model & model, ggml_backend_t backend);
void free_modulation_bank(Model & model);

// Load an SVSW container into a backend-resident weight buffer.
std::shared_ptr<Model> load_model(const std::string & path, ggml_backend_t backend);

} // namespace svs
