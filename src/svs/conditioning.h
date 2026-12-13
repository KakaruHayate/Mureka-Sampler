// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// SoulX-Singer SVS runtime -- score parsing, mel frontend, conditioning.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "model.h"

namespace svs {

// ---------------------------------------------------------------------------
// Minimal JSON helpers for the upstream metadata format. The metadata is a
// JSON array of segments; each segment has string-encoded vectors:
//   "phoneme":    "<SP> zh_a1 zh_b2 ..."
//   "note_pitch": "0 62 65 ..."
//   "note_type":  "1 2 2 ..."
//   "duration":   "0.21 0.18 ..."   (seconds, per note)
//   "f0":         "0.0 294.1 ..."   (Hz, per mel frame, optional)
//   "time":       [start_ms, end_ms]
// ---------------------------------------------------------------------------
struct Segment {
    std::string phoneme, note_pitch, note_type, duration, f0;
    double time_start_ms = 0, time_end_ms = 0;
    bool has_f0 = false;
};

// Parse one metadata file (JSON array) into segments.
std::vector<Segment> parse_metadata_file(const std::string & path);

// Parse the phoneme set into symbol -> id.
std::map<std::string, int32_t> parse_phoneset(const std::string & path);

// Build the per-frame aligned Score for one segment (mirrors
// soulxsinger/utils/data_processor.py: merge_phoneme + preprocess).
Score build_score(const Segment & seg, const std::map<std::string, int32_t> & phones);

// ---------------------------------------------------------------------------
// Mel frontend: 24 kHz mono waveform -> normalized mel [frames, 128].
// Mirrors soulxsinger/models/modules/mel_transform.py.
// ---------------------------------------------------------------------------
struct MelFrontend {
    const Model * model = nullptr;
    int64_t n_fft = kNFft, n_mels = kNumMels;
    float mean = kMelMean, var = kMelVar;

    // Returns time-major mel, frames * 128 floats.
    std::vector<float> compute(const std::vector<float> & wav);
};

// ---------------------------------------------------------------------------
// Score conditioner: embeddings + 4x ConvNeXtV2 preflow + f0 embedding.
// Output: [frames, 512] time-major.
// ---------------------------------------------------------------------------
struct Conditioner {
    ggml_backend_t backend = nullptr;
    const Model * model = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * in_text = nullptr, * in_pitch = nullptr, * in_type = nullptr;
    ggml_tensor * in_frames = nullptr, * in_f0 = nullptr, * out = nullptr;
    ggml_tensor * dbg_out = nullptr;      // optional block-0 probe
    ggml_tensor * dbg_blocks[4] = {};     // optional per-block probes
    ggml_tensor * dbg_dw = nullptr;       // block-0 depthwise output
    ggml_tensor * dbg_ln = nullptr;       // block-0 layernorm output
    std::string dbg_path;                 // where to write the probes
    bool dbg_written = false;
    int64_t notes = 0, frames = 0;

    ~Conditioner();
    void build(int64_t notes, int64_t frames);
    // note arrays are per-note; frames/f0 are per mel frame.
    std::vector<float> run(const Score & score, int pitch_shift, bool melody);
};

// f0 (Hz) -> coarse bin index, matching SoulXSinger::f0_to_coarse.
int32_t f0_to_coarse(float f0, int f0_shift_bins);

} // namespace svs
