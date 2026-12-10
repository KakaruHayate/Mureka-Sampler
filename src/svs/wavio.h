// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// WAV I/O plus the sample-rate / channel normalisation a service needs. The CLI
// only ever saw 24 kHz mono files, but the HTTP API accepts arbitrary user audio,
// so this version downmixes and resamples instead of rejecting anything that is
// not already 24 kHz.
#pragma once

#include <string>
#include <vector>

namespace svs {

struct WavData {
    std::vector<float> samples;   // interleaved as read
    int sample_rate = 0;
    int channels = 1;
};

// Reads PCM16 or F32 WAV (plain or WAVE_FORMAT_EXTENSIBLE).
WavData load_wav(const std::string & path);

// Averages channels down to mono. No-op for already-mono input.
WavData to_mono(const WavData & in);

// Windowed-sinc resampler (Kaiser beta 8, 32 taps per side). Returns `in` unchanged
// when the rate already matches.
WavData resample(const WavData & in, int target_rate);

// load_wav + to_mono + resample(24000). Throws on unreadable input.
std::vector<float> load_wav_mono_24k(const std::string & path);

// F32 mono WAV.
void write_wav(const std::string & path, const std::vector<float> & x, int sample_rate);

} // namespace svs
