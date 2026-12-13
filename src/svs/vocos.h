// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// SoulX-Singer SVS runtime -- Vocos vocoder (30 ConvNeXt blocks + iSTFT head).
#pragma once

#include <cstdint>
#include <memory>
#include <vector>
#include "model.h"

namespace svs {

class Vocos {
  public:
    Vocos(ggml_backend_t backend, const Model & model);
    ~Vocos();

    // mel: [frames, 128] normalized, time-major. Returns 24 kHz samples.
    // If spec_out is non-null it receives the head output [frames, 1922].
    // If probe is non-null it receives {embed, dwconv, layernorm} of block 0.
    std::vector<float> decode(const std::vector<float> & mel, int64_t frames,
                              std::vector<float> * spec_out = nullptr,
                              std::vector<std::vector<float>> * probe = nullptr);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace svs
