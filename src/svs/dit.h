// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// SoulX-Singer SVS runtime -- DiT (22-layer DiffLlama) + flow-matching sampler.
//
// Graph-optimisation contract:
//   * cond_mlp (1024->4096->1024 over T frames) is step-invariant: it is
//     computed ONCE in prepare() and kept as a persistent tensor. It must NOT
//     appear in the per-step graph.
//   * The timestep embedding and the per-layer AdaRMSNorm scales DO change per
//     step (they depend on t), so they are computed in the step graph, but as
//     a single modulation bank: one GEMM for all 22 layers instead of 44.
//   * Bn = 0 for DBCache, so the cached path is Fn + residual reuse + head.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "conditioning.h"
#include "model.h"

namespace svs {

struct DitOptions {
    int64_t steps = 32;
    float   guidance = 3.0f;
    float   rescale = 0.75f;
    // DBCache (FnB0 + TaylorSeer order 1)
    bool    cache = false;
    int64_t fn_blocks = 2;
    int64_t warmup_steps = 4;
    // Skip the first N sampler iterations entirely (gsv.cpp's skip-first-step trick):
    // no model evaluation and no xt update, while the time grid keeps advancing, so
    // sampling starts at t = N*h from the same noise. Saves N steps of compute and
    // avoids the least reliable early velocity estimates.
    int64_t skip_steps = 0;
    // Relative L1 velocity change below which the Mn block is skipped.
    // Swept 2026-12 on the 32-step config (see NOTES): the hit rate is capped by
    // max_continuous_cached, not by this threshold -- 0.30 and 0.60 give the same
    // 62.5% -- and raising the cap alone degrades quality hard (mc=32 hits 78% at
    // cosine 0.65) because the residual estimate drifts. The accum gate below is
    // what makes a high cap safe.
    float   residual_threshold = 0.15f;
    int64_t max_continuous_cached = 12;
    // Temporal downsampling factor for the hit/miss metric (ports the
    // dbcache_downsample idea from gsv.cpp: the diff is evaluated on every Nth
    // frame). Relative L1 is unchanged by subsampling, so the threshold keeps
    // its scale while the host-side work drops by the factor.
    //
    // 1 here, NOT 4: at 4 the threshold comparison sits on a knife edge, and the
    // GPU's run-to-run numeric differences flip cached/full decisions, which
    // changes the whole cache pattern. Measured at mc=12/accum=0.10: ds=4 gave
    // cosine 0.9979 / 0.9991 / 0.9993 over three runs (and once 0.605), while
    // ds=1 gave 0.999418 / 0.999419 / 0.999418. The extra host work is ~1 ms/step.
    int     cache_downsample = 1;
    // Accumulated residual-diff gate (ports max_accum from gsv.cpp). The metric
    // is summed across consecutive cached steps and a full step is forced once
    // the sum reaches this; 0 = off. This is the second safety gate that lets
    // the threshold itself be raised, and it also pins the cache pattern, which
    // is what makes the result reproducible at all.
    //
    // Stable frontier at ds=1, mc=12 (32 steps, threshold 0.15):
    //   0.10 -> 59.4% hits, mel cosine 0.999418  <- chosen
    //   0.15 -> 59.4% hits, cosine 0.99575
    //   0.20 -> 65.6% hits, cosine 0.99186
    //   0.30 -> 65.6% hits, cosine 0.98159
    // The old defaults (mc=3, gate off, ds=4) were 56.2% at 0.999004, so 0.10
    // wins on both axes.
    float   cache_max_accum = 0.10f;
    int     taylor_order = 1;
    // Uncond reuse (see gsv.cpp): on odd steps skip the negative CFG branch and
    // reuse/extrapolate it instead.  0 = off, 1 = hold last, 2 = linear
    // extrapolation 2*neg[k-1] - neg[k-2].
    //
    // DEFAULT OFF: the plumbing works (g_pos runs, time drops) but the Pos
    // graph does not yet reproduce lane 0 of the full graph
    // (SVS_CHECK_POS=1 -> max|lane0 diff| 2.2 at step 1), so results are wrong.
    // Flash attention with F16 keys/values. The Vulkan backend keeps separate FA
    // pipelines per k/v type: with F32 k/v it runs the non-tensor-core FP32 path
    // (~4.4 TFLOPS on a 2070, close to that card's 7.5 TFLOPS FP32 peak) while
    // the matmuls reach 12-13.5 TFLOPS on tensor cores. F16 k/v selects the
    // tensor-core kernels; q stays F32. Costs ~5e-4 relative precision on k/v.
    bool    f16_attn = true;   // opt out with --no-f16-attn
    int     uncond_reuse = 0;
    // Debug: if non-null, write the latent after every step to "<prefix>.xtN".
    const std::string * dump_xt = nullptr;
    // Diagnostic: print the Fn split-point hidden-state checksum each step.
    bool dump_hf = false;
    // Use the materialised softmax(QK^T)V path instead of flash attention.
    // Slower and needs a 2.1 GiB arena, but useful for cross-checking.
    bool explicit_attn = false;
    // A/B reference: one flash-attention call over the fused 2T sequence
    // instead of batch=2 over T. Same maths, twice the attention FLOPs.
    bool fused_attn = false;
};

struct DitStats {
    int64_t full_steps = 0, cached_steps = 0, uncond_reused = 0, skipped_steps = 0;
    std::vector<float> diff_cond, diff_uncond;   // per-step relative L1
};

class Dit {
  public:
    Dit(ggml_backend_t backend, const Model & model, const DitOptions & opt);
    ~Dit();

    // Build / rebind the graphs for one request.
    //   cond: [T, 512] time-major preflow output (prompt ++ target)
    //   prompt_frames: leading frames that belong to the reference
    //   target_frames: frames to generate
    //   ref_mel: [prompt_frames, 128] normalized reference mel (fixed prefix)
    void prepare(const std::vector<float> & cond, int64_t prompt_frames, int64_t target_frames,
                 const std::vector<float> & ref_mel);

    // Run the Euler sampler. noise is [target_frames, 128].
    std::vector<float> sample(const std::vector<float> & noise, DitStats * stats = nullptr);

    // Single DiT evaluation: returns the raw velocity field for the target
    // region, [target_frames, 128] for the positive lane. Used for parity
    // checks that isolate the denoiser from the sampler.
    std::vector<float> velocity(const std::vector<float> & latent, float t, int lane = 0);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace svs








