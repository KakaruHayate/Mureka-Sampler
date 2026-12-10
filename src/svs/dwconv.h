// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// Direct 1-D depthwise convolution for {T, C} activations (time on ne0).
//
// ggml lowers ggml_conv_1d_dw to im2col + mul_mat, and the Vulkan backend has no
// native depthwise kernel, so each depthwise conv becomes a *batched mat-vec over K
// taps* plus a K-fold materialisation of the activation. In our vocoder that was
// 347 ms of a 484 ms vocoder at 2.9-7.2 GFLOPS.
//
// This does what gsv.cpp's ConvNeXtV2 blocks do (gsv_dit.cpp: pad with concat, then
// K shifted views times the K taps, summed). Every term is a plain elementwise op,
// so the only traffic is K reads of the activation -- no im2col expansion and no
// batched mat-vec.
//
// `wT` must be the tap-major table built by build_dw_bank(): {C, K}, so tap k is the
// contiguous slice [k*C, (k+1)*C).
#pragma once

#include <cstdint>
#include "ggml.h"

namespace svs {

// Zero pad along time by `pad` on both sides, stride 1, so the output keeps T.
inline ggml_tensor * dwconv_direct(ggml_context * ctx, ggml_tensor * wT,
                                   ggml_tensor * x, int64_t pad) {
    const int64_t T = x->ne[0];
    const int64_t C = x->ne[1];
    const int64_t K = wT->ne[1];

    // Symmetric zero padding via concat. The zeros are derived from a real slice of
    // x (scaled by 0) because ggml has no "uninitialised tensor" path: 0 * NaN is
    // NaN, so an allocated-but-untouched tensor cannot be used here.
    ggml_tensor * z = ggml_scale(ctx, ggml_cont(ctx, ggml_view_2d(ctx, x, pad, C, x->nb[1], 0)), 0.0f);
    ggml_tensor * xp = ggml_concat(ctx, ggml_concat(ctx, z, x, 0), z, 0);   // {T + 2*pad, C}

    ggml_tensor * y = nullptr;
    for (int64_t k = 0; k < K; ++k) {
        // window [k, k + T) of the padded signal
        ggml_tensor * xk = ggml_view_2d(ctx, xp, T, C, xp->nb[1], static_cast<size_t>(k) * xp->nb[0]);
        ggml_tensor * wk = ggml_reshape_2d(
            ctx, ggml_view_1d(ctx, wT, C, static_cast<size_t>(k) * C * wT->nb[0]), 1, C);
        ggml_tensor * term = ggml_mul(ctx, xk, wk);                       // broadcasts over T
        // Accumulate in place: the partial sum is consumed only by the next tap, so
        // aliasing it saves one full write+read of a {T, C} tensor per tap. The terms
        // are the same size (no broadcasting on this side), which in-place requires.
        y = y ? ggml_add_inplace(ctx, y, term) : term;
    }
    return y;
}

} // namespace svs
