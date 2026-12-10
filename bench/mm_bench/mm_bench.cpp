// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// Standalone mul_mat micro-benchmark for the exact shapes our two networks use.
//
// Builds against any ggml tree, so the pinned submodule and an upstream checkout can
// be measured with the same code and the same driver path. Reports TFLOPS per shape.
//
//   A {k, m} F16 (weight, in-major)  x  B {k, n} F32 (activation)  ->  C {m, n} F32
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct Shape {
    const char * name;
    int64_t k, m, n;
};

int main(int argc, char ** argv) {
    const char * dev_name = (argc > 1) ? argv[1] : "Vulkan0";
    const int reps = (argc > 2) ? std::atoi(argv[2]) : 20;

    ggml_backend_t backend = ggml_backend_init_by_name(dev_name, nullptr);
    if (!backend) {
        std::fprintf(stderr, "no backend %s\n", dev_name);
        return 1;
    }

    // Exact shapes the runtime feeds to mul_mat (A is the F16 weight {k, m}, B the F32
    // activation {k, n}). n = T + L = 2547 + 2868 = 5415 for the DiT, and the mel frame
    // count for the vocoder. Keep these in sync with a fresh GGML_VK_PERF_LOGGER dump.
    const Shape shapes[] = {
        {"DiT qkv         k=1024 m=3072 n=5415", 1024, 3072, 5415},
        {"DiT o_proj      k=1024 m=1024 n=5415", 1024, 1024, 5415},
        {"DiT gate_up     k=1024 m=8192 n=5415", 1024, 8192, 5415},
        {"DiT down_proj   k=4096 m=1024 n=5415", 4096, 1024, 5415},
        {"vocos pwconv1   k=1024 m=4096 n=2547", 1024, 4096, 2547},
        {"vocos pwconv2   k=4096 m=1024 n=2547", 4096, 1024, 2547},
        {"square ref      k=4096 m=4096 n=4096", 4096, 4096, 4096},
    };

    std::printf("%-42s %10s %10s\n", "shape", "GFLOPS", "ms/call");
    for (const Shape & s : shapes) {
        ggml_init_params ip{};
        ip.mem_size   = 64ull << 20;
        ip.mem_buffer = nullptr;
        ip.no_alloc   = true;          // every tensor lives in the backend buffer
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * A = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.k, s.m);
        ggml_tensor * B = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.k, s.n);
        ggml_set_name(A, "A");
        ggml_set_name(B, "B");
        ggml_tensor * C = ggml_mul_mat(ctx, A, B);
        ggml_set_name(C, "C");
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, C);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(alloc, g)) { std::fprintf(stderr, "alloc failed\n"); return 1; }

        // fill the backend-side buffers with finite, non-denormal data
        std::vector<ggml_fp16_t> ha(static_cast<size_t>(s.k * s.m));
        for (size_t i = 0; i < ha.size(); ++i) ha[i] = ggml_fp32_to_fp16(0.001f * float(i % 97));
        ggml_backend_tensor_set(A, ha.data(), 0, ha.size() * sizeof(ggml_fp16_t));
        std::vector<float> hb(static_cast<size_t>(s.k * s.n));
        for (size_t i = 0; i < hb.size(); ++i) hb[i] = 0.01f * float(i % 31);
        ggml_backend_tensor_set(B, hb.data(), 0, hb.size() * sizeof(float));

        for (int i = 0; i < 3; ++i) ggml_backend_graph_compute(backend, g);   // warm
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) ggml_backend_graph_compute(backend, g);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
        const double flops = 2.0 * double(s.k) * double(s.m) * double(s.n);
        std::printf("%-42s %10.0f %10.1f\n", s.name, flops / (ms * 1e6), ms);
        std::fflush(stdout);

        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    return 0;
}
