// SoulX-Singer SVS runtime -- Vocos vocoder.
#include "vocos.h"

#include "ggml-backend.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace svs {

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

// Vocos ConvNeXt block (no GRN):
//   dwconv(k=7, groups=C) -> LayerNorm -> pwconv1 -> GELU -> pwconv2 -> *gamma -> (+residual)
ggml_tensor * convnext_block(ggml_context * ctx, ggml_tensor * x, const Model & m,
                             const std::string & p, int64_t C, int64_t H,
                             ggml_tensor ** dbg_dw = nullptr, ggml_tensor ** dbg_ln = nullptr) {
    ggml_tensor * residual = x;
    ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, x));             // {T, C}
    ggml_tensor * y  = ggml_conv_1d_dw(ctx, m.w.get(p + ".dwconv.weight"), xt, 1, 3, 1);
    y = ggml_add(ctx, y, ggml_reshape_2d(ctx, m.w.get(p + ".dwconv.bias"), 1, C));
    y = ggml_cont(ctx, ggml_transpose(ctx, y));                             // {C, T}
    if (dbg_dw) { *dbg_dw = ggml_cont(ctx, y); ggml_set_output(*dbg_dw); }

    y = ggml_norm(ctx, y, 1e-6f);
    y = ggml_mul(ctx, y, m.w.get(p + ".norm.weight"));
    y = ggml_add(ctx, y, m.w.get(p + ".norm.bias"));
    if (dbg_ln) { *dbg_ln = ggml_cont(ctx, y); ggml_set_output(*dbg_ln); }

    ggml_tensor * h = ggml_mul_mat(ctx, m.w.get(p + ".pwconv1.weight"), y);
    h = ggml_add(ctx, h, m.w.get(p + ".pwconv1.bias"));
    h = ggml_gelu_erf(ctx, h);

    ggml_tensor * o = ggml_mul_mat(ctx, m.w.get(p + ".pwconv2.weight"), h);
    o = ggml_add(ctx, o, m.w.get(p + ".pwconv2.bias"));
    o = ggml_mul(ctx, o, ggml_repeat(ctx, m.w.get(p + ".gamma"), o));
    return ggml_add(ctx, residual, o);
}

} // namespace

struct Vocos::Impl {
    ggml_backend_t backend = nullptr;
    const Model & model;
    ggml_context * ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * in = nullptr, * out = nullptr;
    // optional probe tensors for parity checks (block 0 internals)
    ggml_tensor * dbg_embed = nullptr, * dbg_dw = nullptr, * dbg_ln = nullptr;
    bool probe = false;
    int64_t frames = 0;

    Impl(ggml_backend_t b, const Model & m) : backend(b), model(m) {}
    ~Impl() {
        if (alloc) ggml_gallocr_free(alloc);
        if (ctx) ggml_free(ctx);
    }

    void build(int64_t T) {
        if (ctx && frames == T) return;
        if (alloc) { ggml_gallocr_free(alloc); alloc = nullptr; }
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
        frames = T;

        ggml_init_params ip{};
        ip.mem_size   = 512ull << 20;
        ip.mem_buffer = nullptr;
        ip.no_alloc   = true;
        ctx = ggml_init(ip);
        if (!ctx) throw std::runtime_error("svs: vocos ggml_init failed");

        in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kNumMels, T);
        ggml_set_input(in);

        // embed conv: {128, T} -> conv1d -> {T, 1024} -> transpose -> {1024, T}
        ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, in));         // {T, 128}
        ggml_tensor * x  = ggml_conv_1d(ctx, model.w.get("vocos.backbone.embed.weight"), xt, 1, 3, 1);
        x = ggml_add(ctx, x, ggml_reshape_2d(ctx, model.w.get("vocos.backbone.embed.bias"), 1, kHidden));
        x = ggml_cont(ctx, ggml_transpose(ctx, x));                          // {1024, T}
        if (probe) { dbg_embed = ggml_cont(ctx, x); ggml_set_output(dbg_embed); }

        x = ggml_norm(ctx, x, 1e-6f);
        x = ggml_mul(ctx, x, model.w.get("vocos.backbone.norm.weight"));
        x = ggml_add(ctx, x, model.w.get("vocos.backbone.norm.bias"));

        for (int64_t i = 0; i < 30; ++i) {
            const std::string p = "vocos.backbone.convnext." + std::to_string(i);
            if (i == 0 && probe) {
                x = convnext_block(ctx, x, model, p, kHidden, kInterm, &dbg_dw, &dbg_ln);
            } else {
                x = convnext_block(ctx, x, model, p, kHidden, kInterm);
            }
        }

        x = ggml_norm(ctx, x, 1e-6f);
        x = ggml_mul(ctx, x, model.w.get("vocos.backbone.final_layer_norm.weight"));
        x = ggml_add(ctx, x, model.w.get("vocos.backbone.final_layer_norm.bias"));

        out = ggml_mul_mat(ctx, model.w.get("vocos.head.out.weight"), x);
        out = ggml_add(ctx, out, model.w.get("vocos.head.out.bias"));        // {1922, T}
        ggml_set_output(out);

        graph = ggml_new_graph_custom(ctx, 16384, false);
        ggml_build_forward_expand(graph, out);
        if (probe) {
            for (auto * t : {dbg_embed, dbg_dw, dbg_ln}) if (t) ggml_build_forward_expand(graph, t);
        }
        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!alloc || !ggml_gallocr_alloc_graph(alloc, graph))
            throw std::runtime_error("svs: vocos graph alloc failed");
    }
};

Vocos::Vocos(ggml_backend_t backend, const Model & model)
    : impl_(std::make_unique<Impl>(backend, model)) {}
Vocos::~Vocos() = default;

std::vector<float> Vocos::decode(const std::vector<float> & mel, int64_t frames,
                                std::vector<float> * spec_out,
                                std::vector<std::vector<float>> * probe) {
    Impl & s = *impl_;
    if (static_cast<int64_t>(mel.size()) != frames * kNumMels)
        throw std::runtime_error("svs: vocos mel size mismatch");
    s.probe = probe != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    s.build(frames);
    const auto t1 = std::chrono::steady_clock::now();

    ggml_backend_tensor_set(s.in, mel.data(), 0, mel.size() * sizeof(float));
    if (ggml_backend_graph_compute(s.backend, s.graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("svs: vocos compute failed");
    const auto t2 = std::chrono::steady_clock::now();

    const int64_t bins = kNFft / 2 + 1;      // 961
    std::vector<float> spec(static_cast<size_t>(frames) * 2 * bins);
    ggml_backend_tensor_get(s.out, spec.data(), 0, spec.size() * sizeof(float));
    const auto t3 = std::chrono::steady_clock::now();
    if (spec_out) *spec_out = spec;
    if (probe) {
        const size_t n = static_cast<size_t>(frames) * kHidden;
        for (auto * t : {s.dbg_embed, s.dbg_dw, s.dbg_ln}) {
            if (!t) { probe->push_back({}); continue; }
            std::vector<float> v(n);
            ggml_backend_tensor_get(t, v.data(), 0, n * sizeof(float));
            probe->push_back(std::move(v));
        }
    }

    // ---- iSTFT (host) ----
    // head output per frame: [log-mag(961) | phase(961)]
    // torch.istft(center=True) reflect-pads n_fft/2 on both sides, so the
    // overlap-add buffer is frames*hop + n_fft long and frame f starts at
    // f*hop (no extra offset).
    const int64_t n = kNFft, hop = kHop;
    const int64_t total = frames * hop + n;
    std::vector<float> audio(static_cast<size_t>(total), 0.0f);
    std::vector<float> win(static_cast<size_t>(n));
    {
        std::vector<uint8_t> tmp(ggml_nbytes(s.model.w.get("vocos.head.istft.window")));
        ggml_backend_tensor_get(s.model.w.get("vocos.head.istft.window"), tmp.data(), 0, tmp.size());
        if (s.model.w.get("vocos.head.istft.window")->type == GGML_TYPE_F16) {
            ggml_fp16_t * w = reinterpret_cast<ggml_fp16_t *>(tmp.data());
            for (int64_t i = 0; i < n; ++i) win[static_cast<size_t>(i)] = ggml_fp16_to_fp32(w[i]);
        } else {
            std::memcpy(win.data(), tmp.data(), win.size() * sizeof(float));
        }
    }
    std::vector<float> env(static_cast<size_t>(total), 0.0f);

    // inverse real FFT of n = 1920 = 128 * 15. Cooley-Tukey, decimation in time
    // with stride Q:
    //   in = i*Q + q,  out = k*P + p
    //   A[q][p] = sum_i x[i*Q+q] W_P^{i p}                 (P-point IFFT)
    //   X[k*P+p] = sum_q A[q][p] * W_n^{q p} * W_Q^{q k}    (twiddle + Q-point DFT)
    // The twiddles are precomputed into flat tables so the hot loop contains no
    // modulo and reads sequentially along p. The previous version evaluated
    // `(q*(k*P+p)) % n` on every one of ~73M complex MACs and took 81% of the
    // whole Vocos stage.
    std::vector<float> re(static_cast<size_t>(n)), im(static_cast<size_t>(n));
    const int P = 128, Q = n / P;
    std::vector<float> wr(static_cast<size_t>(n)), wi(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const float ang = 2.0f * static_cast<float>(M_PI) * static_cast<float>(i) / static_cast<float>(n);
        wr[static_cast<size_t>(i)] = std::cos(ang);
        wi[static_cast<size_t>(i)] = std::sin(ang);
    }
    // t1[q][p] = W_n^{q p}   (q*p < Q*P == n, so no reduction needed)
    std::vector<float> t1r(static_cast<size_t>(Q) * P), t1i(static_cast<size_t>(Q) * P);
    for (int q = 0; q < Q; ++q)
        for (int p = 0; p < P; ++p) {
            const size_t idx = static_cast<size_t>(q) * P + static_cast<size_t>(p);
            const size_t e = static_cast<size_t>(q) * static_cast<size_t>(p);
            t1r[idx] = wr[e];
            t1i[idx] = wi[e];
        }
    // t2[k][q] = W_Q^{q k} = W_n^{(q k mod Q) * P}, stored k-major
    std::vector<float> t2r(static_cast<size_t>(Q) * Q), t2i(static_cast<size_t>(Q) * Q);
    for (int k = 0; k < Q; ++k)
        for (int q = 0; q < Q; ++q) {
            const size_t idx = static_cast<size_t>(k) * Q + static_cast<size_t>(q);
            const size_t e = static_cast<size_t>(q * k % Q) * P;
            t2r[idx] = wr[e];
            t2i[idx] = wi[e];
        }
    // Scratch, reused across frames (was allocated inside the per-frame lambda).
    std::vector<float> Ar(static_cast<size_t>(Q) * P), Ai(static_cast<size_t>(Q) * P);
    std::vector<float> Tr(static_cast<size_t>(Q) * P), Ti(static_cast<size_t>(Q) * P);
    std::vector<float> br(static_cast<size_t>(P)), bi(static_cast<size_t>(P));
    const float inv_n = 1.0f / static_cast<float>(n);

    const auto ifft_inplace = [&](std::vector<float> & xr, std::vector<float> & xi) {
        // stage 1: Q blocks of P-point inverse FFT
        for (int q = 0; q < Q; ++q) {
            for (int i = 0; i < P; ++i) {
                br[static_cast<size_t>(i)] = xr[static_cast<size_t>(q) + static_cast<size_t>(i) * Q];
                bi[static_cast<size_t>(i)] = xi[static_cast<size_t>(q) + static_cast<size_t>(i) * Q];
            }
            for (int i = 1, j = 0; i < P; ++i) {
                int bit = P >> 1;
                for (; j & bit; bit >>= 1) j ^= bit;
                j ^= bit;
                if (i < j) {
                    std::swap(br[static_cast<size_t>(i)], br[static_cast<size_t>(j)]);
                    std::swap(bi[static_cast<size_t>(i)], bi[static_cast<size_t>(j)]);
                }
            }
            for (int len = 2; len <= P; len <<= 1) {
                const int half = len / 2;
                const int step = n / len;
                for (int i = 0; i < P; i += len) {
                    for (int k = 0; k < half; ++k) {
                        const size_t tw = static_cast<size_t>(k * step);
                        const float c = wr[tw], s = wi[tw];
                        const size_t a = static_cast<size_t>(i + k), b = a + static_cast<size_t>(half);
                        const float ur = br[a], ui = bi[a];
                        const float vr = br[b] * c - bi[b] * s;
                        const float vi = br[b] * s + bi[b] * c;
                        br[a] = ur + vr; bi[a] = ui + vi;
                        br[b] = ur - vr; bi[b] = ui - vi;
                    }
                }
            }
            for (int i = 0; i < P; ++i) {
                const size_t d = static_cast<size_t>(q) * P + static_cast<size_t>(i);
                Ar[d] = br[static_cast<size_t>(i)];
                Ai[d] = bi[static_cast<size_t>(i)];
            }
        }
        // twiddle by W_n^{q p}
        for (size_t i = 0; i < static_cast<size_t>(Q) * P; ++i) {
            Tr[i] = Ar[i] * t1r[i] - Ai[i] * t1i[i];
            Ti[i] = Ar[i] * t1i[i] + Ai[i] * t1r[i];
        }
        // stage 2: Q-point DFT over q, inner loop contiguous along p
        for (int k = 0; k < Q; ++k) {
            float * orow = &xr[static_cast<size_t>(k) * P];
            float * oim  = &xi[static_cast<size_t>(k) * P];
            for (int p = 0; p < P; ++p) { orow[p] = 0.0f; oim[p] = 0.0f; }
            for (int q = 0; q < Q; ++q) {
                const float c = t2r[static_cast<size_t>(k) * Q + static_cast<size_t>(q)];
                const float s = t2i[static_cast<size_t>(k) * Q + static_cast<size_t>(q)];
                const float * tr = &Tr[static_cast<size_t>(q) * P];
                const float * ti = &Ti[static_cast<size_t>(q) * P];
                for (int p = 0; p < P; ++p) {
                    orow[p] += tr[p] * c - ti[p] * s;
                    oim[p]  += tr[p] * s + ti[p] * c;
                }
            }
            for (int p = 0; p < P; ++p) { orow[p] *= inv_n; oim[p] *= inv_n; }
        }
    };

    for (int64_t f = 0; f < frames; ++f) {
        const float * row = spec.data() + static_cast<size_t>(f) * 2 * bins;
        for (int64_t b = 0; b < bins; ++b) {
            const float mag   = std::exp(std::min(row[b], 100.0f));
            const float phase = row[bins + b];
            re[static_cast<size_t>(b)] = mag * std::cos(phase);
            im[static_cast<size_t>(b)] = mag * std::sin(phase);
        }
        for (int64_t b = bins; b < n; ++b) {
            // Hermitian extension
            const int64_t src = n - b;
            re[static_cast<size_t>(b)] =  re[static_cast<size_t>(src)];
            im[static_cast<size_t>(b)] = -im[static_cast<size_t>(src)];
        }
        ifft_inplace(re, im);

        const size_t base = static_cast<size_t>(f) * hop;
        for (int64_t i = 0; i < n; ++i) {
            const size_t at = base + static_cast<size_t>(i);
            if (at >= audio.size()) break;
            const float w = win[static_cast<size_t>(i)];
            audio[at] += re[static_cast<size_t>(i)] * w;
            env[at]   += w * w;
        }
    }
    for (size_t i = 0; i < audio.size(); ++i)
        if (env[i] > 1e-8f) audio[i] /= env[i];

    // torch.istft(center=True) trims n_fft/2 on both sides, leaving
    // frames*hop samples. Vocos then drops one more hop (its mel front end
    // produced (frames-1) segments), which is what the reference output has.
    std::vector<float> out(audio.begin() + n / 2, audio.end() - n / 2);
    if (static_cast<int64_t>(out.size()) >= hop)
        out.resize(out.size() - static_cast<size_t>(hop));
    if (std::getenv("SVS_VOCOS_PROF")) {
        const auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const auto t4 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[vocos-prof] build=%.1f compute=%.1f spec_get=%.1f istft=%.1f ms\n",
                     ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4));
    }
    return out;
}

} // namespace svs
