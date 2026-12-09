// SoulX-Singer SVS runtime -- Vocos vocoder.
#include "vocos.h"

#include "ggml-backend.h"

#include <cmath>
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
    s.build(frames);

    ggml_backend_tensor_set(s.in, mel.data(), 0, mel.size() * sizeof(float));
    if (ggml_backend_graph_compute(s.backend, s.graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("svs: vocos compute failed");

    const int64_t bins = kNFft / 2 + 1;      // 961
    std::vector<float> spec(static_cast<size_t>(frames) * 2 * bins);
    ggml_backend_tensor_get(s.out, spec.data(), 0, spec.size() * sizeof(float));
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

    // inverse real FFT of n=1920 = 2^7 * 15. Use a direct O(n log n) split:
    // precompute a 1920-point inverse DFT via two-stage mixed radix.
    std::vector<float> re(static_cast<size_t>(n)), im(static_cast<size_t>(n));
    // twiddles for the 1920-point inverse transform (radix-2 on 128 + 15)
    const int P = 128, Q = n / P;
    std::vector<float> wr(static_cast<size_t>(n)), wi(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const float ang = 2.0f * static_cast<float>(M_PI) * static_cast<float>(i) / static_cast<float>(n);
        wr[static_cast<size_t>(i)] = std::cos(ang);
        wi[static_cast<size_t>(i)] = std::sin(ang);
    }

    auto ifft_inplace = [&](std::vector<float> & xr, std::vector<float> & xi) {
        // iterative radix-2 on the 128-point sub-blocks, then a direct 15-way combine
        std::vector<float> ar(static_cast<size_t>(n)), ai(static_cast<size_t>(n));
        // stage 1: 15 blocks of 128-point inverse FFT (bit reversal + butterflies)
        for (int q = 0; q < Q; ++q) {
            std::vector<float> br(static_cast<size_t>(P)), bi(static_cast<size_t>(P));
            for (int i = 0; i < P; ++i) { br[static_cast<size_t>(i)] = xr[static_cast<size_t>(q + i * Q)]; bi[static_cast<size_t>(i)] = xi[static_cast<size_t>(q + i * Q)]; }
            // radix-2 inverse FFT
            for (int i = 1, j = 0; i < P; ++i) {
                int bit = P >> 1;
                for (; j & bit; bit >>= 1) j ^= bit;
                j ^= bit;
                if (i < j) { std::swap(br[static_cast<size_t>(i)], br[static_cast<size_t>(j)]); std::swap(bi[static_cast<size_t>(i)], bi[static_cast<size_t>(j)]); }
            }
            for (int len = 2; len <= P; len <<= 1) {
                const int half = len / 2;
                for (int i = 0; i < P; i += len) {
                    for (int k = 0; k < half; ++k) {
                        const int tw = k * (n / len);
                        const float c = wr[static_cast<size_t>(tw)], s = wi[static_cast<size_t>(tw)];
                        const float ur = br[static_cast<size_t>(i + k)], ui = bi[static_cast<size_t>(i + k)];
                        const float vr = br[static_cast<size_t>(i + k + half)] * c - bi[static_cast<size_t>(i + k + half)] * s;
                        const float vi = br[static_cast<size_t>(i + k + half)] * s + bi[static_cast<size_t>(i + k + half)] * c;
                        br[static_cast<size_t>(i + k)] = ur + vr; bi[static_cast<size_t>(i + k)] = ui + vi;
                        br[static_cast<size_t>(i + k + half)] = ur - vr; bi[static_cast<size_t>(i + k + half)] = ui - vi;
                    }
                }
            }
            for (int i = 0; i < P; ++i) { ar[static_cast<size_t>(q) * P + static_cast<size_t>(i)] = br[static_cast<size_t>(i)]; ai[static_cast<size_t>(q) * P + static_cast<size_t>(i)] = bi[static_cast<size_t>(i)]; }
        }
        // stage 2: combine with the 15-point structure
        for (int k = 0; k < Q; ++k) {
            for (int p = 0; p < P; ++p) {
                float sr = 0.0f, si = 0.0f;
                for (int q = 0; q < Q; ++q) {
                    const int idx = (q * (k * P + p)) % n;
                    const float c = wr[static_cast<size_t>(idx)], s = wi[static_cast<size_t>(idx)];
                    const float ar_ = ar[static_cast<size_t>(q) * P + static_cast<size_t>(p)];
                    const float ai_ = ai[static_cast<size_t>(q) * P + static_cast<size_t>(p)];
                    sr += ar_ * c - ai_ * s;
                    si += ar_ * s + ai_ * c;
                }
                xr[static_cast<size_t>(k * P + p)] = sr / static_cast<float>(n);
                xi[static_cast<size_t>(k * P + p)] = si / static_cast<float>(n);
            }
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
    return out;
}

} // namespace svs
