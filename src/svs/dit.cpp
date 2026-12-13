// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// SoulX-Singer SVS runtime -- DiT implementation.
//
// CFG lane layout: both lanes are fused into ONE sequence of 2T tokens so a
// single graph computes both branches.
//   lane 0 (positive): [ref_mel(P) | latent(L)]  cond = cond_proj
//   lane 1 (negative): [ref_mel(P) | latent(L)]  cond = 0, prefix keys masked
// The negative lane keeps the prefix in its sequence for shape symmetry, but
// the additive key mask removes it, which reproduces the reference's
// "uncond = DiT(xt, zeros)" exactly.
//
// Graph-optimisation contract:
//   * cond_mlp (512->4096->1024 over T frames) is step-invariant: computed
//     ONCE in prepare(), stored in cond_proj, never rebuilt per step.
//   * timestep embedding + per-layer AdaRMSNorm scales depend on t and are
//     recomputed each step (small: 1024-dim vectors).
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "dit.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace svs {

namespace {

constexpr float kRopeTheta = 10000.0f;
constexpr float kNormEps   = 1e-6f;
constexpr float kNegInf    = -3.0e38f;

// SinusoidalPosEmb(dim=1024): emb = exp(arange(half) * -log(10000)/(half-1))
std::vector<float> timestep_features(float t, int width) {
    const int half = width / 2;
    std::vector<float> out(static_cast<size_t>(width));
    const float scale = std::log(10000.0f) / static_cast<float>(half - 1);
    for (int i = 0; i < half; ++i) {
        const float f = t * std::exp(static_cast<float>(i) * -scale);
        out[static_cast<size_t>(i)]         = std::sin(f);
        out[static_cast<size_t>(i + half)]  = std::cos(f);
    }
    return out;
}

// AdaRMSNorm: rms_norm(x) * scale, where `scale` is a {1024} vector coming from the
// modulation bank. Splitting the projection out lets all 44 scale vectors come from a
// single GEMM per step (see build_modulation).
//
// `scale` must be a graph LEAF for ggml-vulkan to fuse RMS_NORM+MUL into one kernel; see
// the comment on the `scale` member. With a scale computed inside the graph the MUL is
// never adjacent to the norm, the fusion silently declines, and the scale costs a
// separate full-size pass (~0.2 ms x 45 per step).
ggml_tensor * adaptive_rms(ggml_context * ctx, ggml_tensor * x, ggml_tensor * scale) {
    ggml_tensor * n = ggml_rms_norm(ctx, x, kNormEps);
    // ggml_mul broadcasts the {kHidden} operand, so no ggml_repeat is needed: the repeat
    // that used to sit here materialised a {kHidden, n} copy on every layer (11 ms/step).
    return ggml_mul(ctx, n, scale);
}

ggml_tensor * swiglu_ffn(ggml_context * ctx, ggml_tensor * x, const Model & m, const std::string & lp) {
    // gate and up are merged into ONE {kHidden, 2*kFfn} weight (tools/repack_svsw.py,
    // or export_svs.py for fresh exports), so this is a single matmul producing
    // {2*kFfn, n} followed by ggml_swiglu, which splits ne0 in half and computes
    // silu(gate) * up inside one GLU kernel.
    //
    // Two-separate-matmuls + ggml_mul(ggml_silu(gate), up) cost 3 kernels and
    // streamed an extra {kFfn, 2T} intermediate; SILU alone measured 20.9 ms per
    // full step.
    ggml_tensor * gu = ggml_mul_mat(ctx, m.w.get(lp + "mlp.gate_up_proj.weight"), x);  // {2*kFfn, n}
    ggml_tensor * h  = ggml_swiglu(ctx, gu);                                          // {kFfn, n}
    return ggml_mul_mat(ctx, m.w.get(lp + "mlp.down_proj.weight"), h);
}

// Self-attention over the two CFG lanes.
//
// The lanes are fused into one 2T-long sequence for every *linear* op (matmuls
// and norms are O(N), so fusing is free), but attention is O(N^2) and the two
// lanes never attend to each other anyway -- the mask already blocked that.
// So attention is run as batch=2 over T tokens instead of one 2T sequence,
// which halves its FLOPs: 2*T^2 instead of (2T)^2.
//
// `x` is {kHidden, 2*n_lane} with lane 0 in columns [0, n_lane) and lane 1 in
// [n_lane, 2*n_lane); the return value has the same layout.
//
// `explicit_attn` selects the materialised softmax(QK^T)V path over the fused
// 2T sequence (with the full {2T,2T} mask). It is slower and needs a 2.1 GiB
// score tensor, but is kept as a debugging reference.
ggml_tensor * self_attn(ggml_context * ctx, ggml_tensor * x, ggml_tensor * kq_mask,
                        ggml_tensor * rope_pos, const Model & m, const std::string & lp,
                        int64_t n_tokens, int64_t n_prompt, int64_t n_target,
                        bool explicit_attn, bool fused_attn, bool f16_attn) {
    // In Pos mode the caller passes the single-lane length, so n_tokens is
    // already the fused length; the 2-lane case passes 2*(prompt+target).
    const int64_t n_total = n_tokens;
    const bool single_lane = (n_total == n_prompt + n_target);

    // q, k and v come from ONE {kHidden, 3*kHidden} weight: the layer's input is
    // read once instead of three times and two kernel launches per layer go away.
    // The three projections are strided views into the fused {3*kHidden, n}
    // result; everything downstream (rope, the lane slices, flash attention)
    // already walks nb[1]/nb[2], so it adapts unchanged.
    ggml_tensor * qkv = ggml_mul_mat(ctx, m.w.get(lp + "self_attn.qkv_proj.weight"), x);
    const auto qkv_part = [&](int64_t idx) {
        return ggml_view_4d(ctx, qkv, kHeadDim, kHeads, n_total, 1,
                            static_cast<size_t>(kHeadDim) * sizeof(float),   // head stride
                            qkv->nb[1],                                      // token stride
                            qkv->nb[1] * static_cast<size_t>(n_total),
                            static_cast<size_t>(idx) * kHidden * sizeof(float));
    };
    ggml_tensor * q = qkv_part(0);
    ggml_tensor * k = qkv_part(1);
    ggml_tensor * v = qkv_part(2);

    // RoPE runs on the fused sequence: the two lanes use different position
    // ramps (the uncond lane's target starts at 0), and rope_ext takes a single
    // {n} pos vector, so it must see both lanes laid out flat.
    //
    // In-place: the Vulkan rope kernel launches one workgroup per row (a row is
    // only head_dim floats = 256 B here) with 256 threads for n_dims/2 = 32
    // pairs, so it is latency/occupancy bound. Writing back to the lines just
    // read keeps them in cache instead of streaming a second buffer out.
    // q and k are dead after this point, so aliasing is safe.
    q = ggml_rope_ext_inplace(ctx, q, rope_pos, nullptr, kHeadDim, GGML_ROPE_TYPE_NEOX, 0,
                              kRopeTheta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext_inplace(ctx, k, rope_pos, nullptr, kHeadDim, GGML_ROPE_TYPE_NEOX, 0,
                              kRopeTheta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    // F16 keys/values select the tensor-core FA pipeline; q stays F32. The cast
    // runs once per layer on the fused sequence rather than once per lane.
    // q MUST stay F32: the backend pipeline is flash_attn_f32_f16 (f32 q/dst,
    // f16 k/v), and handing it an F16 q silently produces garbage.
    if (f16_attn) {
        k = ggml_cast(ctx, k, GGML_TYPE_F16);
        v = ggml_cast(ctx, v, GGML_TYPE_F16);
    }

    if (explicit_attn) {
        ggml_tensor * kp = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));   // {hd, N, heads}
        ggml_tensor * qp = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
        ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);                           // {N, N, heads}
        // The mask is stored as F16 for flash attention; software softmax
        // wants F32, so widen it here.
        ggml_tensor * m32 = ggml_cast(ctx, kq_mask, GGML_TYPE_F32);
        kq = ggml_soft_max_ext(ctx, kq, m32,
                               1.0f / std::sqrt(static_cast<float>(kHeadDim)), 0.0f);
        ggml_tensor * vt  = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
        ggml_tensor * kqv = ggml_mul_mat(ctx, vt, kq);                          // {hd, N, heads}
        kqv = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3));               // {hd, heads, N}
        kqv = ggml_cont_2d(ctx, kqv, kHidden, n_total);
        return ggml_mul_mat(ctx, m.w.get(lp + "self_attn.o_proj.weight"), kqv);
    }

    if (fused_attn) {
        // A/B reference: one flash-attention call over the fused 2T sequence.
        // Mathematically identical but O((2T)^2) instead of 2*T^2.
        ggml_tensor * q3 = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));   // {hd, 2T, heads, 1}
        ggml_tensor * k3 = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
        ggml_tensor * v3 = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, q3, k3, v3, kq_mask,
                                               1.0f / std::sqrt(static_cast<float>(kHeadDim)), 0.0f, 0.0f);
        ggml_tensor * kqv = ggml_cont_2d(ctx, ggml_cont(ctx, fa), kHidden, n_total);
        return ggml_mul_mat(ctx, m.w.get(lp + "self_attn.o_proj.weight"), kqv);
    }

    // Default path: two maskless flash-attention calls.
    //
    //   lane 0 (cond)   : tokens [0, T)        -- [prompt | xt], all keys visible
    //   lane 1 (uncond) : tokens [T+P, 2T)     -- only the target region. The
    //                     reference's uncond branch is DiT(xt) with NO prefix at
    //                     all, so its prefix hidden states existed only to be
    //                     masked out. Dropping them removes the mask entirely
    //                     and cuts attention FLOPs from 2*T^2 to T^2 + L^2.
    //
    // Both calls pass mask == nullptr: without a mask the kernel does not load
    // or apply one, and no {2T,2T} (or {T,T,2}) mask tensor is needed at all.
    const auto attn_one = [&](int64_t off, int64_t n) {
        const auto slice = [&](ggml_tensor * t) {
            // {hd, heads, n, 1} window over the fused sequence at `off`
            return ggml_view_4d(ctx, t, kHeadDim, kHeads, n, 1,
                                t->nb[1], t->nb[2], t->nb[3],
                                static_cast<size_t>(off) * t->nb[2]);
        };
        // flash_attn_ext places no contiguity requirement on q/k/v (only the
        // mask must be contiguous), so keep the permuted views and let the
        // kernel read them with strides instead of materialising 3 copies.
        ggml_tensor * q3 = ggml_permute(ctx, slice(q), 0, 2, 1, 3);            // {hd, n, heads, 1}
        ggml_tensor * k3 = ggml_permute(ctx, slice(k), 0, 2, 1, 3);
        ggml_tensor * v3 = ggml_permute(ctx, slice(v), 0, 2, 1, 3);
        ggml_tensor * fa = ggml_flash_attn_ext(ctx, q3, k3, v3, nullptr,
                                               1.0f / std::sqrt(static_cast<float>(kHeadDim)), 0.0f, 0.0f);
        // {hd, heads, n, 1}: (hd, heads) are adjacent, so this flattens to kHidden
        // fa is already {hd, heads, n, 1} contiguous, so flattening (hd, heads)
        // is a pure reshape view -- both the inner cont and the outer cont_2d
        // were copies.
        return ggml_reshape_2d(ctx, fa, kHidden, n);                           // {kHidden, n}
    };

    if (single_lane) {
        // Uncond reuse: only lane 0 is in the graph, so one maskless call and
        // no reassembly at all.
        return ggml_mul_mat(ctx, m.w.get(lp + "self_attn.o_proj.weight"), attn_one(0, n_total));
    }

    // Lane 0 is [0, T) and lane 1 is [T, T+L), so the two attention results sit
    // back to back and one concat rebuilds the fused sequence.
    const int64_t n_lane0 = n_prompt + n_target;                              // T
    ggml_tensor * o0 = attn_one(0, n_lane0);                                  // {kHidden, T}
    ggml_tensor * o1 = attn_one(n_lane0, n_target);                            // {kHidden, L}
    ggml_tensor * cat = ggml_concat(ctx, o0, o1, 1);                           // {kHidden, T+L}
    return ggml_mul_mat(ctx, m.w.get(lp + "self_attn.o_proj.weight"), cat);
}


} // namespace

// Graphs. Each is SELF-CONTAINED and exactly ONE runs per step: running a
// probe graph before the real one made the two graphs interfere on Vulkan
// (verified: 0-hit cache runs diverged from the baseline at step 1 by ~4.9).
// The hit/miss decision is therefore DEFERRED by one step, based on the
// velocity change measured on the previous step.
//   Full   : embed -> layers[0,22) -> head, plus the Mn residual for the
//            TaylorSeer anchor refresh
//   Cached : embed -> layers[0, fn) -> +rm_pred -> head   (skips Mn)
enum class GraphMode { Full, Cached, Pos };

struct GraphHandles {
    ggml_context * ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * xin    = nullptr;   // {128, NF}    input: [ref|lat] (+ [0|lat])
    ggml_tensor * latent = nullptr;   // {128, L}     input (unused, reserved)
    ggml_tensor * t      = nullptr;   // {1024}       input
    ggml_tensor * ref    = nullptr;   // {128, P}     input
    ggml_tensor * h_out  = nullptr;   // {1024, 2T}   (unused, reserved)
    ggml_tensor * rm_out = nullptr;   // {1024, 2T}   output (Full): Mn residual
    ggml_tensor * pred   = nullptr;   // {128, L, 2}  output (Full/Cached)
    ggml_tensor * h0     = nullptr;   // {1024, 2T}   embed output
    ggml_tensor * dbg_x     = nullptr; // {128, NF}    SVS_CHECK_POS probe
    ggml_tensor * dbg_embed = nullptr; // {1024, NF}   SVS_CHECK_POS probe
    ggml_tensor * dbg_c     = nullptr; // {1024, NF}   SVS_CHECK_POS probe
    ggml_tensor * dbg_l0    = nullptr; // {1024, NF}   SVS_CHECK_POS probe
};

struct Dit::Impl {
    ggml_backend_t backend = nullptr;
    const Model & model;
    DitOptions opt;

    int64_t prompt_frames = 0, target_frames = 0, total = 0;

    // persistent device tensors
    ggml_context * ctx_io = nullptr;
    ggml_backend_buffer_t buf_io = nullptr;
    ggml_tensor * cond_proj  = nullptr;   // {1024, T}  step-invariant
    ggml_tensor * uncond_vec = nullptr;   // {1024}     cond_mlp(0), step-invariant
    ggml_tensor * rope_pos_  = nullptr;   // {2T} I32
    ggml_tensor * kq_mask    = nullptr;   // {2T, 2T} F32
    const std::string * dump_xt = nullptr; // optional per-step xt dump prefix
    bool dump_hf = false;                  // print the Fn split-point checksum

    // graph
    ggml_context * ctx_g = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * g_latent = nullptr;     // {128, L}
    ggml_tensor * g_t      = nullptr;     // {1024}
    ggml_tensor * g_ref    = nullptr;     // {128, P} reference mel prefix
    ggml_tensor * g_pred   = nullptr;     // {128, L, 2}

    // DBCache graphs. Only the ones the current mode needs are built.
    GraphHandles g_full;    // complete graph (miss step, and the no-cache baseline)
    GraphHandles g_cached;  // embed -> layers[0, fn) + rm_pred -> head
    GraphHandles g_pos;     // lane 0 only (uncond reuse: the neg branch is skipped)
    GraphHandles g_neg;     // unused; reserved
    // One arena shared by every graph: they run strictly sequentially, so
    // their intermediates can overlap. Without this, 5 separate arenas blow
    // past 8 GB VRAM alongside the 2.8 GB of weights.
    ggml_gallocr_t shared_alloc = nullptr;

    // ---- DBCache state (FnB0 + TaylorSeer order 1) ----
    // Anchors live on the HOST: they only change on full steps, and keeping
    // them host-side avoids every ggml_cpy between graphs (a cpy result is a
    // VIEW of its destination, which made cross-graph hand-off unreliable).
    // ---- AdaRMSNorm scales, precomputed per step and fed as graph LEAVES ----
    // ggml-vulkan can fuse RMS_NORM+MUL into a single kernel, but only when the MUL is
    // the node immediately after RMS_NORM and its scale operand is already available.
    // A scale built inside the graph (view + reshape + add of the modulation bank) is
    // always emitted between the two, so the fusion never fired -- measured 0 of 45
    // RMS_NORM nodes had a MUL successor, and the scale remained a separate full-size
    // MUL pass (~5 ms/step). As io tensors the scale has no producing node, the fusion
    // triggers, and the values are identical.
    std::vector<ggml_tensor *> scale;   // 2*kLayers scales + the head norm scale
    // Small persistent graph that computes this step's te/bank and copies the 44 bank
    // slices plus the head scale into the leaves above. It has to be a separate
    // submission because the leaves must be fully written before the denoise graph runs.
    ggml_context * ctx_mod = nullptr;
    ggml_gallocr_t alloc_mod = nullptr;
    ggml_cgraph * graph_mod = nullptr;
    ggml_tensor * mod_t = nullptr;      // {kHidden} timestep features input
    void build_modulation();
    void update_scales(int64_t step);

    ggml_tensor * rm_pred_buf = nullptr;  // {1024, 2T} TaylorSeer residual, uploaded on a hit
    std::vector<float> h_rm, h_rm_prev, h_rm_delta;   // fused {kHidden, 2T} TaylorSeer state
    std::vector<float> h_rm_comb;         // {1024*2T} lane-stacked residual for a hit
    // Host copy of the reference mel prefix. Uploaded before every sample()
    // run: it is a graph *leaf* input, and relying on it surviving from
    // prepare() proved fragile once a second graph was allocated.
    std::vector<float> ref_mel_host;
    int64_t anchor_step = -1, prev_anchor_step = -1;
    bool    anchor_valid = false;
    int64_t continuous = 0;

    Impl(ggml_backend_t b, const Model & m, const DitOptions & o) : backend(b), model(m), opt(o) {
        dump_xt = o.dump_xt;
        dump_hf  = o.dump_hf;
    }
    ~Impl() {
        free_graphs();
        if (alloc_mod) { ggml_gallocr_free(alloc_mod); alloc_mod = nullptr; }
        if (ctx_mod) { ggml_free(ctx_mod); ctx_mod = nullptr; }
        if (buf_io) ggml_backend_buffer_free(buf_io);
        if (ctx_io) ggml_free(ctx_io);
    }

    static void free_one(GraphHandles & g) {
        if (g.alloc) { ggml_gallocr_free(g.alloc); g.alloc = nullptr; }
        if (g.ctx) { ggml_free(g.ctx); g.ctx = nullptr; }
        g = GraphHandles{};
    }
    void free_graphs() {
        free_one(g_full); free_one(g_cached); free_one(g_pos);
    }

    void free_all() {
        free_graphs();
        // The modulation graph hands its results to leaves that live in buf_io, so it
        // must go before the io buffer and context.
        if (alloc_mod) { ggml_gallocr_free(alloc_mod); alloc_mod = nullptr; }
        if (ctx_mod) { ggml_free(ctx_mod); ctx_mod = nullptr; }
        graph_mod = nullptr;
        mod_t = nullptr;
        if (buf_io) { ggml_backend_buffer_free(buf_io); buf_io = nullptr; }
        if (ctx_io) { ggml_free(ctx_io); ctx_io = nullptr; }
        scale.clear();
    }

    void compute_cond_proj(const std::vector<float> & cond);
    // The uncond branch feeds cond_mlp(zeros), which is a non-zero constant
    // vector (bias terms survive SiLU). Compute it once.
    void compute_uncond_vec();
    GraphHandles build_graph(GraphMode mode, int64_t fn_blocks);
    void fill_xin(const std::vector<float> & latent, std::vector<float> & out) const;
    void reset_cache();
};

// ---------------------------------------------------------------------------
void Dit::Impl::compute_cond_proj(const std::vector<float> & cond) {
    // Mirrors CFMDecoder.reverse_diffusion + DiffLlama.forward:
    //   cond_emb  : 512 -> 1024   (linear, part of the frame conditioning)
    //   cond_mlp  : 1024 -> 4096 -> 1024
    // Both are step-invariant, so the whole chain runs ONCE per request.
    ggml_init_params ip{};
    ip.mem_size   = 64ull << 20;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * c = ggml_init(ip);
    if (!c) throw std::runtime_error("svs: cond ggml_init failed");
    ggml_tensor * ci = ggml_new_tensor_2d(c, GGML_TYPE_F32, kCondDim, total);
    ggml_set_input(ci);

    ggml_tensor * h = ggml_mul_mat(c, model.w.get("cond.cond_emb.weight"), ci);   // {1024, T}
    h = ggml_add(c, h, model.w.get("cond.cond_emb.bias"));
    h = ggml_mul_mat(c, model.w.get("dit.cond_mlp.0.weight"), h);                // {4096, T}
    h = ggml_add(c, h, model.w.get("dit.cond_mlp.0.bias"));
    h = ggml_silu(c, h);
    h = ggml_mul_mat(c, model.w.get("dit.cond_mlp.2.weight"), h);                // {1024, T}
    h = ggml_add(c, h, model.w.get("dit.cond_mlp.2.bias"));
    ggml_cgraph * g = ggml_new_graph(c);
    ggml_build_forward_expand(g, ggml_cpy(c, h, cond_proj));
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ga || !ggml_gallocr_alloc_graph(ga, g)) { ggml_free(c); throw std::runtime_error("svs: cond alloc"); }
    ggml_backend_tensor_set(ci, cond.data(), 0, cond.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, g) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(ga); ggml_free(c);
        throw std::runtime_error("svs: cond compute failed");
    }
    ggml_gallocr_free(ga);
    ggml_free(c);
}

void Dit::Impl::compute_uncond_vec() {
    ggml_init_params ip{};
    ip.mem_size   = 4ull << 20;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * c = ggml_init(ip);
    if (!c) throw std::runtime_error("svs: uncond ggml_init failed");

    // Input for cond_mlp is exactly zeros, but it must be derived from an
    // INITIALISED tensor: 0 * (uninitialised arena garbage) is not 0 -- if the
    // garbage happens to be NaN/Inf the product stays NaN/Inf and poisons the
    // whole unconditional branch. That made runs non-deterministic.
    ggml_tensor * z = ggml_scale(c,
        ggml_reshape_2d(c, model.w.get("cond.cond_emb.bias"), kHidden, 1), 0.0f);
    ggml_tensor * h = ggml_mul_mat(c, model.w.get("dit.cond_mlp.0.weight"), z);
    h = ggml_add(c, h, model.w.get("dit.cond_mlp.0.bias"));
    h = ggml_silu(c, h);
    h = ggml_mul_mat(c, model.w.get("dit.cond_mlp.2.weight"), h);
    h = ggml_add(c, h, model.w.get("dit.cond_mlp.2.bias"));
    ggml_cgraph * g = ggml_new_graph(c);
    ggml_build_forward_expand(g, ggml_cpy(c, h, uncond_vec));
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ga || !ggml_gallocr_alloc_graph(ga, g)) { ggml_free(c); throw std::runtime_error("svs: uncond alloc"); }
    if (ggml_backend_graph_compute(backend, g) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(ga); ggml_free(c);
        throw std::runtime_error("svs: uncond compute failed");
    }
    ggml_gallocr_free(ga);
    ggml_free(c);
}

// ---------------------------------------------------------------------------
void Dit::Impl::reset_cache() {
    anchor_step = -1;
    prev_anchor_step = -1;
    anchor_valid = false;
    continuous = 0;
}

// Build the small per-step graph that fills the AdaRMSNorm scale leaves.
//
// The scale tensors must be *leaves* of the denoise graph so that ggml-vulkan's
// RMS_NORM+MUL fusion can fire (see the note in build_graph). That means something else
// has to produce them, and doing it in a separate tiny submission keeps the projection
// at n=1 -- batching the bank GEMM over steps takes the MUL_MAT_VEC path and measured
// 14.6 s for a single call.
void Dit::Impl::build_modulation() {
    const int64_t blocks = 2 * kLayers;

    ggml_init_params ip{};
    ip.mem_size   = 128ull << 20;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ctx_mod = ggml_init(ip);
    if (!ctx_mod) throw std::runtime_error("svs: modulation ggml_init failed");

    ggml_context * c = ctx_mod;
    mod_t = ggml_new_tensor_2d(c, GGML_TYPE_F32, kHidden, 1);
    ggml_set_input(mod_t);

    ggml_tensor * te = ggml_mul_mat(c, model.w.get("dit.diff_step_mlp.0.weight"), mod_t);
    te = ggml_add(c, te, model.w.get("dit.diff_step_mlp.0.bias"));
    te = ggml_silu(c, te);
    te = ggml_mul_mat(c, model.w.get("dit.diff_step_mlp.2.weight"), te);
    te = ggml_add(c, te, model.w.get("dit.diff_step_mlp.2.bias"));          // {1024, 1}

    // ---- modulation bank: ONE GEMM for all 44 AdaRMSNorm scales ----
    ggml_tensor * bank = ggml_mul_mat(c, model.mod_bank_w, te);             // {44*1024, 1}
    bank = ggml_add(c, bank, ggml_reshape_2d(c, model.mod_bank_b, blocks * kHidden, 1));
    bank = ggml_reshape_2d(c, bank, kHidden, blocks);                       // {1024, 44}

    ggml_tensor * head = ggml_mul_mat(c, model.w.get("dit.norm.to_weight.weight"), te);
    head = ggml_add(c, head,
                    ggml_reshape_2d(c, model.w.get("dit.norm.to_weight.bias"), kHidden, 1));

    graph_mod = ggml_new_graph(c);
    // Copy straight into the leaves: no readback and no host upload of the scales.
    for (int64_t b = 0; b < blocks; ++b) {
        ggml_tensor * v = ggml_view_2d(c, bank, kHidden, 1, bank->nb[1], b * bank->nb[1]);
        ggml_build_forward_expand(graph_mod, ggml_cpy(c, v, scale[static_cast<size_t>(b)]));
    }
    ggml_build_forward_expand(
        graph_mod,
        ggml_cpy(c, ggml_reshape_2d(c, head, kHidden, 1), scale[static_cast<size_t>(blocks)]));

    alloc_mod = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!alloc_mod || !ggml_gallocr_alloc_graph(alloc_mod, graph_mod)) {
        throw std::runtime_error("svs: modulation alloc");
    }
}

void Dit::Impl::update_scales(int64_t step) {
    const int64_t steps = opt.steps > 0 ? opt.steps : 1;
    const int64_t j = (step >= 0 && step < steps) ? step : 0;
    const float tval = (static_cast<float>(j) + 0.5f) / static_cast<float>(steps);
    const auto feats = timestep_features(tval, kHidden);
    ggml_backend_tensor_set(mod_t, feats.data(), 0, feats.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, graph_mod) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("svs: modulation compute failed");
}

GraphHandles Dit::Impl::build_graph(GraphMode mode, int64_t fn_blocks) {
    GraphHandles g;

    ggml_init_params ip{};
    ip.mem_size   = 1024ull << 20;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) throw std::runtime_error("svs: dit ggml_init failed");
    g.ctx = ctx;

    const int64_t T = total, L = target_frames, P = prompt_frames, N = 2 * T;
    // Pos mode computes lane 0 only, so the fused sequence is just T long.
    const bool single_lane = (mode == GraphMode::Pos);
    ggml_tensor * rope_pos = rope_pos_;
    // Pos mode only has lane 0, i.e. T tokens, and rope requires
    // pos->ne[0] == q->ne[2]. The first T entries of rope_pos_ are exactly
    // lane 0's position ramp.
    if (single_lane) rope_pos = ggml_view_1d(ctx, rope_pos_, T, 0);

    // ---- inputs ----
    // The mel sequence is assembled on the HOST and uploaded as one tensor.
    // It used to be built in-graph from three leaves (ref, lat, and a
    // scale(ref,0) zero prefix) glued with two ggml_concat calls; with two
    // graphs allocated the lane-0 prefix of the full graph came out as
    // unrelated constant data while the pos graph's was correct, so the ref
    // leaf was evidently not surviving. Assembling on the host removes both
    // the leaf-lifetime question and the two concat kernels.
    // Two lanes are laid out back to back: lane 0 is [ref|latent] (T tokens)
    // and lane 1 is just [latent] (L tokens). Lane 1 used to carry a zero
    // prefix of the same length as the prompt purely so a mask could hide it;
    // dropping it shortens every linear op by P tokens (5.6% at T=2869).
    const int64_t NF = single_lane ? T : (T + L);
    ggml_tensor * xin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kMelDim, NF);
    ggml_tensor * tt  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kHidden);
    ggml_set_input(xin);
    ggml_set_input(tt);
    g.xin    = xin;
    g.t      = tt;
    ggml_tensor * x = xin;                                                    // {128, NF}

    // mel_mlp
    ggml_tensor * h = ggml_mul_mat(ctx, model.w.get("dit.mel_mlp.0.weight"), x);
    h = ggml_add(ctx, h, model.w.get("dit.mel_mlp.0.bias"));
    h = ggml_silu(ctx, h);
    h = ggml_mul_mat(ctx, model.w.get("dit.mel_mlp.2.weight"), h);
    h = ggml_add(ctx, h, model.w.get("dit.mel_mlp.2.bias"));                  // {1024, NF}

    // cond: lane 0 = cond_proj, lane 1 = cond_mlp(zeros) (a constant vector)
    ggml_tensor * c = nullptr;
    if (single_lane) {
        c = ggml_cont(ctx, ggml_reshape_2d(ctx, cond_proj, kHidden, T));      // {1024, T}
    } else {
        ggml_tensor * c1 = ggml_repeat(ctx, ggml_reshape_3d(ctx, uncond_vec, kHidden, 1, 1),
                                       ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kHidden, L, 1));
        c = ggml_cont(ctx, ggml_concat(ctx, ggml_cont(ctx, ggml_reshape_2d(ctx, cond_proj, kHidden, T)),
                                       ggml_reshape_2d(ctx, c1, kHidden, L), 1));   // {1024, T+L}
    }
    h = ggml_add(ctx, h, c);
    ggml_tensor * h_embed = h;
    // SVS_CHECK_POS probes: bisect the Pos graph against lane 0 of Full.
    const bool dbg_probe = std::getenv("SVS_CHECK_POS") != nullptr;
    if (dbg_probe) {
        g.dbg_x     = ggml_cont(ctx, ggml_reshape_2d(ctx, x, kMelDim, NF));
        g.dbg_c     = ggml_cont(ctx, ggml_reshape_2d(ctx, c, kHidden, NF));
        g.dbg_embed = ggml_cont(ctx, h);
        ggml_set_output(g.dbg_x); ggml_set_output(g.dbg_c); ggml_set_output(g.dbg_embed);
    }

    // AdaRMSNorm scales are precomputed per step and arrive as io tensors.
    //
    // They MUST be leaves: ggml-vulkan's RMS_NORM+MUL fusion requires the MUL to be the
    // node immediately after RMS_NORM, and a scale computed inside this graph (a view,
    // reshape and add of the modulation bank) is always topologically emitted between
    // the two. Measured before this change: 0 of 45 RMS_NORM nodes had a MUL successor,
    // so the fusion never fired and the scale stayed a separate 22 MB MUL pass. With a
    // leaf operand the adjacency holds and the fusion triggers (verified: MUL disappears
    // from the per-step profile and RMS_NORM_MUL takes its place).
    const auto scale_at = [&](int64_t block) { return scale[block]; };

    // Only the cached graph stops early; Full and Pos both run every layer.
    const int64_t end_layer = (mode == GraphMode::Cached) ? fn_blocks : kLayers;
    g.graph = ggml_new_graph_custom(ctx, 32768, false);

    ggml_tensor * hf = nullptr;
    for (int64_t li = 0; li < end_layer; ++li) {
        const std::string lp = "dit.layers." + std::to_string(li) + ".";
        ggml_tensor * n  = adaptive_rms(ctx, h, scale_at(2 * li));
        h = ggml_add(ctx, h, self_attn(ctx, n, kq_mask, rope_pos, model, lp, NF, P, L,
                                  opt.explicit_attn, opt.fused_attn, opt.f16_attn));
        ggml_tensor * n2 = adaptive_rms(ctx, h, scale_at(2 * li + 1));
        h = ggml_add(ctx, h, swiglu_ffn(ctx, n2, model, lp));
        if (dbg_probe && li == 0) { g.dbg_l0 = ggml_cont(ctx, h); ggml_set_output(g.dbg_l0); }
        if (li + 1 == fn_blocks) hf = h;
    }
    if (!hf) hf = h;   // fn_blocks == kLayers

    // ---- head ----
    if (mode == GraphMode::Cached) {
        // Replace the skipped Mn block with its TaylorSeer prediction.
        h = ggml_add(ctx, h, rm_pred_buf);
    }
    ggml_tensor * o = adaptive_rms(ctx, h, scale_at(2 * kLayers));
    o = ggml_mul_mat(ctx, model.w.get("dit.mel_out_mlp.0.weight"), o);
    o = ggml_add(ctx, o, model.w.get("dit.mel_out_mlp.0.bias"));
    o = ggml_silu(ctx, o);
    o = ggml_mul_mat(ctx, model.w.get("dit.mel_out_mlp.2.weight"), o);
    o = ggml_add(ctx, o, model.w.get("dit.mel_out_mlp.2.bias"));              // {128, 2T}

    // keep the target region of each lane
    ggml_tensor * pred = nullptr;
    if (single_lane) {
        // {128, T} -> target region [P, T) = {128, L}
        pred = ggml_view_2d(ctx, o, kMelDim, L, o->nb[1], P * o->nb[1]);
        pred = ggml_cont(ctx, pred);
    } else {
        // o is {kMelDim, T+L}: lane 0's target is [P, T) and lane 1 occupies
        // [T, T+L), so [P, P+2L) is contiguous and reshapes to {kMelDim, L, 2}.
        ggml_tensor * p2 = ggml_cont(ctx, ggml_view_2d(ctx, o, kMelDim, 2 * L,
                                                       o->nb[1], static_cast<size_t>(P) * o->nb[1]));
        pred = ggml_cont(ctx, ggml_reshape_3d(ctx, p2, kMelDim, L, 2));
    }
    ggml_set_output(pred);
    g.pred = pred;
    ggml_build_forward_expand(g.graph, pred);

    if (mode == GraphMode::Full) {
        // Mn residual, for the TaylorSeer anchor refresh. Emitted
        // UNCONDITIONALLY: with `opt.cache` it would change the arena layout
        // between cache and non-cache runs, and this runtime's Vulkan kernels
        // proved sensitive to that (0-hit cache runs drifted to cosine 0.87
        // against the baseline). Identical layouts make the two modes
        // numerically identical.
        g.rm_out = ggml_cont(ctx, ggml_sub(ctx, h, hf));
        ggml_set_output(g.rm_out);
        ggml_build_forward_expand(g.graph, g.rm_out);
    }

    if (dbg_probe) {
        ggml_build_forward_expand(g.graph, g.dbg_x);
        ggml_build_forward_expand(g.graph, g.dbg_c);
        ggml_build_forward_expand(g.graph, g.dbg_embed);
        ggml_build_forward_expand(g.graph, g.dbg_l0);
    }
    if (std::getenv("SVS_DUMP_GRAPH")) {
        // Debug aid: list every node so unexpected layout ops (CPY/CONT/CONCAT) can be
        // traced back to the call site that created them.
        std::fprintf(stderr, "[svs] graph nodes: %d\n", ggml_graph_n_nodes(g.graph));
        for (int i = 0; i < ggml_graph_n_nodes(g.graph); ++i) {
            const ggml_tensor * t = ggml_graph_node(g.graph, i);
            std::fprintf(stderr, "[g] %-16s %-14s <- %-14s %-16s [%lld,%lld]",
                         ggml_op_name(t->op), t->name,
                         t->src[0] ? ggml_op_name(t->src[0]->op) : "-",
                         t->src[0] ? t->src[0]->name : "-",
                         (long long) t->ne[0], (long long) t->ne[1]);
            if (t->src[1])
                std::fprintf(stderr, " %-14s %-16s", ggml_op_name(t->src[1]->op), t->src[1]->name);
            std::fprintf(stderr, "\n");
        }
    }
    g.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!g.alloc || !ggml_gallocr_alloc_graph(g.alloc, g.graph))
        throw std::runtime_error("svs: dit graph alloc failed");
    return g;
}
Dit::Dit(ggml_backend_t backend, const Model & model, const DitOptions & opt)
    : impl_(std::make_unique<Impl>(backend, model, opt)) {}

Dit::~Dit() = default;
void Dit::prepare(const std::vector<float> & cond, int64_t prompt_frames, int64_t target_frames,
                  const std::vector<float> & ref_mel) {
    Impl & s = *impl_;
    const int64_t T = prompt_frames + target_frames;
    if (static_cast<int64_t>(cond.size()) != T * kCondDim)
        throw std::runtime_error("svs: conditioning size mismatch");
    if (static_cast<int64_t>(ref_mel.size()) != prompt_frames * kMelDim)
        throw std::runtime_error("svs: reference mel size mismatch");

    const bool shape_changed = (s.total != T);
    s.prompt_frames = prompt_frames;
    s.target_frames = target_frames;
    s.total = T;

    if (shape_changed) {
        s.free_all();
        ggml_init_params ip{};
        ip.mem_size   = 256ull << 20;
        ip.mem_buffer = nullptr;
        ip.no_alloc   = true;
        s.ctx_io = ggml_init(ip);

        const int64_t N = 2 * T;               // only the reference flat-mask path
        const int64_t Lc = target_frames;
        const int64_t NF = T + Lc;
        s.cond_proj = ggml_new_tensor_2d(s.ctx_io, GGML_TYPE_F32, kHidden, T);
        s.uncond_vec = ggml_new_tensor_1d(s.ctx_io, GGML_TYPE_F32, kHidden);
        s.rope_pos_ = ggml_new_tensor_1d(s.ctx_io, GGML_TYPE_I32, NF);
        // The default path runs two maskless flash-attention calls, so no mask
        // tensor exists at all. Only the two reference paths (explicit softmax
        // and the fused A/B variant) need the flat {2T, 2T} plane.
        const bool flat_mask = s.opt.explicit_attn || s.opt.fused_attn;
        s.kq_mask = flat_mask ? ggml_new_tensor_2d(s.ctx_io, GGML_TYPE_F16, NF, NF)
                              : nullptr;

        // DBCache device buffer. Allocated unconditionally so the io buffer
        // layout is identical in cache and non-cache runs.
        s.rm_pred_buf = ggml_new_tensor_2d(s.ctx_io, GGML_TYPE_F32, kHidden, NF);
        // AdaRMSNorm scales as io tensors; see the member comment for why they must be
        // leaves rather than graph outputs.
        s.scale.assign(static_cast<size_t>(2 * kLayers + 1), nullptr);
        for (auto & st : s.scale) st = ggml_new_tensor_1d(s.ctx_io, GGML_TYPE_F32, kHidden);
        s.buf_io = ggml_backend_alloc_ctx_tensors(s.ctx_io, s.backend);
        if (!s.buf_io) throw std::runtime_error("svs: dit io alloc failed");

        // RoPE positions, per lane:
        //   lane 0 (cond)   : [0, T)   -- reference feeds [prompt | xt]
        //   lane 1 (uncond) : [0, L)   -- reference feeds [xt] alone, so its
        //                     target frames start at 0, NOT at P.
        std::vector<int32_t> pos(static_cast<size_t>(NF));
        for (int64_t i = 0; i < T; ++i) pos[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        // lane 1 starts at token T and is only its target, so its ramp is [0, L)
        for (int64_t i = 0; i < Lc; ++i) pos[static_cast<size_t>(T + i)] = static_cast<int32_t>(i);
        ggml_backend_tensor_set(s.rope_pos_, pos.data(), 0, pos.size() * sizeof(int32_t));

        // Flat additive key mask, only for the reference paths.
        //   lane 0 rows: may attend to all of lane 0
        //   lane 1 rows: may attend only to lane 1's target columns [T+P, 2T)
        if (flat_mask) {
            // Block diagonal over [lane 0 | lane 1]; neither lane has a prefix to
            // hide any more, so cross-lane blocking is the whole mask.
            std::vector<ggml_fp16_t> mh(static_cast<size_t>(NF) * NF);
            for (int64_t r = 0; r < NF; ++r) {
                const bool r_neg = r >= T;
                for (int64_t c = 0; c < NF; ++c) {
                    const bool c_neg = c >= T;
                    const bool blocked = (r_neg != c_neg);
                    mh[static_cast<size_t>(r) * NF + c] =
                        blocked ? ggml_fp32_to_fp16(kNegInf) : ggml_fp16_t(0);
                }
            }
            ggml_backend_tensor_set(s.kq_mask, mh.data(), 0, mh.size() * sizeof(ggml_fp16_t));
        }
    }

    s.ref_mel_host = ref_mel;
    s.compute_cond_proj(cond);
    s.compute_uncond_vec();
    s.build_modulation();
    s.reset_cache();

    if (shape_changed) {
        // Each graph owns its arena. Sharing one gallocr would be unsafe:
        // every alloc_graph remaps the buffer and invalidates the tensor
        // addresses of graphs allocated earlier.
        if (s.opt.cache) {
            const size_t span = static_cast<size_t>(T + s.target_frames) * static_cast<size_t>(kHidden);
            s.h_rm_comb.assign(span, 0.0f);
            // One buffer for the fused {kHidden, 2T} residual, not one per lane:
            // the two lanes were always written with identical data and only
            // differed by a base offset, so the per-lane pair doubled the
            // per-full-step update for nothing.
            s.h_rm.assign(span, 0.0f);
            s.h_rm_prev.assign(span, 0.0f);
            s.h_rm_delta.assign(span, 0.0f);
            // rm_pred_buf must be zeroed: the first cached step needs a
            // defined value, and 0 * garbage would otherwise leak in.
            {
                std::vector<float> zero(span, 0.0f);
                ggml_backend_tensor_set(s.rm_pred_buf, zero.data(), 0, zero.size() * sizeof(float));
            }
            s.g_full   = s.build_graph(GraphMode::Full,   s.opt.fn_blocks);   // miss step
            // Caching is impossible with a zero threshold, so don't pay for
            // the second arena in that case (explicit attention needs 2.1 GiB
            // per graph and would OOM).
            if (s.opt.residual_threshold > 0.0f)
                s.g_cached = s.build_graph(GraphMode::Cached, s.opt.fn_blocks);
            if (s.opt.uncond_reuse > 0 && !s.opt.explicit_attn && !s.opt.fused_attn)
                s.g_pos = s.build_graph(GraphMode::Pos, s.opt.fn_blocks);
        } else {
            s.g_full = s.build_graph(GraphMode::Full, s.opt.fn_blocks);
            if (s.opt.uncond_reuse > 0 && !s.opt.explicit_attn && !s.opt.fused_attn)
                s.g_pos = s.build_graph(GraphMode::Pos, s.opt.fn_blocks);
        }
    }

    // The mel sequence is now a single host-assembled graph input:
    //   lane 0 = [ref_mel | latent], lane 1 = [zeros | latent]
    // stored lane-major as {kMelDim, 2T}. Pos mode uses only the first T
    // columns. The reference prefix never changes, so it is written once here
    // and only the latent halves are refreshed per step.
    s.ref_mel_host = ref_mel;
}

// Assemble the {kMelDim, 2T} mel input into `out`. `latent` is {L, kMelDim}
// row-major. `out` is sized and seeded once (reference prefix + the zero
// prefix of lane 1); per step only the two latent halves are rewritten, which
// avoids re-zeroing 2.9 MB on every step.
void Dit::Impl::fill_xin(const std::vector<float> & latent, std::vector<float> & out) const {
    const int64_t T = total, L = target_frames, P = prompt_frames;
    const size_t need = static_cast<size_t>(T + L) * kMelDim;
    if (out.size() != need) {
        out.assign(need, 0.0f);
        if (!ref_mel_host.empty())
            std::memcpy(out.data(), ref_mel_host.data(), ref_mel_host.size() * sizeof(float));
    }
    for (int64_t c = 0; c < L; ++c) {
        std::memcpy(&out[static_cast<size_t>(P + c) * kMelDim],
                    &latent[static_cast<size_t>(c) * kMelDim], kMelDim * sizeof(float));
        std::memcpy(&out[static_cast<size_t>(T + c) * kMelDim],
                    &latent[static_cast<size_t>(c) * kMelDim], kMelDim * sizeof(float));
    }
}

std::vector<float> Dit::velocity(const std::vector<float> & latent, float t, int lane) {
    Impl & s = *impl_;
    const int64_t L = s.target_frames;
    if (static_cast<int64_t>(latent.size()) != L * kMelDim)
        throw std::runtime_error("svs: velocity latent size mismatch");
    if (!s.g_full.graph) throw std::runtime_error("svs: dit not prepared");

    const auto feats = timestep_features(t, kHidden);
    std::vector<float> xin;
    s.fill_xin(latent, xin);
    ggml_backend_tensor_set(s.g_full.xin, xin.data(), 0, xin.size() * sizeof(float));
    if (ggml_backend_graph_compute(s.backend, s.g_full.graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("svs: dit velocity failed");

    std::vector<float> pred(static_cast<size_t>(L) * kMelDim * 2);
    ggml_backend_tensor_get(s.g_full.pred, pred.data(), 0, pred.size() * sizeof(float));
    const size_t off = static_cast<size_t>(lane) * L * kMelDim;
    return std::vector<float>(pred.begin() + off, pred.begin() + off + static_cast<size_t>(L) * kMelDim);
}

std::vector<float> Dit::sample(const std::vector<float> & noise, DitStats * stats) {
    Impl & s = *impl_;
    const int64_t L = s.target_frames;
    const int64_t T = s.total;
    if (static_cast<int64_t>(noise.size()) != L * kMelDim)
        throw std::runtime_error("svs: noise size mismatch");
    const bool use_cache = s.opt.cache;
    if (!s.g_full.graph) throw std::runtime_error("svs: dit not prepared");

    const float h = 1.0f / static_cast<float>(s.opt.steps);
    const bool guided = s.opt.guidance > 0.0f;
    const size_t lane = static_cast<size_t>(L) * kMelDim;
    const size_t span = static_cast<size_t>(T + s.target_frames) * static_cast<size_t>(kHidden);
    const int64_t last = s.opt.steps - 1;

    std::vector<float> xt = noise;
    // Reused across steps: fill_xin only rewrites the latent halves.
    std::vector<float> xin;
    std::vector<float> pred(lane * 2);
    std::vector<float> rm_host(use_cache ? span : 0);
    // Velocity of the previous step's positive lane, for the hit/miss metric.
    std::vector<float> prev_vel(use_cache ? lane : 0);
    std::vector<float> prev_neg(use_cache ? lane : 0);
    bool have_prev_vel = false;
    // Drift summed over consecutive cached steps (gsv.cpp max_accum gate).
    double accum = 0.0;
    // Decided at the end of the previous step: exactly ONE graph runs per step.
    bool want_cached = false;
    // ---- per-phase timing (SVS_STEP_PROF) ----
    // Split a step into host prep (mel assembly + uploads), GPU compute,
    // downloads, and the TaylorSeer bookkeeping, to find where the ~0.3 s of a
    // cached step goes when its graph only covers fn=2 of 22 layers.
    double pf[4] = {0.0, 0.0, 0.0, 0.0};
    const auto clk = [] { return std::chrono::steady_clock::now(); };
    const auto el = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    // ---- Uncond reuse (from gsv.cpp) ----
    // On odd steps the negative CFG branch is skipped: reuse the last computed
    // one (ur=1) or extrapolate linearly, neg[k] = 2*neg[k-1] - neg[k-2] (ur=2).
    // Only valid without the block cache: a cached step already runs a
    // different graph variant, and combining both needs a 4th graph.
    const int ur = use_cache ? 0 : s.opt.uncond_reuse;
    const bool cfg_on = s.opt.guidance > 1e-5f;
    const bool reuse_on = ur > 0 && cfg_on && s.g_pos.graph;
    std::vector<float> h_neg(reuse_on ? lane : 0);
    std::vector<float> h_neg_prev(reuse_on ? lane : 0);
    int64_t neg_count = 0;

    if (stats) {
        stats->full_steps = stats->cached_steps = 0;
        stats->diff_cond.clear();
        stats->diff_uncond.clear();
    }

    for (int64_t step = 0; step < s.opt.steps; ++step) {
        const float t = (static_cast<float>(step) + 0.5f) * h;

        // gsv.cpp's skip-first-step trick: advance the time grid, but do not evaluate
        // the model and do not move xt. The next evaluated step must be a full one, so
        // the cache state is reset here.
        if (step < s.opt.skip_steps) {
            want_cached = false;
            if (stats) ++stats->skipped_steps;
            continue;
        }

        const auto feats = timestep_features(t, kHidden);
        // Fills the AdaRMSNorm scale leaves for this step; shared by every graph
        // variant below. Has to run before the denoise graph is submitted.
        s.update_scales(step);

        const int64_t next = step + 1;
        const bool allow = want_cached && s.anchor_valid && next != last && s.g_cached.graph &&
                           (s.opt.max_continuous_cached < 0 ||
                            s.continuous < s.opt.max_continuous_cached);

        // ---- decide whether this step needs the negative branch at all ----
        bool do_neg = true;
        if (reuse_on) {
            const bool odd = (step & 1) != 0;
            if (odd && neg_count >= 1) {
                if (ur >= 2 && neg_count >= 2) {
                    // linear extrapolation over the last two computed values
                    for (size_t i = 0; i < lane; ++i)
                        h_neg[i] = 2.0f * h_neg[i] - h_neg_prev[i];
                }
                do_neg = false;
            }
        }

        if (!do_neg) {
            // ---- positive-only step: lane 0 through all layers, neg reused ----
            s.fill_xin(xt, xin);
            ggml_backend_tensor_set(s.g_pos.xin, xin.data(), 0, static_cast<size_t>(T) * kMelDim * sizeof(float));
            if (ggml_backend_graph_compute(s.backend, s.g_pos.graph) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("svs: dit pos step failed");
            ggml_backend_tensor_get(s.g_pos.pred, pred.data(), 0, lane * sizeof(float));
            std::memcpy(pred.data() + lane, h_neg.data(), lane * sizeof(float));
            if (stats) ++stats->uncond_reused;
            if (std::getenv("SVS_CHECK_POS")) {
                // Debug: the pos graph must reproduce lane 0 of the full graph.
                std::vector<float> full(lane * 2);
                s.fill_xin(xt, xin);
            ggml_backend_tensor_set(s.g_full.xin, xin.data(), 0, xin.size() * sizeof(float));
                    if (ggml_backend_graph_compute(s.backend, s.g_full.graph) == GGML_STATUS_SUCCESS)
                    ggml_backend_tensor_get(s.g_full.pred, full.data(), 0, full.size() * sizeof(float));

                const size_t nprobe = static_cast<size_t>(T) * kHidden;
                std::vector<float> e_full(nprobe), e_pos(nprobe);
                std::vector<float> l_full(nprobe), l_pos(nprobe);
                ggml_backend_tensor_get(s.g_full.dbg_embed, e_full.data(), 0, nprobe * sizeof(float));
                ggml_backend_tensor_get(s.g_pos.dbg_embed, e_pos.data(), 0, nprobe * sizeof(float));
                ggml_backend_tensor_get(s.g_full.dbg_l0, l_full.data(), 0, nprobe * sizeof(float));
                ggml_backend_tensor_get(s.g_pos.dbg_l0, l_pos.data(), 0, nprobe * sizeof(float));
                const auto cmp = [](const std::vector<float> & a, const std::vector<float> & b) {
                    double mx = 0, den = 0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        mx = std::max(mx, static_cast<double>(std::fabs(a[i] - b[i])));
                        den += std::fabs(a[i]);
                    }
                    return std::pair<double, double>{mx, den > 0 ? mx * double(a.size()) / den : 0.0};
                };
                auto ce = cmp(e_full, e_pos);
                auto cl = cmp(l_full, l_pos);
                std::vector<float> xf(static_cast<size_t>(T) * kMelDim), xp(xf.size());
                std::vector<float> cf(nprobe), cp(nprobe);
                ggml_backend_tensor_get(s.g_full.dbg_x, xf.data(), 0, xf.size() * sizeof(float));
                ggml_backend_tensor_get(s.g_pos.dbg_x,  xp.data(), 0, xp.size() * sizeof(float));
                ggml_backend_tensor_get(s.g_full.dbg_c, cf.data(), 0, cf.size() * sizeof(float));
                ggml_backend_tensor_get(s.g_pos.dbg_c,  cp.data(), 0, cp.size() * sizeof(float));
                auto cx = cmp(xf, xp);
                auto cc = cmp(cf, cp);
                size_t amax = 0;
                for (size_t i = 0; i < xf.size(); ++i)
                    if (std::fabs(xf[i] - xp[i]) > std::fabs(xf[amax] - xp[amax])) amax = i;
                std::fprintf(stderr,
                    "[check-pos] step=%lld x=%.3e c=%.3e embed=%.3e layer0=%.3e\n"
                    "    x[0..3] full=%.4f,%.4f pos=%.4f,%.4f | xt[0..3]=%.4f,%.4f lat=P.. full=%.4f pos=%.4f\n",
                    (long long) step, cx.first, cc.first, ce.first, cl.first,
                    xf[0], xf[1], xp[0], xp[1],
                    xt[0], xt[1],
                    xf[static_cast<size_t>(s.prompt_frames) * kMelDim], xp[static_cast<size_t>(s.prompt_frames) * kMelDim]);
                std::memcpy(pred.data() + lane, full.data() + lane, lane * sizeof(float));
            }
        } else if (use_cache && allow) {
            // ---- cached step: embed + Fn + TaylorSeer residual + head ----
            const float k = static_cast<float>(step - s.anchor_step);
            auto t_a = clk();
            // One fused buffer now: lane 0 is [0, T) and lane 1 is [T, T+L), so
            // the TaylorSeer combination is a single pass over the whole span.
            for (size_t i = 0; i < span; ++i)
                s.h_rm_comb[i] = s.h_rm[i] + k * s.h_rm_delta[i];
            auto t_b = clk();
            ggml_backend_tensor_set(s.rm_pred_buf, s.h_rm_comb.data(), 0, span * sizeof(float));
            s.fill_xin(xt, xin);
            ggml_backend_tensor_set(s.g_cached.xin, xin.data(), 0, xin.size() * sizeof(float));
            auto t_c = clk();
            if (ggml_backend_graph_compute(s.backend, s.g_cached.graph) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("svs: dit cached step failed");
            auto t_d = clk();
            ggml_backend_tensor_get(s.g_cached.pred, pred.data(), 0, pred.size() * sizeof(float));
            pf[0] += el(t_a, t_b);   // TaylorSeer combine
            pf[1] += el(t_b, t_c);   // mel assembly + uploads
            pf[2] += el(t_c, t_d);   // GPU compute
            pf[3] += el(t_d, clk());  // pred download
            ++s.continuous;
        } else {
            // ---- full step ----
            auto t_a = clk();
            s.fill_xin(xt, xin);
            ggml_backend_tensor_set(s.g_full.xin, xin.data(), 0, xin.size() * sizeof(float));
            auto t_b = clk();
            if (ggml_backend_graph_compute(s.backend, s.g_full.graph) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("svs: dit full step failed");
            auto t_c = clk();
            ggml_backend_tensor_get(s.g_full.pred, pred.data(), 0, pred.size() * sizeof(float));
            pf[1] += el(t_a, t_b);   // mel assembly + uploads
            pf[2] += el(t_b, t_c);   // GPU compute
            pf[3] += el(t_c, clk());  // pred download

            // Remember the negative branch for the next reuse step.
            if (reuse_on) {
                h_neg_prev = h_neg;
                std::memcpy(h_neg.data(), pred.data() + lane, lane * sizeof(float));
                ++neg_count;
            }

            if (use_cache) {
                // A full step is a refresh: the accumulated drift starts over.
                accum = 0.0;
                // Refresh the TaylorSeer anchors: rm = hm - hf, with the
                // first-order derivative taken over the full-step gap.
                auto t_r0 = clk();
                ggml_backend_tensor_get(s.g_full.rm_out, rm_host.data(), 0, span * sizeof(float));
                const int64_t gap = (s.prev_anchor_step >= 0) ? (step - s.prev_anchor_step) : 0;
                const float inv_gap = gap > 0 ? 1.0f / static_cast<float>(gap) : 0.0f;
                s.h_rm_prev = s.h_rm;
                for (size_t i = 0; i < span; ++i) {
                    s.h_rm[i] = rm_host[i];
                    s.h_rm_delta[i] = (rm_host[i] - s.h_rm_prev[i]) * inv_gap;
                }
                pf[0] += el(t_r0, clk());   // rm download + TaylorSeer update
                s.prev_anchor_step = s.anchor_step;
                s.anchor_step = step;
                s.anchor_valid = true;
                s.continuous = 0;
            }
        }

        // ---- decide whether the NEXT step may reuse this residual ----
        // Metric: relative L1 change of each lane's velocity between consecutive
        // steps, evaluated on every `cache_downsample`-th frame (ports the
        // dbcache_downsample idea: subsampling a relative L1 leaves the ratio on
        // the same scale while cutting the host work).
        if (use_cache) {
            const int64_t ds = std::max<int64_t>(1, s.opt.cache_downsample);
            const float * pos = pred.data();
            const float * neg = pred.data() + lane;
            float d_cond = 0.0f, d_uncond = 0.0f;
            if (have_prev_vel) {
                double num_c = 0, den_c = 0, num_u = 0, den_u = 0;
                for (int64_t f = 0; f < s.target_frames; f += ds) {
                    const size_t base = static_cast<size_t>(f) * kMelDim;
                    for (int64_t b = 0; b < kMelDim; ++b) {
                        const size_t i = base + b;
                        num_c += std::fabs(pos[i] - prev_vel[i]);
                        den_c += std::fabs(prev_vel[i]);
                        // The uncond metric needs its own history: comparing the
                        // negative lane against the positive lane's previous
                        // velocity measured branch divergence, not drift.
                        num_u += std::fabs(neg[i] - prev_neg[i]);
                        den_u += std::fabs(prev_neg[i]);
                    }
                }
                const double eps = 1e-12;
                d_cond   = static_cast<float>(num_c / std::max(den_c, eps));
                d_uncond = static_cast<float>(num_u / std::max(den_u, eps));
            }
            if (have_prev_vel) {
                // Second safety gate: force a full step once the drift summed
                // over consecutive cached steps reaches the limit.
                const bool accum_ok = s.opt.cache_max_accum <= 0.0f ||
                                      accum < static_cast<double>(s.opt.cache_max_accum);
                want_cached = (d_cond < s.opt.residual_threshold &&
                               d_uncond < s.opt.residual_threshold &&
                               accum_ok &&
                               next >= s.opt.warmup_steps && next != last);
            }
            for (size_t i = 0; i < lane; ++i) { prev_vel[i] = pos[i]; prev_neg[i] = neg[i]; }
            have_prev_vel = true;
            accum += std::max(d_cond, d_uncond);
            if (stats) {
                stats->diff_cond.push_back(d_cond);
                stats->diff_uncond.push_back(d_uncond);
            }
        }

        // ---- CFG + rescale + midpoint Euler ----
        const float * ppos = pred.data();
        const float * pneg = pred.data() + lane;
        if (guided) {
            // torch's .std() is the UNBIASED estimator around the MEAN:
            //   std = sqrt( sum((x - mean)^2) / (N - 1) )
            double mp = 0, mg = 0;
            for (size_t i = 0; i < lane; ++i) {
                mp += ppos[i];
                mg += ppos[i] + s.opt.guidance * (ppos[i] - pneg[i]);
            }
            mp /= static_cast<double>(lane);
            mg /= static_cast<double>(lane);
            double sp = 0, sg = 0;
            for (size_t i = 0; i < lane; ++i) {
                const float g = ppos[i] + s.opt.guidance * (ppos[i] - pneg[i]);
                const double dp = ppos[i] - mp, dg = g - mg;
                sp += dp * dp;
                sg += dg * dg;
            }
            const double n = static_cast<double>(lane) - 1.0;
            const float std_p = std::sqrt(sp / n);
            const float std_g = std::sqrt(sg / n);
            const float factor = s.opt.rescale * (std_g > 0 ? std_p / std_g : 1.0f) + (1.0f - s.opt.rescale);
            for (size_t i = 0; i < lane; ++i)
                xt[i] += (ppos[i] + s.opt.guidance * (ppos[i] - pneg[i])) * factor * h;
        } else {
            for (size_t i = 0; i < lane; ++i) xt[i] += ppos[i] * h;
        }

        if (stats) {
            if (use_cache && allow) ++stats->cached_steps;
            else                    ++stats->full_steps;
        }
        if (s.dump_xt) {
            const std::string file = *s.dump_xt + ".xt" + std::to_string(step);
            FILE * f = std::fopen(file.c_str(), "wb");
            if (f) { std::fwrite(xt.data(), 4, xt.size(), f); std::fclose(f); }
        }
    }
    if (std::getenv("SVS_STEP_PROF")) {
        const double tot = pf[0] + pf[1] + pf[2] + pf[3];
        std::fprintf(stderr,
            "[step-prof] taylor+rm=%.1f prep=%.1f compute=%.1f download=%.1f ms"
            " (sum %.1f over %lld steps)\n",
            pf[0], pf[1], pf[2], pf[3], tot, (long long) s.opt.steps);
    }
    return xt;
}

} // namespace svs

















