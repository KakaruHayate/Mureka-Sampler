// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// SoulX-Singer SVS runtime -- model loader for the SVSW container.
#include <cstdint>
#include <memory>
#include <utility>
#include "model.h"
#include "port.h"

#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace svs {

namespace {

inline uint32_t rd_u32(const uint8_t * p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t rd_u64(const uint8_t * p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline int64_t  rd_i64(const uint8_t * p) { int64_t  v; std::memcpy(&v, p, 8); return v; }

} // namespace

ggml_tensor * TensorStore::get(const std::string & name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("svs: missing tensor '" + name + "'");
    return it->second;
}

Model::~Model() {
    if (dw_buf) ggml_backend_buffer_free(dw_buf);
    if (dw_ctx) ggml_free(dw_ctx);
    if (buf) ggml_backend_buffer_free(buf);
    if (ctx) ggml_free(ctx);
}

std::shared_ptr<Model> load_model_svsw(const std::string & path, ggml_backend_t backend) {
    std::printf("[svs] load_model: opening %s (SVSW)\n", path.c_str());
    std::fflush(stdout);
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("svs: cannot open " + path);
    // 64-bit seek: the container is ~2.8 GB, which overflows MSVC's 32-bit long.
    if (fseek64(f, 0, SEEK_END) != 0) { std::fclose(f); throw std::runtime_error("svs: seek failed"); }
    const size_t size = static_cast<size_t>(ftell64(f));
    if (fseek64(f, 0, SEEK_SET) != 0) { std::fclose(f); throw std::runtime_error("svs: seek failed"); }
    std::printf("[svs] load_model: size=%zu bytes\n", size);
    std::fflush(stdout);

    std::vector<uint8_t> blob(size);
    if (std::fread(blob.data(), 1, size, f) != size) {
        std::fclose(f);
        throw std::runtime_error("svs: short read on " + path);
    }
    std::fclose(f);
    std::printf("[svs] load_model: read ok\n");
    std::fflush(stdout);

    const uint8_t * p = blob.data();
    if (std::memcmp(p, "SVSW", 4) != 0) throw std::runtime_error("svs: bad magic");
    p += 4;
    const uint32_t version = rd_u32(p); p += 4;
    const uint32_t count   = rd_u32(p); p += 4;
    if (version != 1) throw std::runtime_error("svs: unsupported container version");

    const uint32_t cfg_len = rd_u32(p); p += 4;
    p += cfg_len + ((8 - cfg_len % 8) % 8);

    struct Entry {
        std::string name;
        uint32_t ndim, dtype;
        std::vector<int64_t> dims;
        uint64_t offset, nbytes;
    };
    std::vector<Entry> entries;
    entries.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        Entry e;
        const uint32_t nl = rd_u32(p); p += 4;
        e.name.assign(reinterpret_cast<const char *>(p), nl);
        p += nl + ((8 - nl % 8) % 8);
        e.ndim  = rd_u32(p); p += 4;
        e.dtype = rd_u32(p); p += 4;
        e.dims.resize(e.ndim);
        for (uint32_t d = 0; d < e.ndim; ++d) { e.dims[d] = rd_i64(p); p += 8; }
        e.offset = rd_u64(p); p += 8;
        e.nbytes = rd_u64(p); p += 8;
        entries.push_back(std::move(e));
    }
    const size_t data_base = static_cast<size_t>(p - blob.data());
    std::printf("[svs] load_model: parsed %zu entries, data_base=%zu\n", entries.size(), data_base);
    std::fflush(stdout);

    auto model = std::make_shared<Model>();
    ggml_init_params ip{};
    // 587 tensors: sizeof(ggml_tensor) + per-tensor object overhead + name
    ip.mem_size   = static_cast<size_t>(count) * (sizeof(ggml_tensor) + 512) + (1ull << 20);
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    model->ctx = ggml_init(ip);
    if (!model->ctx) throw std::runtime_error("svs: ggml_init failed");

    for (const auto & e : entries) {
        const ggml_type type = e.dtype == 1 ? GGML_TYPE_F16
                             : e.dtype == 2 ? GGML_TYPE_Q8_0
                                            : GGML_TYPE_F32;
        ggml_tensor * t = e.ndim == 1 ? ggml_new_tensor_1d(model->ctx, type, e.dims[0])
                        : e.ndim == 2 ? ggml_new_tensor_2d(model->ctx, type, e.dims[0], e.dims[1])
                        : e.ndim == 3 ? ggml_new_tensor_3d(model->ctx, type, e.dims[0], e.dims[1], e.dims[2])
                                      : ggml_new_tensor_4d(model->ctx, type, e.dims[0], e.dims[1], e.dims[2], e.dims[3]);
        if (!t) throw std::runtime_error("svs: tensor alloc failed for " + e.name);
        // The exporter writes ggml's exact row layout, so the byte counts must
        // agree; catching this here beats a bounds assert during upload.
        if (e.nbytes != ggml_nbytes(t))
            throw std::runtime_error("svs: size mismatch for " + e.name + " (" +
                                     std::to_string(e.nbytes) + " vs " +
                                     std::to_string(ggml_nbytes(t)) + ")");
        ggml_set_name(t, e.name.c_str());
        model->w.add(e.name, t);
    }

    model->buf = ggml_backend_alloc_ctx_tensors(model->ctx, backend);
    if (!model->buf) throw std::runtime_error("svs: weight buffer alloc failed");
    std::printf("[svs] load_model: backend buffer ok\n");
    std::fflush(stdout);

    for (const auto & e : entries) {
        ggml_tensor * t = model->w.get(e.name);
        if (data_base + e.offset + e.nbytes > size)
            throw std::runtime_error("svs: payload out of range for " + e.name);
        ggml_backend_tensor_set(t, blob.data() + data_base + e.offset, 0, e.nbytes);
    }
    std::printf("[svs] load_model: uploaded %zu tensors\n", entries.size());
    std::fflush(stdout);

    model->mel_basis = model->w.get("mel.mel_basis");
    model->hann      = model->w.get("mel.hann_window");
    model->note_text  = model->w.get("score.note_text_encoder.weight");
    model->note_pitch = model->w.get("score.note_pitch_encoder.weight");
    model->note_type  = model->w.get("score.note_type_encoder.weight");
    model->f0_emb     = model->w.get("score.f0_encoder.weight");
    return model;
}

namespace {

// Read `n` elements of `t` as float, whatever storage type it uses. Needed
// because the modulation bank is assembled from weights that may be F16.
void read_as_f32(ggml_tensor * t, float * dst, int64_t n) {
    if (static_cast<int64_t>(ggml_nelements(t)) != n)
        throw std::runtime_error("svs: read_as_f32 element count mismatch for " +
                                 std::string(t->name));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst, 0, static_cast<size_t>(n) * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(static_cast<size_t>(n));
        ggml_backend_tensor_get(t, tmp.data(), 0, static_cast<size_t>(n) * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tmp.data(), dst, n);
    } else {
        throw std::runtime_error("svs: read_as_f32 unsupported type for " + std::string(t->name));
    }
}

} // namespace

// Transpose every depthwise kernel from ggml's {K, 1, C} to {C, K}. See the note
// on Model::dw: the forward path needs one contiguous tap vector per channel, and
// the ggml layout interleaves taps per channel instead.
void build_dw_bank(Model & model, ggml_backend_t backend) {
    static const std::string kSuffix = ".dwconv.weight";
    std::vector<std::string> names;
    for (const auto & kv : model.w.all()) {
        if (kv.first.size() > kSuffix.size() &&
            kv.first.compare(kv.first.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0) {
            names.push_back(kv.first);
        }
    }
    if (names.empty()) return;   // no depthwise convs in this checkpoint

    ggml_init_params ip{};
    ip.mem_size   = names.size() * (sizeof(ggml_tensor) + 512) + (1ull << 20);
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) throw std::runtime_error("svs: dw bank ggml_init failed");

    for (const auto & nm : names) {
        ggml_tensor * src = model.w.get(nm);          // {K, 1, C}
        const int64_t K = src->ne[0];
        const int64_t C = src->ne[2];
        ggml_tensor * dst = ggml_new_tensor_2d(ctx, src->type, C, K);   // {C, K}
        ggml_set_name(dst, nm.c_str());
        model.dw.add(nm, dst);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); throw std::runtime_error("svs: dw bank alloc failed"); }

    for (const auto & nm : names) {
        ggml_tensor * src = model.w.get(nm);
        ggml_tensor * dst = model.dw.get(nm);
        const int64_t K = src->ne[0];
        const int64_t C = src->ne[2];
        std::vector<float> s(static_cast<size_t>(K * C));
        read_as_f32(src, s.data(), K * C);
        std::vector<float> d(s.size());
        for (int64_t c = 0; c < C; ++c)
            for (int64_t k = 0; k < K; ++k)
                d[static_cast<size_t>(c + k * C)] = s[static_cast<size_t>(k + c * K)];
        if (dst->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(d.size());
            ggml_fp32_to_fp16_row(d.data(), h.data(), static_cast<int64_t>(h.size()));
            ggml_backend_tensor_set(dst, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
        } else {
            ggml_backend_tensor_set(dst, d.data(), 0, d.size() * sizeof(float));
        }
    }

    model.dw_ctx = ctx;
    model.dw_buf = buf;
    std::printf("[svs] dw bank: transposed %zu depthwise kernels to {C, K}\n", names.size());
    std::fflush(stdout);
}

void build_modulation_bank(Model & model, ggml_backend_t backend) {
    // 22 layers x 2 projections = 44 blocks of {1024, 1024} weights.
    const int64_t blocks = 2 * kLayers;
    const int64_t rows   = blocks * kHidden;

    ggml_init_params ip{};
    ip.mem_size   = 2 * (sizeof(ggml_tensor) + 256);
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) throw std::runtime_error("svs: modulation bank ggml_init failed");

    // Match the storage type of the layers it is assembled from, so an F16
    // checkpoint also gets an F16 bank (184 MB -> 92 MB).
    ggml_tensor * src0 = model.w.get("dit.layers.0.input_layernorm.to_weight.weight");
    const ggml_type bank_type = (src0 && src0->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * w = ggml_new_tensor_2d(ctx, bank_type, kHidden, rows);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, bank_type, rows);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); throw std::runtime_error("svs: modulation bank alloc failed"); }

    std::vector<float> wbuf(static_cast<size_t>(rows) * kHidden);
    std::vector<float> bbuf(static_cast<size_t>(rows));
    for (int64_t li = 0; li < kLayers; ++li) {
        for (int k = 0; k < 2; ++k) {
            const std::string name = "dit.layers." + std::to_string(li) + "." +
                (k == 0 ? "input_layernorm" : "post_attention_layernorm") + ".to_weight.";
            ggml_tensor * sw = model.w.get(name + "weight");   // {1024, 1024}
            ggml_tensor * sb = model.w.get(name + "bias");     // {1024}
            const int64_t off = (2 * li + k) * kHidden;
            read_as_f32(sw, wbuf.data() + off * kHidden, kHidden * kHidden);
            read_as_f32(sb, bbuf.data() + off, kHidden);
        }
    }
    if (bank_type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(static_cast<size_t>(rows) * kHidden);
        ggml_fp32_to_fp16_row(wbuf.data(), h.data(), static_cast<int64_t>(h.size()));
        ggml_backend_tensor_set(w, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
        std::vector<ggml_fp16_t> hb(static_cast<size_t>(rows));
        ggml_fp32_to_fp16_row(bbuf.data(), hb.data(), rows);
        ggml_backend_tensor_set(b, hb.data(), 0, hb.size() * sizeof(ggml_fp16_t));
    } else {
        ggml_backend_tensor_set(w, wbuf.data(), 0, wbuf.size() * sizeof(float));
        ggml_backend_tensor_set(b, bbuf.data(), 0, bbuf.size() * sizeof(float));
    }

    model.mod_bank_w = w;
    model.mod_bank_b = b;
    // Deliberately leaked: the tensors must outlive this function and the
    // Model destructor does not own ctx/buf for the bank. Store them so the
    // caller can free them; see svs::free_modulation_bank.
    model.bank_ctx = ctx;
    model.bank_buf = buf;
}

void free_modulation_bank(Model & model) {
    if (model.bank_buf) ggml_backend_buffer_free(model.bank_buf);
    if (model.bank_ctx) ggml_free(model.bank_ctx);
    model.bank_buf = nullptr;
    model.bank_ctx = nullptr;
    model.mod_bank_w = nullptr;
    model.mod_bank_b = nullptr;
}


std::shared_ptr<Model> load_model_gguf(const std::string & path, ggml_backend_t backend) {
    std::printf("[svs] load_model: opening %s (GGUF)\n", path.c_str());
    std::fflush(stdout);

    ggml_context * ctx = nullptr;
    gguf_init_params gp{};
    gp.no_alloc = true;   // only metadata + tensor shapes; we upload the payload
    gp.ctx      = &ctx;
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) throw std::runtime_error("svs: gguf_init_from_file failed for " + path);
    if (!ctx) { gguf_free(g); throw std::runtime_error("svs: gguf produced no context"); }

    const int64_t nt        = gguf_get_n_tensors(g);
    const size_t  data_base = gguf_get_data_offset(g);

    // Snapshot what we need: gguf_free invalidates the gguf-owned strings.
    std::vector<std::string> names(static_cast<size_t>(nt));
    std::vector<size_t> offs(static_cast<size_t>(nt)), nbytes(static_cast<size_t>(nt));

    auto model = std::make_shared<Model>();
    model->ctx = ctx;
    for (int64_t i = 0; i < nt; ++i) {
        names[static_cast<size_t>(i)] = gguf_get_tensor_name(g, i);
        offs[static_cast<size_t>(i)]  = static_cast<size_t>(gguf_get_tensor_offset(g, i));
        ggml_tensor * t = ggml_get_tensor(ctx, names[static_cast<size_t>(i)].c_str());
        if (!t) {
            gguf_free(g);
            throw std::runtime_error("svs: gguf tensor missing: " + names[static_cast<size_t>(i)]);
        }
        nbytes[static_cast<size_t>(i)] = ggml_nbytes(t);
        model->w.add(names[static_cast<size_t>(i)], t);
    }
    gguf_free(g);
    std::printf("[svs] load_model: gguf with %lld tensors, data at %zu\n",
                (long long) nt, data_base);
    std::fflush(stdout);

    model->buf = ggml_backend_alloc_ctx_tensors(model->ctx, backend);
    if (!model->buf) throw std::runtime_error("svs: weight buffer alloc failed");

    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("svs: cannot open " + path);
    std::vector<uint8_t> tmp;
    for (int64_t i = 0; i < nt; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (fseek64(f, static_cast<int64_t>(data_base + offs[idx]), SEEK_SET) != 0) {
            std::fclose(f);
            throw std::runtime_error("svs: seek failed for " + names[idx]);
        }
        tmp.resize(nbytes[idx]);
        if (std::fread(tmp.data(), 1, nbytes[idx], f) != nbytes[idx]) {
            std::fclose(f);
            throw std::runtime_error("svs: short read for " + names[idx]);
        }
        ggml_backend_tensor_set(model->w.get(names[idx]), tmp.data(), 0, nbytes[idx]);
    }
    std::fclose(f);
    std::printf("[svs] load_model: uploaded %lld tensors\n", (long long) nt);
    std::fflush(stdout);

    model->mel_basis = model->w.get("mel.mel_basis");
    model->hann      = model->w.get("mel.hann_window");
    model->note_text  = model->w.get("score.note_text_encoder.weight");
    model->note_pitch = model->w.get("score.note_pitch_encoder.weight");
    model->note_type  = model->w.get("score.note_type_encoder.weight");
    model->f0_emb     = model->w.get("score.f0_encoder.weight");
    return model;
}

// Dispatch on the file magic: GGUF is the shipping format, SVSW is still read
// so already-exported .bin files keep working.
std::shared_ptr<Model> load_model(const std::string & path, ggml_backend_t backend) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("svs: cannot open " + path);
    char magic[4] = {0, 0, 0, 0};
    const size_t got = std::fread(magic, 1, 4, f);
    std::fclose(f);
    if (got == 4 && std::memcmp(magic, "GGUF", 4) == 0) return load_model_gguf(path, backend);
    return load_model_svsw(path, backend);
}

} // namespace svs
