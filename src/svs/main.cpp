// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// SoulX-Singer SVS runtime -- CLI.
//
//   svs_cli --model svs-f32.bin --phoneset phone_set.json \
//           --prompt-meta ref.json --target-meta tgt.json --prompt-wav ref24k.wav \
//           --backend vulkan --out out.wav [--stage mel|preflow|denoise|full] [--ref-dir dir]
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include "conditioning.h"
#include "dit.h"
#include "model.h"
#include "port.h"
#include "vocos.h"

#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::vector<float> load_wav_mono(const std::string & path, int expect_sr) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("svs: cannot open wav " + path);
    // minimal RIFF/WAVE float parser
    char riff[12];
    if (std::fread(riff, 1, 12, f) != 12 || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) {
        std::fclose(f);
        throw std::runtime_error("svs: not a wav file: " + path);
    }
    int channels = 1, sr = 0, bits = 32, fmt = 3;
    while (true) {
        char id[4];
        uint32_t sz;
        if (std::fread(id, 1, 4, f) != 4) break;
        if (std::fread(&sz, 4, 1, f) != 1) break;
        if (std::memcmp(id, "fmt ", 4) == 0) {
            std::vector<uint8_t> b(sz);
            if (std::fread(b.data(), 1, sz, f) != sz) break;
            uint16_t tag = 3;
            std::memcpy(&tag, b.data(), 2);
            std::memcpy(&channels, b.data() + 2, 2);
            std::memcpy(&sr, b.data() + 4, 4);
            if (sz >= 16) std::memcpy(&bits, b.data() + 14, 2);
            fmt = tag;
            if (tag == 0xFFFE && sz >= 40) std::memcpy(&fmt, b.data() + 24, 2);  // WAVE_FORMAT_EXTENSIBLE
        } else if (std::memcmp(id, "data", 4) == 0) {
            if (sr != expect_sr) { std::fclose(f); throw std::runtime_error("svs: wav must be " + std::to_string(expect_sr) + " Hz"); }
            const size_t n = sz / (bits / 8);
            std::vector<uint8_t> b(sz);
            if (std::fread(b.data(), 1, sz, f) != sz) { std::fclose(f); throw std::runtime_error("svs: short wav"); }
            std::fclose(f);
            std::vector<float> out;
            out.reserve(n / channels);
            for (size_t i = 0; i + channels <= n; ++i) {
                float v = 0;
                if (fmt == 3 && bits == 32) { float t; std::memcpy(&t, b.data() + i * 4, 4); v = t; }
                else if (fmt == 1 && bits == 16) { int16_t t; std::memcpy(&t, b.data() + i * 2, 2); v = t / 32768.0f; }
                else throw std::runtime_error("svs: unsupported wav format (fmt=" + std::to_string(fmt) + ", bits=" + std::to_string(bits) + ")");
                out.push_back(v);
            }
            return out;
        } else {
            std::fseek(f, sz + (sz & 1), SEEK_CUR);
        }
    }
    std::fclose(f);
    throw std::runtime_error("svs: no data chunk in " + path);
}

void write_wav(const std::string & path, const std::vector<float> & x, int sr) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("svs: cannot write " + path);
    const uint32_t data = static_cast<uint32_t>(x.size() * 4);
    const uint32_t riff = 36 + data;
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff, 4, 1, f);
    std::fwrite("WAVEfmt ", 1, 8, f);
    const uint32_t fmtlen = 16; std::fwrite(&fmtlen, 4, 1, f);
    const uint16_t pcm = 3, ch = 1, block = 4, bits = 32;
    std::fwrite(&pcm, 2, 1, f); std::fwrite(&ch, 2, 1, f);
    std::fwrite(&sr, 4, 1, f);
    const uint32_t byte_rate = static_cast<uint32_t>(sr) * 4;
    std::fwrite(&byte_rate, 4, 1, f);
    std::fwrite(&block, 2, 1, f); std::fwrite(&bits, 2, 1, f);
    std::fwrite("data", 1, 4, f); std::fwrite(&data, 4, 1, f);
    std::fwrite(x.data(), 4, x.size(), f);
    std::fclose(f);
}

// Compare against a reference .npy (float32). Handles both C and Fortran
// order, which numpy writes for transposed arrays.
bool compare_npy(const std::string & path, const std::vector<float> & got, const char * label, double * cos_out,
                 const std::vector<int64_t> & shape = {}) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) { std::printf("[cmp] %-18s reference missing (%s)\n", label, path.c_str()); return false; }
    std::fseek(f, 0, SEEK_END);
    const size_t size = static_cast<size_t>(std::ftell(f));
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> b(size);
    if (std::fread(b.data(), 1, size, f) != size) { std::fclose(f); return false; }
    std::fclose(f);

    size_t off;
    size_t hlen;
    if (b[6] == 1) { uint16_t v; std::memcpy(&v, b.data() + 8, 2); hlen = v; off = 10 + hlen; }
    else { uint32_t v; std::memcpy(&v, b.data() + 8, 4); hlen = v; off = 12 + hlen; }
    const std::string hdr(reinterpret_cast<const char *>(b.data() + (off - hlen)), hlen);
    const bool fortran = hdr.find("'fortran_order': True") != std::string::npos;

    const size_t n = (size - off) / 4;
    if (n != got.size()) {
        std::printf("[cmp] %-18s SIZE mismatch ref=%zu got=%zu\n", label, n, got.size());
        return false;
    }
    const float * raw = reinterpret_cast<const float *>(b.data() + off);

    // Reorder to row-major when the file is Fortran order and a shape is given.
    std::vector<float> ref(raw, raw + n);
    if (fortran && shape.size() == 2) {
        const size_t rows = static_cast<size_t>(shape[0]), cols = static_cast<size_t>(shape[1]);
        std::vector<float> tmp(n);
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < cols; ++c)
                tmp[r * cols + c] = raw[c * rows + r];
        ref.swap(tmp);
    }

    double aa = 0, bb = 0, ab = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        aa += double(ref[i]) * ref[i];
        bb += double(got[i]) * got[i];
        ab += double(ref[i]) * got[i];
        mx = std::max(mx, std::abs(double(ref[i]) - got[i]));
    }
    const double cos = ab / std::sqrt(aa * bb);
    if (cos_out) *cos_out = cos;
    std::printf("[cmp] %-18s cosine=%.8f max_abs=%.6e%s\n", label, cos, mx, fortran ? " (fortran->rowmajor)" : "");
    return true;
}

std::string arg(int argc, char ** argv, const char * key, const char * def = nullptr) {
    for (int i = 1; i + 1 < argc; ++i) if (std::strcmp(argv[i], key) == 0) return argv[i + 1];
    if (def) return def;
    throw std::runtime_error(std::string("missing arg ") + key);
}

bool has_flag(int argc, char ** argv, const char * key) {
    for (int i = 1; i < argc; ++i) if (std::strcmp(argv[i], key) == 0) return true;
    return false;
}

void usage() {
    std::printf(
        "svs_cli -- one-shot SoulX-Singer DiT + vocoder inference\n"
        "\n"
        "required:\n"
        "  --model <path>          GGUF model\n"
        "  --phoneset <path>       phone_set.json\n"
        "  --prompt-meta <path>    prompt metadata json\n"
        "  --target-meta <path>    target metadata json\n"
        "  --prompt-wav <path>     prompt audio, 24 kHz mono WAV\n"
        "\n"
        "runtime:\n"
        "  --backend <name>        ggml backend device (default Vulkan0)\n"
        "  --stage mel|preflow|velocity|full   (default full)\n"
        "  --steps <n>             sampler steps (default 32)\n"
        "  --cfg <x>               CFG strength, <=0 disables (default 3)\n"
        "  --control score|melody  (default score)\n"
        "  --shift <semis>         pitch shift (default 0)\n"
        "  --skip-steps <n>        skip the first n model calls (measured harmful)\n"
        "  --noise <path>          raw or .npy f32 noise [frames,128], for exact repro\n"
        "  --mel-in <path>         skip sampling and vocode this mel\n"
        "  --out <path>            output WAV (default out.wav)\n"
        "  --out-mel <path>        also write the generated mel as raw f32\n"
        "\n"
        "acceleration:\n"
        "  --cache                 enable DBCache FnB0 + TaylorSeer(1)\n"
        "  --cache-fn <n>          cached blocks (default 2)\n"
        "  --cache-warmup <n>      full steps before caching (default 4)\n"
        "  --cache-threshold <x>   residual threshold (default 0.15)\n"
        "  --cache-max-cont <n>    max consecutive cached steps (default 12)\n"
        "  --cache-downsample <n>  keep 1; 4 makes decisions unstable\n"
        "  --cache-max-accum <x>   drift cap, 0 disables (default 0.10)\n"
        "  --uncond-reuse <0|1|2>  reuse/extrapolate the negative branch (default 0)\n"
        "\n"
        "debug / parity:\n"
        "  --ref-dir <dir>         compare stages against reference dumps\n"
        "  --explicit-attn         explicit attention instead of flash attention\n"
        "  --fused-attn            fused 2T flash attention (slower, A/B only)\n"
        "  --no-f16-attn           keep attention k/v in F32\n"
        "  --no-coopmat2           disable coopmat2 entirely (bit-reproducible, slow)\n"
        "\n"
        "There is also a resident service (svs_serve) and a C ABI (svs_capi);\n"
        "see docs/API.md.\n");
}

} // namespace

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    // Handle introspection before touching any required argument, so CI and users can
    // query the tool without a 1.4 GB model present.
    if (has_flag(argc, argv, "--help") || has_flag(argc, argv, "-h")) { usage(); return 0; }
    if (has_flag(argc, argv, "--version")) {
        std::printf("svs_cli 0.1 (svs/v1, ABI 1)\n");
        return 0;
    }
    try {
        const std::string model_path = arg(argc, argv, "--model");
        const std::string phoneset   = arg(argc, argv, "--phoneset");
        const std::string pmeta      = arg(argc, argv, "--prompt-meta");
        const std::string tmeta      = arg(argc, argv, "--target-meta");
        const std::string pwav       = arg(argc, argv, "--prompt-wav");
        const std::string backend_nm = arg(argc, argv, "--backend", "vulkan");
        const std::string stage      = arg(argc, argv, "--stage", "full");
        const std::string ref_dir    = arg(argc, argv, "--ref-dir", "");
        const std::string out_wav    = arg(argc, argv, "--out", "out.wav");
        const std::string control    = arg(argc, argv, "--control", "score");
        const int64_t steps          = std::stoll(arg(argc, argv, "--steps", "32"));
        const float   cfg            = std::stof(arg(argc, argv, "--cfg", "3"));
        const int     shift          = std::stoi(arg(argc, argv, "--shift", "0"));
        const std::string noise_path = arg(argc, argv, "--noise", "");

        // ggml-vulkan is patched (see third_party/ggml: get_fa_tuning_params)
        // so that the coopmat2 FLASH-ATTENTION kernel is not used on Turing,
        // where it is non-deterministic. coopmat2 matmuls stay enabled because
        // that is where the ~2.6x speedup comes from. This flag is an escape
        // hatch that disables coopmat2 entirely (slow but maximally
        // conservative). ggml reads it at backend init.
        if (has_flag(argc, argv, "--no-coopmat2")) {
            svs::set_env("GGML_VK_DISABLE_COOPMAT2", "1");
            std::printf("[svs] coopmat2 disabled entirely (slow fallback)\n");
        }

        const auto t_proc = std::chrono::steady_clock::now();
        ggml_backend_t backend = ggml_backend_init_by_name(backend_nm.c_str(), nullptr);
        if (!backend) {
            std::fprintf(stderr, "[svs] available devices:\n");
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                std::fprintf(stderr, "  %s\n", ggml_backend_dev_name(d));
            }
            throw std::runtime_error("svs: cannot init backend " + backend_nm);
        }

        std::printf("[svs] backend init: %.1f ms\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_proc).count());
        std::fflush(stdout);
        const auto t0 = std::chrono::steady_clock::now();
        auto model = svs::load_model(model_path, backend);
        svs::build_modulation_bank(*model, backend);
        svs::build_dw_bank(*model, backend);
        std::printf("[svs] model loaded in %.1f ms\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

        const auto phones = svs::parse_phoneset(phoneset);
        std::printf("[svs] phoneset: %zu symbols\n", phones.size());
        const auto psegs  = svs::parse_metadata_file(pmeta);
        std::printf("[svs] prompt segments: %zu\n", psegs.size());
        const auto tsegs  = svs::parse_metadata_file(tmeta);
        std::printf("[svs] target segments: %zu\n", tsegs.size());
        const auto t_score = std::chrono::steady_clock::now();
        const svs::Score ps = svs::build_score(psegs.front(), phones);
        std::printf("[svs] prompt score ok\n");
        const svs::Score ts = svs::build_score(tsegs.front(), phones);
        std::printf("[svs] score: %.1f ms\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_score).count());
        if (!ref_dir.empty()) {
            FILE * f1 = std::fopen((ref_dir + "/cpp_prompt_mel2note.bin").c_str(), "wb");
            if (f1) { std::fwrite(ps.mel2note.data(), 4, ps.mel2note.size(), f1); std::fclose(f1); }
            FILE * f2 = std::fopen((ref_dir + "/cpp_target_mel2note.bin").c_str(), "wb");
            if (f2) { std::fwrite(ts.mel2note.data(), 4, ts.mel2note.size(), f2); std::fclose(f2); }
            FILE * f3 = std::fopen((ref_dir + "/cpp_prompt_phoneme.bin").c_str(), "wb");
            if (f3) { std::fwrite(ps.phonemes.data(), 4, ps.phonemes.size(), f3); std::fclose(f3); }
            FILE * f4 = std::fopen((ref_dir + "/cpp_target_phoneme.bin").c_str(), "wb");
            if (f4) { std::fwrite(ts.phonemes.data(), 4, ts.phonemes.size(), f4); std::fclose(f4); }
        }
        std::printf("[svs] prompt notes=%zu frames=%lld | target notes=%zu frames=%lld\n",
                    ps.phonemes.size(), (long long) ps.frames, ts.phonemes.size(), (long long) ts.frames);

        // ---- reference mel ----
        const auto wav = load_wav_mono(pwav, svs::kSampleRate);
        const auto t_mel = std::chrono::steady_clock::now();
        svs::MelFrontend mel{model.get()};
        auto ref_mel = mel.compute(std::vector<float>(wav.begin(), wav.begin() + std::min<int64_t>(
            static_cast<int64_t>(wav.size()), ps.frames * svs::kHop)));
        if (static_cast<int64_t>(ref_mel.size()) != ps.frames * svs::kNumMels)
            throw std::runtime_error("svs: mel frames " + std::to_string(ref_mel.size() / svs::kNumMels) +
                                     " != score frames " + std::to_string(ps.frames));
        std::printf("[svs] mel: %.1f ms\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mel).count());
        if (!ref_dir.empty()) compare_npy(ref_dir + "/reference_mel.npy", ref_mel, "reference_mel", nullptr,
                                         {ps.frames, svs::kNumMels});
        if (!ref_dir.empty()) {
            // dump for offline inspection
            FILE * df = std::fopen((ref_dir + "/cpp_reference_mel.bin").c_str(), "wb");
            if (df) { std::fwrite(ref_mel.data(), 4, ref_mel.size(), df); std::fclose(df); }
            std::printf("[svs] mel frames=%zu  first row:", ref_mel.size() / svs::kNumMels);
            for (int i = 0; i < 6; ++i) std::printf(" %.5f", ref_mel[i]);
            std::printf("\n");
        }
        if (stage == "mel") return 0;

        // ---- conditioning (once per request) ----
        svs::Conditioner cond;
        cond.backend = backend;
        cond.model   = model.get();
        if (!ref_dir.empty() && has_flag(argc, argv, "--dump-block0"))
            cond.dbg_path = ref_dir + "/cpp_block0.bin";
        const auto t_cond = std::chrono::steady_clock::now();
        const bool melody = control == "melody";
        // Upstream shifts note_pitch for BOTH segments in score mode
        // (soulxsinger.py:175-176); in melody mode only the target f0 is shifted.
        auto pc = cond.run(ps, melody ? 0 : shift, melody);
        auto tc = cond.run(ts, shift, melody);
        pc.insert(pc.end(), tc.begin(), tc.end());
        std::printf("[svs] conditioning: %.1f ms\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cond).count());
        if (!ref_dir.empty()) compare_npy(ref_dir + "/conditioning.npy", pc, "conditioning", nullptr,
                                         {ps.frames + ts.frames, svs::kCondDim});
        if (!ref_dir.empty()) {
            FILE * df = std::fopen((ref_dir + "/cpp_conditioning.bin").c_str(), "wb");
            if (df) { std::fwrite(pc.data(), 4, pc.size(), df); std::fclose(df); }
        }
        if (stage == "preflow") return 0;

        // ---- denoise ----
        svs::DitOptions opt;
        opt.steps = steps;
        opt.skip_steps = std::stoll(arg(argc, argv, "--skip-steps", "0"));
        opt.guidance = cfg;

        // DBCache FnB0 + TaylorSeer(order 1). Disabled unless --cache is given.
        opt.cache = has_flag(argc, argv, "--cache");
        opt.fn_blocks = std::stoll(arg(argc, argv, "--cache-fn", "2"));
        opt.warmup_steps = std::stoll(arg(argc, argv, "--cache-warmup", "4"));
        opt.residual_threshold = std::stof(arg(argc, argv, "--cache-threshold", "0.15"));
        opt.max_continuous_cached = std::stoll(arg(argc, argv, "--cache-max-cont", "12"));
        opt.dump_hf = has_flag(argc, argv, "--dump-hf");
        opt.explicit_attn = has_flag(argc, argv, "--explicit-attn");
        opt.fused_attn = has_flag(argc, argv, "--fused-attn");
        opt.f16_attn = !has_flag(argc, argv, "--no-f16-attn");
        opt.uncond_reuse = std::stoi(arg(argc, argv, "--uncond-reuse", "0"));
        opt.cache_downsample = std::stoi(arg(argc, argv, "--cache-downsample", "1"));
        opt.cache_max_accum = std::stof(arg(argc, argv, "--cache-max-accum", "0.10"));
        if (opt.fn_blocks < 1 || opt.fn_blocks > svs::kLayers)
            throw std::runtime_error("--cache-fn must be in [1, 22]");

        static std::string dump_prefix;
        if (!ref_dir.empty() && has_flag(argc, argv, "--dump-xt")) {
            dump_prefix = ref_dir + "/cpp";
            opt.dump_xt = &dump_prefix;
        }
        svs::Dit dit(backend, *model, opt);
        dit.prepare(pc, ps.frames, ts.frames, ref_mel);

        // --mel-in skips sampling entirely; build the noise vector lazily.
        std::vector<float> noise(static_cast<size_t>(ts.frames) * svs::kMelDim);
        if (!noise_path.empty()) {
            FILE * f = std::fopen(noise_path.c_str(), "rb");
            if (!f) throw std::runtime_error("svs: cannot open noise");
            std::fseek(f, 0, SEEK_END);
            const size_t size = static_cast<size_t>(std::ftell(f));
            std::fseek(f, 0, SEEK_SET);
            std::vector<uint8_t> b(size);
            if (std::fread(b.data(), 1, size, f) != size) { std::fclose(f); throw std::runtime_error("short noise"); }
            std::fclose(f);
            uint16_t hlen; std::memcpy(&hlen, b.data() + 8, 2);
            const size_t off = 10 + hlen;
            const std::string hdr(reinterpret_cast<const char *>(b.data() + 10), hlen);
            const bool fortran = hdr.find("'fortran_order': True") != std::string::npos;
            std::memcpy(noise.data(), b.data() + off, noise.size() * sizeof(float));
            if (fortran) {
                // stored column-major for shape (frames, 128)
                std::vector<float> rowmajor(noise.size());
                for (int64_t t = 0; t < ts.frames; ++t)
                    for (int64_t c = 0; c < svs::kMelDim; ++c)
                        rowmajor[static_cast<size_t>(t) * svs::kMelDim + static_cast<size_t>(c)] =
                            noise[static_cast<size_t>(c) * ts.frames + static_cast<size_t>(t)];
                noise.swap(rowmajor);
            }
        } else {
            std::printf("[svs] no --noise given; using deterministic LCG noise\n");
            uint64_t s = 2026;
            for (auto & v : noise) {
                s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                const float u = static_cast<float>((s >> 11) & 0xFFFFFF) / 16777216.0f;
                const float u2 = static_cast<float>((s >> 31) & 0xFFFFFF) / 16777216.0f;
                v = std::sqrt(-2.0f * std::log(u + 1e-12f)) * std::cos(6.283185307f * u2);
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        std::vector<float> gen;
        const bool skip_dit = !arg(argc, argv, "--mel-in", "").empty();
        if (skip_dit) {
            gen.assign(static_cast<size_t>(ts.frames) * svs::kMelDim, 0.0f);
        } else if (stage == "velocity") {
            const float t = 0.5f / static_cast<float>(steps);
            auto v_cond   = dit.velocity(noise, t, 0);
            auto v_uncond = dit.velocity(noise, t, 1);
            if (!ref_dir.empty()) {
                compare_npy(ref_dir + "/vel_cond_0.npy", v_cond, "vel_cond", nullptr, {ts.frames, svs::kMelDim});
                compare_npy(ref_dir + "/vel_uncond_0.npy", v_uncond, "vel_uncond", nullptr, {ts.frames, svs::kMelDim});
            }
            return 0;
        } else {
            svs::DitStats stats;
            gen = dit.sample(noise, &stats);
            std::printf("[svs] denoise: %lld steps in %.1f ms\n", (long long) steps,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
            if (opt.cache) {
                const double hit_pct = 100.0 * static_cast<double>(stats.cached_steps) /
                                       static_cast<double>(stats.full_steps + stats.cached_steps);
                if (stats.uncond_reused > 0)
                    std::printf("[svs] uncond reuse: %lld/%lld steps skipped the negative branch\n",
                                (long long) stats.uncond_reused, (long long) steps);
                std::printf("[svs] dbcache: full=%lld cached=%lld (%.1f%% hits) fn=%lld warmup=%lld rdt=%.4f\n",
                            (long long) stats.full_steps, (long long) stats.cached_steps, hit_pct,
                            (long long) opt.fn_blocks, (long long) opt.warmup_steps, opt.residual_threshold);
                if (!stats.diff_cond.empty()) {
                    std::vector<float> ds = stats.diff_cond;
                    std::sort(ds.begin(), ds.end());
                    std::printf("[svs] dbcache diff_cond: min=%.6f p50=%.6f max=%.6f\n",
                                ds.front(), ds[ds.size() / 2], ds.back());
                }
            }
            if (!ref_dir.empty()) compare_npy(ref_dir + "/mel.npy", gen, "mel", nullptr, {ts.frames, svs::kMelDim});
            // raw F32 dump of the generated mel, for baseline-vs-cache diffs
            const std::string out_mel = arg(argc, argv, "--out-mel", "");
            if (!out_mel.empty()) {
                FILE * mf = std::fopen(out_mel.c_str(), "wb");
                if (mf) { std::fwrite(gen.data(), 4, gen.size(), mf); std::fclose(mf); }
                std::printf("[svs] wrote mel: %s (%zu floats)\n", out_mel.c_str(), gen.size());
            }
        }
        if (stage == "denoise") return 0;

        // ---- vocode ----
        // --mel-in feeds a reference mel directly, isolating the vocoder from
        // the sampler for parity checks.
        const std::string mel_in = arg(argc, argv, "--mel-in", "");
        std::vector<float> voc_mel = gen;
        if (!mel_in.empty()) {
            FILE * f = std::fopen(mel_in.c_str(), "rb");
            if (!f) throw std::runtime_error("svs: cannot open " + mel_in);
            std::fseek(f, 0, SEEK_END);
            const size_t size = static_cast<size_t>(std::ftell(f));
            std::fseek(f, 0, SEEK_SET);
            std::vector<uint8_t> b(size);
            if (std::fread(b.data(), 1, size, f) != size) { std::fclose(f); throw std::runtime_error("short mel"); }
            std::fclose(f);
            uint16_t hlen; std::memcpy(&hlen, b.data() + 8, 2);
            const size_t off = 10 + hlen;
            const size_t n = (size - off) / 4;
            const std::string hdr(reinterpret_cast<const char *>(b.data() + 10), hlen);
            const bool fortran = hdr.find("'fortran_order': True") != std::string::npos;
            voc_mel.resize(n);
            std::memcpy(voc_mel.data(), b.data() + off, n * sizeof(float));
            const int64_t frames_in = static_cast<int64_t>(n) / svs::kNumMels;
            if (fortran) {
                // stored column-major for shape (frames, 128): reorder to
                // row-major so ggml sees {128, frames}.
                std::vector<float> rowmajor(static_cast<size_t>(frames_in) * svs::kNumMels);
                for (int64_t t = 0; t < frames_in; ++t)
                    for (int64_t c = 0; c < svs::kNumMels; ++c)
                        rowmajor[static_cast<size_t>(t) * svs::kNumMels + static_cast<size_t>(c)] =
                            voc_mel[static_cast<size_t>(c) * frames_in + static_cast<size_t>(t)];
                voc_mel.swap(rowmajor);
            }
            std::printf("[svs] --mel-in: %lld frames (%s)\n", (long long) frames_in,
                        fortran ? "fortran" : "C");
        }

        svs::Vocos vocos(backend, *model);
        const auto t2 = std::chrono::steady_clock::now();
        std::vector<float> spec_out;
        std::vector<std::vector<float>> probe;
        auto audio = vocos.decode(voc_mel, static_cast<int64_t>(voc_mel.size()) / svs::kNumMels,
                                  &spec_out, has_flag(argc, argv, "--probe-vocos") ? &probe : nullptr);
        std::printf("[svs] vocos: %.1f ms, %zu samples\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count(),
                    audio.size());
        const int64_t vframes = static_cast<int64_t>(voc_mel.size()) / svs::kNumMels;
        if (!ref_dir.empty() && !spec_out.empty())
            compare_npy(ref_dir + "/py_vocos_spec.npy", spec_out, "vocos_spec", nullptr, {vframes, 1922});
        if (!ref_dir.empty() && probe.size() == 3) {
            const char * names[3] = {"py_v_embed", "py_v_dw", "py_v_ln"};
            for (int i = 0; i < 3; ++i)
                if (!probe[i].empty())
                    compare_npy(ref_dir + "/" + names[i] + ".npy", probe[i], names[i], nullptr, {vframes, svs::kHidden});
        }
        write_wav(out_wav, audio, svs::kSampleRate);
        if (!ref_dir.empty()) compare_npy(ref_dir + "/waveform.npy", audio, "waveform", nullptr);
        std::printf("[svs] wrote %s\n", out_wav.c_str());
        std::printf("[svs] total: %.1f ms\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_proc).count());
        std::fflush(stdout);
        ggml_backend_free(backend);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}





