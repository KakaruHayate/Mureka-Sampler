// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// SoulX-Singer SVS runtime -- score parsing, mel frontend, conditioning.
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include "conditioning.h"

#include "pocketfft_hdronly.h"

#include "ggml-backend.h"

#include <algorithm>
#include <complex>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace svs {

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---------------------------------------------------------------------------
// Minimal JSON scanning. The metadata format is fixed and shallow, so a
// targeted scanner is enough and avoids pulling in a JSON dependency.
// ---------------------------------------------------------------------------
namespace {

std::string read_file(const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("svs: cannot open " + path);
    std::fseek(f, 0, SEEK_END);
    const size_t n = static_cast<size_t>(std::ftell(f));
    std::fseek(f, 0, SEEK_SET);
    std::string s(n, '\0');
    if (n && std::fread(&s[0], 1, n, f) != n) { std::fclose(f); throw std::runtime_error("svs: short read " + path); }
    std::fclose(f);
    return s;
}

// Find `"key"` after `pos`, then the following colon, and return the position
// just past it. Returns npos when absent.
size_t find_key(const std::string & s, const char * key, size_t pos) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t at = s.find(pat, pos);
    if (at == std::string::npos) return std::string::npos;
    at = s.find(':', at + pat.size());
    if (at == std::string::npos) return std::string::npos;
    return at + 1;
}

std::string scan_string(const std::string & s, size_t at) {
    while (at < s.size() && s[at] != '"') ++at;
    if (at >= s.size()) return {};
    ++at;
    std::string out;
    while (at < s.size() && s[at] != '"') {
        if (s[at] == '\\' && at + 1 < s.size()) { out += s[at + 1]; at += 2; continue; }
        out += s[at++];
    }
    return out;
}

// Split the top-level array into per-segment substrings.
std::vector<std::string> split_segments(const std::string & s) {
    std::vector<std::string> out;
    size_t i = s.find('[');
    if (i == std::string::npos) return out;
    int depth = 0;
    bool in_str = false;
    size_t start = 0;
    for (size_t p = i; p < s.size(); ++p) {
        const char c = s[p];
        if (in_str) {
            if (c == '\\') { ++p; continue; }
            if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == '[' || c == '{') {
            if (c == '{' && depth == 1) start = p;
            ++depth;
        } else if (c == ']' || c == '}') {
            --depth;
            if (c == '}' && depth == 1) out.push_back(s.substr(start, p - start + 1));
            if (depth == 0) break;
        }
    }
    return out;
}

std::vector<std::string> split_ws(const std::string & s) {
    std::vector<std::string> out;
    std::istringstream is(s);
    std::string tok;
    while (is >> tok) out.push_back(tok);
    return out;
}

} // namespace

std::vector<Segment> parse_metadata_file(const std::string & path) {
    const std::string text = read_file(path);
    std::vector<Segment> out;
    for (const auto & seg : split_segments(text)) {
        Segment s;
        size_t at = find_key(seg, "phoneme", 0);
        if (at != std::string::npos) s.phoneme = scan_string(seg, at);
        at = find_key(seg, "note_pitch", 0);
        if (at != std::string::npos) s.note_pitch = scan_string(seg, at);
        at = find_key(seg, "note_type", 0);
        if (at != std::string::npos) s.note_type = scan_string(seg, at);
        at = find_key(seg, "duration", 0);
        if (at != std::string::npos) s.duration = scan_string(seg, at);
        at = find_key(seg, "f0", 0);
        if (at != std::string::npos) { s.f0 = scan_string(seg, at); s.has_f0 = !s.f0.empty(); }
        at = find_key(seg, "time", 0);
        if (at != std::string::npos) {
            const size_t lb = seg.find('[', at);
            if (lb != std::string::npos) {
                size_t p = lb + 1;
                const size_t comma = seg.find(',', p);
                const size_t rb = seg.find(']', p);
                if (comma != std::string::npos && rb != std::string::npos) {
                    s.time_start_ms = std::stod(seg.substr(p, comma - p));
                    s.time_end_ms   = std::stod(seg.substr(comma + 1, rb - comma - 1));
                }
            }
        }
        if (!s.phoneme.empty() && !s.duration.empty()) out.push_back(std::move(s));
    }
    if (out.empty()) throw std::runtime_error("svs: no segments in " + path);
    return out;
}

std::map<std::string, int32_t> parse_phoneset(const std::string & path) {
    const std::string text = read_file(path);
    std::map<std::string, int32_t> out;
    // The phoneme set is a flat JSON array of strings; index is the id.
    size_t p = text.find('[');
    if (p == std::string::npos) throw std::runtime_error("svs: bad phoneset");
    ++p;
    int32_t id = 0;
    while (p < text.size()) {
        const size_t q = text.find('"', p);
        if (q == std::string::npos) break;
        std::string name;
        size_t r = q + 1;
        while (r < text.size() && text[r] != '"') {
            if (text[r] == '\\' && r + 1 < text.size()) { name += text[r + 1]; r += 2; continue; }
            name += text[r++];
        }
        out[name] = id++;
        p = r + 1;
    }
    if (out.empty()) throw std::runtime_error("svs: empty phoneset");
    return out;
}

int32_t f0_to_coarse(float f0, int f0_shift_bins) {
    constexpr float kF0Min = 32.7031956625f;
    if (!(f0 > 0.0f)) return 0;
    const float safe  = std::max(f0, kF0Min);
    const float cents = 1200.0f * std::log2(safe / kF0Min);
    int32_t coarse = static_cast<int32_t>(std::nearbyint(cents / 20.0f + 1.0f));
    coarse = std::clamp(coarse, 1, kF0Bin - 1);
    if (f0_shift_bins != 0) coarse = std::clamp(coarse + f0_shift_bins, 1, kF0Bin - 1);
    return coarse;
}

Score build_score(const Segment & seg, const std::map<std::string, int32_t> & phones) {
    // ---- merge_phoneme ----
    std::vector<std::string> ph;
    std::vector<double>      dur;
    std::vector<int32_t>     pitch, type;
    {
        auto raw_ph    = split_ws(seg.phoneme);
        auto raw_pitch = split_ws(seg.note_pitch);
        auto raw_type  = split_ws(seg.note_type);
        auto raw_dur   = split_ws(seg.duration);
        if (raw_dur.size() != raw_ph.size())
            throw std::runtime_error("svs: duration/phoneme length mismatch");
        for (auto & s : raw_ph) {
            const std::string ap = "<AP>";
            if (s.compare(0, ap.size(), ap) == 0) s = "<SP>";
        }
        if (raw_type.size() != raw_ph.size() || raw_pitch.size() != raw_ph.size())
            throw std::runtime_error("svs: note length mismatch");
        for (size_t i = 0; i < raw_ph.size(); ++i) {
            int32_t ty = std::stoi(raw_type[i]);
            if (raw_ph[i] == "<SP>") ty = 1;
            const int32_t pi = std::stoi(raw_pitch[i]);
            const double  du = std::stod(raw_dur[i]);
            if (i > 0 && raw_ph[i] == "<SP>" && raw_ph[i - 1] == "<SP>" &&
                ty == type.back() && pi == pitch.back()) {
                dur.back() += du;
            } else {
                ph.push_back(raw_ph[i]);
                dur.push_back(du);
                pitch.push_back(pi);
                type.push_back(ty);
            }
        }
        if (std::getenv("SVS_TRACE")) {
            double s = 0.0, c = 0.0;
            for (double d : dur) {
                const double t = s + d;
                c += std::abs(s) >= std::abs(d) ? (s - t) + d : (d - t) + s;
                s = t;
            }
            s += c;
            std::printf("[score] merged=%zu dur_total=%.17g total=%lld\n",
                        ph.size(), s, (long long) static_cast<int64_t>(s * kSampleRate / kHop));
        }
    }

    // ---- preprocess ----
    // The reference computes `int(sum(note_duration) * sr / hop)`. CPython only gained
    // compensated summation for sum() on floats in 3.12; the reference runs 3.10, so a
    // plain left-to-right double accumulation is what has to be reproduced. Getting this
    // wrong is worth a whole frame: for example/audio/music.json naive gives
    // 2547.9999999999995 -> 2547 frames, while a compensated sum gives 2548.0 -> 2548.
    double dur_total = 0.0;
    for (double d : dur) dur_total += d;
    const int64_t total = static_cast<int64_t>(dur_total * kSampleRate / kHop);
    std::vector<int32_t> mel2note(static_cast<size_t>(total), 0);

    struct Loc { int64_t at; int64_t len; };
    std::vector<Loc> locs;
    std::vector<std::string> new_ph;
    std::vector<int32_t> note2origin;
    double dur_sum = 0.0;
    for (size_t i = 0; i < ph.size(); ++i) {
        // np.round uses banker's rounding (round-half-to-even); llround does not.
        const double scaled = dur_sum * kSampleRate / kHop;
        const double floored = std::floor(scaled);
        const double frac = scaled - floored;
        int64_t at;
        if (frac > 0.5)      at = static_cast<int64_t>(floored) + 1;
        else if (frac < 0.5) at = static_cast<int64_t>(floored);
        else                 at = (static_cast<int64_t>(floored) % 2 == 0) ? static_cast<int64_t>(floored)
                                                                          : static_cast<int64_t>(floored) + 1;
        at = std::min<int64_t>(at, total - 1);
        new_ph.push_back("<BOW>");
        note2origin.push_back(static_cast<int32_t>(i));
        if (ph[i].compare(0, 3, "en_") == 0) {
            std::vector<std::string> parts;
            std::istringstream is(ph[i].substr(3));
            std::string tok;
            while (std::getline(is, tok, '-')) parts.push_back("en_" + tok);
            parts.push_back("<SEP>");
            locs.push_back({at, std::max<int64_t>(1, static_cast<int64_t>(parts.size()))});
            for (auto & s : parts) { new_ph.push_back(s); note2origin.push_back(static_cast<int32_t>(i)); }
        } else {
            locs.push_back({at, 1});
            new_ph.push_back(ph[i]);
            note2origin.push_back(static_cast<int32_t>(i));
        }
        new_ph.push_back("<EOW>");
        note2origin.push_back(static_cast<int32_t>(i));
        dur_sum += dur[i];
    }

    int64_t ph_idx = 1;
    for (size_t idx = 0; idx < locs.size(); ++idx) {
        int64_t i = locs[idx].at;
        const int64_t j = locs[idx].len;
        const int64_t next_start = idx + 1 < locs.size() ? locs[idx + 1].at : total;
        if (i >= total || i + j > total) break;
        if (i < total && mel2note[static_cast<size_t>(i)] > 0) {
            while (i < total && mel2note[static_cast<size_t>(i)] > 0) ++i;
        }
        if (i >= total) break;
        mel2note[static_cast<size_t>(i)] = static_cast<int32_t>(ph_idx);
        int64_t k = i + 1;
        while (k + j < next_start) {
            for (int64_t t = 0; t < j; ++t)
                mel2note[static_cast<size_t>(k + t)] = static_cast<int32_t>(ph_idx + t + 1);
            k += j;
        }
        if (next_start - 1 >= 0 && next_start - 1 < total)
            mel2note[static_cast<size_t>(next_start - 1)] = static_cast<int32_t>(ph_idx + j + 1);
        ph_idx += j + 2;
    }

    Score out;
    out.phonemes.reserve(new_ph.size() + 1);
    out.phonemes.push_back(phones.at("<PAD>"));
    out.pitches.push_back(0);
    out.types.push_back(1);
    for (const auto & s : new_ph) {
        auto it = phones.find(s);
        if (it == phones.end()) throw std::runtime_error("svs: unknown phoneme '" + s + "'");
        out.phonemes.push_back(it->second);
    }
    for (int32_t o : note2origin) {
        out.pitches.push_back(pitch[static_cast<size_t>(o)]);
        out.types.push_back(type[static_cast<size_t>(o)]);
    }

    // ---- f0 / frame truncation ----
    std::vector<float> f0;
    if (seg.has_f0) for (const auto & s : split_ws(seg.f0)) f0.push_back(std::stof(s));
    const int64_t n_mel = static_cast<int64_t>(mel2note.size());
    const int64_t min_frame = f0.empty() ? n_mel : std::min<int64_t>(n_mel, static_cast<int64_t>(f0.size()));
    out.mel2note.assign(mel2note.begin(), mel2note.begin() + min_frame);
    out.frames = min_frame;
    if (f0.empty()) out.f0.assign(static_cast<size_t>(min_frame), 0.0f);
    else out.f0.assign(f0.begin(), f0.begin() + min_frame);
    return out;
}

// ---------------------------------------------------------------------------
// Mel frontend
// ---------------------------------------------------------------------------
std::vector<float> MelFrontend::compute(const std::vector<float> & wav) {
    if (!model) throw std::runtime_error("svs: mel frontend has no model");
    const int64_t nfft = n_fft;
    const int pad = static_cast<int>((nfft - kHop) / 2);
    const int64_t n = static_cast<int64_t>(wav.size());
    if (n < 2 * pad) throw std::runtime_error("svs: waveform too short for mel");

    // reflect padding, as in the reference
    std::vector<float> y(static_cast<size_t>(n + 2 * pad));
    for (int i = 0; i < pad; ++i) y[static_cast<size_t>(i)] = wav[static_cast<size_t>(pad - i)];
    for (int64_t i = 0; i < n; ++i) y[static_cast<size_t>(pad + i)] = wav[static_cast<size_t>(i)];
    for (int i = 0; i < pad; ++i)
        y[static_cast<size_t>(pad + n + i)] = wav[static_cast<size_t>(n - 2 - i)];

    const int64_t frames = (static_cast<int64_t>(y.size()) - nfft) / kHop + 1;
    const int bins = static_cast<int>(nfft / 2 + 1);

    // window + mel basis on host (ggml order: ne0 = fastest)
    std::vector<float> hann_w(static_cast<size_t>(nfft));
    {
        std::vector<uint8_t> tmp(ggml_nbytes(model->hann));
        ggml_backend_tensor_get(model->hann, tmp.data(), 0, tmp.size());
        if (model->hann->type == GGML_TYPE_F16) {
            ggml_fp16_t * h = reinterpret_cast<ggml_fp16_t *>(tmp.data());
            for (int64_t i = 0; i < nfft; ++i) hann_w[static_cast<size_t>(i)] = ggml_fp16_to_fp32(h[i]);
        } else {
            std::memcpy(hann_w.data(), tmp.data(), hann_w.size() * sizeof(float));
        }
    }
    std::vector<float> mel_basis(static_cast<size_t>(n_mels) * bins);
    {
        std::vector<uint8_t> tmp(ggml_nbytes(model->mel_basis));
        ggml_backend_tensor_get(model->mel_basis, tmp.data(), 0, tmp.size());
        if (model->mel_basis->type == GGML_TYPE_F16) {
            ggml_fp16_t * m = reinterpret_cast<ggml_fp16_t *>(tmp.data());
            for (size_t i = 0; i < mel_basis.size(); ++i) mel_basis[i] = ggml_fp16_to_fp32(m[i]);
        } else {
            std::memcpy(mel_basis.data(), tmp.data(), mel_basis.size() * sizeof(float));
        }
    }

    std::vector<float> out(static_cast<size_t>(frames) * n_mels);
    const float norm = 1.0f / std::sqrt(var);

    // Frames are independent: split into stripes and run one BATCHED pocketfft
    // r2c per stripe, which amortises the plan across frames. pocketfft is a
    // proper mixed-radix transform and returns the half spectrum directly, unlike
    // the hand-rolled 128-point radix-2 + direct 15-point combination.
    auto worker = [&](int64_t t_begin, int64_t t_end) {
        const int64_t block = t_end - t_begin;
        std::vector<float> f2d(static_cast<size_t>(nfft) * static_cast<size_t>(block));
        std::vector<std::complex<float>> s2d(static_cast<size_t>(bins) * static_cast<size_t>(block));
        std::vector<float> mag(static_cast<size_t>(bins));

        // window into a [nfft, block] buffer, frames column-contiguous
        for (int64_t f = t_begin; f < t_end; ++f) {
            const size_t base = static_cast<size_t>(f) * kHop;
            float * dst = f2d.data() + static_cast<size_t>(f - t_begin) * static_cast<size_t>(nfft);
            for (int64_t i = 0; i < nfft; ++i) dst[i] = y[base + static_cast<size_t>(i)] * hann_w[static_cast<size_t>(i)];
        }

        pocketfft::shape_t  shape  = {static_cast<size_t>(nfft), static_cast<size_t>(block)};
        pocketfft::stride_t stride_in  = {static_cast<std::ptrdiff_t>(sizeof(float)),
                                          static_cast<std::ptrdiff_t>(sizeof(float) * nfft)};
        pocketfft::stride_t stride_out = {static_cast<std::ptrdiff_t>(sizeof(std::complex<float>)),
                                          static_cast<std::ptrdiff_t>(sizeof(std::complex<float>) * bins)};
        pocketfft::shape_t  axes   = {0};
        pocketfft::r2c(shape, stride_in, stride_out, axes, pocketfft::FORWARD,
                       f2d.data(), s2d.data(), 1.0f);

        for (int64_t f = t_begin; f < t_end; ++f) {
            const std::complex<float> * sp =
                s2d.data() + static_cast<size_t>(f - t_begin) * static_cast<size_t>(bins);
            // one magnitude per bin for all n_mels filters
            for (int b = 0; b < bins; ++b) {
                const float rr = sp[b].real(), ii = sp[b].imag();
                mag[static_cast<size_t>(b)] = std::sqrt(rr * rr + ii * ii + 1e-9f);
            }
            float * dst = out.data() + static_cast<size_t>(f) * static_cast<size_t>(n_mels);
            for (int m = 0; m < n_mels; ++m) {
                const float * row = mel_basis.data() + static_cast<size_t>(m) * static_cast<size_t>(bins);
                float acc = 0.0f;
                for (int b = 0; b < bins; ++b) acc += row[b] * mag[static_cast<size_t>(b)];
                dst[m] = (std::log(std::max(acc, 1e-5f)) - mean) * norm;
            }
        }
    };

    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    const int n_thr = std::max(1, std::min<int>(std::min<unsigned>(hw, 8u),
                                                static_cast<int>(frames / 128 + 1)));
    if (n_thr <= 1 || frames < 256) {
        worker(0, frames);
        return out;
    }
    const int64_t per = (frames + n_thr - 1) / n_thr;
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_thr));
    for (int i = 0; i < n_thr; ++i) {
        const int64_t t0 = static_cast<int64_t>(i) * per;
        const int64_t t1 = std::min<int64_t>(frames, t0 + per);
        if (t0 >= t1) break;
        pool.emplace_back(worker, t0, t1);
    }
    for (auto & th : pool) th.join();
    return out;
}

} // namespace svs
