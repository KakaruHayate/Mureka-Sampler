// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
#include <string>
#include <vector>
#include "wavio.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace svs {

namespace {
constexpr double kPi = 3.14159265358979323846;
}

WavData load_wav(const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open wav " + path);
    char riff[12];
    if (std::fread(riff, 1, 12, f) != 12 || std::memcmp(riff, "RIFF", 4) != 0 ||
        std::memcmp(riff + 8, "WAVE", 4) != 0) {
        std::fclose(f);
        throw std::runtime_error("not a wav file: " + path);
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
            if (tag == 0xFFFE && sz >= 40) std::memcpy(&fmt, b.data() + 24, 2);
        } else if (std::memcmp(id, "data", 4) == 0) {
            const size_t frame_bytes = static_cast<size_t>(bits / 8) * static_cast<size_t>(channels);
            if (frame_bytes == 0) { std::fclose(f); throw std::runtime_error("bad wav frame size"); }
            const size_t n = sz / frame_bytes * static_cast<size_t>(channels);
            std::vector<uint8_t> b(sz);
            if (std::fread(b.data(), 1, sz, f) != sz) { std::fclose(f); throw std::runtime_error("short wav"); }
            std::fclose(f);
            WavData out;
            out.sample_rate = sr;
            out.channels = channels;
            out.samples.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                float v = 0.0f;
                if (fmt == 3 && bits == 32) { float t; std::memcpy(&t, b.data() + i * 4, 4); v = t; }
                else if (fmt == 1 && bits == 16) { int16_t t; std::memcpy(&t, b.data() + i * 2, 2); v = t / 32768.0f; }
                else throw std::runtime_error("unsupported wav format (fmt=" + std::to_string(fmt) +
                                              ", bits=" + std::to_string(bits) + ")");
                out.samples.push_back(v);
            }
            return out;
        } else {
            std::fseek(f, static_cast<long>(sz + (sz & 1)), SEEK_CUR);
        }
    }
    std::fclose(f);
    throw std::runtime_error("no data chunk in " + path);
}

WavData to_mono(const WavData & in) {
    if (in.channels <= 1) return in;
    WavData out;
    out.sample_rate = in.sample_rate;
    out.channels = 1;
    const size_t frames = in.samples.size() / static_cast<size_t>(in.channels);
    out.samples.resize(frames);
    const float inv = 1.0f / static_cast<float>(in.channels);
    for (size_t i = 0; i < frames; ++i) {
        float acc = 0.0f;
        for (int c = 0; c < in.channels; ++c)
            acc += in.samples[i * static_cast<size_t>(in.channels) + static_cast<size_t>(c)];
        out.samples[i] = acc * inv;
    }
    return out;
}

namespace {

double bessel_i0(double x) {
    // Series expansion; x <= 12 in our use (beta = 8).
    double sum = 1.0, term = 1.0;
    const double hx = x * 0.5;
    for (int k = 1; k < 32; ++k) {
        term *= (hx / k) * (hx / k);
        sum += term;
        if (term < sum * 1e-12) break;
    }
    return sum;
}

} // namespace

WavData resample(const WavData & in, int target_rate) {
    if (target_rate <= 0) throw std::runtime_error("resample: bad target rate");
    if (in.sample_rate == target_rate) return in;
    if (in.sample_rate <= 0) throw std::runtime_error("resample: source rate unknown");

    const double ratio = static_cast<double>(target_rate) / static_cast<double>(in.sample_rate);
    const int64_t n_in = static_cast<int64_t>(in.samples.size());
    const int64_t n_out = static_cast<int64_t>(std::llround(static_cast<double>(n_in) * ratio));

    // Low-pass below the lower Nyquist, expressed in cycles per input sample.
    const double cutoff = 0.5 * std::min(1.0, ratio) * 0.96;
    const int taps = 32;                       // per side
    const double beta = 8.0;
    const double i0_beta = bessel_i0(beta);

    WavData out;
    out.sample_rate = target_rate;
    out.channels = 1;
    out.samples.resize(static_cast<size_t>(std::max<int64_t>(n_out, 0)));

    for (int64_t i = 0; i < n_out; ++i) {
        const double t = static_cast<double>(i) / ratio;   // position in input samples
        const int64_t centre = static_cast<int64_t>(std::floor(t));
        double acc = 0.0, wsum = 0.0;
        for (int k = -taps + 1; k <= taps; ++k) {
            const int64_t idx = centre + k;
            if (idx < 0 || idx >= n_in) continue;
            const double dt = t - static_cast<double>(idx);
            // ideal low-pass times Kaiser window over [-taps, taps]
            const double x = 2.0 * cutoff * dt;
            const double sinc = (std::fabs(x) < 1e-12) ? 1.0 : std::sin(kPi * x) / (kPi * x);
            const double r = dt / static_cast<double>(taps);
            if (std::fabs(r) >= 1.0) continue;
            const double win = bessel_i0(beta * std::sqrt(1.0 - r * r)) / i0_beta;
            const double w = 2.0 * cutoff * sinc * win;
            acc += in.samples[static_cast<size_t>(idx)] * w;
            wsum += w;
        }
        out.samples[static_cast<size_t>(i)] = wsum != 0.0 ? static_cast<float>(acc / wsum)
                                                          : 0.0f;
    }
    return out;
}

std::vector<float> load_wav_mono_24k(const std::string & path) {
    WavData w = load_wav(path);
    w = to_mono(w);
    w = resample(w, 24000);
    return w.samples;
}

void write_wav(const std::string & path, const std::vector<float> & x, int sample_rate) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const uint32_t data = static_cast<uint32_t>(x.size() * 4);
    const uint32_t riff = 36 + data;
    std::fwrite("RIFF", 1, 4, f);
    std::fwrite(&riff, 4, 1, f);
    std::fwrite("WAVEfmt ", 1, 8, f);
    const uint32_t fmtlen = 16;
    std::fwrite(&fmtlen, 4, 1, f);
    const uint16_t pcm = 3, ch = 1, block = 4, bits = 32;
    std::fwrite(&pcm, 2, 1, f);
    std::fwrite(&ch, 2, 1, f);
    const uint32_t sr = static_cast<uint32_t>(sample_rate);
    std::fwrite(&sr, 4, 1, f);
    const uint32_t byte_rate = sr * 4;
    std::fwrite(&byte_rate, 4, 1, f);
    std::fwrite(&block, 2, 1, f);
    std::fwrite(&bits, 2, 1, f);
    std::fwrite("data", 1, 4, f);
    std::fwrite(&data, 4, 1, f);
    std::fwrite(x.data(), 4, x.size(), f);
    std::fclose(f);
}

} // namespace svs
