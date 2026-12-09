// SoulX-Singer SVS runtime -- small mixed-radix FFT helpers.
//
// n_fft = 1920 = 2^7 * 15. The real-input forward transform and the complex
// inverse transform both decompose as:
//   stage 1: Q = 15 blocks of P = 128 samples, each a radix-2 FFT
//   stage 2: a direct Q-point combination with twiddle factors
#include "fft.h"

#include <cmath>

namespace svs {

namespace {

// Iterative radix-2 decimation-in-time FFT, in place. sign = -1 forward,
// +1 inverse (unnormalised).
void radix2(float * re, float * im, int n, int sign) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len / 2;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; ++k) {
                const float ang = static_cast<float>(sign) * 2.0f * kPi * static_cast<float>(k) / static_cast<float>(len);
                const float c = std::cos(ang), s = std::sin(ang);
                const float ur = re[i + k], ui = im[i + k];
                const float vr = re[i + k + half] * c - im[i + k + half] * s;
                const float vi = re[i + k + half] * s + im[i + k + half] * c;
                re[i + k]        = ur + vr; im[i + k]        = ui + vi;
                re[i + k + half] = ur - vr; im[i + k + half] = ui - vi;
            }
        }
    }
}

} // namespace

void fft(const float * in_re, const float * in_im, float * out_re, float * out_im, int n, int sign) {
    // n = P * Q with P the largest power of two dividing n.
    int P = 1;
    while (n % (P * 2) == 0) P *= 2;
    const int Q = n / P;

    std::vector<float> ar(static_cast<size_t>(n)), ai(static_cast<size_t>(n));
    std::vector<float> br(static_cast<size_t>(P)), bi(static_cast<size_t>(P));

    // stage 1: block q gathers samples q, q+Q, q+2Q, ...
    for (int q = 0; q < Q; ++q) {
        for (int i = 0; i < P; ++i) {
            br[static_cast<size_t>(i)] = in_re[q + i * Q];
            bi[static_cast<size_t>(i)] = in_im ? in_im[q + i * Q] : 0.0f;
        }
        radix2(br.data(), bi.data(), P, sign);
        for (int i = 0; i < P; ++i) {
            ar[static_cast<size_t>(q) * P + static_cast<size_t>(i)] = br[static_cast<size_t>(i)];
            ai[static_cast<size_t>(q) * P + static_cast<size_t>(i)] = bi[static_cast<size_t>(i)];
        }
    }

    // stage 2: X[k] = sum_q w^(q*k) * A[q][k mod P],  w = e^{sign*2*pi*i/n}
    for (int k = 0; k < n; ++k) {
        const int p = k % P;
        float sr = 0.0f, si = 0.0f;
        for (int q = 0; q < Q; ++q) {
            const int idx = (int)(((long long) q * k) % n);
            const float ang = static_cast<float>(sign) * 2.0f * kPi * static_cast<float>(idx) / static_cast<float>(n);
            const float c = std::cos(ang), s = std::sin(ang);
            const float xr = ar[static_cast<size_t>(q) * P + static_cast<size_t>(p)];
            const float xi = ai[static_cast<size_t>(q) * P + static_cast<size_t>(p)];
            sr += xr * c - xi * s;
            si += xr * s + xi * c;
        }
        out_re[k] = sr;
        out_im[k] = si;
    }
}

} // namespace svs
