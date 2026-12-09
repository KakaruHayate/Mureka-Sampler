// SoulX-Singer SVS runtime -- small mixed-radix FFT helpers.
//
// n_fft = 1920 = 2^7 * 15. The real-input forward transform decomposes as:
//   stage 1: Q = 15 blocks of P = 128 samples, each a radix-2 FFT
//   stage 2: a direct Q-point combination with twiddle factors
//
// The twiddles live in a cached table. The previous version evaluated
// std::cos/std::sin inside BOTH the butterfly loop and the stage-2 MAC loop, plus
// an int64 modulo per MAC and a fresh allocation per call -- ~42k transcendentals
// per 1920-point frame, which made the mel front end the single most expensive
// host loop in the pipeline.
#include "fft.h"

#include <cmath>
#include <cstdlib>

namespace svs {

namespace {

// exp(sign * 2*pi*i * k / n) for k in [0, n), cached: the mel front end calls
// this with the same n and sign for every frame.
struct TwiddleTable {
    int n = 0;
    int sign = 0;
    std::vector<float> c;
    std::vector<float> s;

    void ensure(int vn, int vs) {
        if (n == vn && sign == vs && !c.empty()) {
            return;
        }
        n = vn;
        sign = vs;
        c.resize(static_cast<size_t>(vn));
        s.resize(static_cast<size_t>(vn));
        const double step = static_cast<double>(vs) * 2.0 * double(kPi) / static_cast<double>(vn);
        for (int k = 0; k < vn; ++k) {
            c[static_cast<size_t>(k)] = static_cast<float>(std::cos(step * k));
            s[static_cast<size_t>(k)] = static_cast<float>(std::sin(step * k));
        }
    }
};

// Iterative radix-2 decimation-in-time FFT, in place. `n` must be a power of two
// that divides the table size.
void radix2(float * re, float * im, int n, const TwiddleTable & tw) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len / 2;
        const int step = tw.n / len;              // stride into the cached table
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; ++k) {
                const size_t ti = static_cast<size_t>(k * step);
                const float c = tw.c[ti], s = tw.s[ti];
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

    static thread_local TwiddleTable tw;
    tw.ensure(n, sign);

    // Scratch reused across calls instead of allocated per frame.
    static thread_local std::vector<float> ar, ai, br, bi;
    ar.resize(static_cast<size_t>(n));
    ai.resize(static_cast<size_t>(n));
    br.resize(static_cast<size_t>(P));
    bi.resize(static_cast<size_t>(P));

    // stage 1: block q gathers samples q, q+Q, q+2Q, ...
    for (int q = 0; q < Q; ++q) {
        for (int i = 0; i < P; ++i) {
            br[static_cast<size_t>(i)] = in_re[q + i * Q];
            bi[static_cast<size_t>(i)] = in_im ? in_im[q + i * Q] : 0.0f;
        }
        radix2(br.data(), bi.data(), P, tw);
        for (int i = 0; i < P; ++i) {
            ar[static_cast<size_t>(q) * P + static_cast<size_t>(i)] = br[static_cast<size_t>(i)];
            ai[static_cast<size_t>(q) * P + static_cast<size_t>(i)] = bi[static_cast<size_t>(i)];
        }
    }

    // stage 2: X[k] = sum_q w^(q*k) * A[q][k mod P], w = e^{sign*2*pi*i/n}
    // The twiddle index (q*k) mod n advances by k each step, so no modulo and no
    // trig call is needed in the inner loop.
    for (int k = 0; k < n; ++k) {
        const int p = k % P;
        float sr = 0.0f, si = 0.0f;
        size_t ti = 0;
        const size_t kstep = static_cast<size_t>(k);
        for (int q = 0; q < Q; ++q) {
            const float c = tw.c[ti], s = tw.s[ti];
            const float xr = ar[static_cast<size_t>(q) * P + static_cast<size_t>(p)];
            const float xi = ai[static_cast<size_t>(q) * P + static_cast<size_t>(p)];
            sr += xr * c - xi * s;
            si += xr * s + xi * c;
            ti += kstep;
            if (ti >= static_cast<size_t>(n)) ti -= static_cast<size_t>(n);
        }
        out_re[k] = sr;
        out_im[k] = si;
    }
}

} // namespace svs
