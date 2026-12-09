// SoulX-Singer SVS runtime -- small mixed-radix FFT helpers.
#pragma once

#include <vector>

namespace svs {

constexpr float kPi = 3.14159265358979323846f;

// In-place-ready complex FFT of size n (any n with a power-of-two factor).
// sign = -1 forward, +1 inverse (unnormalised).
// in_im may be nullptr for a real input.
void fft(const float * in_re, const float * in_im, float * out_re, float * out_im, int n, int sign);

} // namespace svs
