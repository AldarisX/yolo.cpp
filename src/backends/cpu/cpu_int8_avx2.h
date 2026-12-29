// cpu_int8_avx2.h - AVX2 signed-16 dot products for the CPU INT8 test backend.
#pragma once
#include <cstdint>

namespace yolo {

// Computes one output channel: out[m] = sum_k col[k * mpad + m] * w[k].
// col is UINT8 [K][mpad], w is INT8 [K], and both mpad and out's capacity are multiples of 16.
void cpu_int8_dot_avx2(const uint8_t* col, int k, int mpad, const int8_t* w, int32_t* out);

}  // namespace yolo
