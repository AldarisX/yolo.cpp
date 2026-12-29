// cpu_int8_avx2.cpp - AVX2 kernels for the experimental CPU INT8 backend.
//
// Each 16-column block widens UINT8 activations and INT8 weights to signed 16-bit products.
// A product is at most 255 * 127 = 32385, so one multiply still fits in int16; widening the
// product to int32 before accumulation avoids both int16 overflow and VPMADDUBSW saturation.
#include "backends/cpu/cpu_int8_avx2.h"

#include <immintrin.h>

namespace yolo {

void cpu_int8_dot_avx2(const uint8_t* col, int k, int mpad, const int8_t* w, int32_t* out) {
    for (int m = 0; m < mpad; m += 16) {
        __m256i lo = _mm256_setzero_si256();
        __m256i hi = _mm256_setzero_si256();
        const uint8_t* p = col + m;
        for (int kk = 0; kk < k; kk++, p += mpad) {
            const __m256i x = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
            const __m256i wv = _mm256_set1_epi16((short)w[kk]);
            const __m256i prod = _mm256_mullo_epi16(x, wv);
            lo = _mm256_add_epi32(lo, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(prod)));
            hi = _mm256_add_epi32(hi, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(prod, 1)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + m), lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + m + 8), hi);
    }
}

}  // namespace yolo
