#include "onednn_f16_simd.h"

#if (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))) || \
        ((defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)))
#define YOLO_ONEDNN_F16_SIMD_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

namespace yolo {
#ifdef YOLO_ONEDNN_F16_SIMD_X86
namespace {

bool detect_f16c() {
#if defined(_MSC_VER)
    int r[4] = {0, 0, 0, 0};
    __cpuid(r, 1);
    const bool osxsave = (r[2] & (1 << 27)) != 0;
    const bool avx = (r[2] & (1 << 28)) != 0;
    const bool f16c = (r[2] & (1 << 29)) != 0;
    int r7[4] = {0, 0, 0, 0};
    __cpuidex(r7, 7, 0);
    const bool avx2 = (r7[1] & (1 << 5)) != 0;
    if (!osxsave || !avx || !avx2 || !f16c) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    return (xcr0 & 0x6ULL) == 0x6ULL;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx") && __builtin_cpu_supports("avx2")
            && __builtin_cpu_supports("f16c");
#endif
}

// F16C round-to-nearest-even uses the default MXCSR masking; bit 3 is not an
// immediate control bit for the AVX VCVTPS2PH form used here.
constexpr int kRoundNearest = 0x00;

inline void clear_ftz_daz(unsigned& saved) {
    saved = _mm_getcsr();
    _mm_setcsr(saved & ~0x8040u);
}
inline void restore_mxcsr(unsigned saved) { _mm_setcsr(saved); }

inline void f32_to_half8(const float* src, uint16_t* dst) {
    const __m256 v = _mm256_loadu_ps(src);
    const __m128i h = _mm256_cvtps_ph(v, kRoundNearest);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), h);
}

inline void half_to_f328(const uint16_t* src, float* dst) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    _mm256_storeu_ps(dst, _mm256_cvtph_ps(h));
}

inline void roundtrip8(const float* src, uint16_t* half, float* rounded) {
    const __m256 v = _mm256_loadu_ps(src);
    const __m128i h = _mm256_cvtps_ph(v, kRoundNearest);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(half), h);
    _mm256_storeu_ps(rounded, _mm256_cvtph_ps(h));
}

inline void round_f32_8(float* data) {
    const __m256 v = _mm256_loadu_ps(data);
    const __m128i h = _mm256_cvtps_ph(v, kRoundNearest);
    _mm256_storeu_ps(data, _mm256_cvtph_ps(h));
}

}  // namespace

bool onednn_f16_simd_available() {
    static const bool available = detect_f16c();
    return available;
}

void onednn_f16_f32_to_half(const float* src, uint16_t* dst, int64_t n) {
#if defined(_OPENMP)
#pragma omp parallel if(n >= 32768)
#endif
    {
        unsigned saved = 0;
        clear_ftz_daz(saved);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int64_t i = 0; i < n; i += 8) f32_to_half8(src + i, dst + i);
        restore_mxcsr(saved);
    }
}

void onednn_f16_half_to_f32(const uint16_t* src, float* dst, int64_t n) {
#if defined(_OPENMP)
#pragma omp parallel if(n >= 32768)
#endif
    {
        unsigned saved = 0;
        clear_ftz_daz(saved);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int64_t i = 0; i < n; i += 8) half_to_f328(src + i, dst + i);
        restore_mxcsr(saved);
    }
}

void onednn_f16_f32_roundtrip(const float* src, uint16_t* half, float* rounded, int64_t n) {
#if defined(_OPENMP)
#pragma omp parallel if(n >= 32768)
#endif
    {
        unsigned saved = 0;
        clear_ftz_daz(saved);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int64_t i = 0; i < n; i += 8) roundtrip8(src + i, half + i, rounded + i);
        restore_mxcsr(saved);
    }
}

void onednn_f16_round_f32(float* data, int64_t n) {
#if defined(_OPENMP)
#pragma omp parallel if(n >= 32768)
#endif
    {
        unsigned saved = 0;
        clear_ftz_daz(saved);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int64_t i = 0; i < n; i += 8) round_f32_8(data + i);
        restore_mxcsr(saved);
    }
}

#else

bool onednn_f16_simd_available() { return false; }
void onednn_f16_f32_to_half(const float*, uint16_t*, int64_t) {}
void onednn_f16_half_to_f32(const uint16_t*, float*, int64_t) {}
void onednn_f16_f32_roundtrip(const float*, uint16_t*, float*, int64_t) {}
void onednn_f16_round_f32(float*, int64_t) {}

#endif
}  // namespace yolo
