// cpu_kernels_sse42.cpp - 128-bit SSE4.2 GEMM and convolution kernels
#include "backends/cpu/cpu_kernels.h"

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse4.2"))), apply_to = function)
#endif
#include <smmintrin.h>
#include <nmmintrin.h>

#include <cmath>

namespace yolo {

// exp(x) for four lanes, using the same Cephes coefficients as the wider kernels.
// exp(x) = 2^n * (1 + z + z^2*P(z)) with z = x - n*ln2, |z| <= ln2/2.
static inline __m128 exp128(__m128 x) {
    const __m128 ln2 = _mm_set1_ps(0.6931471805599453f);
    x = _mm_max_ps(_mm_set1_ps(-87.f), _mm_min_ps(_mm_set1_ps(88.f), x));
    const __m128i ni = _mm_cvtps_epi32(_mm_mul_ps(x, _mm_set1_ps(1.4426950408889634f)));
    const __m128 n = _mm_cvtepi32_ps(ni);
    const __m128 z = _mm_sub_ps(x, _mm_mul_ps(n, ln2));
    __m128 p = _mm_set1_ps(1.9875691500e-4f);
    p = _mm_add_ps(_mm_mul_ps(p, z), _mm_set1_ps(1.3981999507e-3f));
    p = _mm_add_ps(_mm_mul_ps(p, z), _mm_set1_ps(8.3334519073e-3f));
    p = _mm_add_ps(_mm_mul_ps(p, z), _mm_set1_ps(4.1665795894e-2f));
    p = _mm_add_ps(_mm_mul_ps(p, z), _mm_set1_ps(1.6666665459e-1f));
    p = _mm_add_ps(_mm_mul_ps(p, z), _mm_set1_ps(5.0000001201e-1f));
    const __m128 zz = _mm_mul_ps(z, z);
    p = _mm_add_ps(_mm_add_ps(_mm_mul_ps(p, zz), z), _mm_set1_ps(1.f));
    const __m128i ei = _mm_slli_epi32(_mm_add_epi32(ni, _mm_set1_epi32(127)), 23);
    return _mm_mul_ps(p, _mm_castsi128_ps(ei));
}

static inline __m128 silu128(__m128 v) {
    const __m128 e = exp128(_mm_sub_ps(_mm_setzero_ps(), v));
    const __m128 d = _mm_add_ps(_mm_set1_ps(1.f), e);
    // rcp + two Newton steps gives ~22 bits, enough for fp32 output without a slow divide.
    __m128 r = _mm_rcp_ps(d);
    r = _mm_mul_ps(r, _mm_sub_ps(_mm_set1_ps(2.f), _mm_mul_ps(d, r)));
    r = _mm_mul_ps(r, _mm_sub_ps(_mm_set1_ps(2.f), _mm_mul_ps(d, r)));
    return _mm_mul_ps(v, r);
}

static inline __m128 epilogue128(__m128 acc, __m128 bias, int act) {
    const __m128 v = _mm_add_ps(acc, bias);
    return act == 1 ? silu128(v) : v;
}

// 6 oc x 8 j register blocking: 12 accumulators + two A vectors + one weight vector fit
// in the 16 xmm registers on x86-64. Each broadcast weight feeds two mul/add pairs.
template <int ON>
static inline void gemm_tile8(const float* __restrict w, const float* __restrict a_tile, float* __restrict c,
                              int m, int k, const float* __restrict bias, int m0, int j, int act, int a_stride,
                              int ob) {
    __m128 c0[ON], c1[ON];
    const __m128 zero = _mm_setzero_ps();
    for (int i = 0; i < ON; i++) c0[i] = c1[i] = zero;
    const float* ap = a_tile + j;
    for (int kk = 0; kk < k; kk++, ap += a_stride) {
        const __m128 v0 = _mm_loadu_ps(ap);
        const __m128 v1 = _mm_loadu_ps(ap + 4);
        for (int i = 0; i < ON; i++) {
            const __m128 wv = _mm_set1_ps(w[(size_t)(ob + i) * k + kk]);
            c0[i] = _mm_add_ps(c0[i], _mm_mul_ps(wv, v0));
            c1[i] = _mm_add_ps(c1[i], _mm_mul_ps(wv, v1));
        }
    }
    for (int i = 0; i < ON; i++) {
        const __m128 bb = _mm_set1_ps(bias[ob + i]);
        float* row = c + (size_t)(ob + i) * m + m0 + j;
        _mm_storeu_ps(row, epilogue128(c0[i], bb, act));
        _mm_storeu_ps(row + 4, epilogue128(c1[i], bb, act));
    }
}

static inline void gemm_tile8_any(const float* __restrict w, const float* __restrict a_tile, float* __restrict c,
                                  int m, int k, const float* __restrict bias, int m0, int j, int act, int a_stride,
                                  int ob, int on) {
    switch (on) {
        case 1: gemm_tile8<1>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 2: gemm_tile8<2>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 3: gemm_tile8<3>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 4: gemm_tile8<4>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 5: gemm_tile8<5>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        default: gemm_tile8<6>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
    }
}

template <int ON>
static inline void gemm_tile4(const float* __restrict w, const float* __restrict a_tile, float* __restrict c,
                              int m, int k, const float* __restrict bias, int m0, int j, int act, int a_stride,
                              int ob) {
    __m128 acc[ON];
    const __m128 zero = _mm_setzero_ps();
    for (int i = 0; i < ON; i++) acc[i] = zero;
    const float* ap = a_tile + j;
    for (int kk = 0; kk < k; kk++, ap += a_stride) {
        const __m128 av = _mm_loadu_ps(ap);
        for (int i = 0; i < ON; i++) {
            const __m128 wv = _mm_set1_ps(w[(size_t)(ob + i) * k + kk]);
            acc[i] = _mm_add_ps(acc[i], _mm_mul_ps(wv, av));
        }
    }
    for (int i = 0; i < ON; i++) {
        const __m128 bb = _mm_set1_ps(bias[ob + i]);
        float* row = c + (size_t)(ob + i) * m + m0 + j;
        _mm_storeu_ps(row, epilogue128(acc[i], bb, act));
    }
}

static inline void gemm_tile4_any(const float* __restrict w, const float* __restrict a_tile, float* __restrict c,
                                  int m, int k, const float* __restrict bias, int m0, int j, int act, int a_stride,
                                  int ob, int on) {
    switch (on) {
        case 1: gemm_tile4<1>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 2: gemm_tile4<2>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 3: gemm_tile4<3>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 4: gemm_tile4<4>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 5: gemm_tile4<5>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 6: gemm_tile4<6>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 7: gemm_tile4<7>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        default: gemm_tile4<8>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
    }
}

static void gemm_sse42(const float* __restrict w, const float* __restrict a_tile, float* __restrict c, int oc, int m,
                       int k, const float* __restrict bias, int m0, int mn, int act, int a_stride) {
    int j = 0;
    for (; j + 8 <= mn; j += 8) {
        int ob = 0;
        for (; ob + 6 <= oc; ob += 6) gemm_tile8<6>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob);
        if (ob < oc) gemm_tile8_any(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob, oc - ob);
    }
    for (; j + 4 <= mn; j += 4) {
        int ob = 0;
        for (; ob + 8 <= oc; ob += 8) gemm_tile4<8>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob);
        if (ob < oc) gemm_tile4_any(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob, oc - ob);
    }
    for (; j < mn; j++) {
        for (int i = 0; i < oc; i++) {
            const float* wp = w + (size_t)i * k;
            float s = 0.f;
            for (int kk = 0; kk < k; kk++) s += wp[kk] * a_tile[(size_t)kk * a_stride + j];
            s += bias[i];
            if (act == 1) s = s / (1.f + std::exp(-s));
            c[(size_t)i * m + m0 + j] = s;
        }
    }
}

template <int ON>
static inline void conv_tile8(const float* __restrict w, const float* __restrict src, const int* __restrict koff,
                              int nk, float* __restrict c, int m, const float* __restrict bias, int ob, int j,
                              int act) {
    __m128 c0[ON], c1[ON];
    const __m128 zero = _mm_setzero_ps();
    for (int i = 0; i < ON; i++) c0[i] = c1[i] = zero;
    for (int kk = 0; kk < nk; kk++) {
        const float* ap = src + koff[kk] + j;
        const __m128 v0 = _mm_loadu_ps(ap);
        const __m128 v1 = _mm_loadu_ps(ap + 4);
        for (int i = 0; i < ON; i++) {
            const __m128 wv = _mm_set1_ps(w[(size_t)(ob + i) * nk + kk]);
            c0[i] = _mm_add_ps(c0[i], _mm_mul_ps(wv, v0));
            c1[i] = _mm_add_ps(c1[i], _mm_mul_ps(wv, v1));
        }
    }
    for (int i = 0; i < ON; i++) {
        const __m128 bb = _mm_set1_ps(bias[ob + i]);
        float* row = c + (size_t)(ob + i) * m + j;
        _mm_storeu_ps(row, epilogue128(c0[i], bb, act));
        _mm_storeu_ps(row + 4, epilogue128(c1[i], bb, act));
    }
}

static inline void conv_tile8_any(const float* __restrict w, const float* __restrict src,
                                  const int* __restrict koff, int nk, float* __restrict c, int m,
                                  const float* __restrict bias, int ob, int j, int on, int act) {
    switch (on) {
        case 1: conv_tile8<1>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 2: conv_tile8<2>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 3: conv_tile8<3>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 4: conv_tile8<4>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 5: conv_tile8<5>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        default: conv_tile8<6>(w, src, koff, nk, c, m, bias, ob, j, act); break;
    }
}

template <int ON>
static inline void conv_tile4(const float* __restrict w, const float* __restrict src, const int* __restrict koff,
                              int nk, float* __restrict c, int m, const float* __restrict bias, int ob, int j,
                              int act) {
    __m128 acc[ON];
    const __m128 zero = _mm_setzero_ps();
    for (int i = 0; i < ON; i++) acc[i] = zero;
    for (int kk = 0; kk < nk; kk++) {
        const __m128 av = _mm_loadu_ps(src + koff[kk] + j);
        for (int i = 0; i < ON; i++) {
            const __m128 wv = _mm_set1_ps(w[(size_t)(ob + i) * nk + kk]);
            acc[i] = _mm_add_ps(acc[i], _mm_mul_ps(wv, av));
        }
    }
    for (int i = 0; i < ON; i++) {
        const __m128 bb = _mm_set1_ps(bias[ob + i]);
        float* row = c + (size_t)(ob + i) * m + j;
        _mm_storeu_ps(row, epilogue128(acc[i], bb, act));
    }
}

static inline void conv_tile4_any(const float* __restrict w, const float* __restrict src,
                                  const int* __restrict koff, int nk, float* __restrict c, int m,
                                  const float* __restrict bias, int ob, int j, int on, int act) {
    switch (on) {
        case 1: conv_tile4<1>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 2: conv_tile4<2>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 3: conv_tile4<3>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 4: conv_tile4<4>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 5: conv_tile4<5>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 6: conv_tile4<6>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 7: conv_tile4<7>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        default: conv_tile4<8>(w, src, koff, nk, c, m, bias, ob, j, act); break;
    }
}

static void conv_gemm_sse42(const float* __restrict w, const float* __restrict src, const int* __restrict koff,
                            int nk, float* __restrict c, int oc, int m, const float* __restrict bias, int mn, int act) {
    int j = 0;
    for (; j + 8 <= mn; j += 8) {
        int ob = 0;
        for (; ob + 6 <= oc; ob += 6) conv_tile8<6>(w, src, koff, nk, c, m, bias, ob, j, act);
        if (ob < oc) conv_tile8_any(w, src, koff, nk, c, m, bias, ob, j, oc - ob, act);
    }
    for (; j + 4 <= mn; j += 4) {
        int ob = 0;
        for (; ob + 8 <= oc; ob += 8) conv_tile4<8>(w, src, koff, nk, c, m, bias, ob, j, act);
        if (ob < oc) conv_tile4_any(w, src, koff, nk, c, m, bias, ob, j, oc - ob, act);
    }
    for (; j < mn; j++) {
        for (int i = 0; i < oc; i++) {
            const float* wp = w + (size_t)i * nk;
            float s = 0.f;
            for (int kk = 0; kk < nk; kk++) s += wp[kk] * src[koff[kk] + j];
            s += bias[i];
            if (act == 1) s = s / (1.f + std::exp(-s));
            c[(size_t)i * m + j] = s;
        }
    }
}

static void silu_inplace_sse42(float* y, int64_t n) {
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) _mm_storeu_ps(y + i, silu128(_mm_loadu_ps(y + i)));
    for (; i < n; i++) {
        const float v = y[i];
        y[i] = v / (1.f + std::exp(-v));
    }
}

// ---- Winograd transforms -------------------------------------------------
// The vector axis is the tile index. Four consecutive tiles start 2*4 = 8 pixels apart,
// so two 4-float loads plus an even-lane shuffle gather the four stride-2 samples.
static void wino_in16_sse42(const float* src, int iw, int ix0, float* v, long long pstride, int jj) {
    for (int g = 0; g < 16; g += 4) {
        __m128 d[4][4];
        for (int r = 0; r < 4; r++) {
            const float* row = src + (size_t)r * iw + ix0 + 2 * g;
            for (int c = 0; c < 4; c++) {
                const __m128 lo = _mm_loadu_ps(row + c);
                const __m128 hi = _mm_loadu_ps(row + c + 4);
                d[r][c] = _mm_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0));
            }
        }
        __m128 u[4][4];
        for (int c = 0; c < 4; c++) {
            u[0][c] = _mm_sub_ps(d[0][c], d[2][c]);
            u[1][c] = _mm_add_ps(d[1][c], d[2][c]);
            u[2][c] = _mm_sub_ps(d[2][c], d[1][c]);
            u[3][c] = _mm_sub_ps(d[1][c], d[3][c]);
        }
        for (int r = 0; r < 4; r++) {
            const __m128 a0 = u[r][0], a1 = u[r][1], a2 = u[r][2], a3 = u[r][3];
            float* base = v + (size_t)(r * 4) * (size_t)pstride + jj + g;
            _mm_storeu_ps(base + 0 * pstride, _mm_sub_ps(a0, a2));
            _mm_storeu_ps(base + 1 * pstride, _mm_add_ps(a1, a2));
            _mm_storeu_ps(base + 2 * pstride, _mm_sub_ps(a2, a1));
            _mm_storeu_ps(base + 3 * pstride, _mm_sub_ps(a1, a3));
        }
    }
}

static void wino_out16_sse42(const float* m, long long pstride, long long t, float* y, long long ow, float bias) {
    const __m128 bb = _mm_set1_ps(bias);
    for (int g = 0; g < 16; g += 4) {
        __m128 mm[16];
        for (int p = 0; p < 16; p++) mm[p] = _mm_loadu_ps(m + (size_t)p * (size_t)pstride + (size_t)t + g);
        __m128 tmp[4][2];
        for (int r = 0; r < 4; r++) {
            tmp[r][0] = _mm_add_ps(_mm_add_ps(mm[r * 4 + 0], mm[r * 4 + 1]), mm[r * 4 + 2]);
            tmp[r][1] = _mm_sub_ps(_mm_sub_ps(mm[r * 4 + 1], mm[r * 4 + 2]), mm[r * 4 + 3]);
        }
        for (int dy = 0; dy < 2; dy++) {
            __m128 r0, r1;
            if (dy == 0) {
                r0 = _mm_add_ps(_mm_add_ps(tmp[0][0], tmp[1][0]), tmp[2][0]);
                r1 = _mm_add_ps(_mm_add_ps(tmp[0][1], tmp[1][1]), tmp[2][1]);
            } else {
                r0 = _mm_sub_ps(_mm_sub_ps(tmp[1][0], tmp[2][0]), tmp[3][0]);
                r1 = _mm_sub_ps(_mm_sub_ps(tmp[1][1], tmp[2][1]), tmp[3][1]);
            }
            r0 = _mm_add_ps(r0, bb);
            r1 = _mm_add_ps(r1, bb);
            float* dst = y + (size_t)dy * (size_t)ow + 2 * g;
            _mm_storeu_ps(dst, _mm_unpacklo_ps(r0, r1));
            _mm_storeu_ps(dst + 4, _mm_unpackhi_ps(r0, r1));
        }
    }
}

const CpuKernels& kernels_sse42() {
    static const CpuKernels k{"sse4.2", gemm_sse42, silu_inplace_sse42, conv_gemm_sse42, wino_in16_sse42,
                              wino_out16_sse42};
    return k;
}

}  // namespace yolo

#if defined(__clang__)
#pragma clang attribute pop
#endif