// cpu_kernels_avx2.cpp - AVX2/FMA GEMM over 64-wide im2col tiles (4 oc x 8 j), fused epilogue
#include "backends/cpu/cpu_kernels.h"

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#endif
#include <immintrin.h>

#include <cmath>

namespace yolo {

// exp(x) for 8 lanes, ~1 ulp (Cephes expf coefficients); see cpu_kernels_avx512.cpp
// for why the SiLU epilogue has to be vectorised.
// exp(x) = 2^n * (1 + z + z^2*P(z)) with z = x - n*ln2, |z| <= ln2/2.
static inline __m256 exp256(__m256 x) {
    const __m256 ln2 = _mm256_set1_ps(0.6931471805599453f);
    x = _mm256_max_ps(_mm256_set1_ps(-87.f), _mm256_min_ps(_mm256_set1_ps(88.f), x));
    const __m256i ni = _mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)));
    const __m256 n = _mm256_cvtepi32_ps(ni);
    const __m256 z = _mm256_fnmadd_ps(n, ln2, x);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 zz = _mm256_mul_ps(z, z);
    p = _mm256_add_ps(_mm256_fmadd_ps(p, zz, z), _mm256_set1_ps(1.f));
    const __m256i ei = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ei));
}

static inline __m256 silu256(__m256 v) {
    const __m256 e = exp256(_mm256_sub_ps(_mm256_setzero_ps(), v));
    const __m256 d = _mm256_add_ps(_mm256_set1_ps(1.f), e);
    // 1/d without vdivps: rcp + two Newton steps gives ~22 bits, enough for fp32 output
    __m256 r = _mm256_rcp_ps(d);
    r = _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.f)));
    r = _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.f)));
    return _mm256_mul_ps(v, r);
}

// 6 oc x 16 j register blocking - the classic AVX2 shape (BLIS calls it 6x16): 12 accumulators
// + 2 A vectors + 1 weight broadcast = 15 of the 16 ymm registers. Every weight broadcast then
// feeds six FMAs instead of four, which is the difference between 1.33 and 1.5 FMA per load.
// Above 6 output channels the accumulators spill and it gets slower, so 8 does not pay here.
template <int ON>
static inline void gemm_tile16(const float* __restrict w, const float* __restrict a_tile, float* __restrict c,
                               int m, int k, const float* __restrict bias, int m0, int j, int act, int a_stride,
                               int ob) {
    __m256 c0[ON], c1[ON];
    for (int i = 0; i < ON; i++) c0[i] = c1[i] = _mm256_setzero_ps();
    const float* ap = a_tile + j;
    for (int kk = 0; kk < k; kk++, ap += a_stride) {
        const __m256 v0 = _mm256_loadu_ps(ap);
        const __m256 v1 = _mm256_loadu_ps(ap + 8);
        for (int i = 0; i < ON; i++) {
            const __m256 wv = _mm256_set1_ps(w[(size_t)(ob + i) * k + kk]);
            c0[i] = _mm256_fmadd_ps(wv, v0, c0[i]);
            c1[i] = _mm256_fmadd_ps(wv, v1, c1[i]);
        }
    }
    for (int i = 0; i < ON; i++) {
        const __m256 bb = _mm256_set1_ps(bias[ob + i]);
        float* row = c + (size_t)(ob + i) * m + m0 + j;
        if (act == 1) {
            _mm256_storeu_ps(row, silu256(_mm256_add_ps(c0[i], bb)));
            _mm256_storeu_ps(row + 8, silu256(_mm256_add_ps(c1[i], bb)));
        } else {
            _mm256_storeu_ps(row, _mm256_add_ps(c0[i], bb));
            _mm256_storeu_ps(row + 8, _mm256_add_ps(c1[i], bb));
        }
    }
}

static inline void gemm_tile16_any(const float* __restrict w, const float* __restrict a_tile, float* __restrict c,
                                   int m, int k, const float* __restrict bias, int m0, int j, int act, int a_stride,
                                   int ob, int on) {
    switch (on) {
        case 1: gemm_tile16<1>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 2: gemm_tile16<2>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 3: gemm_tile16<3>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 4: gemm_tile16<4>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 5: gemm_tile16<5>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        default: gemm_tile16<6>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
    }
}

// Column tile outermost so the k x 16 slice of A is read once and reused by every 6-channel
// block (see the AVX-512 kernel for the measurement that motivated the same order there).
static void gemm_avx2(const float* __restrict w, const float* __restrict a_tile, float* __restrict c, int oc, int m,
                      int k, const float* __restrict bias, int m0, int mn, int act, int a_stride) {
    int j = 0;
    for (; j + 16 <= mn; j += 16) {
        int ob = 0;
        for (; ob + 6 <= oc; ob += 6) gemm_tile16<6>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob);
        if (ob < oc) gemm_tile16_any(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob, oc - ob);
    }
    for (; j + 8 <= mn; j += 8) {
        int ob = 0;
        for (; ob + 4 <= oc; ob += 4) {
            __m256 acc[4];
            for (int i = 0; i < 4; i++) acc[i] = _mm256_setzero_ps();
            const float* ap = a_tile + j;
            for (int kk = 0; kk < k; kk++, ap += a_stride) {
                const __m256 av = _mm256_loadu_ps(ap);
                for (int i = 0; i < 4; i++)
                    acc[i] = _mm256_fmadd_ps(_mm256_set1_ps(w[(size_t)(ob + i) * k + kk]), av, acc[i]);
            }
            for (int i = 0; i < 4; i++) {
                const __m256 bb = _mm256_set1_ps(bias[ob + i]);
                float* row = c + (size_t)(ob + i) * m + m0 + j;
                if (act == 1) {
                    _mm256_storeu_ps(row, silu256(_mm256_add_ps(acc[i], bb)));
                } else {
                    _mm256_storeu_ps(row, _mm256_add_ps(acc[i], bb));
                }
            }
        }
        for (; ob < oc; ob++) {
            __m256 acc0 = _mm256_setzero_ps();
            const float* wp = w + (size_t)ob * k;
            const float* ap = a_tile + j;
            for (int kk = 0; kk < k; kk++, ap += a_stride)
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(wp[kk]), _mm256_loadu_ps(ap), acc0);
            const __m256 bb = _mm256_set1_ps(bias[ob]);
            float* row = c + (size_t)ob * m + m0 + j;
            if (act == 1) {
                _mm256_storeu_ps(row, silu256(_mm256_add_ps(acc0, bb)));
            } else {
                _mm256_storeu_ps(row, _mm256_add_ps(acc0, bb));
            }
        }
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

// Implicit GEMM for AVX2: without this the 3x3 stride-1 layers on a machine without AVX-512
// have to materialise im2col. Same column-outer blocking as above.
template <int ON>
static inline void conv_tile16(const float* __restrict w, const float* __restrict src, const int* __restrict koff,
                               int nk, float* __restrict c, int m, const float* __restrict bias, int ob, int j,
                               int act) {
    __m256 c0[ON], c1[ON];
    for (int i = 0; i < ON; i++) c0[i] = c1[i] = _mm256_setzero_ps();
    for (int kk = 0; kk < nk; kk++) {
        const float* ap = src + koff[kk] + j;
        const __m256 v0 = _mm256_loadu_ps(ap);
        const __m256 v1 = _mm256_loadu_ps(ap + 8);
        for (int i = 0; i < ON; i++) {
            const __m256 wv = _mm256_set1_ps(w[(size_t)(ob + i) * nk + kk]);
            c0[i] = _mm256_fmadd_ps(wv, v0, c0[i]);
            c1[i] = _mm256_fmadd_ps(wv, v1, c1[i]);
        }
    }
    for (int i = 0; i < ON; i++) {
        const __m256 bb = _mm256_set1_ps(bias[ob + i]);
        float* row = c + (size_t)(ob + i) * m + j;
        if (act == 1) {
            _mm256_storeu_ps(row, silu256(_mm256_add_ps(c0[i], bb)));
            _mm256_storeu_ps(row + 8, silu256(_mm256_add_ps(c1[i], bb)));
        } else {
            _mm256_storeu_ps(row, _mm256_add_ps(c0[i], bb));
            _mm256_storeu_ps(row + 8, _mm256_add_ps(c1[i], bb));
        }
    }
}

static inline void conv_tile16_any(const float* __restrict w, const float* __restrict src,
                                   const int* __restrict koff, int nk, float* __restrict c, int m,
                                   const float* __restrict bias, int ob, int j, int on, int act) {
    switch (on) {
        case 1: conv_tile16<1>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 2: conv_tile16<2>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 3: conv_tile16<3>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 4: conv_tile16<4>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 5: conv_tile16<5>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        default: conv_tile16<6>(w, src, koff, nk, c, m, bias, ob, j, act); break;
    }
}

static void conv_gemm_avx2(const float* __restrict w, const float* __restrict src, const int* __restrict koff,
                           int nk, float* __restrict c, int oc, int m, const float* __restrict bias, int mn, int act) {
    int j = 0;
    for (; j + 16 <= mn; j += 16) {
        int ob = 0;
        for (; ob + 6 <= oc; ob += 6) conv_tile16<6>(w, src, koff, nk, c, m, bias, ob, j, act);
        if (ob < oc) conv_tile16_any(w, src, koff, nk, c, m, bias, ob, j, oc - ob, act);
    }
    for (; j + 8 <= mn; j += 8) {
        int ob = 0;
        for (; ob + 4 <= oc; ob += 4) {
            __m256 acc[4];
            for (int i = 0; i < 4; i++) acc[i] = _mm256_setzero_ps();
            for (int kk = 0; kk < nk; kk++) {
                const __m256 av = _mm256_loadu_ps(src + koff[kk] + j);
                for (int i = 0; i < 4; i++)
                    acc[i] = _mm256_fmadd_ps(_mm256_set1_ps(w[(size_t)(ob + i) * nk + kk]), av, acc[i]);
            }
            for (int i = 0; i < 4; i++) {
                const __m256 bb = _mm256_set1_ps(bias[ob + i]);
                float* row = c + (size_t)(ob + i) * m + j;
                if (act == 1) {
                    _mm256_storeu_ps(row, silu256(_mm256_add_ps(acc[i], bb)));
                } else {
                    _mm256_storeu_ps(row, _mm256_add_ps(acc[i], bb));
                }
            }
        }
        for (; ob < oc; ob++) {
            __m256 acc0 = _mm256_setzero_ps();
            const float* wp = w + (size_t)ob * nk;
            for (int kk = 0; kk < nk; kk++)
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(wp[kk]), _mm256_loadu_ps(src + koff[kk] + j), acc0);
            const __m256 bb = _mm256_set1_ps(bias[ob]);
            float* row = c + (size_t)ob * m + j;
            if (act == 1) {
                _mm256_storeu_ps(row, silu256(_mm256_add_ps(acc0, bb)));
            } else {
                _mm256_storeu_ps(row, _mm256_add_ps(acc0, bb));
            }
        }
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

static void silu_inplace_avx2(float* y, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, silu256(_mm256_loadu_ps(y + i)));
    for (; i < n; i++) {
        const float v = y[i];
        y[i] = v / (1.f + std::exp(-v));
    }
}

// ---- Winograd F(4,3) transforms, 8 adjacent x-tiles per vector -------------------------
// Transform coefficients follow ncnn (Copyright 2022 Tencent, BSD-3-Clause).
static inline __m256 w4_mul(__m256 a, float k) { return _mm256_mul_ps(a, _mm256_set1_ps(k)); }

static void wino4_in8_avx2(const float* src, int iw, int ix0, float* v, long long pstride, int jj) {
    // Tile j starts at column ix0 + 4*j; column c of all 8 tiles is gathered at stride 4.
    const __m256i idx = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    __m256 d[6][6];
    for (int r = 0; r < 6; r++) {
        const float* row = src + (long long)r * iw + ix0;
        for (int c = 0; c < 6; c++) d[r][c] = _mm256_i32gather_ps(row + c, idx, 4);
    }
    const float sq2 = 1.4142135623730951f, h2 = 0.7071067811865476f;
    __m256 tmp[6][6];
    for (int c = 0; c < 6; c++) {
        const __m256 d0 = d[0][c], d1 = d[1][c], d2 = d[2][c], d3 = d[3][c], d4 = d[4][c], d5 = d[5][c];
        tmp[0][c] = _mm256_add_ps(_mm256_sub_ps(d0, w4_mul(d2, 2.5f)), d4);
        tmp[1][c] = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(d4, w4_mul(d2, 2.0f)), w4_mul(d1, sq2)), w4_mul(d3, h2));
        tmp[2][c] = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(d4, w4_mul(d3, h2)), w4_mul(d2, 2.0f)), w4_mul(d1, sq2));
        tmp[3][c] = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(d4, w4_mul(d2, 0.5f)), w4_mul(d1, h2)), w4_mul(d3, sq2));
        tmp[4][c] = _mm256_sub_ps(_mm256_add_ps(_mm256_sub_ps(d4, w4_mul(d2, 0.5f)), w4_mul(d1, h2)), w4_mul(d3, sq2));
        tmp[5][c] = _mm256_add_ps(_mm256_sub_ps(d1, w4_mul(d3, 2.5f)), d5);
    }
    for (int r = 0; r < 6; r++) {
        const __m256 a0 = tmp[r][0], a1 = tmp[r][1], a2 = tmp[r][2], a3 = tmp[r][3], a4 = tmp[r][4], a5 = tmp[r][5];
        __m256 o[6];
        o[0] = _mm256_add_ps(_mm256_sub_ps(a0, w4_mul(a2, 2.5f)), a4);
        o[1] = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(a4, w4_mul(a2, 2.0f)), w4_mul(a1, sq2)), w4_mul(a3, h2));
        o[2] = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(a4, w4_mul(a3, h2)), w4_mul(a2, 2.0f)), w4_mul(a1, sq2));
        o[3] = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(a4, w4_mul(a2, 0.5f)), w4_mul(a1, h2)), w4_mul(a3, sq2));
        o[4] = _mm256_sub_ps(_mm256_add_ps(_mm256_sub_ps(a4, w4_mul(a2, 0.5f)), w4_mul(a1, h2)), w4_mul(a3, sq2));
        o[5] = _mm256_add_ps(_mm256_sub_ps(a1, w4_mul(a3, 2.5f)), a5);
        for (int c = 0; c < 6; c++)
            _mm256_storeu_ps(v + (size_t)(r * 6 + c) * pstride + jj, o[c]);
    }
}

static void wino4_out8_avx2(const float* m, long long pstride, long long t, float* y, long long ow, float bias) {
    __m256 mm[6][6];
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++) mm[r][c] = _mm256_loadu_ps(m + (size_t)(r * 6 + c) * pstride + t);
    const float sq2 = 1.4142135623730951f, h2 = 0.7071067811865476f;
    __m256 tmp[4][6];
    for (int c = 0; c < 6; c++) {
        const __m256 a0 = mm[0][c], a1 = mm[1][c], a2 = mm[2][c], a3 = mm[3][c], a4 = mm[4][c], a5 = mm[5][c];
        tmp[0][c] = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), a4);
        tmp[1][c] = _mm256_add_ps(w4_mul(_mm256_sub_ps(a1, a2), h2), w4_mul(_mm256_sub_ps(a3, a4), sq2));
        tmp[2][c] = _mm256_add_ps(w4_mul(_mm256_add_ps(a1, a2), 0.5f), w4_mul(_mm256_add_ps(a3, a4), 2.0f));
        tmp[3][c] = _mm256_add_ps(_mm256_add_ps(w4_mul(_mm256_sub_ps(a1, a2), 0.3535533905932738f),
                                                 w4_mul(_mm256_sub_ps(a3, a4), 2.8284271247461903f)), a5);
    }
    const __m256 bv = _mm256_set1_ps(bias);
    for (int r = 0; r < 4; r++) {
        const __m256 a0 = tmp[r][0], a1 = tmp[r][1], a2 = tmp[r][2], a3 = tmp[r][3], a4 = tmp[r][4], a5 = tmp[r][5];
        const __m256 c0 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), _mm256_add_ps(a4, bv));
        const __m256 c1 = _mm256_add_ps(_mm256_add_ps(w4_mul(_mm256_sub_ps(a1, a2), h2), w4_mul(_mm256_sub_ps(a3, a4), sq2)), bv);
        const __m256 c2 = _mm256_add_ps(_mm256_add_ps(w4_mul(_mm256_add_ps(a1, a2), 0.5f), w4_mul(_mm256_add_ps(a3, a4), 2.0f)), bv);
        const __m256 c3 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(w4_mul(_mm256_sub_ps(a1, a2), 0.3535533905932738f),
                                                                   w4_mul(_mm256_sub_ps(a3, a4), 2.8284271247461903f)), a5), bv);
        const __m256 t0 = _mm256_unpacklo_ps(c0, c1), t1 = _mm256_unpackhi_ps(c0, c1);
        const __m256 t2 = _mm256_unpacklo_ps(c2, c3), t3 = _mm256_unpackhi_ps(c2, c3);
        const __m256 q0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));  // tiles 0,4
        const __m256 q1 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));  // tiles 2,6
        const __m256 q2 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));  // tiles 1,5
        const __m256 q3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));  // tiles 3,7
        float* row = y + (size_t)r * ow;
        _mm_storeu_ps(row + 0,  _mm256_castps256_ps128(q0));
        _mm_storeu_ps(row + 16, _mm256_extractf128_ps(q0, 1));
        _mm_storeu_ps(row + 8,  _mm256_castps256_ps128(q1));
        _mm_storeu_ps(row + 24, _mm256_extractf128_ps(q1, 1));
        _mm_storeu_ps(row + 4,  _mm256_castps256_ps128(q2));
        _mm_storeu_ps(row + 20, _mm256_extractf128_ps(q2, 1));
        _mm_storeu_ps(row + 12, _mm256_castps256_ps128(q3));
        _mm_storeu_ps(row + 28, _mm256_extractf128_ps(q3, 1));
    }
}

const CpuKernels& kernels_avx2() {
    static const CpuKernels k{"avx2", gemm_avx2, silu_inplace_avx2, conv_gemm_avx2, nullptr, nullptr,
                              wino4_in8_avx2, wino4_out8_avx2};
    return k;
}

}  // namespace yolo

#if defined(__clang__)
#pragma clang attribute pop
#endif
