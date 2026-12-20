// cpu_kernels_avx512.cpp - AVX-512F GEMM over 64-wide im2col tiles, fused epilogue
#include "cpu_kernels.h"

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f,avx512bw,fma,avx512vnni"))), apply_to = function)
#endif
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace yolo {

// exp(x) for 16 lanes with ~1 ulp relative error (Cephes expf coefficients).
// The SiLU epilogue runs on *every* conv output element; a scalar std::exp there
// used to cost more than the FMA loop itself on the small-K layers (detection
// heads, 1x1 convs), which is exactly where the CPU backend lagged.
// exp(x) = 2^n * (1 + z + z^2*P(z)) with z = x - n*ln2, |z| <= ln2/2.
static inline __m512 exp512(__m512 x) {
    const __m512 ln2 = _mm512_set1_ps(0.6931471805599453f);
    // keep x inside the representable range; 1 + exp(-v) is what silu needs, so
    // clamping the magnitude only ever saturates a denominator that would overflow
    x = _mm512_max_ps(_mm512_set1_ps(-87.f), _mm512_min_ps(_mm512_set1_ps(88.f), x));
    const __m512i ni = _mm512_cvtps_epi32(_mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)));
    const __m512 n = _mm512_cvtepi32_ps(ni);
    const __m512 z = _mm512_fnmadd_ps(n, ln2, x);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(5.0000001201e-1f));
    const __m512 zz = _mm512_mul_ps(z, z);
    p = _mm512_add_ps(_mm512_fmadd_ps(p, zz, z), _mm512_set1_ps(1.f));
    const __m512i ei = _mm512_slli_epi32(_mm512_add_epi32(ni, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(ei));
}

// x / (1 + exp(-x)); the reciprocal uses rcp14 + one Newton step (~3e-9 relative)
static inline __m512 silu512(__m512 v) {
    const __m512 e = exp512(_mm512_sub_ps(_mm512_setzero_ps(), v));
    const __m512 d = _mm512_add_ps(_mm512_set1_ps(1.f), e);
    __m512 r = _mm512_rcp14_ps(d);
    r = _mm512_mul_ps(r, _mm512_fnmadd_ps(d, r, _mm512_set1_ps(2.f)));
    return _mm512_mul_ps(v, r);
}

// 8 oc x 32 j register blocking. Doubling the j width halves the number of weight
// broadcasts per FMA (8 broadcasts now feed 16 FMAs instead of 8), which is the
// limiting factor in the inner loop: 32 accumulator + 2 A + 8 W vectors = 42 live
// values, so the 32-wide path is used only when the full 8 oc are available.
static void gemm_avx512(const float* __restrict w, const float* __restrict a_tile, float* __restrict c, int oc, int m,
                        int k, const float* __restrict bias, int m0, int mn, int act, int a_stride) {
    for (int ob = 0; ob < oc; ob += 8) {
        const int on = (oc - ob) < 8 ? (oc - ob) : 8;
        const __m512 b0 = _mm512_set1_ps(bias[ob + 0]);
        const __m512 b1 = on > 1 ? _mm512_set1_ps(bias[ob + 1]) : b0;
        const __m512 b2 = on > 2 ? _mm512_set1_ps(bias[ob + 2]) : b0;
        const __m512 b3 = on > 3 ? _mm512_set1_ps(bias[ob + 3]) : b0;
        const __m512 b4 = on > 4 ? _mm512_set1_ps(bias[ob + 4]) : b0;
        const __m512 b5 = on > 5 ? _mm512_set1_ps(bias[ob + 5]) : b0;
        const __m512 b6 = on > 6 ? _mm512_set1_ps(bias[ob + 6]) : b0;
        const __m512 b7 = on > 7 ? _mm512_set1_ps(bias[ob + 7]) : b0;
        const __m512 bs[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
        int j = 0;
        // wide path: 8 oc x 32 j
        if (on == 8) {
            for (; j + 32 <= mn; j += 32) {
                __m512 c0[8], c1[8];
                for (int i = 0; i < 8; i++) c0[i] = c1[i] = _mm512_setzero_ps();
                const float* ap = a_tile + j;
                for (int kk = 0; kk < k; kk++, ap += a_stride) {
                    const __m512 v0 = _mm512_loadu_ps(ap);
                    const __m512 v1 = _mm512_loadu_ps(ap + 16);
                    const float* wk = w + (size_t)ob * k + kk;
                    for (int i = 0; i < 8; i++) {
                        const __m512 wv = _mm512_set1_ps(wk[(size_t)i * k]);
                        c0[i] = _mm512_fmadd_ps(wv, v0, c0[i]);
                        c1[i] = _mm512_fmadd_ps(wv, v1, c1[i]);
                    }
                }
                float* cp = c + (size_t)ob * m + m0 + j;
                for (int i = 0; i < 8; i++) {
                    float* row = cp + (size_t)i * m;
                    if (act == 1) {
                        _mm512_storeu_ps(row, silu512(_mm512_add_ps(c0[i], bs[i])));
                        _mm512_storeu_ps(row + 16, silu512(_mm512_add_ps(c1[i], bs[i])));
                    } else {
                        _mm512_storeu_ps(row, _mm512_add_ps(c0[i], bs[i]));
                        _mm512_storeu_ps(row + 16, _mm512_add_ps(c1[i], bs[i]));
                    }
                }
            }
        }
        for (; j + 16 <= mn; j += 16) {
            __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
            __m512 acc4 = acc0, acc5 = acc0, acc6 = acc0, acc7 = acc0;
            const float* wp0 = w + (size_t)(ob + 0) * k;
            const float* wp1 = w + (size_t)(ob + (on > 1 ? 1 : 0)) * k;
            const float* wp2 = w + (size_t)(ob + (on > 2 ? 2 : 0)) * k;
            const float* wp3 = w + (size_t)(ob + (on > 3 ? 3 : 0)) * k;
            const float* wp4 = w + (size_t)(ob + (on > 4 ? 4 : 0)) * k;
            const float* wp5 = w + (size_t)(ob + (on > 5 ? 5 : 0)) * k;
            const float* wp6 = w + (size_t)(ob + (on > 6 ? 6 : 0)) * k;
            const float* wp7 = w + (size_t)(ob + (on > 7 ? 7 : 0)) * k;
            const float* ap = a_tile + j;
            for (int kk = 0; kk < k; kk++, ap += a_stride) {
                const __m512 av = _mm512_loadu_ps(ap);
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(wp0[kk]), av, acc0);
                if (on > 1) acc1 = _mm512_fmadd_ps(_mm512_set1_ps(wp1[kk]), av, acc1);
                if (on > 2) acc2 = _mm512_fmadd_ps(_mm512_set1_ps(wp2[kk]), av, acc2);
                if (on > 3) acc3 = _mm512_fmadd_ps(_mm512_set1_ps(wp3[kk]), av, acc3);
                if (on > 4) acc4 = _mm512_fmadd_ps(_mm512_set1_ps(wp4[kk]), av, acc4);
                if (on > 5) acc5 = _mm512_fmadd_ps(_mm512_set1_ps(wp5[kk]), av, acc5);
                if (on > 6) acc6 = _mm512_fmadd_ps(_mm512_set1_ps(wp6[kk]), av, acc6);
                if (on > 7) acc7 = _mm512_fmadd_ps(_mm512_set1_ps(wp7[kk]), av, acc7);
            }
            float* c0 = c + (size_t)(ob + 0) * m + m0 + j;
            if (act == 1) {
                _mm512_storeu_ps(c0, silu512(_mm512_add_ps(acc0, b0)));
                if (on > 1) _mm512_storeu_ps(c0 + m, silu512(_mm512_add_ps(acc1, b1)));
                if (on > 2) _mm512_storeu_ps(c0 + 2 * m, silu512(_mm512_add_ps(acc2, b2)));
                if (on > 3) _mm512_storeu_ps(c0 + 3 * m, silu512(_mm512_add_ps(acc3, b3)));
                if (on > 4) _mm512_storeu_ps(c0 + 4 * m, silu512(_mm512_add_ps(acc4, b4)));
                if (on > 5) _mm512_storeu_ps(c0 + 5 * m, silu512(_mm512_add_ps(acc5, b5)));
                if (on > 6) _mm512_storeu_ps(c0 + 6 * m, silu512(_mm512_add_ps(acc6, b6)));
                if (on > 7) _mm512_storeu_ps(c0 + 7 * m, silu512(_mm512_add_ps(acc7, b7)));
            } else {
                _mm512_storeu_ps(c0, _mm512_add_ps(acc0, b0));
                if (on > 1) _mm512_storeu_ps(c0 + m, _mm512_add_ps(acc1, b1));
                if (on > 2) _mm512_storeu_ps(c0 + 2 * m, _mm512_add_ps(acc2, b2));
                if (on > 3) _mm512_storeu_ps(c0 + 3 * m, _mm512_add_ps(acc3, b3));
                if (on > 4) _mm512_storeu_ps(c0 + 4 * m, _mm512_add_ps(acc4, b4));
                if (on > 5) _mm512_storeu_ps(c0 + 5 * m, _mm512_add_ps(acc5, b5));
                if (on > 6) _mm512_storeu_ps(c0 + 6 * m, _mm512_add_ps(acc6, b6));
                if (on > 7) _mm512_storeu_ps(c0 + 7 * m, _mm512_add_ps(acc7, b7));
            }
        }
        if (j < mn) {
            // Masked sub-16-lane tail. Keep separate multiply/add here so the rounding stays
            // identical to the scalar tail used by the other ISA kernels and pre-tail code.
            const int lanes = mn - j;
            const __mmask16 mask = (__mmask16)((1u << lanes) - 1u);
            __m512 acc[8];
            for (int i = 0; i < 8; i++) acc[i] = _mm512_setzero_ps();
            const float* ap = a_tile + j;
            for (int kk = 0; kk < k; kk++, ap += a_stride) {
                const __m512 av = _mm512_maskz_loadu_ps(mask, ap);
                for (int i = 0; i < on; i++) {
                    const __m512 wv = _mm512_set1_ps(w[(size_t)(ob + i) * k + kk]);
                    acc[i] = _mm512_add_ps(acc[i], _mm512_mul_ps(wv, av));
                }
            }
            for (int i = 0; i < on; i++) {
                __m512 v = _mm512_add_ps(acc[i], bs[i]);
                if (act == 1) v = silu512(v);
                _mm512_mask_storeu_ps(c + (size_t)(ob + i) * m + m0 + j, mask, v);
            }
        }
    }
}

// Implicit GEMM: same 8 oc x 32 j micro-kernel, but the A rows come from a per-layer offset
// table instead of a materialised im2col buffer. One extra load per k step buys us the entire
// im2col write+read traffic back; everything else (blocking, epilogue) is identical.
//
// Block order matters more than the micro-kernel here: the k x 32 slice of A for one column
// tile is what every output-channel block multiplies, so the column loop has to be OUTERMOST.
// With the channel block outside (the obvious order) that slice was streamed oc/8 times per
// inference - for 22.Detect.cv3.0.0 (K=576, M=6400, oc=80) that is 140 MB of A traffic instead
// of 14 MB, and it is why the backend stopped scaling past ~12 threads.
template <int ON>
static inline void conv_tile32(const float* __restrict w, const float* __restrict src,
                               const int* __restrict koff, int nk, float* __restrict c, int m,
                               const float* __restrict bias, int ob, int j, int act) {
    __m512 c0[ON], c1[ON];
    for (int i = 0; i < ON; i++) c0[i] = c1[i] = _mm512_setzero_ps();
    for (int kk = 0; kk < nk; kk++) {
        const float* ap = src + koff[kk] + j;
        const __m512 v0 = _mm512_loadu_ps(ap);
        const __m512 v1 = _mm512_loadu_ps(ap + 16);
        for (int i = 0; i < ON; i++) {
            const __m512 wv = _mm512_set1_ps(w[(size_t)(ob + i) * nk + kk]);
            c0[i] = _mm512_fmadd_ps(wv, v0, c0[i]);
            c1[i] = _mm512_fmadd_ps(wv, v1, c1[i]);
        }
    }
    for (int i = 0; i < ON; i++) {
        const __m512 bb = _mm512_set1_ps(bias[ob + i]);
        float* row = c + (size_t)(ob + i) * m + j;
        if (act == 1) {
            _mm512_storeu_ps(row, silu512(_mm512_add_ps(c0[i], bb)));
            _mm512_storeu_ps(row + 16, silu512(_mm512_add_ps(c1[i], bb)));
        } else {
            _mm512_storeu_ps(row, _mm512_add_ps(c0[i], bb));
            _mm512_storeu_ps(row + 16, _mm512_add_ps(c1[i], bb));
        }
    }
}

static inline void conv_tile32_any(const float* __restrict w, const float* __restrict src,
                                   const int* __restrict koff, int nk, float* __restrict c, int m,
                                   const float* __restrict bias, int ob, int j, int on, int act) {
    switch (on) {
        case 1: conv_tile32<1>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 2: conv_tile32<2>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 3: conv_tile32<3>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 4: conv_tile32<4>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 5: conv_tile32<5>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 6: conv_tile32<6>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 7: conv_tile32<7>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        default: conv_tile32<8>(w, src, koff, nk, c, m, bias, ob, j, act); break;
    }
}

static void conv_gemm_avx512(const float* __restrict w, const float* __restrict src, const int* __restrict koff,
                             int nk, float* __restrict c, int oc, int m, const float* __restrict bias, int mn,
                             int act) {
    int j = 0;
    for (; j + 32 <= mn; j += 32) {
        int ob = 0;
        for (; ob + 8 <= oc; ob += 8) conv_tile32<8>(w, src, koff, nk, c, m, bias, ob, j, act);
        if (ob < oc) conv_tile32_any(w, src, koff, nk, c, m, bias, ob, j, oc - ob, act);
    }

    for (; j + 16 <= mn; j += 16) {
        int ob = 0;
        for (; ob + 8 <= oc; ob += 8) {
            __m512 acc[8];
            for (int i = 0; i < 8; i++) acc[i] = _mm512_setzero_ps();
            for (int kk = 0; kk < nk; kk++) {
                const __m512 av = _mm512_loadu_ps(src + koff[kk] + j);
                for (int i = 0; i < 8; i++)
                    acc[i] = _mm512_fmadd_ps(_mm512_set1_ps(w[(size_t)(ob + i) * nk + kk]), av, acc[i]);
            }
            for (int i = 0; i < 8; i++) {
                const __m512 bb = _mm512_set1_ps(bias[ob + i]);
                float* row = c + (size_t)(ob + i) * m + j;
                if (act == 1) {
                    _mm512_storeu_ps(row, silu512(_mm512_add_ps(acc[i], bb)));
                } else {
                    _mm512_storeu_ps(row, _mm512_add_ps(acc[i], bb));
                }
            }
        }
        for (; ob < oc; ob++) {
            __m512 acc0 = _mm512_setzero_ps();
            const float* wp = w + (size_t)ob * nk;
            for (int kk = 0; kk < nk; kk++)
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(wp[kk]), _mm512_loadu_ps(src + koff[kk] + j), acc0);
            const __m512 bb = _mm512_set1_ps(bias[ob]);
            float* row = c + (size_t)ob * m + j;
            if (act == 1) {
                _mm512_storeu_ps(row, silu512(_mm512_add_ps(acc0, bb)));
            } else {
                _mm512_storeu_ps(row, _mm512_add_ps(acc0, bb));
            }
        }
    }

    if (j < mn) {
        // Widths such as 40 and 20 leave an 8- or 4-lane tail after the 32/16-wide loops.
        // Masked AVX-512 lets the implicit path handle them without the scalar tail that
        // previously forced the entire 40x40/20x20 layers back to materialised im2col.
        const int lanes = mn - j;
        const __mmask16 mask = (__mmask16)((1u << lanes) - 1u);
        int ob = 0;
        for (; ob + 8 <= oc; ob += 8) {
            __m512 acc[8];
            for (int i = 0; i < 8; i++) acc[i] = _mm512_setzero_ps();
            for (int kk = 0; kk < nk; kk++) {
                const __m512 av = _mm512_maskz_loadu_ps(mask, src + koff[kk] + j);
                for (int i = 0; i < 8; i++)
                    acc[i] = _mm512_fmadd_ps(_mm512_set1_ps(w[(size_t)(ob + i) * nk + kk]), av, acc[i]);
            }
            for (int i = 0; i < 8; i++) {
                const __m512 bb = _mm512_set1_ps(bias[ob + i]);
                __m512 v = _mm512_add_ps(acc[i], bb);
                if (act == 1) v = silu512(v);
                _mm512_mask_storeu_ps(c + (size_t)(ob + i) * m + j, mask, v);
            }
        }
        for (; ob < oc; ob++) {
            __m512 acc0 = _mm512_setzero_ps();
            const float* wp = w + (size_t)ob * nk;
            for (int kk = 0; kk < nk; kk++)
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(wp[kk]), _mm512_maskz_loadu_ps(mask, src + koff[kk] + j), acc0);
            __m512 v = _mm512_add_ps(acc0, _mm512_set1_ps(bias[ob]));
            if (act == 1) v = silu512(v);
            _mm512_mask_storeu_ps(c + (size_t)ob * m + j, mask, v);
        }
    }
}

static void silu_inplace_avx512(float* y, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) _mm512_storeu_ps(y + i, silu512(_mm512_loadu_ps(y + i)));
    for (; i < n; i++) {
        const float v = y[i];
        y[i] = v / (1.f + std::exp(-v));
    }
}

// ---- Winograd transforms -------------------------------------------------
// The vector axis is the *tile*, not the channel: for a fixed (row, column) tap of the
// 4x4 window, consecutive tiles are a stride-2 slice of the image row, so 32 contiguous
// floats (two zmm loads) + one permute give all 16 lanes. That turns the transform from
// ~64 scalar ops per tile into ~8 vector ops, which is what makes F(2x3) pay off.
static void wino_in16_avx512(const float* src, int iw, int ix0, float* v, long long pstride, int jj) {
    const __m512i even = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    __m512 d[4][4];
    for (int r = 0; r < 4; r++) {
        const float* row = src + (size_t)r * iw + ix0;
        for (int c = 0; c < 4; c++) {
            const __m512 lo = _mm512_loadu_ps(row + c);
            const __m512 hi = _mm512_loadu_ps(row + c + 16);
            d[r][c] = _mm512_permutex2var_ps(lo, even, hi);
        }
    }
    __m512 u[4][4];
    for (int c = 0; c < 4; c++) {
        u[0][c] = _mm512_sub_ps(d[0][c], d[2][c]);
        u[1][c] = _mm512_add_ps(d[1][c], d[2][c]);
        u[2][c] = _mm512_sub_ps(d[2][c], d[1][c]);
        u[3][c] = _mm512_sub_ps(d[1][c], d[3][c]);
    }
    for (int r = 0; r < 4; r++) {
        const __m512 a0 = u[r][0], a1 = u[r][1], a2 = u[r][2], a3 = u[r][3];
        float* base = v + (size_t)(r * 4) * pstride + jj;
        _mm512_storeu_ps(base + 0 * pstride, _mm512_sub_ps(a0, a2));
        _mm512_storeu_ps(base + 1 * pstride, _mm512_add_ps(a1, a2));
        _mm512_storeu_ps(base + 2 * pstride, _mm512_sub_ps(a2, a1));
        _mm512_storeu_ps(base + 3 * pstride, _mm512_sub_ps(a1, a3));
    }
}

static void wino_out16_avx512(const float* m, long long pstride, long long t, float* y, long long ow,
                              float bias) {
    __m512 mm[16];
    for (int p = 0; p < 16; p++) mm[p] = _mm512_loadu_ps(m + (size_t)p * pstride + t);
    __m512 tmp[4][2];
    for (int r = 0; r < 4; r++) {
        tmp[r][0] = _mm512_add_ps(_mm512_add_ps(mm[r * 4 + 0], mm[r * 4 + 1]), mm[r * 4 + 2]);
        tmp[r][1] = _mm512_sub_ps(_mm512_sub_ps(mm[r * 4 + 1], mm[r * 4 + 2]), mm[r * 4 + 3]);
    }
    const __m512 bb = _mm512_set1_ps(bias);
    // even pixels -> y[j], odd pixels -> y[j+1]; two permutes build 32 contiguous floats
    const __m512i il = _mm512_set_epi32(23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
    const __m512i ih = _mm512_set_epi32(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8);
    for (int dy = 0; dy < 2; dy++) {
        __m512 r0, r1;
        if (dy == 0) {
            r0 = _mm512_add_ps(_mm512_add_ps(tmp[0][0], tmp[1][0]), tmp[2][0]);
            r1 = _mm512_add_ps(_mm512_add_ps(tmp[0][1], tmp[1][1]), tmp[2][1]);
        } else {
            r0 = _mm512_sub_ps(_mm512_sub_ps(tmp[1][0], tmp[2][0]), tmp[3][0]);
            r1 = _mm512_sub_ps(_mm512_sub_ps(tmp[1][1], tmp[2][1]), tmp[3][1]);
        }
        r0 = _mm512_add_ps(r0, bb);
        r1 = _mm512_add_ps(r1, bb);
        float* dst = y + (size_t)dy * ow;
        _mm512_storeu_ps(dst, _mm512_permutex2var_ps(r0, il, r1));
        _mm512_storeu_ps(dst + 16, _mm512_permutex2var_ps(r0, ih, r1));
    }
}

// Row-major attention GEMM. The scalar backend uses separate multiply/add (SSE2 has no FMA),
// so keep the same rounding here instead of contracting to FMA: the result is bitwise equal
// to the previous reference implementation while processing 8 rows x 32 columns per tile.
template <int NR>
static inline void matmul_rows_fixed(const float* __restrict a, const float* __restrict b, float* __restrict c,
                                     int K, int N, int i0) {
    int j = 0;
    for (; j + 32 <= N; j += 32) {
        __m512 c0[NR], c1[NR];
        for (int r = 0; r < NR; r++) c0[r] = c1[r] = _mm512_setzero_ps();
        for (int kk = 0; kk < K; kk++) {
            const float* brow = b + (size_t)kk * N + j;
            const __m512 b0 = _mm512_loadu_ps(brow);
            const __m512 b1 = _mm512_loadu_ps(brow + 16);
            for (int r = 0; r < NR; r++) {
                const __m512 av = _mm512_set1_ps(a[(size_t)(i0 + r) * K + kk]);
                c0[r] = _mm512_add_ps(c0[r], _mm512_mul_ps(av, b0));
                c1[r] = _mm512_add_ps(c1[r], _mm512_mul_ps(av, b1));
            }
        }
        for (int r = 0; r < NR; r++) {
            float* crow = c + (size_t)(i0 + r) * N + j;
            _mm512_storeu_ps(crow, c0[r]);
            _mm512_storeu_ps(crow + 16, c1[r]);
        }
    }
    for (; j + 16 <= N; j += 16) {
        __m512 acc[NR];
        for (int r = 0; r < NR; r++) acc[r] = _mm512_setzero_ps();
        for (int kk = 0; kk < K; kk++) {
            const __m512 bv = _mm512_loadu_ps(b + (size_t)kk * N + j);
            for (int r = 0; r < NR; r++) {
                const __m512 av = _mm512_set1_ps(a[(size_t)(i0 + r) * K + kk]);
                acc[r] = _mm512_add_ps(acc[r], _mm512_mul_ps(av, bv));
            }
        }
        for (int r = 0; r < NR; r++) _mm512_storeu_ps(c + (size_t)(i0 + r) * N + j, acc[r]);
    }
    if (j < N) {
        const int lanes = N - j;
        const __mmask16 mask = (__mmask16)((1u << lanes) - 1u);
        __m512 acc[NR];
        for (int r = 0; r < NR; r++) acc[r] = _mm512_setzero_ps();
        for (int kk = 0; kk < K; kk++) {
            const __m512 bv = _mm512_maskz_loadu_ps(mask, b + (size_t)kk * N + j);
            for (int r = 0; r < NR; r++) {
                const __m512 av = _mm512_set1_ps(a[(size_t)(i0 + r) * K + kk]);
                acc[r] = _mm512_add_ps(acc[r], _mm512_mul_ps(av, bv));
            }
        }
        for (int r = 0; r < NR; r++)
            _mm512_mask_storeu_ps(c + (size_t)(i0 + r) * N + j, mask, acc[r]);
    }
}

static void matmul_rows_avx512(const float* a, const float* b, float* c, int M, int K, int N, int i0, int i1) {
    (void)M;
    for (int i = i0; i < i1; i += 8) {
        const int nr = (i1 - i) < 8 ? (i1 - i) : 8;
        switch (nr) {
            case 1: matmul_rows_fixed<1>(a, b, c, K, N, i); break;
            case 2: matmul_rows_fixed<2>(a, b, c, K, N, i); break;
            case 3: matmul_rows_fixed<3>(a, b, c, K, N, i); break;
            case 4: matmul_rows_fixed<4>(a, b, c, K, N, i); break;
            case 5: matmul_rows_fixed<5>(a, b, c, K, N, i); break;
            case 6: matmul_rows_fixed<6>(a, b, c, K, N, i); break;
            case 7: matmul_rows_fixed<7>(a, b, c, K, N, i); break;
            default: matmul_rows_fixed<8>(a, b, c, K, N, i); break;
        }
    }
}

static void deinterleave_row_avx512(const float* src, int iw, float* pe, float* po, int nh) {
    if (nh <= 0) return;
    pe[0] = 0.f;
    po[0] = 0.f;
    const int entries = std::min((iw + 1) / 2, nh - 1);  // i = 1..entries may contain data
    const int full_pairs = std::min(iw / 2, entries);
    const __m512i ev = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i od = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    int p = 0;
    for (; p + 16 <= full_pairs; p += 16) {
        const float* s = src + 2 * p;
        const __m512 lo = _mm512_loadu_ps(s);
        const __m512 hi = _mm512_loadu_ps(s + 16);
        _mm512_storeu_ps(pe + 1 + p, _mm512_permutex2var_ps(lo, ev, hi));
        _mm512_storeu_ps(po + 1 + p, _mm512_permutex2var_ps(lo, od, hi));
    }
    for (; p < full_pairs; p++) {
        pe[1 + p] = src[2 * p];
        po[1 + p] = src[2 * p + 1];
    }
    // An odd input width has one final even sample without a partner.
    if (entries > full_pairs) {
        pe[1 + full_pairs] = src[2 * full_pairs];
        po[1 + full_pairs] = 0.f;
    }
    for (int i = 1 + entries; i < nh; i++) pe[i] = po[i] = 0.f;
}

// Depthwise 3x3, stride 1, padding 1. Keep the scalar reference's tap order and separate
// multiply/add (so act=0 is bitwise identical), but evaluate 16 horizontal outputs at once.
template <bool FULL>
static inline __m512 dw3x3_vec(const float* r0, const float* r1, const float* r2, int x, const float* w,
                               float bias, __mmask16 mask) {
    auto ld = [&](const float* p) -> __m512 {
        return FULL ? _mm512_loadu_ps(p) : _mm512_maskz_loadu_ps(mask, p);
    };
    __m512 acc = _mm512_set1_ps(bias);
    if (r0) {
        acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_set1_ps(w[0]), ld(r0 + x - 1)));
        acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_set1_ps(w[1]), ld(r0 + x)));
        acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_set1_ps(w[2]), ld(r0 + x + 1)));
    }
    if (r1) {
        acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_set1_ps(w[3]), ld(r1 + x - 1)));
        acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_set1_ps(w[4]), ld(r1 + x)));
        acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_set1_ps(w[5]), ld(r1 + x + 1)));
    }
    if (r2) {
        acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_set1_ps(w[6]), ld(r2 + x - 1)));
        acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_set1_ps(w[7]), ld(r2 + x)));
        acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_set1_ps(w[8]), ld(r2 + x + 1)));
    }
    return acc;
}

static void dw3x3_channel_avx512(const float* x, const float* w9, float bias, float* y, int H, int W, int act) {
    auto scalar_pixel = [&](const float* r0, const float* r1, const float* r2, int ox) -> float {
        float s = bias;
        const float* rows[3] = {r0, r1, r2};
        for (int ky = 0; ky < 3; ky++) {
            if (!rows[ky]) continue;
            const float* row = rows[ky];
            for (int kx = 0; kx < 3; kx++) {
                const int ix = ox + kx - 1;
                if (ix >= 0 && ix < W) s += row[ix] * w9[ky * 3 + kx];
            }
        }
        if (act == 1) s = s / (1.f + std::exp(-s));
        return s;
    };
    for (int oy = 0; oy < H; oy++) {
        const float* r0 = oy > 0 ? x + (size_t)(oy - 1) * W : nullptr;
        const float* r1 = x + (size_t)oy * W;
        const float* r2 = oy + 1 < H ? x + (size_t)(oy + 1) * W : nullptr;
        float* dst = y + (size_t)oy * W;
        if (W < 3) {
            for (int ox = 0; ox < W; ox++) dst[ox] = scalar_pixel(r0, r1, r2, ox);
            continue;
        }
        dst[0] = scalar_pixel(r0, r1, r2, 0);
        int ox = 1;
        for (; ox + 16 <= W - 1; ox += 16) {
            __m512 v = dw3x3_vec<true>(r0, r1, r2, ox, w9, bias, (__mmask16)0xffff);
            if (act == 1) v = silu512(v);
            _mm512_storeu_ps(dst + ox, v);
        }
        if (ox < W - 1) {
            const int lanes = W - 1 - ox;
            const __mmask16 mask = (__mmask16)((1u << lanes) - 1u);
            __m512 v = dw3x3_vec<false>(r0, r1, r2, ox, w9, bias, mask);
            if (act == 1) v = silu512(v);
            _mm512_mask_storeu_ps(dst + ox, mask, v);
        }
        dst[W - 1] = scalar_pixel(r0, r1, r2, W - 1);
    }
}

const CpuKernels& kernels_avx512() {
    static const CpuKernels k{"avx512", gemm_avx512, silu_inplace_avx512, conv_gemm_avx512, wino_in16_avx512,
                              wino_out16_avx512, matmul_rows_avx512, true, deinterleave_row_avx512,
                              dw3x3_channel_avx512};
    return k;
}

}  // namespace yolo

#if defined(__clang__)
#pragma clang attribute pop
#endif
