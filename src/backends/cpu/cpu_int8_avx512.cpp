// cpu_int8_avx512.cpp - AVX-512 VNNI kernel for the experimental CPU INT8 backend.
//
// VPDPBUSD accumulates four UINT8 x INT8 products into each INT32 lane.  Activations are
// packed as 16 outputs by four k values, weights are broadcast as four k values, and each
// instruction therefore advances 16 independent output columns by four reduction steps.
#include "backends/cpu/cpu_int8_avx512.h"

#include <immintrin.h>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <limits>

namespace yolo {

void cpu_int8_minmax_avx512(const float* x, int64_t n, float* mn, float* mx) {
    __m512 vmin = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    __m512 vmax = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_loadu_ps(x + i);
        vmin = _mm512_min_ps(vmin, v);
        vmax = _mm512_max_ps(vmax, v);
    }
    alignas(64) float lo[16], hi[16];
    _mm512_store_ps(lo, vmin);
    _mm512_store_ps(hi, vmax);
    float a = lo[0], b = hi[0];
    for (int j = 1; j < 16; j++) {
        a = std::min(a, lo[j]);
        b = std::max(b, hi[j]);
    }
    for (; i < n; i++) {
        a = std::min(a, x[i]);
        b = std::max(b, x[i]);
    }
    *mn = a;
    *mx = b;
}

void cpu_int8_quant_avx512(const float* x, uint8_t* q, int64_t n, float inv_scale, float zero) {
    const __m512 vinv = _mm512_set1_ps(inv_scale);
    const __m512 vzp = _mm512_set1_ps(zero);
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i v255 = _mm512_set1_epi32(255);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinv), vzp);
        const __m512i iv = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(v), vzero), v255);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q + i), _mm512_cvtepi32_epi8(iv));
    }
    for (; i < n; i++) {
        const float v = x[i] * inv_scale + zero;
        const int qv = (int)std::nearbyintf(v);
        q[i] = (uint8_t)std::max(0, std::min(255, qv));
    }
}

void cpu_int8_dot_vnni(const uint8_t* col, int kpad, int mpad, const int8_t* w, int32_t* out) {
    const int mb_count = mpad / 16;
    for (int mb = 0; mb < mb_count; mb++) {
        __m512i acc = _mm512_setzero_si512();
        for (int kb = 0; kb < kpad / 4; kb++) {
            int32_t w4 = 0;
            std::memcpy(&w4, w + kb * 4, sizeof(w4));
            const __m512i wv = _mm512_set1_epi32(w4);
            const uint8_t* a = col + ((size_t)mb * (kpad / 4) + kb) * 64;
            acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512(a), wv);
        }
        _mm512_storeu_si512(out + mb * 16, acc);
    }
}

template <int U>
static void dot_vnni_u(const uint8_t* col, int kpad, int mpad, const int8_t* const* w,
                       int32_t* const* out) {
    const int mb_count = mpad / 16;
    const int kb_count = kpad / 4;
    for (int mb = 0; mb < mb_count; mb++) {
        __m512i acc[U];
        for (int t = 0; t < U; t++) acc[t] = _mm512_setzero_si512();
        for (int kb = 0; kb < kb_count; kb++) {
            const uint8_t* a = col + ((size_t)mb * kb_count + kb) * 64;
            const __m512i av = _mm512_loadu_si512(a);
            for (int t = 0; t < U; t++) {
                int32_t w4 = 0;
                std::memcpy(&w4, w[t] + kb * 4, sizeof(w4));
                acc[t] = _mm512_dpbusd_epi32(acc[t], av, _mm512_set1_epi32(w4));
            }
        }
        for (int t = 0; t < U; t++) _mm512_storeu_si512(out[t] + mb * 16, acc[t]);
    }
}

void cpu_int8_dot_vnni2(const uint8_t* col, int kpad, int mpad, const int8_t* const* w, int32_t* const* out) {
    dot_vnni_u<2>(col, kpad, mpad, w, out);
}
void cpu_int8_dot_vnni4(const uint8_t* col, int kpad, int mpad, const int8_t* const* w, int32_t* const* out) {
    dot_vnni_u<4>(col, kpad, mpad, w, out);
}
void cpu_int8_dot_vnni8(const uint8_t* col, int kpad, int mpad, const int8_t* const* w, int32_t* const* out) {
    dot_vnni_u<8>(col, kpad, mpad, w, out);
}
void cpu_int8_dot_vnni16(const uint8_t* col, int kpad, int mpad, const int8_t* const* w, int32_t* const* out) {
    dot_vnni_u<16>(col, kpad, mpad, w, out);
}

void cpu_int8_conv3x3_vnni(const uint8_t* qpad, int in_h, int in_w, int out_h, int out_w,
                           int stride, int c, int oc, const int8_t* w3, int32_t* out,
                           int tile_begin, int tile_end) {
    const int m_count = out_h * out_w;
    const int row_stride = in_w + 4;
    const int plane = (in_h + 2) * row_stride;
    const int blocks = (oc + 15) / 16;
    const int k_terms = c * 3;
    for (int tile = tile_begin; tile < tile_end; tile++) {
        int m[8], oy[8], ox[8];
        int valid = 0;
        for (int t = 0; t < 8; t++) {
            m[t] = tile * 8 + t;
            if (m[t] < m_count) {
                oy[t] = m[t] / out_w;
                ox[t] = m[t] - oy[t] * out_w;
                valid++;
            }
        }
        auto store_block = [&](int ob, __m512i acc[8]) {
            alignas(64) int32_t tmp[8][16];
            for (int t = 0; t < valid; t++) _mm512_store_si512(tmp[t], acc[t]);
            for (int t = 0; t < valid; t++) {
                for (int lane = 0; lane < 16; lane++) {
                    const int o = ob * 16 + lane;
                    if (o < oc) out[(size_t)o * m_count + m[t]] = tmp[t][lane];
                }
            }
        };
        int ob = 0;
        for (; ob + 1 < blocks; ob += 2) {
            __m512i a0[8], a1[8];
            for (int t = 0; t < 8; t++) {
                a0[t] = _mm512_setzero_si512();
                a1[t] = _mm512_setzero_si512();
            }
            for (int term = 0; term < k_terms; term++) {
                const int ic = term / 3, ky = term - ic * 3;
                const __m512i w0 = _mm512_loadu_si512(
                    w3 + ((size_t)ob * (size_t)k_terms + (size_t)term) * 64);
                const __m512i w1v = _mm512_loadu_si512(
                    w3 + ((size_t)(ob + 1) * (size_t)k_terms + (size_t)term) * 64);
                const uint8_t* src = qpad + (size_t)ic * plane + (size_t)ky * row_stride;
                for (int t = 0; t < valid; t++) {
                    uint32_t a4 = 0;
                    std::memcpy(&a4, src + (size_t)(oy[t] * stride) * row_stride +
                                            (size_t)(ox[t] * stride), sizeof(a4));
                    const __m512i av = _mm512_set1_epi32((int32_t)a4);
                    a0[t] = _mm512_dpbusd_epi32(a0[t], av, w0);
                    a1[t] = _mm512_dpbusd_epi32(a1[t], av, w1v);
                }
            }
            store_block(ob, a0);
            store_block(ob + 1, a1);
        }
        if (ob < blocks) {
            __m512i acc[8];
            for (int t = 0; t < 8; t++) acc[t] = _mm512_setzero_si512();
            for (int term = 0; term < k_terms; term++) {
                const int ic = term / 3, ky = term - ic * 3;
                const __m512i wb = _mm512_loadu_si512(
                    w3 + ((size_t)ob * (size_t)k_terms + (size_t)term) * 64);
                const uint8_t* src = qpad + (size_t)ic * plane + (size_t)ky * row_stride;
                for (int t = 0; t < valid; t++) {
                    uint32_t a4 = 0;
                    std::memcpy(&a4, src + (size_t)(oy[t] * stride) * row_stride +
                                            (size_t)(ox[t] * stride), sizeof(a4));
                    acc[t] = _mm512_dpbusd_epi32(acc[t], _mm512_set1_epi32((int32_t)a4), wb);
                }
            }
            store_block(ob, acc);
        }
    }
}

void cpu_int8_conv1x1_vnni(const uint8_t* qx, int c, int m_count, int oc,
                           const int8_t* w1, int32_t* out, int tile_begin, int tile_end) {
    const int blocks = (oc + 15) / 16;
    const int kb_count = (c + 3) / 4;
    for (int tile = tile_begin; tile < tile_end; tile++) {
        int m[8];
        int valid = 0;
        for (int t = 0; t < 8; t++) {
            m[t] = tile * 8 + t;
            if (m[t] < m_count) valid++;
        }
        auto store_block = [&](int ob, __m512i acc[8]) {
            alignas(64) int32_t tmp[8][16];
            for (int t = 0; t < valid; t++) _mm512_store_si512(tmp[t], acc[t]);
            for (int t = 0; t < valid; t++) {
                for (int lane = 0; lane < 16; lane++) {
                    const int o = ob * 16 + lane;
                    if (o < oc) out[(size_t)o * m_count + m[t]] = tmp[t][lane];
                }
            }
        };
        // Two output blocks share each gathered activation word.
        int ob = 0;
        for (; ob + 1 < blocks; ob += 2) {
            __m512i a0[8], a1[8];
            for (int t = 0; t < 8; t++) {
                a0[t] = _mm512_setzero_si512();
                a1[t] = _mm512_setzero_si512();
            }
            for (int kb = 0; kb < kb_count; kb++) {
                const __m512i w0 = _mm512_loadu_si512(w1 + ((size_t)ob * kb_count + kb) * 64);
                const __m512i w1v = _mm512_loadu_si512(w1 + ((size_t)(ob + 1) * kb_count + kb) * 64);
                const int k0 = kb * 4;
                for (int t = 0; t < valid; t++) {
                    uint32_t a4 = 0;
                    for (int kk = 0; kk < 4 && k0 + kk < c; kk++)
                        a4 |= (uint32_t)qx[(size_t)(k0 + kk) * m_count + m[t]] << (8 * kk);
                    const __m512i av = _mm512_set1_epi32((int32_t)a4);
                    a0[t] = _mm512_dpbusd_epi32(a0[t], av, w0);
                    a1[t] = _mm512_dpbusd_epi32(a1[t], av, w1v);
                }
            }
            store_block(ob, a0);
            store_block(ob + 1, a1);
        }
        if (ob < blocks) {
            __m512i acc[8];
            for (int t = 0; t < 8; t++) acc[t] = _mm512_setzero_si512();
            for (int kb = 0; kb < kb_count; kb++) {
                const __m512i wb = _mm512_loadu_si512(w1 + ((size_t)ob * kb_count + kb) * 64);
                const int k0 = kb * 4;
                for (int t = 0; t < valid; t++) {
                    uint32_t a4 = 0;
                    for (int kk = 0; kk < 4 && k0 + kk < c; kk++)
                        a4 |= (uint32_t)qx[(size_t)(k0 + kk) * m_count + m[t]] << (8 * kk);
                    acc[t] = _mm512_dpbusd_epi32(acc[t], _mm512_set1_epi32((int32_t)a4), wb);
                }
            }
            store_block(ob, acc);
        }
    }
}

}  // namespace yolo
