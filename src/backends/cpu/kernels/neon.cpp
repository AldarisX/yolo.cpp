// cpu_kernels_neon.cpp - AArch64 NEON GEMM, convolution and activation kernels
//
// fp32 NEON FMA plus half<->single conversion (vcvt_f16_f32 / vcvt_f32_f16) for the
// fp16-storage / fp32-accumulate path. The AArch64 build targets Armv8.2-A + FEAT_FP16
// (minimum Cortex-A55); the native fp16-accumulate kernels live in cpu_kernels_neon_fp16.cpp.
#include "backends/cpu/cpu_kernels.h"
#include "core/base.h"

#include <arm_neon.h>
#include <cmath>
#include <cstdint>

namespace yolo {

namespace {

// exp(x) for four lanes, using the same Cephes coefficients as the x86 kernels.
static inline float32x4_t exp128(float32x4_t x) {
    const float32x4_t ln2 = vdupq_n_f32(0.6931471805599453f);
    x = vmaxq_f32(vdupq_n_f32(-87.f), vminq_f32(vdupq_n_f32(88.f), x));
    const int32x4_t ni = vcvtnq_s32_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
    const float32x4_t n = vcvtq_f32_s32(ni);
    const float32x4_t z = vsubq_f32(x, vmulq_f32(n, ln2));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, z);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, z);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, z);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, z);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, z);
    const float32x4_t zz = vmulq_f32(z, z);
    p = vaddq_f32(vfmaq_f32(z, p, zz), vdupq_n_f32(1.f));
    const int32x4_t ei = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(ei));
}

static inline float32x4_t silu128(float32x4_t v) {
    const float32x4_t e = exp128(vnegq_f32(v));
    const float32x4_t d = vaddq_f32(vdupq_n_f32(1.f), e);
    // rcp + two Newton steps gives ~22 bits, enough for fp32 output without a slow divide.
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vsubq_f32(vdupq_n_f32(2.f), vmulq_f32(d, r)));
    r = vmulq_f32(r, vsubq_f32(vdupq_n_f32(2.f), vmulq_f32(d, r)));
    return vmulq_f32(v, r);
}

static inline float32x4_t epilogue128(float32x4_t acc, float32x4_t bias, int act) {
    const float32x4_t v = vaddq_f32(acc, bias);
    return act == 1 ? silu128(v) : v;
}

static inline float silu_scalar(float v) { return v / (1.f + std::exp(-v)); }

// ---- element storage traits (4 lanes at a time) ----
// F32Ops stores float directly. F16Ops stores IEEE binary16 in uint16_t and converts around
// the fp32 accumulation; both share the same kernel bodies.

struct F32Ops {
    using elem = float;
    static inline float32x4_t load4(const float* p) { return vld1q_f32(p); }
    static inline void store4(float* p, float32x4_t v) { vst1q_f32(p, v); }
    static inline float32x4_t broadcast(const float* p, size_t i) { return vdupq_n_f32(p[i]); }
    static inline float scalar(const float* p, size_t i) { return p[i]; }
    static inline float bias(const float* p, int i) { return p[i]; }
    static inline float write_scalar(float v) { return v; }
};

struct F16Ops {
    using elem = uint16_t;
    static inline float32x4_t load4(const uint16_t* p) {
        return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
    }
    static inline void store4(uint16_t* p, float32x4_t v) {
        vst1_u16(p, vreinterpret_u16_f16(vcvt_f16_f32(v)));
    }
    static inline float32x4_t broadcast(const uint16_t* p, size_t i) {
        const float16x4_t h = vreinterpret_f16_u16(vdup_n_u16(p[i]));
        return vdupq_laneq_f32(vcvt_f32_f16(h), 0);
    }
    static inline float scalar(const uint16_t* p, size_t i) { return fp16_to_fp32(p[i]); }
    static inline float bias(const uint16_t* p, int i) { return fp16_to_fp32(p[i]); }
    static inline uint16_t write_scalar(float v) { return fp32_to_fp16(v); }
};

// ---- GEMM over 64-wide m-tiles ----

template <typename Ops, int ON>
static inline void gemm_tile8(const typename Ops::elem* __restrict w,
                              const typename Ops::elem* __restrict a_tile,
                              typename Ops::elem* __restrict c, int m, int k,
                              const typename Ops::elem* __restrict bias, int m0, int j, int act,
                              int a_stride, int ob) {
    using E = typename Ops::elem;
    float32x4_t c0[ON], c1[ON];
    const float32x4_t zero = vdupq_n_f32(0.f);
    for (int i = 0; i < ON; i++) c0[i] = c1[i] = zero;
    const E* ap = a_tile + j;
    for (int kk = 0; kk < k; kk++, ap += a_stride) {
        const float32x4_t v0 = Ops::load4(ap);
        const float32x4_t v1 = Ops::load4(ap + 4);
        for (int i = 0; i < ON; i++) {
            const float32x4_t wv = Ops::broadcast(w, (size_t)(ob + i) * k + kk);
            c0[i] = vfmaq_f32(c0[i], wv, v0);
            c1[i] = vfmaq_f32(c1[i], wv, v1);
        }
    }
    for (int i = 0; i < ON; i++) {
        const float32x4_t bb = vdupq_n_f32(Ops::bias(bias, ob + i));
        E* row = c + (size_t)(ob + i) * m + m0 + j;
        Ops::store4(row, epilogue128(c0[i], bb, act));
        Ops::store4(row + 4, epilogue128(c1[i], bb, act));
    }
}

template <typename Ops>
static inline void gemm_tile8_any(const typename Ops::elem* __restrict w,
                                  const typename Ops::elem* __restrict a_tile,
                                  typename Ops::elem* __restrict c, int m, int k,
                                  const typename Ops::elem* __restrict bias, int m0, int j, int act,
                                  int a_stride, int ob, int on) {
    switch (on) {
        case 1: gemm_tile8<Ops, 1>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 2: gemm_tile8<Ops, 2>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 3: gemm_tile8<Ops, 3>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 4: gemm_tile8<Ops, 4>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 5: gemm_tile8<Ops, 5>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        default: gemm_tile8<Ops, 6>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
    }
}

// 16 columns x ON channels: four float32x4 column vectors, each weight broadcast feeds four
// FMAs. ON <= 6 keeps 24 accumulators + 4 A vectors + the weight vector in 32 NEON registers.
template <typename Ops, int ON>
static inline void gemm_tile16(const typename Ops::elem* __restrict w,
                               const typename Ops::elem* __restrict a_tile,
                               typename Ops::elem* __restrict c, int m, int k,
                               const typename Ops::elem* __restrict bias, int m0, int j, int act,
                               int a_stride, int ob) {
    using E = typename Ops::elem;
    float32x4_t acc[ON][4];
    const float32x4_t zero = vdupq_n_f32(0.f);
    for (int i = 0; i < ON; i++)
        for (int v = 0; v < 4; v++) acc[i][v] = zero;
    const E* ap = a_tile + j;
    for (int kk = 0; kk < k; kk++, ap += a_stride) {
        float32x4_t av[4];
        for (int v = 0; v < 4; v++) av[v] = Ops::load4(ap + 4 * v);
        for (int i = 0; i < ON; i++) {
            const float32x4_t wv = Ops::broadcast(w, (size_t)(ob + i) * k + kk);
            for (int v = 0; v < 4; v++) acc[i][v] = vfmaq_f32(acc[i][v], wv, av[v]);
        }
    }
    for (int i = 0; i < ON; i++) {
        const float32x4_t bb = vdupq_n_f32(Ops::bias(bias, ob + i));
        E* row = c + (size_t)(ob + i) * m + m0 + j;
        for (int v = 0; v < 4; v++) Ops::store4(row + 4 * v, epilogue128(acc[i][v], bb, act));
    }
}

template <typename Ops>
static inline void gemm_tile16_any(const typename Ops::elem* __restrict w,
                                   const typename Ops::elem* __restrict a_tile,
                                   typename Ops::elem* __restrict c, int m, int k,
                                   const typename Ops::elem* __restrict bias, int m0, int j, int act,
                                   int a_stride, int ob, int on) {
    switch (on) {
        case 1: gemm_tile16<Ops, 1>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 2: gemm_tile16<Ops, 2>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 3: gemm_tile16<Ops, 3>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 4: gemm_tile16<Ops, 4>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 5: gemm_tile16<Ops, 5>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        default: gemm_tile16<Ops, 6>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
    }
}

template <typename Ops, int ON>
static inline void gemm_tile4(const typename Ops::elem* __restrict w,
                              const typename Ops::elem* __restrict a_tile,
                              typename Ops::elem* __restrict c, int m, int k,
                              const typename Ops::elem* __restrict bias, int m0, int j, int act,
                              int a_stride, int ob) {
    using E = typename Ops::elem;
    float32x4_t acc[ON];
    const float32x4_t zero = vdupq_n_f32(0.f);
    for (int i = 0; i < ON; i++) acc[i] = zero;
    const E* ap = a_tile + j;
    for (int kk = 0; kk < k; kk++, ap += a_stride) {
        const float32x4_t av = Ops::load4(ap);
        for (int i = 0; i < ON; i++) {
            const float32x4_t wv = Ops::broadcast(w, (size_t)(ob + i) * k + kk);
            acc[i] = vfmaq_f32(acc[i], wv, av);
        }
    }
    for (int i = 0; i < ON; i++) {
        const float32x4_t bb = vdupq_n_f32(Ops::bias(bias, ob + i));
        E* row = c + (size_t)(ob + i) * m + m0 + j;
        Ops::store4(row, epilogue128(acc[i], bb, act));
    }
}

template <typename Ops>
static inline void gemm_tile4_any(const typename Ops::elem* __restrict w,
                                  const typename Ops::elem* __restrict a_tile,
                                  typename Ops::elem* __restrict c, int m, int k,
                                  const typename Ops::elem* __restrict bias, int m0, int j, int act,
                                  int a_stride, int ob, int on) {
    switch (on) {
        case 1: gemm_tile4<Ops, 1>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 2: gemm_tile4<Ops, 2>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 3: gemm_tile4<Ops, 3>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 4: gemm_tile4<Ops, 4>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 5: gemm_tile4<Ops, 5>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 6: gemm_tile4<Ops, 6>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 7: gemm_tile4<Ops, 7>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        default: gemm_tile4<Ops, 8>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
    }
}

template <typename Ops>
static inline void gemm_tail(const typename Ops::elem* __restrict w,
                             const typename Ops::elem* __restrict a_tile,
                             typename Ops::elem* __restrict c, int oc, int m, int k,
                             const typename Ops::elem* __restrict bias, int m0, int j, int act,
                             int a_stride) {
    using E = typename Ops::elem;
    for (int i = 0; i < oc; i++) {
        const E* wp = w + (size_t)i * k;
        float s = 0.f;
        for (int kk = 0; kk < k; kk++) s += Ops::scalar(wp, (size_t)kk) * Ops::scalar(a_tile, (size_t)kk * a_stride + j);
        s += Ops::bias(bias, i);
        if (act == 1) s = silu_scalar(s);
        c[(size_t)i * m + m0 + j] = Ops::write_scalar(s);
    }
}

template <typename Ops>
static void gemm_impl(const typename Ops::elem* __restrict w, const typename Ops::elem* __restrict a_tile,
                      typename Ops::elem* __restrict c, int oc, int m, int k,
                      const typename Ops::elem* __restrict bias, int m0, int mn, int act, int a_stride) {
    int j = 0;
    for (; j + 16 <= mn; j += 16) {
        int ob = 0;
        for (; ob + 6 <= oc; ob += 6) gemm_tile16<Ops, 6>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob);
        if (ob < oc) gemm_tile16_any<Ops>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob, oc - ob);
    }
    for (; j + 8 <= mn; j += 8) {
        int ob = 0;
        for (; ob + 6 <= oc; ob += 6) gemm_tile8<Ops, 6>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob);
        if (ob < oc) gemm_tile8_any<Ops>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob, oc - ob);
    }
    for (; j + 4 <= mn; j += 4) {
        int ob = 0;
        for (; ob + 8 <= oc; ob += 8) gemm_tile4<Ops, 8>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob);
        if (ob < oc) gemm_tile4_any<Ops>(w, a_tile, c, m, k, bias, m0, j, act, a_stride, ob, oc - ob);
    }
    for (; j < mn; j++) gemm_tail<Ops>(w, a_tile, c, oc, m, k, bias, m0, j, act, a_stride);
}

// ---- implicit GEMM (conv_gemm) ----

template <typename Ops, int ON>
static inline void conv_tile8(const typename Ops::elem* __restrict w,
                              const typename Ops::elem* __restrict src, const int* __restrict koff,
                              int nk, typename Ops::elem* __restrict c, int m,
                              const typename Ops::elem* __restrict bias, int ob, int j, int act) {
    using E = typename Ops::elem;
    float32x4_t c0[ON], c1[ON];
    const float32x4_t zero = vdupq_n_f32(0.f);
    for (int i = 0; i < ON; i++) c0[i] = c1[i] = zero;
    for (int kk = 0; kk < nk; kk++) {
        const E* ap = src + koff[kk] + j;
        const float32x4_t v0 = Ops::load4(ap);
        const float32x4_t v1 = Ops::load4(ap + 4);
        for (int i = 0; i < ON; i++) {
            const float32x4_t wv = Ops::broadcast(w, (size_t)(ob + i) * nk + kk);
            c0[i] = vfmaq_f32(c0[i], wv, v0);
            c1[i] = vfmaq_f32(c1[i], wv, v1);
        }
    }
    for (int i = 0; i < ON; i++) {
        const float32x4_t bb = vdupq_n_f32(Ops::bias(bias, ob + i));
        E* row = c + (size_t)(ob + i) * m + j;
        Ops::store4(row, epilogue128(c0[i], bb, act));
        Ops::store4(row + 4, epilogue128(c1[i], bb, act));
    }
}

template <typename Ops>
static inline void conv_tile8_any(const typename Ops::elem* __restrict w,
                                  const typename Ops::elem* __restrict src, const int* __restrict koff,
                                  int nk, typename Ops::elem* __restrict c, int m,
                                  const typename Ops::elem* __restrict bias, int ob, int j, int on, int act) {
    switch (on) {
        case 1: conv_tile8<Ops, 1>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 2: conv_tile8<Ops, 2>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 3: conv_tile8<Ops, 3>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 4: conv_tile8<Ops, 4>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 5: conv_tile8<Ops, 5>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        default: conv_tile8<Ops, 6>(w, src, koff, nk, c, m, bias, ob, j, act); break;
    }
}

template <typename Ops, int ON>
static inline void conv_tile16(const typename Ops::elem* __restrict w,
                               const typename Ops::elem* __restrict src, const int* __restrict koff,
                               int nk, typename Ops::elem* __restrict c, int m,
                               const typename Ops::elem* __restrict bias, int ob, int j, int act) {
    using E = typename Ops::elem;
    float32x4_t acc[ON][4];
    const float32x4_t zero = vdupq_n_f32(0.f);
    for (int i = 0; i < ON; i++)
        for (int v = 0; v < 4; v++) acc[i][v] = zero;
    for (int kk = 0; kk < nk; kk++) {
        float32x4_t av[4];
        for (int v = 0; v < 4; v++) av[v] = Ops::load4(src + koff[kk] + j + 4 * v);
        for (int i = 0; i < ON; i++) {
            const float32x4_t wv = Ops::broadcast(w, (size_t)(ob + i) * nk + kk);
            for (int v = 0; v < 4; v++) acc[i][v] = vfmaq_f32(acc[i][v], wv, av[v]);
        }
    }
    for (int i = 0; i < ON; i++) {
        const float32x4_t bb = vdupq_n_f32(Ops::bias(bias, ob + i));
        E* row = c + (size_t)(ob + i) * m + j;
        for (int v = 0; v < 4; v++) Ops::store4(row + 4 * v, epilogue128(acc[i][v], bb, act));
    }
}

template <typename Ops>
static inline void conv_tile16_any(const typename Ops::elem* __restrict w,
                                   const typename Ops::elem* __restrict src, const int* __restrict koff,
                                   int nk, typename Ops::elem* __restrict c, int m,
                                   const typename Ops::elem* __restrict bias, int ob, int j, int on, int act) {
    switch (on) {
        case 1: conv_tile16<Ops, 1>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 2: conv_tile16<Ops, 2>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 3: conv_tile16<Ops, 3>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 4: conv_tile16<Ops, 4>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 5: conv_tile16<Ops, 5>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        default: conv_tile16<Ops, 6>(w, src, koff, nk, c, m, bias, ob, j, act); break;
    }
}

template <typename Ops, int ON>
static inline void conv_tile4(const typename Ops::elem* __restrict w,
                              const typename Ops::elem* __restrict src, const int* __restrict koff,
                              int nk, typename Ops::elem* __restrict c, int m,
                              const typename Ops::elem* __restrict bias, int ob, int j, int act) {
    using E = typename Ops::elem;
    float32x4_t acc[ON];
    const float32x4_t zero = vdupq_n_f32(0.f);
    for (int i = 0; i < ON; i++) acc[i] = zero;
    for (int kk = 0; kk < nk; kk++) {
        const float32x4_t av = Ops::load4(src + koff[kk] + j);
        for (int i = 0; i < ON; i++) {
            const float32x4_t wv = Ops::broadcast(w, (size_t)(ob + i) * nk + kk);
            acc[i] = vfmaq_f32(acc[i], wv, av);
        }
    }
    for (int i = 0; i < ON; i++) {
        const float32x4_t bb = vdupq_n_f32(Ops::bias(bias, ob + i));
        E* row = c + (size_t)(ob + i) * m + j;
        Ops::store4(row, epilogue128(acc[i], bb, act));
    }
}

template <typename Ops>
static inline void conv_tile4_any(const typename Ops::elem* __restrict w,
                                  const typename Ops::elem* __restrict src, const int* __restrict koff,
                                  int nk, typename Ops::elem* __restrict c, int m,
                                  const typename Ops::elem* __restrict bias, int ob, int j, int on, int act) {
    switch (on) {
        case 1: conv_tile4<Ops, 1>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 2: conv_tile4<Ops, 2>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 3: conv_tile4<Ops, 3>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 4: conv_tile4<Ops, 4>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 5: conv_tile4<Ops, 5>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 6: conv_tile4<Ops, 6>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        case 7: conv_tile4<Ops, 7>(w, src, koff, nk, c, m, bias, ob, j, act); break;
        default: conv_tile4<Ops, 8>(w, src, koff, nk, c, m, bias, ob, j, act); break;
    }
}

template <typename Ops>
static inline void conv_tail(const typename Ops::elem* __restrict w,
                             const typename Ops::elem* __restrict src, const int* __restrict koff,
                             int nk, typename Ops::elem* __restrict c, int oc, int m,
                             const typename Ops::elem* __restrict bias, int j, int act) {
    using E = typename Ops::elem;
    for (int i = 0; i < oc; i++) {
        const E* wp = w + (size_t)i * nk;
        float s = 0.f;
        for (int kk = 0; kk < nk; kk++) s += Ops::scalar(wp, (size_t)kk) * Ops::scalar(src, (size_t)koff[kk] + j);
        s += Ops::bias(bias, i);
        if (act == 1) s = silu_scalar(s);
        c[(size_t)i * m + j] = Ops::write_scalar(s);
    }
}

template <typename Ops>
static void conv_impl(const typename Ops::elem* __restrict w, const typename Ops::elem* __restrict src,
                      const int* __restrict koff, int nk, typename Ops::elem* __restrict c, int oc, int m,
                      const typename Ops::elem* __restrict bias, int mn, int act) {
    int j = 0;
    for (; j + 16 <= mn; j += 16) {
        int ob = 0;
        for (; ob + 6 <= oc; ob += 6) conv_tile16<Ops, 6>(w, src, koff, nk, c, m, bias, ob, j, act);
        if (ob < oc) conv_tile16_any<Ops>(w, src, koff, nk, c, m, bias, ob, j, oc - ob, act);
    }
    for (; j + 8 <= mn; j += 8) {
        int ob = 0;
        for (; ob + 6 <= oc; ob += 6) conv_tile8<Ops, 6>(w, src, koff, nk, c, m, bias, ob, j, act);
        if (ob < oc) conv_tile8_any<Ops>(w, src, koff, nk, c, m, bias, ob, j, oc - ob, act);
    }
    for (; j + 4 <= mn; j += 4) {
        int ob = 0;
        for (; ob + 8 <= oc; ob += 8) conv_tile4<Ops, 8>(w, src, koff, nk, c, m, bias, ob, j, act);
        if (ob < oc) conv_tile4_any<Ops>(w, src, koff, nk, c, m, bias, ob, j, oc - ob, act);
    }
    for (; j < mn; j++) conv_tail<Ops>(w, src, koff, nk, c, oc, m, bias, j, act);
}

template <typename Ops>
static void silu_impl(typename Ops::elem* y, int64_t n) {
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) Ops::store4(y + i, silu128(Ops::load4(y + i)));
    for (; i < n; i++) y[i] = Ops::write_scalar(silu_scalar(Ops::scalar(y, (size_t)i)));
}

// ---- batched MatMul blocks (rows i0..i0+nr-1 of one batch) ----
// One block is at most 4 rows; the j loop keeps 4 rows x 16 columns in registers. The fp16
// variant converts each A row to float once (scratch) so the per-element half conversion is
// not repeated for every j tile; B is converted in vectors inside the k loop.
static void matmul_block_f32(const float* __restrict a, const float* __restrict b, float* __restrict c,
                             int K, int N, int i0, int nr, float* /*scratch*/) {
    int j0 = 0;
    for (; j0 + 16 <= N; j0 += 16) {
        float32x4_t acc[4][4];
        const float32x4_t zero = vdupq_n_f32(0.f);
        for (int r = 0; r < nr; r++)
            for (int v = 0; v < 4; v++) acc[r][v] = zero;
        for (int k = 0; k < K; k++) {
            const float* brow = b + (size_t)k * N + j0;
            const float32x4_t b0 = vld1q_f32(brow);
            const float32x4_t b1 = vld1q_f32(brow + 4);
            const float32x4_t b2 = vld1q_f32(brow + 8);
            const float32x4_t b3 = vld1q_f32(brow + 12);
            for (int r = 0; r < nr; r++) {
                const float32x4_t av = vdupq_n_f32(a[(size_t)(i0 + r) * K + k]);
                acc[r][0] = vfmaq_f32(acc[r][0], av, b0);
                acc[r][1] = vfmaq_f32(acc[r][1], av, b1);
                acc[r][2] = vfmaq_f32(acc[r][2], av, b2);
                acc[r][3] = vfmaq_f32(acc[r][3], av, b3);
            }
        }
        for (int r = 0; r < nr; r++) {
            float* crow = c + (size_t)(i0 + r) * N + j0;
            vst1q_f32(crow, acc[r][0]);
            vst1q_f32(crow + 4, acc[r][1]);
            vst1q_f32(crow + 8, acc[r][2]);
            vst1q_f32(crow + 12, acc[r][3]);
        }
    }
    for (; j0 + 4 <= N; j0 += 4) {
        float32x4_t acc[4];
        const float32x4_t zero = vdupq_n_f32(0.f);
        for (int r = 0; r < nr; r++) acc[r] = zero;
        for (int k = 0; k < K; k++) {
            const float32x4_t bv = vld1q_f32(b + (size_t)k * N + j0);
            for (int r = 0; r < nr; r++) {
                const float32x4_t av = vdupq_n_f32(a[(size_t)(i0 + r) * K + k]);
                acc[r] = vfmaq_f32(acc[r], av, bv);
            }
        }
        for (int r = 0; r < nr; r++) vst1q_f32(c + (size_t)(i0 + r) * N + j0, acc[r]);
    }
    for (; j0 < N; j0++) {
        for (int r = 0; r < nr; r++) {
            const float* arow = a + (size_t)(i0 + r) * K;
            float s = 0.f;
            for (int k = 0; k < K; k++) s += arow[k] * b[(size_t)k * N + j0];
            c[(size_t)(i0 + r) * N + j0] = s;
        }
    }
}

static void matmul_block_f16(const uint16_t* __restrict a, const uint16_t* __restrict b,
                             uint16_t* __restrict c, int K, int N, int i0, int nr, float* __restrict scratch) {
    for (int r = 0; r < nr; r++) {
        const uint16_t* arow = a + (size_t)(i0 + r) * K;
        float* dst = scratch + (size_t)r * K;
        int k = 0;
        for (; k + 4 <= K; k += 4) vst1q_f32(dst + k, F16Ops::load4(arow + k));
        for (; k < K; k++) dst[k] = fp16_to_fp32(arow[k]);
    }
    int j0 = 0;
    for (; j0 + 16 <= N; j0 += 16) {
        float32x4_t acc[4][4];
        const float32x4_t zero = vdupq_n_f32(0.f);
        for (int r = 0; r < nr; r++)
            for (int v = 0; v < 4; v++) acc[r][v] = zero;
        for (int k = 0; k < K; k++) {
            const uint16_t* brow = b + (size_t)k * N + j0;
            const float32x4_t b0 = F16Ops::load4(brow);
            const float32x4_t b1 = F16Ops::load4(brow + 4);
            const float32x4_t b2 = F16Ops::load4(brow + 8);
            const float32x4_t b3 = F16Ops::load4(brow + 12);
            for (int r = 0; r < nr; r++) {
                const float32x4_t av = vdupq_n_f32(scratch[(size_t)r * K + k]);
                acc[r][0] = vfmaq_f32(acc[r][0], av, b0);
                acc[r][1] = vfmaq_f32(acc[r][1], av, b1);
                acc[r][2] = vfmaq_f32(acc[r][2], av, b2);
                acc[r][3] = vfmaq_f32(acc[r][3], av, b3);
            }
        }
        for (int r = 0; r < nr; r++) {
            uint16_t* crow = c + (size_t)(i0 + r) * N + j0;
            F16Ops::store4(crow, acc[r][0]);
            F16Ops::store4(crow + 4, acc[r][1]);
            F16Ops::store4(crow + 8, acc[r][2]);
            F16Ops::store4(crow + 12, acc[r][3]);
        }
    }
    for (; j0 + 4 <= N; j0 += 4) {
        float32x4_t acc[4];
        const float32x4_t zero = vdupq_n_f32(0.f);
        for (int r = 0; r < nr; r++) acc[r] = zero;
        for (int k = 0; k < K; k++) {
            const float32x4_t bv = F16Ops::load4(b + (size_t)k * N + j0);
            for (int r = 0; r < nr; r++) {
                const float32x4_t av = vdupq_n_f32(scratch[(size_t)r * K + k]);
                acc[r] = vfmaq_f32(acc[r], av, bv);
            }
        }
        for (int r = 0; r < nr; r++) F16Ops::store4(c + (size_t)(i0 + r) * N + j0, acc[r]);
    }
    for (; j0 < N; j0++) {
        for (int r = 0; r < nr; r++) {
            float s = 0.f;
            for (int k = 0; k < K; k++) s += scratch[(size_t)r * K + k] * fp16_to_fp32(b[(size_t)k * N + j0]);
            c[(size_t)(i0 + r) * N + j0] = fp32_to_fp16(s);
        }
    }
}

// ---- packed-weight fp32 GEMM (4 output channels per weight vector) ----
template <int I, int ON, int V>
struct LaneFmaF32 {
    static inline void run(float32x4_t acc[ON][V], const float32x4_t av[V], const float32x4_t wv) {
        if constexpr (I < ON) {
            for (int v = 0; v < V; v++) acc[I][v] = vfmaq_laneq_f32(acc[I][v], av[v], wv, I);
            LaneFmaF32<I + 1, ON, V>::run(acc, av, wv);
        }
    }
};

template <int V, int ON>
static inline void gemm_f32_tile_packed(const float* __restrict wb, const float* __restrict a_tile,
                                        float* __restrict c, int m, int k, const float* __restrict bias, int m0,
                                        int j, int act, int a_stride, int ob) {
    float32x4_t acc[ON][V];
    const float32x4_t zero = vdupq_n_f32(0.f);
    for (int i = 0; i < ON; i++)
        for (int v = 0; v < V; v++) acc[i][v] = zero;
    const float* ap = a_tile + j;
    for (int kk = 0; kk < k; kk++, ap += a_stride) {
        float32x4_t av[V];
        for (int v = 0; v < V; v++) av[v] = vld1q_f32(ap + 4 * v);
        const float32x4_t wv = vld1q_f32(wb + (size_t)kk * 4);
        LaneFmaF32<0, ON, V>::run(acc, av, wv);
    }
    for (int i = 0; i < ON; i++) {
        const float32x4_t bb = vdupq_n_f32(bias[ob + i]);
        float* row = c + (size_t)(ob + i) * m + m0 + j;
        for (int v = 0; v < V; v++) vst1q_f32(row + 4 * v, epilogue128(acc[i][v], bb, act));
    }
}

template <int V>
static inline void gemm_f32_tile_dispatch(const float* __restrict wb, const float* __restrict a_tile,
                                          float* __restrict c, int m, int k, const float* __restrict bias,
                                          int m0, int j, int act, int a_stride, int ob, int on) {
    switch (on) {
        case 1: gemm_f32_tile_packed<V, 1>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 2: gemm_f32_tile_packed<V, 2>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 3: gemm_f32_tile_packed<V, 3>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        default: gemm_f32_tile_packed<V, 4>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
    }
}

template <int V>
static inline void gemm_f32_block(const float* __restrict w, const float* __restrict a_tile, float* __restrict c,
                                  int oc, int m, int k, const float* __restrict bias, int m0, int j, int act,
                                  int a_stride) {
    for (int ob = 0; ob < oc; ob += 4) {
        const float* wb = w + (size_t)(ob / 4) * (size_t)k * 4;
        gemm_f32_tile_dispatch<V>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob, std::min(4, oc - ob));
    }
}

static inline void gemm_f32_tail(const float* __restrict w, const float* __restrict a_tile, float* __restrict c,
                                 int oc, int m, int k, const float* __restrict bias, int m0, int j, int act,
                                 int a_stride) {
    for (int i = 0; i < oc; i++) {
        const float* wp = w + (size_t)(i / 4) * (size_t)k * 4 + (size_t)(i % 4);
        float s = 0.f;
        for (int kk = 0; kk < k; kk++) s += wp[(size_t)kk * 4] * a_tile[(size_t)kk * a_stride + j];
        s += bias[i];
        if (act == 1) s = silu_scalar(s);
        c[(size_t)i * m + m0 + j] = s;
    }
}

static void gemm_f32_packed(const float* __restrict w, const float* __restrict a_tile, float* __restrict c,
                            int oc, int m, int k, const float* __restrict bias, int m0, int mn, int act,
                            int a_stride) {
    int j = 0;
    for (; j + 16 <= mn; j += 16) gemm_f32_block<4>(w, a_tile, c, oc, m, k, bias, m0, j, act, a_stride);
    for (; j + 8 <= mn; j += 8) gemm_f32_block<2>(w, a_tile, c, oc, m, k, bias, m0, j, act, a_stride);
    for (; j + 4 <= mn; j += 4) gemm_f32_block<1>(w, a_tile, c, oc, m, k, bias, m0, j, act, a_stride);
    for (; j < mn; j++) gemm_f32_tail(w, a_tile, c, oc, m, k, bias, m0, j, act, a_stride);
}

template <int V, int ON>
static inline void conv_f32_tile_packed(const float* __restrict wb, const float* __restrict src,
                                        const int* __restrict koff, int nk, float* __restrict c, int m,
                                        const float* __restrict bias, int ob, int j, int act) {
    float32x4_t acc[ON][V];
    const float32x4_t zero = vdupq_n_f32(0.f);
    for (int i = 0; i < ON; i++)
        for (int v = 0; v < V; v++) acc[i][v] = zero;
    for (int kk = 0; kk < nk; kk++) {
        float32x4_t av[V];
        for (int v = 0; v < V; v++) av[v] = vld1q_f32(src + koff[kk] + j + 4 * v);
        const float32x4_t wv = vld1q_f32(wb + (size_t)kk * 4);
        LaneFmaF32<0, ON, V>::run(acc, av, wv);
    }
    for (int i = 0; i < ON; i++) {
        const float32x4_t bb = vdupq_n_f32(bias[ob + i]);
        float* row = c + (size_t)(ob + i) * m + j;
        for (int v = 0; v < V; v++) vst1q_f32(row + 4 * v, epilogue128(acc[i][v], bb, act));
    }
}

template <int V>
static inline void conv_f32_tile_dispatch(const float* __restrict wb, const float* __restrict src,
                                          const int* __restrict koff, int nk, float* __restrict c, int m,
                                          const float* __restrict bias, int ob, int j, int on, int act) {
    switch (on) {
        case 1: conv_f32_tile_packed<V, 1>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 2: conv_f32_tile_packed<V, 2>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 3: conv_f32_tile_packed<V, 3>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        default: conv_f32_tile_packed<V, 4>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
    }
}

template <int V>
static inline void conv_f32_block(const float* __restrict w, const float* __restrict src,
                                  const int* __restrict koff, int nk, float* __restrict c, int oc, int m,
                                  const float* __restrict bias, int j, int act) {
    for (int ob = 0; ob < oc; ob += 4) {
        const float* wb = w + (size_t)(ob / 4) * (size_t)nk * 4;
        conv_f32_tile_dispatch<V>(wb, src, koff, nk, c, m, bias, ob, j, std::min(4, oc - ob), act);
    }
}

static inline void conv_f32_tail(const float* __restrict w, const float* __restrict src,
                                 const int* __restrict koff, int nk, float* __restrict c, int oc, int m,
                                 const float* __restrict bias, int j, int act) {
    for (int i = 0; i < oc; i++) {
        const float* wp = w + (size_t)(i / 4) * (size_t)nk * 4 + (size_t)(i % 4);
        float s = 0.f;
        for (int kk = 0; kk < nk; kk++) s += wp[(size_t)kk * 4] * src[(size_t)koff[kk] + j];
        s += bias[i];
        if (act == 1) s = silu_scalar(s);
        c[(size_t)i * m + j] = s;
    }
}

static void conv_gemm_f32_packed(const float* __restrict w, const float* __restrict src,
                                 const int* __restrict koff, int nk, float* __restrict c, int oc, int m,
                                 const float* __restrict bias, int mn, int act) {
    int j = 0;
    for (; j + 16 <= mn; j += 16) conv_f32_block<4>(w, src, koff, nk, c, oc, m, bias, j, act);
    for (; j + 8 <= mn; j += 8) conv_f32_block<2>(w, src, koff, nk, c, oc, m, bias, j, act);
    for (; j + 4 <= mn; j += 4) conv_f32_block<1>(w, src, koff, nk, c, oc, m, bias, j, act);
    for (; j < mn; j++) conv_f32_tail(w, src, koff, nk, c, oc, m, bias, j, act);
}

}  // namespace

const CpuKernels& kernels_neon() {
    static const CpuKernels k{"neon", gemm_f32_packed, silu_impl<F32Ops>, conv_gemm_f32_packed, nullptr, nullptr,
                              nullptr, nullptr, false, matmul_block_f32, true};
    return k;
}

const CpuKernels16& kernels_neon_f16() {
    static const CpuKernels16 k{"neon-f16", gemm_impl<F16Ops>, silu_impl<F16Ops>, conv_impl<F16Ops>, nullptr,
                                nullptr, nullptr, nullptr, false, matmul_block_f16, false};
    return k;
}

}  // namespace yolo
