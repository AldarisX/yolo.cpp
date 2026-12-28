// cpu_kernels_neon_fp16.cpp - AArch64 FEAT_FP16 fp16-accumulate kernels
//
// The AArch64 build targets Armv8.2-A + FEAT_FP16 (minimum Cortex-A55), so this translation
// unit is compiled with -march=armv8.2-a+fp16 and its object may contain FP16 arithmetic
// instructions. The fp16-storage / fp32-accumulate kernels are in cpu_kernels_neon.cpp.
//
// Weights use the oc-blocked layout from pack_conv_weights_f16(): per group, each 8-output
// channel block stores one half8 weight vector per k, so the inner loop is one vector load per
// k plus lane-broadcast FMAs (vfmaq_laneq_f16).
#include "backends/cpu/cpu_kernels.h"
#include "core/base.h"

#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace yolo {

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
namespace {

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
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vsubq_f32(vdupq_n_f32(2.f), vmulq_f32(d, r)));
    r = vmulq_f32(r, vsubq_f32(vdupq_n_f32(2.f), vmulq_f32(d, r)));
    return vmulq_f32(v, r);
}

static inline float32x4_t epilogue128(float32x4_t acc, float32x4_t bias, int act) {
    const float32x4_t v = vaddq_f32(acc, bias);
    return act == 1 ? silu128(v) : v;
}

static inline float16x8_t load8(const uint16_t* p) { return vreinterpretq_f16_u16(vld1q_u16(p)); }

static inline void store8(uint16_t* p, float16x8_t v) { vst1q_u16(p, vreinterpretq_u16_f16(v)); }

// The vector epilogue converts the fp16 accumulator to float, adds the bias and applies the
// activation there (like the baseline fp16-storage kernels and the HIP fp16 kernels), then
// rounds back to half.
static inline float16x8_t epilogue8(float16x8_t acc, uint16_t bias, int act) {
    const float32x4_t bb = vdupq_n_f32(fp16_to_fp32(bias));
    const float32x4_t lo = epilogue128(vcvt_f32_f16(vget_low_f16(acc)), bb, act);
    const float32x4_t hi = epilogue128(vcvt_f32_f16(vget_high_f16(acc)), bb, act);
    return vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi));
}

static inline float16x4_t load4(const uint16_t* p) { return vreinterpret_f16_u16(vld1_u16(p)); }

static inline void store4(uint16_t* p, float16x4_t v) { vst1_u16(p, vreinterpret_u16_f16(v)); }

static inline float16x4_t epilogue4(float16x4_t acc, uint16_t bias, int act) {
    const float32x4_t bb = vdupq_n_f32(fp16_to_fp32(bias));
    const float32x4_t v = epilogue128(vcvt_f32_f16(acc), bb, act);
    return vcvt_f16_f32(v);
}

// Expand ON lane-broadcast FMAs from one weight vector; the lane index must be an immediate.
template <int I, int ON, int V>
struct LaneFma {
    static inline void run(float16x8_t acc[ON][V], const float16x8_t av[V], const float16x8_t wv) {
        if constexpr (I < ON) {
            for (int v = 0; v < V; v++) acc[I][v] = vfmaq_laneq_f16(acc[I][v], av[v], wv, I);
            LaneFma<I + 1, ON, V>::run(acc, av, wv);
        }
    }
};

// 4-column tail: four half lanes in a 64-bit vector; the weight vector is still the packed
// half8 block and vfma_laneq_f16 broadcasts its lane.
template <int I, int ON>
struct LaneFma4 {
    static inline void run(float16x4_t acc[ON], float16x4_t av, float16x8_t wv) {
        if constexpr (I < ON) {
            acc[I] = vfma_laneq_f16(acc[I], av, wv, I);
            LaneFma4<I + 1, ON>::run(acc, av, wv);
        }
    }
};

// V = number of half8 column vectors per tile (8*V output columns), ON = output channels,
// wb points at the packed weight block for these ON channels. Each k loads one weight vector
// and feeds V FMAs per channel.
template <int V, int ON>
static inline void gemm_tile(const uint16_t* __restrict wb, const uint16_t* __restrict a_tile,
                             uint16_t* __restrict c, int m, int k, const uint16_t* __restrict bias,
                             int m0, int j, int act, int a_stride, int ob) {
    float16x8_t acc[ON][V];
    const float16x8_t zero = vdupq_n_f16((__fp16)0.0f);
    for (int i = 0; i < ON; i++)
        for (int v = 0; v < V; v++) acc[i][v] = zero;
    const uint16_t* ap = a_tile + j;
    for (int kk = 0; kk < k; kk++, ap += a_stride) {
        float16x8_t av[V];
        for (int v = 0; v < V; v++) av[v] = load8(ap + 8 * v);
        const float16x8_t wv = load8(wb + (size_t)kk * 8);
        LaneFma<0, ON, V>::run(acc, av, wv);
    }
    for (int i = 0; i < ON; i++) {
        uint16_t* row = c + (size_t)(ob + i) * m + m0 + j;
        for (int v = 0; v < V; v++) store8(row + 8 * v, epilogue8(acc[i][v], bias[ob + i], act));
    }
}

template <int V>
static inline void gemm_tile_dispatch(const uint16_t* __restrict wb, const uint16_t* __restrict a_tile,
                                      uint16_t* __restrict c, int m, int k, const uint16_t* __restrict bias,
                                      int m0, int j, int act, int a_stride, int ob, int on) {
    switch (on) {
        case 1: gemm_tile<V, 1>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 2: gemm_tile<V, 2>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 3: gemm_tile<V, 3>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 4: gemm_tile<V, 4>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 5: gemm_tile<V, 5>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 6: gemm_tile<V, 6>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 7: gemm_tile<V, 7>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        default: gemm_tile<V, 8>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
    }
}

template <int V>
static inline void gemm_block(const uint16_t* __restrict w, const uint16_t* __restrict a_tile,
                              uint16_t* __restrict c, int oc, int m, int k, const uint16_t* __restrict bias,
                              int m0, int j, int act, int a_stride) {
    for (int ob = 0; ob < oc; ob += 8) {
        const uint16_t* wb = w + (size_t)(ob / 8) * (size_t)k * 8;
        gemm_tile_dispatch<V>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob, std::min(8, oc - ob));
    }
}

template <int ON>
static inline void gemm_tile4(const uint16_t* __restrict wb, const uint16_t* __restrict a_tile,
                              uint16_t* __restrict c, int m, int k, const uint16_t* __restrict bias,
                              int m0, int j, int act, int a_stride, int ob) {
    float16x4_t acc[ON];
    const float16x4_t zero = vdup_n_f16((__fp16)0.0f);
    for (int i = 0; i < ON; i++) acc[i] = zero;
    const uint16_t* ap = a_tile + j;
    for (int kk = 0; kk < k; kk++, ap += a_stride) {
        const float16x4_t av = load4(ap);
        const float16x8_t wv = load8(wb + (size_t)kk * 8);
        LaneFma4<0, ON>::run(acc, av, wv);
    }
    for (int i = 0; i < ON; i++) {
        uint16_t* row = c + (size_t)(ob + i) * m + m0 + j;
        store4(row, epilogue4(acc[i], bias[ob + i], act));
    }
}

static inline void gemm_tile4_dispatch(const uint16_t* __restrict wb, const uint16_t* __restrict a_tile,
                                       uint16_t* __restrict c, int m, int k, const uint16_t* __restrict bias,
                                       int m0, int j, int act, int a_stride, int ob, int on) {
    switch (on) {
        case 1: gemm_tile4<1>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 2: gemm_tile4<2>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 3: gemm_tile4<3>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 4: gemm_tile4<4>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 5: gemm_tile4<5>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 6: gemm_tile4<6>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        case 7: gemm_tile4<7>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
        default: gemm_tile4<8>(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob); break;
    }
}

static inline void gemm_block4(const uint16_t* __restrict w, const uint16_t* __restrict a_tile,
                               uint16_t* __restrict c, int oc, int m, int k, const uint16_t* __restrict bias,
                               int m0, int j, int act, int a_stride) {
    for (int ob = 0; ob < oc; ob += 8) {
        const uint16_t* wb = w + (size_t)(ob / 8) * (size_t)k * 8;
        gemm_tile4_dispatch(wb, a_tile, c, m, k, bias, m0, j, act, a_stride, ob, std::min(8, oc - ob));
    }
}

static inline void gemm_tail(const uint16_t* __restrict w, const uint16_t* __restrict a_tile,
                             uint16_t* __restrict c, int oc, int m, int k,
                             const uint16_t* __restrict bias, int m0, int j, int act, int a_stride) {
    for (int i = 0; i < oc; i++) {
        const uint16_t* wp = w + (size_t)(i / 8) * (size_t)k * 8 + (size_t)(i % 8);
        uint16_t acc = 0;
        for (int kk = 0; kk < k; kk++) {
            const float prod = fp16_to_fp32(wp[(size_t)kk * 8]) *
                               fp16_to_fp32(a_tile[(size_t)kk * a_stride + j]);
            acc = fp32_to_fp16(fp16_to_fp32(acc) + prod);
        }
        float s = fp16_to_fp32(acc) + fp16_to_fp32(bias[i]);
        if (act == 1) s = s / (1.f + std::exp(-s));
        c[(size_t)i * m + m0 + j] = fp32_to_fp16(s);
    }
}

static void gemm_f16acc(const uint16_t* __restrict w, const uint16_t* __restrict a_tile, uint16_t* __restrict c,
                        int oc, int m, int k, const uint16_t* __restrict bias, int m0, int mn, int act,
                        int a_stride) {
    int j = 0;
    for (; j + 24 <= mn; j += 24)
        gemm_block<3>(w, a_tile, c, oc, m, k, bias, m0, j, act, a_stride);
    if (j + 16 <= mn) {
        gemm_block<2>(w, a_tile, c, oc, m, k, bias, m0, j, act, a_stride);
        j += 16;
    }
    for (; j + 8 <= mn; j += 8)
        gemm_block<1>(w, a_tile, c, oc, m, k, bias, m0, j, act, a_stride);
    for (; j + 4 <= mn; j += 4)
        gemm_block4(w, a_tile, c, oc, m, k, bias, m0, j, act, a_stride);
    for (; j < mn; j++) gemm_tail(w, a_tile, c, oc, m, k, bias, m0, j, act, a_stride);
}

template <int V, int ON>
static inline void conv_tile(const uint16_t* __restrict wb, const uint16_t* __restrict src,
                             const int* __restrict koff, int nk, uint16_t* __restrict c, int m,
                             const uint16_t* __restrict bias, int ob, int j, int act) {
    float16x8_t acc[ON][V];
    const float16x8_t zero = vdupq_n_f16((__fp16)0.0f);
    for (int i = 0; i < ON; i++)
        for (int v = 0; v < V; v++) acc[i][v] = zero;
    for (int kk = 0; kk < nk; kk++) {
        float16x8_t av[V];
        for (int v = 0; v < V; v++) av[v] = load8(src + koff[kk] + j + 8 * v);
        const float16x8_t wv = load8(wb + (size_t)kk * 8);
        LaneFma<0, ON, V>::run(acc, av, wv);
    }
    for (int i = 0; i < ON; i++) {
        uint16_t* row = c + (size_t)(ob + i) * m + j;
        for (int v = 0; v < V; v++) store8(row + 8 * v, epilogue8(acc[i][v], bias[ob + i], act));
    }
}

template <int V>
static inline void conv_tile_dispatch(const uint16_t* __restrict wb, const uint16_t* __restrict src,
                                      const int* __restrict koff, int nk, uint16_t* __restrict c, int m,
                                      const uint16_t* __restrict bias, int ob, int j, int on, int act) {
    switch (on) {
        case 1: conv_tile<V, 1>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 2: conv_tile<V, 2>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 3: conv_tile<V, 3>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 4: conv_tile<V, 4>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 5: conv_tile<V, 5>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 6: conv_tile<V, 6>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 7: conv_tile<V, 7>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        default: conv_tile<V, 8>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
    }
}

template <int V>
static inline void conv_block(const uint16_t* __restrict w, const uint16_t* __restrict src,
                              const int* __restrict koff, int nk, uint16_t* __restrict c, int oc, int m,
                              const uint16_t* __restrict bias, int j, int act) {
    for (int ob = 0; ob < oc; ob += 8) {
        const uint16_t* wb = w + (size_t)(ob / 8) * (size_t)nk * 8;
        conv_tile_dispatch<V>(wb, src, koff, nk, c, m, bias, ob, j, std::min(8, oc - ob), act);
    }
}

template <int ON>
static inline void conv_tile4(const uint16_t* __restrict wb, const uint16_t* __restrict src,
                              const int* __restrict koff, int nk, uint16_t* __restrict c, int m,
                              const uint16_t* __restrict bias, int ob, int j, int act) {
    float16x4_t acc[ON];
    const float16x4_t zero = vdup_n_f16((__fp16)0.0f);
    for (int i = 0; i < ON; i++) acc[i] = zero;
    for (int kk = 0; kk < nk; kk++) {
        const float16x4_t av = load4(src + koff[kk] + j);
        const float16x8_t wv = load8(wb + (size_t)kk * 8);
        LaneFma4<0, ON>::run(acc, av, wv);
    }
    for (int i = 0; i < ON; i++) {
        uint16_t* row = c + (size_t)(ob + i) * m + j;
        store4(row, epilogue4(acc[i], bias[ob + i], act));
    }
}

static inline void conv_tile4_dispatch(const uint16_t* __restrict wb, const uint16_t* __restrict src,
                                       const int* __restrict koff, int nk, uint16_t* __restrict c, int m,
                                       const uint16_t* __restrict bias, int ob, int j, int on, int act) {
    switch (on) {
        case 1: conv_tile4<1>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 2: conv_tile4<2>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 3: conv_tile4<3>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 4: conv_tile4<4>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 5: conv_tile4<5>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 6: conv_tile4<6>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        case 7: conv_tile4<7>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
        default: conv_tile4<8>(wb, src, koff, nk, c, m, bias, ob, j, act); break;
    }
}

static inline void conv_block4(const uint16_t* __restrict w, const uint16_t* __restrict src,
                               const int* __restrict koff, int nk, uint16_t* __restrict c, int oc, int m,
                               const uint16_t* __restrict bias, int j, int act) {
    for (int ob = 0; ob < oc; ob += 8) {
        const uint16_t* wb = w + (size_t)(ob / 8) * (size_t)nk * 8;
        conv_tile4_dispatch(wb, src, koff, nk, c, m, bias, ob, j, std::min(8, oc - ob), act);
    }
}

static inline void conv_tail(const uint16_t* __restrict w, const uint16_t* __restrict src,
                             const int* __restrict koff, int nk, uint16_t* __restrict c, int oc, int m,
                             const uint16_t* __restrict bias, int j, int act) {
    for (int i = 0; i < oc; i++) {
        const uint16_t* wp = w + (size_t)(i / 8) * (size_t)nk * 8 + (size_t)(i % 8);
        uint16_t acc = 0;
        for (int kk = 0; kk < nk; kk++) {
            const float prod = fp16_to_fp32(wp[(size_t)kk * 8]) * fp16_to_fp32(src[(size_t)koff[kk] + j]);
            acc = fp32_to_fp16(fp16_to_fp32(acc) + prod);
        }
        float s = fp16_to_fp32(acc) + fp16_to_fp32(bias[i]);
        if (act == 1) s = s / (1.f + std::exp(-s));
        c[(size_t)i * m + j] = fp32_to_fp16(s);
    }
}

static void conv_gemm_f16acc(const uint16_t* __restrict w, const uint16_t* __restrict src,
                             const int* __restrict koff, int nk, uint16_t* __restrict c, int oc, int m,
                             const uint16_t* __restrict bias, int mn, int act) {
    int j = 0;
    for (; j + 24 <= mn; j += 24) conv_block<3>(w, src, koff, nk, c, oc, m, bias, j, act);
    if (j + 16 <= mn) {
        conv_block<2>(w, src, koff, nk, c, oc, m, bias, j, act);
        j += 16;
    }
    for (; j + 8 <= mn; j += 8) conv_block<1>(w, src, koff, nk, c, oc, m, bias, j, act);
    for (; j + 4 <= mn; j += 4) conv_block4(w, src, koff, nk, c, oc, m, bias, j, act);
    for (; j < mn; j++) conv_tail(w, src, koff, nk, c, oc, m, bias, j, act);
}

}  // namespace

const CpuKernels16& kernels_neon_f16acc() {
    static const CpuKernels16 k{"neon+fp16acc", gemm_f16acc, kernels_neon_f16().silu_inplace, conv_gemm_f16acc,
                                nullptr, nullptr, nullptr, nullptr, true, kernels_neon_f16().matmul_block, true};
    return k;
}

#else
// The toolchain did not enable FEAT_FP16 vector arithmetic (e.g. an ARM64 MSVC build without
// the architecture switch). Keep selection working by aliasing the fp32-accumulate kernels.
const CpuKernels16& kernels_neon_f16acc() { return kernels_neon_f16(); }
#endif

}  // namespace yolo
