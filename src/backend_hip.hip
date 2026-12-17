// backend_hip.hip - ROCm/HIP backend.
//
// Convolution: MIOpen (Solution API, per-shape timing) with an im2col + hipBLAS fallback.
// MatMul: hipBLAS strided-batched GEMM (attention).
// Everything else: small purpose-built kernels.
#include "graph.h"
#include "lowering.h"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hip/hip_fp16.h>
#include <miopen/miopen.h>
#include <hipdnn_frontend.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#define HIP_CHECK(x)                                                                    \
    do {                                                                                \
        hipError_t e_ = (x);                                                            \
        if (e_ != hipSuccess) fail(strfmt("%s failed: %s", #x, hipGetErrorString(e_))); \
    } while (0)
#define BLAS_CHECK(x)                                                                     \
    do {                                                                                  \
        hipblasStatus_t e_ = (x);                                                         \
        if (e_ != HIPBLAS_STATUS_SUCCESS) fail(strfmt("%s failed: %d", #x, (int)e_));     \
    } while (0)
#define MIO_CHECK(x)                                                                      \
    do {                                                                                  \
        miopenStatus_t e_ = (x);                                                          \
        if (e_ != miopenStatusSuccess) fail(strfmt("%s failed: %d", #x, (int)e_));        \
    } while (0)

namespace yolo {

// hipblasHalf is a plain 16-bit word in this ROCm build (not __half), so scalar 1.0/0.0
// arguments have to be bit-copied rather than cast.
static inline hipblasHalf hblas_half(float v) {
    const __half h = __float2half(v);
    hipblasHalf r = 0;
    std::memcpy(&r, &h, sizeof(r));
    return r;
}

// ---------------------------------------------------------------- dtype
// In --fp16 mode *every* device buffer (weights, biases and activations) is
// stored as __half, so the kernels below are templated and differ only in their
// load/store width. Values are promoted to float for the actual arithmetic:
// half is the storage format here. The packed-half FMA comes from MIOpen's half
// convolution on the heavy layers; the small ops below run in fp32 internally
// and round only when they write, which is exactly what torch.half does too.
__device__ __forceinline__ float ld1(const float* p) { return *p; }
__device__ __forceinline__ float ld1(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ void st1(float* p, float v) { *p = v; }
__device__ __forceinline__ void st1(__half* p, float v) { *p = __float2half(v); }

// ---------------------------------------------------------------- elementwise
template <typename T>
__global__ void k_silu(const T* __restrict__ x, T* __restrict__ y, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = ld1(x + i);
        st1(y + i, v / (1.f + expf(-v)));
    }
}

template <typename T>
__global__ void k_sigmoid(const T* __restrict__ x, T* __restrict__ y, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) st1(y + i, 1.f / (1.f + expf(-ld1(x + i))));
}

template <typename T>
__global__ void k_add(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ y, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) st1(y + i, ld1(a + i) + ld1(b + i));
}

template <typename T>
__global__ void k_sub(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ y, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) st1(y + i, ld1(a + i) - ld1(b + i));
}

template <typename T>
__global__ void k_mul(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ y, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) st1(y + i, ld1(a + i) * ld1(b + i));
}

template <typename T>
__global__ void k_div(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ y, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) st1(y + i, ld1(a + i) / ld1(b + i));
}

template <typename T>
__global__ void k_scale(const T* __restrict__ a, T* __restrict__ y, long long n, float s) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) st1(y + i, ld1(a + i) * s);
}

// Packed fp16 elementwise path. Add/Sub/Mul/Div use native half2 arithmetic; the
// transcendental activations promote the pair to float2 to match the scalar fp16 path.
__device__ __forceinline__ __half2 h2_silu(__half2 v) {
    const float2 f = __half22float2(v);
    return __floats2half2_rn(f.x / (1.f + expf(-f.x)), f.y / (1.f + expf(-f.y)));
}

__device__ __forceinline__ __half2 h2_sigmoid(__half2 v) {
    const float2 f = __half22float2(v);
    return __floats2half2_rn(1.f / (1.f + expf(-f.x)), 1.f / (1.f + expf(-f.y)));
}

__global__ void k_silu_h2(const __half2* __restrict__ x, __half2* __restrict__ y, long long n) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) y[i / 2] = h2_silu(x[i / 2]);
    else if (i < n) reinterpret_cast<__half*>(y)[i] =
        __float2half(__half2float(x[i / 2].x) / (1.f + expf(-__half2float(x[i / 2].x))));
}

__global__ void k_sigmoid_h2(const __half2* __restrict__ x, __half2* __restrict__ y, long long n) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) y[i / 2] = h2_sigmoid(x[i / 2]);
    else if (i < n) reinterpret_cast<__half*>(y)[i] =
        __float2half(1.f / (1.f + expf(-__half2float(x[i / 2].x))));
}

__global__ void k_add_h2(const __half2* __restrict__ a, const __half2* __restrict__ b, __half2* __restrict__ y,
                         long long n) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) y[i / 2] = __hadd2(a[i / 2], b[i / 2]);
    else if (i < n) reinterpret_cast<__half*>(y)[i] = __hadd(a[i / 2].x, b[i / 2].x);
}

__global__ void k_sub_h2(const __half2* __restrict__ a, const __half2* __restrict__ b, __half2* __restrict__ y,
                         long long n) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) y[i / 2] = __hsub2(a[i / 2], b[i / 2]);
    else if (i < n) reinterpret_cast<__half*>(y)[i] = __hsub(a[i / 2].x, b[i / 2].x);
}

__global__ void k_mul_h2(const __half2* __restrict__ a, const __half2* __restrict__ b, __half2* __restrict__ y,
                         long long n) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) y[i / 2] = __hmul2(a[i / 2], b[i / 2]);
    else if (i < n) reinterpret_cast<__half*>(y)[i] = __hmul(a[i / 2].x, b[i / 2].x);
}

__global__ void k_div_h2(const __half2* __restrict__ a, const __half2* __restrict__ b, __half2* __restrict__ y,
                         long long n) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) y[i / 2] = a[i / 2] / b[i / 2];
    else if (i < n) reinterpret_cast<__half*>(y)[i] = a[i / 2].x / b[i / 2].x;
}

__global__ void k_scale_h2(const __half2* __restrict__ a, __half2* __restrict__ y, long long n, float s) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const __half2 scale = __float2half2_rn(s);
    if (i + 1 < n) y[i / 2] = __hmul2(a[i / 2], scale);
    else if (i < n) reinterpret_cast<__half*>(y)[i] = __hmul(a[i / 2].x, __low2half(scale));
}

// fused epilogue: y = act(y + bias[c]) -- runs on every conv output, so it also
// has to work when y and b are half.
template <typename T>
__global__ void k_bias_act(T* __restrict__ y, const T* __restrict__ b, long long oc, long long m, int act) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= oc * m) return;
    float v = ld1(y + i) + ld1(b + i / m);
    if (act == 1) v = v / (1.f + expf(-v));
    st1(y + i, v);
}

__global__ void k_bias_act_h2(__half2* __restrict__ y, const __half* __restrict__ b, long long oc, long long m,
                              int act) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= oc * m) return;
    if (i + 1 < oc * m) {
        const long long c0 = i / m, c1 = (i + 1) / m;
        // add the bias and apply the activation in float, store back as half: doing this in half
        // (__hadd2 + h2_silu) was the main reason fp16 disagreed with fp32 by ~0.5 on the logits
        float2 v = __half22float2(y[i / 2]);
        v.x += __half2float(b[c0]);
        v.y += __half2float(b[c1]);
        if (act == 1) {
            v.x = v.x / (1.f + expf(-v.x));
            v.y = v.y / (1.f + expf(-v.y));
        }
        y[i / 2] = __floats2half2_rn(v.x, v.y);
    } else {
        const float v = __half2float(y[i / 2].x) + __half2float(b[i / m]);
        reinterpret_cast<__half*>(y)[i] = __float2half(act == 1 ? v / (1.f + expf(-v)) : v);
    }
}

// ---------------------------------------------------------------- conv helpers
template <typename T>
__global__ void k_im2col(const T* __restrict__ x, T* __restrict__ col, int icg, int ih, int iw, int oh, int ow, int kh,
                         int kw, int sh, int sw, int ph, int pw, int dh, int dw, long long total, long long m_total,
                         int g) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        const long long k = idx / m_total;
        const long long m = idx % m_total;
        const int ci = (int)(k / (kh * kw));
        const int r = (int)(k % (kh * kw));
        const int ky = r / kw, kx = r % kw;
        const int oy = (int)(m / ow), ox = (int)(m % ow);
        const int iy = oy * sh - ph + ky * dh;
        const int ix = ox * sw - pw + kx * dw;
        float v = 0.f;
        if (iy >= 0 && iy < ih && ix >= 0 && ix < iw)
            v = ld1(x + ((long long)(g * icg + ci) * ih * iw + (long long)iy * iw + ix));
        st1(col + idx, v);
    }
}

template <typename T>
__global__ void k_dwconv(const T* __restrict__ x, const T* __restrict__ w, const T* __restrict__ b, T* __restrict__ y,
                         int ih, int iw, int oh, int ow, int kh, int kw, int sh, int sw, int ph, int pw, int dh,
                         int dw, long long total, int act) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        const int ox = (int)(idx % ow);
        const int oy = (int)((idx / ow) % oh);
        const int ch = (int)(idx / ((long long)ow * oh));
        float s = b ? ld1(b + ch) : 0.f;
        const T* src = x + (long long)ch * ih * iw;
        const T* wp = w + (long long)ch * kh * kw;
        for (int ky = 0; ky < kh; ky++) {
            const int iy = oy * sh - ph + ky * dh;
            if (iy < 0 || iy >= ih) continue;
            for (int kx = 0; kx < kw; kx++) {
                const int ix = ox * sw - pw + kx * dw;
                if (ix >= 0 && ix < iw) s += ld1(src + (long long)iy * iw + ix) * ld1(wp + ky * kw + kx);
            }
        }
        if (act == 1) s = s / (1.f + expf(-s));
        st1(y + idx, s);
    }
}

// direct convolution: one thread per output element; wins on small/awkward shapes where MIOpen's
// solutions are poor (stem 3-channel layers), loses on large 3x3 (autotune decides per shape).
template <typename T>
__global__ void k_conv_direct(const T* __restrict__ x, const T* __restrict__ w, const T* __restrict__ b,
                              T* __restrict__ y, int IC, int IH, int IW, int OC, int OH, int OW, int kh, int kw, int sh,
                              int sw, int ph, int pw, int dh, int dw, int act, long long total) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        const int ox = (int)(idx % OW);
        const long long t = idx / OW;
        const int oy = (int)(t % OH);
        const int oc = (int)(t / OH);
        float s = b ? ld1(b + oc) : 0.f;
        const T* wp = w + (long long)oc * IC * kh * kw;
        for (int ic = 0; ic < IC; ic++) {
            const T* src = x + (long long)ic * IH * IW;
            const T* wc = wp + (long long)ic * kh * kw;
            for (int ky = 0; ky < kh; ky++) {
                const int iy = oy * sh - ph + ky * dh;
                if (iy < 0 || iy >= IH) continue;
                for (int kx = 0; kx < kw; kx++) {
                    const int ix = ox * sw - pw + kx * dw;
                    if (ix >= 0 && ix < IW) s += ld1(src + (long long)iy * IW + ix) * ld1(wc + ky * kw + kx);
                }
            }
        }
        if (act == 1) s = s / (1.f + expf(-s));
        st1(y + idx, s);
    }
}

// ---------------------------------------------------------------- layout kernels
template <typename T>
__global__ void k_copy_channels(const T* __restrict__ src, T* __restrict__ dst, int csrc, int csrc0, int cdst,
                                int cdst0, int len, int hw, long long total) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        const long long per = (long long)len * hw;
        const int nb = (int)(idx / per);
        const long long r = idx % per;
        const int cc = (int)(r / hw);
        const int e = (int)(r % hw);
        st1(dst + ((long long)nb * cdst + cdst0 + cc) * hw + e, ld1(src + ((long long)nb * csrc + csrc0 + cc) * hw + e));
    }
}

// channel-wise copies (concat/split on axis 1) are dtype-agnostic: move 16 bytes at a time,
// so one kernel serves both fp32 (4 floats) and fp16 (8 halves).
__global__ void k_concat_u4(const uint4* __restrict__ src, uint4* __restrict__ dst, int cs, int cdst, int c0, int hwv) {
    const int nc = blockIdx.y;
    const int c = nc % cs, n = nc / cs;
    uint4* d = dst + ((size_t)n * cdst + c0 + c) * hwv;
    const uint4* s = src + (size_t)nc * hwv;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hwv; i += gridDim.x * blockDim.x) d[i] = s[i];
}

__global__ void k_split_u4(const uint4* __restrict__ src, uint4* __restrict__ dst, int csrc, int c0, int cdst, int hwv) {
    const int nc = blockIdx.y;
    const int c = nc % cdst, n = nc / cdst;
    const uint4* s = src + ((size_t)n * csrc + c0 + c) * hwv;
    uint4* d = dst + (size_t)nc * hwv;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hwv; i += gridDim.x * blockDim.x) d[i] = s[i];
}

template <typename T>
__global__ void k_split_axis(const T* __restrict__ s, T* __restrict__ y, long long total, long long asz_inner,
                             int idim_axis, int off, long long inner) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        const long long q = idx / asz_inner;
        const long long r = idx - q * asz_inner;
        st1(y + idx, ld1(s + (q * idim_axis + off) * inner + r));
    }
}

template <typename T>
__global__ void k_upsample(const T* __restrict__ x, T* __restrict__ y, int ih, int iw, int oh, int ow, int scale,
                           long long total) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        const int ox = (int)(idx % ow);
        const int oy = (int)((idx / ow) % oh);
        const long long nc = idx / ((long long)oh * ow);
        st1(y + idx, ld1(x + nc * ih * iw + (long long)(oy / scale) * iw + (ox / scale)));
    }
}

template <typename T>
__global__ void k_maxpool(const T* __restrict__ x, T* __restrict__ y, int ih, int iw, int oh, int ow, int ksize, int s,
                          int p, long long total) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        const int ox = (int)(idx % ow);
        const int oy = (int)((idx / ow) % oh);
        const long long ch = idx / ((long long)oh * ow);
        const T* src = x + ch * ih * iw;
        float mx = -INFINITY;
        for (int ky = 0; ky < ksize; ky++) {
            const int iy = oy * s - p + ky;
            if (iy < 0 || iy >= ih) continue;
            for (int kx = 0; kx < ksize; kx++) {
                const int ix = ox * s - p + kx;
                if (ix >= 0 && ix < iw) mx = fmaxf(mx, ld1(src + (long long)iy * iw + ix));
            }
        }
        st1(y + idx, mx);
    }
}

template <typename T>
__global__ void k_transpose(const T* __restrict__ x, T* __restrict__ y, const int* __restrict__ odim,
                            const int* __restrict__ perm, const long long* __restrict__ instride, long long total) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        long long rem = idx;
        const long long i3 = rem % odim[3];
        rem /= odim[3];
        const long long i2 = rem % odim[2];
        rem /= odim[2];
        const long long i1 = rem % odim[1];
        const long long i0 = rem / odim[1];
        const long long idxs[4] = {i0, i1, i2, i3};
        long long src = 0;
        for (int d = 0; d < 4; d++) src += idxs[d] * instride[perm[d]];
        st1(y + idx, ld1(x + src));
    }
}

// naive matmul kept as a fallback for tiny batches
template <typename T>
__global__ void k_matmul_naive(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ c, int M, int K, int N,
                               long long sa, long long sb, long long sc, int batch, long long total) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        const int j = (int)(idx % N);
        const long long r = idx / N;
        const int i = (int)(r % M);
        const int bb = (int)(r / M);
        if (bb >= batch) continue;
        const T* ab = a + (long long)bb * sa;
        const T* bp = b + (long long)bb * sb;
        float acc = 0.f;
        for (int k = 0; k < K; k++) acc += ld1(ab + (long long)i * K + k) * ld1(bp + (long long)k * N + j);
        st1(c + (long long)bb * sc + (long long)i * N + j, acc);
    }
}

// in-place last-dim softmax; the max and the sum are accumulated in fp32 and the
// exponentials are recomputed on write so half storage does not eat the reduction.
template <typename T>
__global__ void k_softmax_last(T* __restrict__ y, int W, long long outer) {
    extern __shared__ float sh[];
    for (long long i = (long long)blockIdx.x; i < outer; i += gridDim.x) {
        T* p = y + i * W;
        float mx = -INFINITY;
        for (int j = threadIdx.x; j < W; j += blockDim.x) mx = fmaxf(mx, ld1(p + j));
        sh[threadIdx.x] = mx;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < (unsigned)s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
            __syncthreads();
        }
        mx = sh[0];
        float sum = 0.f;
        for (int j = threadIdx.x; j < W; j += blockDim.x) sum += expf(ld1(p + j) - mx);
        sh[threadIdx.x] = sum;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < (unsigned)s) sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
        }
        const float inv = 1.f / sh[0];
        for (int j = threadIdx.x; j < W; j += blockDim.x) st1(p + j, expf(ld1(p + j) - mx) * inv);
        __syncthreads();
    }
}
// ---------------------------------------------------------------- backend
class HipBackend : public Backend {
public:
    struct ConvKey {
        int n, c, h, w, k, kh, kw, sh, sw, ph, pw, dh, dw, g;
        bool operator<(const ConvKey& o) const {
            return std::tie(n, c, h, w, k, kh, kw, sh, sw, ph, pw, dh, dw, g) <
                   std::tie(o.n, o.c, o.h, o.w, o.k, o.kh, o.kw, o.sh, o.sw, o.ph, o.pw, o.dh, o.dw, o.g);
        }
    };
    struct MioEntry {
        miopenTensorDescriptor_t xd = nullptr, wd = nullptr, yd = nullptr;
        miopenConvolutionDescriptor_t cd = nullptr;
        uint64_t sol = 0;
        size_t ws = 0;
        float ms = 0.f;
        int kind = 0;  // 0 = miopen fp32, 1 = direct kernel, 2 = miopen fp16
    };
    // hipDNN plan for one conv shape. Building it costs ~0.1 ms, so no on-disk cache is needed.
    struct DnnEntry {
        std::shared_ptr<hipdnn_frontend::graph::Graph> graph;
        int64_t ws = 0;
    };

    ~HipBackend() override {

        dnn_plan_.clear();
        if (dnn_) hipdnnDestroy(dnn_);
        if (dnn_ws_) hipFree(dnn_ws_);
        for (auto& kv : miopen_plan_) {
            if (kv.second.xd) miopenDestroyTensorDescriptor(kv.second.xd);
            if (kv.second.wd) miopenDestroyTensorDescriptor(kv.second.wd);
            if (kv.second.yd) miopenDestroyTensorDescriptor(kv.second.yd);
            if (kv.second.cd) miopenDestroyConvolutionDescriptor(kv.second.cd);
        }
        if (miopen_) miopenDestroy(miopen_);
        if (ws_) hipFree(ws_);
        if (blas_) hipblasDestroy(blas_);
        if (col_) hipFree(col_);
        if (d_odim_) hipFree(d_odim_);
        if (d_perm_) hipFree(d_perm_);
        if (d_instride_) hipFree(d_instride_);
        for (void* p : dev_)
            if (p) hipFree(p);
    }

    const char* name() const override { return name_.c_str(); }
    void request_timings(bool on) override { prof_ = on; }

    void prepare(Model& m) override {
        model_ = &m;
        fp16_ = m.meta.fp16;
        scalar_elem_ = getenv("YOLO_HIP_SCALAR_ELEM") != nullptr &&
                       std::string(getenv("YOLO_HIP_SCALAR_ELEM")) != "0";
        HIP_CHECK(hipGetDevice(&dev_id_));
        if (getenv("YOLO_INFO")) fprintf(stderr, "hip: getDevice ok (%d)\n", dev_id_);

        BLAS_CHECK(hipblasCreate(&blas_));
        BLAS_CHECK(hipblasSetStream(blas_, stream_));  // GEMM must be ordered with the frame's stream
        if (getenv("YOLO_INFO")) fprintf(stderr, "hip: hipblasCreate ok\n");
        dev_.assign(m.tensors.size(), nullptr);
        std::vector<__half> tmp;
        for (size_t i = 0; i < m.tensors.size(); i++) {
            auto& t = m.tensors[i];
            const size_t n = (size_t)t.desc.elems();
            HIP_CHECK(hipMalloc(&dev_[i], elemsize() * n));
            // weights and biases are uploaded once; in fp16 mode they are packed as half here,
            // so the convolution path never converts them again
            if (t.kind == TensorKind::Weight || t.kind == TensorKind::Bias) {
                if (fp16_) {
                    tmp.resize(n);
                    for (size_t k = 0; k < n; k++) tmp[k] = __float2half(t.host[k]);
                    HIP_CHECK(hipMemcpy(dev_[i], tmp.data(), elemsize() * n, hipMemcpyHostToDevice));
                } else {
                    HIP_CHECK(hipMemcpy(dev_[i], t.host.data(), elemsize() * n, hipMemcpyHostToDevice));
                }
            }
        }
        if (getenv("YOLO_INFO")) fprintf(stderr, "hip: %zu tensor allocations done\n", dev_.size());
        col_ = nullptr;
        col_elems_ = max_col_elems(m) + 64;
        HIP_CHECK(hipMalloc(&col_, elemsize() * col_elems_));
        HIP_CHECK(hipMalloc(&d_odim_, sizeof(int) * 4));
        HIP_CHECK(hipMalloc(&d_perm_, sizeof(int) * 4));
        HIP_CHECK(hipMalloc(&d_instride_, sizeof(long long) * 4));

        const char* mode = getenv("YOLO_HIP_CONV");
        use_miopen_ = !(mode && std::string(mode) == "im2col");
        // Measured on RX 6800 XT (yolov8n, 40 conv shapes): hipDNN 3.82 / 3.49 ms (fp32/fp16) vs
        // MIOpen+autotune 3.61 / 3.19 ms, so hipDNN stays opt-in (YOLO_HIP_CONV=hipdnn).
        use_hipdnn_ = mode && std::string(mode) == "hipdnn";
        if (use_hipdnn_ && !getenv("MIOPEN_DEBUG_CONV_WINOGRAD")) {
            // hipDNN's MIOpen engine picks a Winograd assembly solution and fails hard when it
            // cannot be JIT-compiled (this ROCm's lld rejects -Wa,-defsym / wavefrontsize64),
            // whereas our own MIOpen path simply skips the candidates that fail to build.
            _putenv_s("MIOPEN_DEBUG_CONV_WINOGRAD", "0");
        }
        if (use_miopen_) {
            // MIOpen needs a writable kernel/find-db cache; default to %TEMP%/yolo_miopen
            if (!getenv("MIOPEN_CUSTOM_CACHE_DIR")) {
                const char* tmp = getenv("TEMP");
                if (!tmp) tmp = getenv("TMP");
                if (!tmp) tmp = ".";
                const std::string dir = std::string(tmp) + "/yolo_miopen";
                std::error_code ec;
                std::filesystem::create_directories(dir, ec);
                _putenv_s("MIOPEN_CUSTOM_CACHE_DIR", dir.c_str());
                _putenv_s("MIOPEN_USER_DB_PATH", dir.c_str());
            }
            // The handle is created lazily: hipDNN runs its own MIOpen engine plugin, and having a
            // second MIOpen context already live in the process made every hipDNN execute fail with
            // "MIOpen error occurred: miopenStatusUnknownError".
        }
        name_ = std::string("hip (") + (use_hipdnn_ ? "hipdnn" : (use_miopen_ ? "miopen" : "im2col+hipblas")) +
                (fp16_ ? ", fp16 activations" : ", fp32") + ")";
        if (use_hipdnn_) init_dnn();

        if (getenv("YOLO_INFO"))
            fprintf(stderr, "hip conv: %s, storage: %s\n", use_miopen_ ? "miopen" : "im2col+hipblas",
                    fp16_ ? "half (weights + activations)" : "float");
    }

    void set_input(int tid, const float* data) override {
        auto& t = model_->T(tid);
        const size_t n = (size_t)t.desc.elems();
        if (!fp16_) {
            HIP_CHECK(hipMemcpyAsync(dev_[(size_t)tid], data, sizeof(float) * n, hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
            return;
        }
        std::vector<__half> tmp(n);
        for (size_t k = 0; k < n; k++) tmp[k] = __float2half(data[k]);
        HIP_CHECK(hipMemcpyAsync(dev_[(size_t)tid], tmp.data(), sizeof(__half) * n, hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
    }

    // One frame's kernel sequence. Kept separate so the same code can be recorded into a graph.
    void run_nodes(bool sync = true) {
        Model& m = *model_;
        static const bool trace = getenv("YOLO_TRACE") != nullptr;
        const bool prof = prof_ || getenv("YOLO_HIP_TIME") != nullptr;
        std::vector<float> host;
        if (prof) {
            ev_start_.assign(m.g.nodes.size(), nullptr);
            ev_end_.assign(m.g.nodes.size(), nullptr);
            for (size_t i = 0; i < m.g.nodes.size(); i++) {
                HIP_CHECK(hipEventCreate(&ev_start_[i]));
                HIP_CHECK(hipEventCreate(&ev_end_[i]));
            }
            timings_.clear();
        }
        for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
            auto& nd = m.g.nodes[ni];
            if (prof) HIP_CHECK(hipEventRecord(ev_start_[ni], stream_));
            compute(m, nd);
            if (prof) HIP_CHECK(hipEventRecord(ev_end_[ni], stream_));
            if (trace) {
                HIP_CHECK(hipStreamSynchronize(stream_));
                const TensorDesc& td = m.D(nd.out[0]);
                host.assign((size_t)td.elems(), 0.f);
                download(nd.out[0], host.data());
                double sum = 0;
                float mn = 1e30f, mx = -1e30f;
                for (float v : host) {
                    sum += v;
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                }
                fprintf(stderr, "  %-9s %-26s mean=%8.4f min=%8.4f max=%8.4f\n", op_name(nd.op), nd.name.c_str(),
                        sum / (double)host.size(), mn, mx);
            }
        }
        if (sync) HIP_CHECK(hipStreamSynchronize(stream_));
        if (prof) {
            for (size_t i = 0; i < m.g.nodes.size(); i++) {
                float ms = 0.f;
                HIP_CHECK(hipEventElapsedTime(&ms, ev_start_[i], ev_end_[i]));
                HIP_CHECK(hipEventDestroy(ev_start_[i]));
                HIP_CHECK(hipEventDestroy(ev_end_[i]));
                timings_.push_back({op_name(m.g.nodes[i].op), m.g.nodes[i].name, ms});
            }
        }
    }

    void run() override { run_nodes(); }

    void get(int tid, float* dst) override { download(tid, dst); }

    std::vector<Timing> timings() const override { return timings_; }

private:
    static size_t max_col_elems(const Model& m) {
        size_t best = 0;
        for (auto& nd : m.g.nodes) {
            if (nd.op != Op::Conv) continue;
            const TensorDesc& in = m.D(nd.in[0]);
            const TensorDesc& o = m.D(nd.out[0]);
            const size_t K = (size_t)(in.c / nd.conv.groups) * nd.conv.kh * nd.conv.kw;
            best = std::max(best, K * (size_t)(o.h * o.w));
        }
        return best;
    }


    template <typename T>
    T* p(int tid) {
        return (T*)dev_[(size_t)tid];
    }
    const TensorDesc& D(int tid) const { return model_->D(tid); }
    size_t elemsize() const { return fp16_ ? sizeof(__half) : sizeof(float); }
    miopenDataType_t mio_dtype() const { return fp16_ ? miopenHalf : miopenFloat; }

    // device -> host with fp16 widening; every readout path (heads, --dump-*, --compare) goes through here
    void download(int tid, float* dst) {
        const size_t n = (size_t)model_->D(tid).elems();
        if (!fp16_) {
            HIP_CHECK(hipStreamSynchronize(stream_));
        HIP_CHECK(hipMemcpyAsync(dst, dev_[(size_t)tid], sizeof(float) * n, hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
            return;
        }
        std::vector<__half> tmp(n);
        HIP_CHECK(hipStreamSynchronize(stream_));
        HIP_CHECK(hipMemcpyAsync(tmp.data(), dev_[(size_t)tid], sizeof(__half) * n, hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        for (size_t k = 0; k < n; k++) dst[k] = __half2float(tmp[k]);
    }

    // fused conv epilogue in whichever storage width is active
    void launch_bias_act(void* yp, int btid, long long oc, long long m, int act) {
        const long long total = oc * m;
        if (fp16_)
            run1d(total, 256, [&](int g, int b) {
                k_bias_act<__half><<<g, b, 0, stream_>>>((__half*)yp, p<__half>(btid), oc, m, act);
            });
        else
            run1d(total, 256, [&](int g, int b) {
                k_bias_act<float><<<g, b, 0, stream_>>>((float*)yp, p<float>(btid), oc, m, act);
            });
    }

    // Conv output pointer, honouring a Concat sink: the producer writes into the Concat
    // buffer at its channel offset and do_concat then skips that input.
    void* outc_ptr(const Node& nd) {
        const WriteTarget wt = conv_write_target(*model_, nd);
        return (char*)dev_[(size_t)wt.tid] + elemsize() * (size_t)wt.elem_off;
    }

    void launch_direct(const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const ConvAttrs a = nd.conv;
        const long long total = (long long)od.c * od.h * od.w;
        void* Y = outc_ptr(nd);
        if (fp16_)
            run1d(total, 256, [&](int g, int b) {
                k_conv_direct<__half><<<g, b, 0, stream_>>>(p<__half>(nd.in[0]), p<__half>(nd.in[1]), p<__half>(nd.in[2]),
                                                (__half*)Y, in.c, in.h, in.w, od.c, od.h, od.w, a.kh, a.kw,
                                                a.sh, a.sw, a.ph, a.pw, a.dh, a.dw, a.act, total);
            });
        else
            run1d(total, 256, [&](int g, int b) {
                k_conv_direct<float><<<g, b, 0, stream_>>>(p<float>(nd.in[0]), p<float>(nd.in[1]), p<float>(nd.in[2]),
                                               (float*)Y, in.c, in.h, in.w, od.c, od.h, od.w, a.kh, a.kw,
                                               a.sh, a.sw, a.ph, a.pw, a.dh, a.dw, a.act, total);
            });
    }

    template <typename F>
    void run1d(long long total, int block, F kernel) {
        if (total <= 0) return;
        long long grid = (total + block - 1) / block;
        if (grid > 65535) grid = 65535;
        kernel((int)grid, block);
    }

    // ---- plan cache -------------------------------------------------------
    std::string plan_dir() const {
        const char* tmp = getenv("TEMP");
        if (!tmp) tmp = getenv("TMP");
        if (!tmp) tmp = ".";
        return std::string(tmp) + "/yolo_miopen";
    }

    void load_plan_cache() {
        std::ifstream f(plan_dir() + (model_->meta.fp16 ? "/plans_v2_fp16.txt" : "/plans_v2_fp32.txt"));
        if (!f) return;
        ConvKey k{};
        uint64_t sid = 0;
        size_t ws = 0;
        while (f >> k.n >> k.c >> k.h >> k.w >> k.k >> k.kh >> k.kw >> k.sh >> k.sw >> k.ph >> k.pw >> k.dh >> k.dw >>
               k.g >> sid >> ws)
            plan_cache_[k] = {sid, ws};
    }

    void save_plans() {
        std::error_code ec;
        std::filesystem::create_directories(plan_dir(), ec);
        std::ofstream f(plan_dir() + (model_->meta.fp16 ? "/plans_v2_fp16.txt" : "/plans_v2_fp32.txt"), std::ios::trunc);
        if (!f) return;
        for (auto& kv : plan_cache_) {
            const ConvKey& k = kv.first;
            f << k.n << ' ' << k.c << ' ' << k.h << ' ' << k.w << ' ' << k.k << ' ' << k.kh << ' ' << k.kw << ' ' << k.sh
              << ' ' << k.sw << ' ' << k.ph << ' ' << k.pw << ' ' << k.dh << ' ' << k.dw << ' ' << k.g << ' '
              << kv.second.first << ' ' << kv.second.second << '\n';
        }
    }

    void save_plan(const ConvKey& k, const MioEntry& e) {
        plan_cache_[k] = {e.sol, e.ws};
        save_plans();
    }

    // ---- dispatch ---------------------------------------------------------
    void compute(Model& m, const Node& nd) {
        if (fp16_)
            compute_t<__half>(m, nd);
        else
            compute_t<float>(m, nd);
    }

    template <typename T>
    void compute_t(Model& m, const Node& nd) {
        switch (nd.op) {
            case Op::Conv: do_conv<T>(m, nd); break;
            case Op::Silu: {
                const long long n = (long long)D(nd.out[0]).elems();
                if (fp16_ && !scalar_elem_)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_silu_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                             reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n);
                    });
                else
                    run1d(n, 256, [&](int g, int b) { k_silu<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.out[0]), n); });
                break;
            }
            case Op::Sigmoid: {
                const long long n = (long long)D(nd.out[0]).elems();
                if (fp16_ && !scalar_elem_)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_sigmoid_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                                reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n);
                    });
                else
                    run1d(n, 256, [&](int g, int b) { k_sigmoid<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.out[0]), n); });
                break;
            }
            case Op::Add: {
                const long long n = (long long)D(nd.out[0]).elems();
                if (fp16_ && !scalar_elem_)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_add_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                            reinterpret_cast<const __half2*>(p<__half>(nd.in[1])),
                                            reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n);
                    });
                else
                    run1d(n, 256,
                          [&](int g, int b) { k_add<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.in[1]), p<T>(nd.out[0]), n); });
                break;
            }
            case Op::Sub: {
                const long long n = (long long)D(nd.out[0]).elems();
                if (fp16_ && !scalar_elem_)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_sub_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                            reinterpret_cast<const __half2*>(p<__half>(nd.in[1])),
                                            reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n);
                    });
                else
                    run1d(n, 256,
                          [&](int g, int b) { k_sub<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.in[1]), p<T>(nd.out[0]), n); });
                break;
            }
            case Op::Mul: {
                const long long n = (long long)D(nd.out[0]).elems();
                if (fp16_ && !scalar_elem_ && nd.in.size() == 2)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_mul_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                            reinterpret_cast<const __half2*>(p<__half>(nd.in[1])),
                                            reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n);
                    });
                else if (fp16_ && !scalar_elem_)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_scale_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                              reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n, nd.scale);
                    });
                else if (nd.in.size() == 2)
                    run1d(n, 256,
                          [&](int g, int b) { k_mul<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.in[1]), p<T>(nd.out[0]), n); });
                else
                    run1d(n, 256,
                          [&](int g, int b) { k_scale<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.out[0]), n, nd.scale); });
                break;
            }
            case Op::Div: {
                const long long n = (long long)D(nd.out[0]).elems();
                if (fp16_ && !scalar_elem_)
                    run1d((n + 1) / 2, 256, [&](int g, int b) {
                        k_div_h2<<<g, b, 0, stream_>>>(reinterpret_cast<const __half2*>(p<__half>(nd.in[0])),
                                            reinterpret_cast<const __half2*>(p<__half>(nd.in[1])),
                                            reinterpret_cast<__half2*>(p<__half>(nd.out[0])), n);
                    });
                else
                    run1d(n, 256, [&](int g, int b) {
                        k_div<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.in[1]), p<T>(nd.out[0]), n);
                    });
                break;
            }
            case Op::MaxPool: do_maxpool<T>(m, nd); break;
            case Op::Upsample: do_upsample<T>(m, nd); break;
            case Op::Concat: do_concat(m, nd); break;
            case Op::Split: do_split(m, nd); break;
            case Op::Reshape: {
                const long long n = (long long)D(nd.out[0]).elems();
                HIP_CHECK(hipMemcpyAsync(dev_[(size_t)nd.out[0]], dev_[(size_t)nd.in[0]], elemsize() * (size_t)n,
                                         hipMemcpyDeviceToDevice, stream_));
                break;
            }
            case Op::Transpose: do_transpose<T>(m, nd); break;
            case Op::MatMul: do_matmul<T>(m, nd); break;
            case Op::Softmax: do_softmax<T>(m, nd); break;
            case Op::Identity: break;
        }
    }

    // ---- convolution ------------------------------------------------------
    template <typename T>
    void bias_act_ptr(T* y, const T* b, long long oc, long long m, int act) {
        const long long total = oc * m;
        if (fp16_ && !scalar_elem_)
            run1d((total + 1) / 2, 256, [&](int g, int blk) {
                k_bias_act_h2<<<g, blk, 0, stream_>>>(reinterpret_cast<__half2*>(y), reinterpret_cast<const __half*>(b), oc, m,
                                          act);
            });
        else
            run1d(total, 256, [&](int g, int blk) { k_bias_act<T><<<g, blk, 0, stream_>>>(y, b, oc, m, act); });
    }

    template <typename T>
    void do_conv(Model& m, const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const T* W = p<T>(nd.in[1]);
        const T* B = p<T>(nd.in[2]);
        const ConvAttrs a = nd.conv;
        const int M = od.h * od.w;
        const int OCg = od.c / a.groups;
        const int ICg = in.c / a.groups;
        const int K = ICg * a.kh * a.kw;
        T* Y = (T*)outc_ptr(nd);
        // one line per distinct conv shape: enough to replay the same shapes through another
        // library (hipDNN / MIOpen) or to feed an offline comparison
        if (getenv("YOLO_HIP_LIST_CONV")) {
            static std::set<std::string> seen;
            char line[256];
            std::snprintf(line, sizeof(line), "conv %d %d %d %d %d %d %d %d %d %d %d %d %d %d", od.n, in.c, in.h,
                          in.w, od.c, a.kh, a.kw, a.sh, a.sw, a.ph, a.pw, a.dh, a.dw, a.groups);
            if (seen.insert(line).second) fprintf(stderr, "%s\n", line);
        }

        if (use_hipdnn_ && do_conv_hipdnn(nd)) return;
        if (use_miopen_ && do_conv_miopen(m, nd)) return;

        // depthwise fallback
        if (a.groups == in.c && a.groups == od.c) {
            const long long total = (long long)od.c * M;
            run1d(total, 256, [&](int g, int b) {
                k_dwconv<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), W, B, Y, in.h, in.w, od.h, od.w, a.kh, a.kw, a.sh, a.sw, a.ph,
                                      a.pw, a.dh, a.dw, total, a.act);
            });
            return;
        }
        for (int grp = 0; grp < a.groups; grp++) {
            const bool pointwise =
                (a.kh == 1 && a.kw == 1 && a.sh == 1 && a.sw == 1 && a.ph == 0 && a.pw == 0 && a.dh == 1 && a.dw == 1);
            const T* A = nullptr;
            if (pointwise) {
                A = p<T>(nd.in[0]) + (size_t)grp * ICg * M;  // NCHW already is [K][M]
            } else {
                const long long total = (long long)K * M;
                T* col = (T*)col_;
                run1d(total, 256, [&](int g, int b) {
                    k_im2col<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), col, ICg, in.h, in.w, od.h, od.w, a.kh, a.kw, a.sh, a.sw,
                                          a.ph, a.pw, a.dh, a.dw, total, M, grp);
                });
                A = col;
            }
            T* Yg = Y + (size_t)grp * OCg * M;
            const T* Wg = W + (size_t)grp * OCg * K;
            // row-major C[OC][M] = W[OC][K] * A[K][M]  ->  column-major (M x OC)
            if (fp16_) {
                const hipblasHalf alpha = hblas_half(1.f), beta = hblas_half(0.f);
                BLAS_CHECK(hipblasHgemm(blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, M, OCg, K, &alpha, (const hipblasHalf*)A, M,
                                        (const hipblasHalf*)Wg, K, &beta, (hipblasHalf*)Yg, M));
            } else {
                const float alpha = 1.f, beta = 0.f;
                BLAS_CHECK(hipblasSgemm(blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, M, OCg, K, &alpha, (const float*)A, M,
                                        (const float*)Wg, K, &beta, (float*)Yg, M));
            }
            bias_act_ptr<T>(Yg, B + (size_t)grp * OCg, OCg, M, a.act);
        }
    }

    void init_dnn() {
        if (dnn_) return;
        if (hipdnnCreate(&dnn_) != HIPDNN_STATUS_SUCCESS) {
            dnn_ = nullptr;
            return;
        }
        hipdnnSetStream(dnn_, stream_);  // same stream as the rest of the frame
        dnn_stream_set_ = true;
    }

    // hipDNN frontend path: one graph + plan per conv shape, executed with our device pointers.
    // Returns false (leaving the output untouched) whenever the shape or the backend is not
    // supported, so the MIOpen/direct path can still take over.
    bool do_conv_hipdnn(const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const ConvAttrs a = nd.conv;
        if (a.groups != 1) return false;  // hipDNN conv_fprop here is dense-only
        if (a.dh != 1 || a.dw != 1 || a.sh <= 0 || a.sw <= 0) return false;

        const ConvKey key{in.n, in.c, in.h, in.w, od.c, a.kh, a.kw, a.sh, a.sw, a.ph, a.pw, a.dh, a.dw, a.groups};
        if (bad_dnn_.count(key)) return false;

        auto it = dnn_plan_.find(key);
        if (it == dnn_plan_.end()) {
            if (!dnn_) {
                bad_dnn_.insert(key);
                return false;
            }            const auto dt = fp16_ ? hipdnn_frontend::DataType::HALF : hipdnn_frontend::DataType::FLOAT;
            auto g = std::make_shared<hipdnn_frontend::graph::Graph>();
            g->set_io_data_type(dt)
                .set_compute_data_type(hipdnn_frontend::DataType::FLOAT)
                .set_name("yolo_conv");
            auto x = hipdnn_frontend::graph::Graph::tensor(hipdnn_frontend::graph::TensorAttributes()
                                                               .set_dim({in.n, in.c, in.h, in.w})
                                                               .set_stride({in.c * in.h * in.w, in.h * in.w, in.w, 1})
                                                               .set_data_type(dt)
                                                               .set_uid(0));
            auto w = hipdnn_frontend::graph::Graph::tensor(hipdnn_frontend::graph::TensorAttributes()
                                                               .set_dim({od.c, in.c, a.kh, a.kw})
                                                               .set_stride({in.c * a.kh * a.kw, a.kh * a.kw, a.kw, 1})
                                                               .set_data_type(dt)
                                                               .set_uid(1));
            auto y = g->conv_fprop(x, w, hipdnn_frontend::graph::ConvFpropAttributes()
                                             .set_padding({a.ph, a.pw})
                                             .set_stride({a.sh, a.sw})
                                             .set_dilation({a.dh, a.dw}));
            y->set_output(true).set_uid(2);

            const auto err = g->build(dnn_);
            if (err.is_bad()) {
                if (getenv("YOLO_HIP_INFO"))
                    fprintf(stderr, "hipdnn: %dx%dx%dx%d k%dx%d build failed: %s\n", in.n, in.c, in.h, in.w, a.kh,
                            a.kw, err.get_message().c_str());
                bad_dnn_.insert(key);
                return false;
            }
            DnnEntry e;
            e.graph = g;
            g->get_workspace_size(e.ws);
            it = dnn_plan_.emplace(key, e).first;
        }

        DnnEntry& e = it->second;
        if ((size_t)e.ws > dnn_ws_size_) {
            if (dnn_ws_) HIP_CHECK(hipFree(dnn_ws_));
            dnn_ws_ = nullptr;
            HIP_CHECK(hipMalloc(&dnn_ws_, (size_t)e.ws));
            dnn_ws_size_ = (size_t)e.ws;
        }
        std::unordered_map<int64_t, void*> pack{{0, dev_[(size_t)nd.in[0]]},
                                                {1, dev_[(size_t)nd.in[1]]},
                                                {2, outc_ptr(nd)}};
        const auto err = e.graph->execute(dnn_, pack, dnn_ws_);
        if (err.is_bad()) {
            if (getenv("YOLO_HIP_INFO"))
                fprintf(stderr, "hipdnn: %dx%dx%dx%d k%dx%d execute failed: %s\n", in.n, in.c, in.h, in.w, a.kh, a.kw,
                        err.get_message().c_str());
            bad_dnn_.insert(key);
            return false;
        }
        const int M = od.h * od.w;
        launch_bias_act(outc_ptr(nd), nd.in[2], od.c, M, a.act);
        return true;
    }

    void ensure_miopen() {
        if (miopen_) return;
        MIO_CHECK(miopenCreate(&miopen_));
        if (stream_) miopenSetStream(miopen_, stream_);
        load_plan_cache();
    }

    bool do_conv_miopen(Model& m, const Node& nd) {
        ensure_miopen();
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const ConvAttrs a = nd.conv;
        const int icg = in.c / a.groups;
        const ConvKey key{in.n, in.c, in.h, in.w, od.c, a.kh, a.kw, a.sh, a.sw, a.ph, a.pw, a.dh, a.dw, a.groups};
        if (bad_key_.count(key)) return false;

        MioEntry* e = nullptr;
        auto it = miopen_plan_.find(key);
        if (it == miopen_plan_.end()) {
            MioEntry entry;
            if (!miopen_build_entry(nd, key, in, od, a, icg, dev_[(size_t)nd.in[0]], dev_[(size_t)nd.in[1]],
                                    outc_ptr(nd), entry)) {
                bad_key_[key] = true;
                return false;
            }
            e = &(miopen_plan_[key] = entry);
        } else {
            e = &it->second;
        }
        if (e->kind == 2) e->kind = 0;  // legacy cache entries from the mixed-precision path
        if (e->kind == 1) {
            launch_direct(nd);
            return true;
        }
        if (e->ws > ws_size_) {
            if (ws_) HIP_CHECK(hipFree(ws_));
            ws_ = nullptr;
            HIP_CHECK(hipMalloc(&ws_, e->ws));
            ws_size_ = e->ws;
        }
        const miopenStatus_t st = miopenConvolutionForwardImmediate(miopen_, e->wd, dev_[(size_t)nd.in[1]], e->xd,
                                                                    dev_[(size_t)nd.in[0]], e->cd, e->yd, outc_ptr(nd),
                                                                    ws_, ws_size_, e->sol);
        if (st != miopenStatusSuccess) {
            bad_key_[key] = true;
            return false;
        }
        const int M = od.h * od.w;
        launch_bias_act(outc_ptr(nd), nd.in[2], od.c, M, a.act);
        return true;
    }

    float time_direct(const Node& nd, int reps) {
        const TensorDesc od = D(nd.out[0]);
        const long long total = (long long)od.c * od.h * od.w;
        hipEvent_t e0 = nullptr, e1 = nullptr;
        HIP_CHECK(hipEventCreate(&e0));
        HIP_CHECK(hipEventCreate(&e1));
        launch_direct(nd);  // warm
        HIP_CHECK(hipEventRecord(e0, nullptr));
        for (int r = 0; r < reps; r++) launch_direct(nd);
        HIP_CHECK(hipEventRecord(e1, nullptr));
        HIP_CHECK(hipEventSynchronize(e1));
        float ms = 0.f;
        HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
        HIP_CHECK(hipEventDestroy(e0));
        HIP_CHECK(hipEventDestroy(e1));
        return ms / reps;
    }

    bool miopen_build_entry(const Node& nd, const ConvKey& key, const TensorDesc& in, const TensorDesc& od, const ConvAttrs& a, int icg,
                            const void* xp, const void* wp, void* yp, MioEntry& e) {
        miopenTensorDescriptor_t xd = nullptr, wd = nullptr, yd = nullptr;
        miopenConvolutionDescriptor_t cd = nullptr;
        bool ok = false;
        do {
            if (miopenCreateTensorDescriptor(&xd) != miopenStatusSuccess) break;
            if (miopenCreateTensorDescriptor(&wd) != miopenStatusSuccess) break;
            if (miopenCreateTensorDescriptor(&yd) != miopenStatusSuccess) break;
            if (miopenCreateConvolutionDescriptor(&cd) != miopenStatusSuccess) break;
            if (miopenSet4dTensorDescriptor(xd, mio_dtype(), in.n, in.c, in.h, in.w) != miopenStatusSuccess) break;
            if (miopenSet4dTensorDescriptor(wd, mio_dtype(), od.c, icg, a.kh, a.kw) != miopenStatusSuccess) break;
            if (miopenSet4dTensorDescriptor(yd, mio_dtype(), od.n, od.c, od.h, od.w) != miopenStatusSuccess) break;
            if (miopenInitConvolutionDescriptor(cd, miopenConvolution, a.ph, a.pw, a.sh, a.sw, a.dh, a.dw) !=
                miopenStatusSuccess)
                break;
            if (a.groups > 1 && miopenSetConvolutionGroupCount(cd, a.groups) != miopenStatusSuccess) break;

            // cached solution first (from a previous run / autotune)
            auto cached = plan_cache_.find(key);
            if (cached != plan_cache_.end() && cached->second.first == 0) {
                e.kind = 1;  // cached decision: direct kernel beat MIOpen for this shape
                return true;
            }
            if (cached != plan_cache_.end()) {
                const uint64_t sid = cached->second.first;
                const size_t cws = cached->second.second;
                if (cws > ws_size_) {
                    if (ws_) HIP_CHECK(hipFree(ws_));
                    ws_ = nullptr;
                    HIP_CHECK(hipMalloc(&ws_, cws ? cws : 4));
                    ws_size_ = cws;
                }
                if (miopenConvolutionForwardCompileSolution(miopen_, wd, xd, cd, yd, sid) == miopenStatusSuccess &&
                    miopenConvolutionForwardImmediate(miopen_, wd, wp, xd, xp, cd, yd, yp, ws_, ws_size_, sid) ==
                        miopenStatusSuccess) {
                    e.xd = xd;
                    e.wd = wd;
                    e.yd = yd;
                    e.cd = cd;
                    e.sol = sid;
                    e.ws = cws;
                    return true;
                }
            }

            size_t count = 0;
            if (miopenConvolutionForwardGetSolutionCount(miopen_, wd, xd, cd, yd, &count) != miopenStatusSuccess) break;
            if (count == 0) break;
            std::vector<miopenConvSolution_t> sols(count);
            size_t got = 0;
            if (miopenConvolutionForwardGetSolution(miopen_, wd, xd, cd, yd, count, &got, sols.data()) !=
                miopenStatusSuccess)
                break;

            // Some solutions need a runtime code-object build that can be unavailable (bundled lld on Windows);
            // the heuristic estimate can also be off, so time the first few that actually run.
            float best_ms = 1e30f;
            uint64_t best_sol = 0;
            size_t best_ws = 0;
            int timed = 0;
            for (size_t i = 0; i < got && timed < 6; i++) {
                const miopenConvSolution_t& s = sols[i];
                if (s.workspace_size > (size_t)1 << 32) continue;
                if (s.workspace_size > ws_size_) {
                    if (ws_) HIP_CHECK(hipFree(ws_));
                    ws_ = nullptr;
                    HIP_CHECK(hipMalloc(&ws_, s.workspace_size ? s.workspace_size : 4));
                    ws_size_ = s.workspace_size;
                }
                if (miopenConvolutionForwardCompileSolution(miopen_, wd, xd, cd, yd, s.solution_id) !=
                    miopenStatusSuccess)
                    continue;
                if (miopenConvolutionForwardImmediate(miopen_, wd, wp, xd, xp, cd, yd, yp, ws_, ws_size_,
                                                      s.solution_id) != miopenStatusSuccess)
                    continue;
                hipEvent_t e0 = nullptr, e1 = nullptr;
                HIP_CHECK(hipEventCreate(&e0));
                HIP_CHECK(hipEventCreate(&e1));
                const int reps = 3;
                HIP_CHECK(hipEventRecord(e0, nullptr));
                for (int r = 0; r < reps; r++)
                    miopenConvolutionForwardImmediate(miopen_, wd, wp, xd, xp, cd, yd, yp, ws_, ws_size_, s.solution_id);
                HIP_CHECK(hipEventRecord(e1, nullptr));
                HIP_CHECK(hipEventSynchronize(e1));
                float ms = 1e30f;
                HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
                HIP_CHECK(hipEventDestroy(e0));
                HIP_CHECK(hipEventDestroy(e1));
                ms /= reps;
                timed++;
                if (getenv("YOLO_INFO"))
                    fprintf(stderr, "miopen: %dx%dx%dx%d k%dx%d g%d  sol %llu: est %.2f ms, measured %.3f ms\n", in.n, in.c,
                            in.h, in.w, a.kh, a.kw, a.groups, (unsigned long long)s.solution_id, s.time, ms);
                if (ms < best_ms) {
                    best_ms = ms;
                    best_sol = s.solution_id;
                    best_ws = s.workspace_size;
                }
            }
            // compare the best MIOpen solution against our direct kernel and keep the faster one
            const float dm = time_direct(nd, 2);
            const bool use_direct = (timed == 0) || (dm < best_ms);
            if (getenv("YOLO_INFO"))
                fprintf(stderr, "tune %dx%dx%dx%d k%dx%d g%d: miopen %s%.3f ms, direct %.3f ms -> %s\n", in.n, in.c, in.h,
                        in.w, a.kh, a.kw, a.groups, timed ? "" : "n/a ", best_ms, dm, use_direct ? "direct" : "miopen");
            if (use_direct) {
                e.kind = 1;
                e.sol = 0;
                e.ws = 0;
                ok = true;
                save_plan(key, e);
            } else {
                e.xd = xd;
                e.wd = wd;
                e.yd = yd;
                e.cd = cd;
                e.sol = best_sol;
                e.ws = best_ws;
                e.ms = best_ms;
                ok = true;
                save_plan(key, e);
            }
        } while (false);

        if (!ok) {
            if (xd) miopenDestroyTensorDescriptor(xd);
            if (wd) miopenDestroyTensorDescriptor(wd);
            if (yd) miopenDestroyTensorDescriptor(yd);
            if (cd) miopenDestroyConvolutionDescriptor(cd);
        }
        return ok;
    }

    // ---- other ops --------------------------------------------------------
    template <typename T>
    void do_maxpool(Model& m, const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const long long total = (long long)od.c * od.h * od.w;
        run1d(total, 256, [&](int g, int b) {
            k_maxpool<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.out[0]), in.h, in.w, od.h, od.w, nd.k, nd.s, nd.p, total);
        });
    }

    template <typename T>
    void do_upsample(Model& m, const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const long long total = (long long)od.c * od.h * od.w;
        run1d(total, 256, [&](int g, int b) {
            k_upsample<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.out[0]), in.h, in.w, od.h, od.w, (int)nd.scale, total);
        });
    }

    // concat/split on the channel axis are pure byte moves, so both precisions use the same
    // 16-byte-vector kernel (one uint4 is 4 floats or 8 halves).
    void do_concat(Model& m, const Node& nd) {
        const int vw = (int)(16 / elemsize());
        for (const CopyRun& r : concat_runs(m, nd)) {
            const int hw = (int)r.inner;
            const int cdst = (int)(r.dst_stride / r.inner);
            const int c0 = (int)(r.dst_base / r.inner);
            if (hw % vw == 0) {
                const int hwv = hw / vw;
                const dim3 grid((unsigned)std::min(1024, (hwv + 255) / 256), (unsigned)(r.outer * r.axis));
                k_concat_u4<<<grid, 256, 0, stream_>>>((const uint4*)dev_[(size_t)r.src], (uint4*)dev_[(size_t)r.dst], (int)r.axis,
                                           cdst, c0, hwv);
            } else {
                const long long total = r.outer * r.count;
                if (fp16_)
                    run1d(total, 256, [&](int g, int b) {
                        k_copy_channels<__half><<<g, b, 0, stream_>>>((const __half*)dev_[(size_t)r.src],
                                                          (__half*)dev_[(size_t)r.dst], (int)r.axis, 0, cdst, c0,
                                                          (int)r.axis, hw, total);
                    });
                else
                    run1d(total, 256, [&](int g, int b) {
                        k_copy_channels<float><<<g, b, 0, stream_>>>((const float*)dev_[(size_t)r.src],
                                                         (float*)dev_[(size_t)r.dst], (int)r.axis, 0, cdst, c0,
                                                         (int)r.axis, hw, total);
                    });
            }
        }
    }

    void do_split(Model& m, const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const int dims[4] = {in.n, in.c, in.h, in.w};
        const int ax = std::max(0, std::min(3, nd.axis));
        const int vw = (int)(16 / elemsize());
        for (const CopyRun& r : split_runs(m, nd)) {
            const int hw = (int)r.inner;
            const long long total = r.outer * r.count;
            if (ax == 1 && hw % vw == 0) {
                const int innerv = hw / vw;
                const dim3 grid((unsigned)std::min(1024, (innerv + 255) / 256), (unsigned)(r.outer * r.axis));
                k_split_u4<<<grid, 256, 0, stream_>>>((const uint4*)dev_[(size_t)r.src], (uint4*)dev_[(size_t)r.dst], dims[1],
                                          (int)(r.src_base / r.inner), (int)r.axis, innerv);
            } else if (fp16_) {
                run1d(total, 256, [&](int g, int b) {
                    k_split_axis<__half><<<g, b, 0, stream_>>>((const __half*)dev_[(size_t)r.src], (__half*)dev_[(size_t)r.dst],
                                                   total, r.count, dims[ax], (int)(r.src_base / r.inner), hw);
                });
            } else {
                run1d(total, 256, [&](int g, int b) {
                    k_split_axis<float><<<g, b, 0, stream_>>>((const float*)dev_[(size_t)r.src], (float*)dev_[(size_t)r.dst],
                                                  total, r.count, dims[ax], (int)(r.src_base / r.inner), hw);
                });
            }
        }
    }

    template <typename T>
    void do_transpose(Model& m, const Node& nd) {
        const TensorDesc in = D(nd.in[0]);
        const TensorDesc od = D(nd.out[0]);
        const int dims[4] = {in.n, in.c, in.h, in.w};
        long long instride[4] = {1, 1, 1, 1};
        for (int i = 2; i >= 0; i--) instride[i] = instride[i + 1] * dims[i + 1];
        int odim[4] = {od.n, od.c, od.h, od.w};
        int perm[4] = {nd.sizes[0], nd.sizes[1], nd.sizes[2], nd.sizes[3]};
        int* d_odim = d_odim_;
        int* d_perm = d_perm_;
        long long* d_instride = d_instride_;
        HIP_CHECK(hipMemcpyAsync(d_odim, odim, sizeof(int) * 4, hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_perm, perm, sizeof(int) * 4, hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(d_instride, instride, sizeof(long long) * 4, hipMemcpyHostToDevice, stream_));
        const long long total = (long long)od.elems();
        run1d(total, 256, [&](int g, int b) {
            k_transpose<T><<<g, b, 0, stream_>>>(p<T>(nd.in[0]), p<T>(nd.out[0]), d_odim, d_perm, d_instride, total);
        });
    }

    // batched A[B,M,K] @ B[B,K,N] -> C[B,M,N]  (attention)
    template <typename T>
    void do_matmul(Model& m, const Node& nd) {
        const TensorDesc da = D(nd.in[0]);
        const TensorDesc db = D(nd.in[1]);
        const int batch = da.n * da.c;
        const int M = da.h, K = da.w, N = db.w;
        const long long sa = (long long)M * K, sb = (long long)K * N, sc = (long long)M * N;
        // row-major C = A*B  <=>  column-major C^T(NxM) = B^T(NxK) * A^T(KxM)
        if (fp16_) {
            const hipblasHalf alpha = hblas_half(1.f), beta = hblas_half(0.f);
            BLAS_CHECK(hipblasHgemmStridedBatched(blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
                                                  (const hipblasHalf*)dev_[(size_t)nd.in[1]], N, sb,
                                                  (const hipblasHalf*)dev_[(size_t)nd.in[0]], K, sa, &beta,
                                                  (hipblasHalf*)dev_[(size_t)nd.out[0]], N, sc, batch));
        } else {
            const float alpha = 1.f, beta = 0.f;
            BLAS_CHECK(hipblasSgemmStridedBatched(blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
                                                  (const float*)dev_[(size_t)nd.in[1]], N, sb,
                                                  (const float*)dev_[(size_t)nd.in[0]], K, sa, &beta,
                                                  (float*)dev_[(size_t)nd.out[0]], N, sc, batch));
        }
    }

    template <typename T>
    void do_softmax(Model& m, const Node& nd) {
        const TensorDesc dsc = D(nd.out[0]);
        HIP_CHECK(hipMemcpyAsync(dev_[(size_t)nd.out[0]], dev_[(size_t)nd.in[0]], elemsize() * (size_t)dsc.elems(),
                                 hipMemcpyDeviceToDevice, stream_));
        const int W = dsc.w;
        const long long outer = (long long)dsc.n * dsc.c * dsc.h;
        const int block = 256;
        k_softmax_last<T><<<(unsigned)std::min<long long>(outer, 1024), block, block * sizeof(float), stream_>>>(
            p<T>(nd.out[0]), W, outer);
    }

    Model* model_ = nullptr;
    int dev_id_ = 0;
    std::string name_ = "hip";
    std::vector<void*> dev_;
    float* col_ = nullptr;
    size_t col_elems_ = 0;
    hipblasHandle_t blas_ = nullptr;
    miopenHandle_t miopen_ = nullptr;
    bool use_miopen_ = true;
    bool use_hipdnn_ = false;
    // nullptr = default stream. Kept as a member so every launch/copy states its stream explicitly
    // (a custom stream is what a future graph-capture path would need, and it is cheap to pass).
    hipStream_t stream_ = nullptr;
    // persistent Transpose parameters: the old code did 3 hipMalloc/hipFree pairs per frame
    int* d_odim_ = nullptr;
    int* d_perm_ = nullptr;
    long long* d_instride_ = nullptr;
    hipdnnHandle_t dnn_ = nullptr;
    bool dnn_stream_set_ = false;
    std::map<ConvKey, DnnEntry> dnn_plan_;
    std::set<ConvKey> bad_dnn_;
    void* dnn_ws_ = nullptr;
    size_t dnn_ws_size_ = 0;
    bool fp16_ = false;  // weights *and* activations stored as half
    bool scalar_elem_ = false;
    bool prof_ = false;  // per-node timings requested (--top or YOLO_HIP_TIME)
    void* ws_ = nullptr;
    size_t ws_size_ = 0;
    std::map<ConvKey, MioEntry> miopen_plan_;
    std::map<ConvKey, std::pair<uint64_t, size_t>> plan_cache_;
    std::map<ConvKey, bool> bad_key_;
    std::vector<hipEvent_t> ev_start_, ev_end_;
    std::vector<Timing> timings_;
};

std::unique_ptr<Backend> make_hip_backend() { return std::make_unique<HipBackend>(); }

}  // namespace yolo
