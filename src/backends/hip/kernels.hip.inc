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
