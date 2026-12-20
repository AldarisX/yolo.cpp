// cpu_kernels.h - ISA-specific SIMD kernel selection
#pragma once
#include <cstdint>
#include <string>

namespace yolo {

// Conv GEMM works on an im2col matrix stored as 64-wide m-tiles:
//   A_tile[k * 64 + j]  (one contiguous K x 64 block per output-position tile)
struct CpuKernels {
    const char* name = "unknown";
    // C[oc][m0 + j] = act( sum_k W[oc][k] * A_tile[k*a_stride + j] + bias[oc] ), j in [0, mn)
    // a_stride = 64 for the packed 64-wide im2col tiles; for a 1x1 stride-1 convolution the
    // activation is already in [ic][H*W] layout, so passing a_stride = H*W and a_tile = x + m0
    // lets the GEMM read the input tensor directly and skip im2col entirely.
    void (*gemm)(const float* w, const float* a_tile, float* c, int oc, int m, int k, const float* bias, int m0,
                 int mn, int act, int a_stride) = nullptr;
    // y = silu(y) in place; used by paths whose epilogue cannot fold it into the GEMM
    // (Winograd's output transform produces four values per thread, so the activation
    // runs as a separate vectorised sweep instead of a scalar std::exp per element).
    void (*silu_inplace)(float* y, int64_t n) = nullptr;

    // Implicit GEMM for stride-1 convolutions: instead of materialising the im2col matrix,
    // the kernel indexes the padded input directly through a per-layer offset table. `koff[k]`
    // is the element offset of im2col row k from `src` (which points at the tile's first input
    // row), so the A row for tap k is `src + koff[k]`. Saves the whole 274 MB/inference of
    // im2col write+read traffic that dominates our memory budget.
    // k = ci*kh*kw + ky*kw + kx, matching the weight layout.
    void (*conv_gemm)(const float* w, const float* src, const int* koff, int nk, float* c, int oc, int m,
                      const float* bias, int mn, int act) = nullptr;

    // ---- Winograd helpers (nullptr => use the generic loop in backend_cpu.cpp) ----
    // Phase 1: transform 16 tiles of ONE input channel that share a tile row.
    // `src` is row iy0 column 0, `iw` the row stride; tile j needs the 4x4 window at
    // columns ix0+2j .. ix0+2j+3, which is gathered as a stride-2 deinterleave of two
    // 16-float loads per column. Writes V[p][jj..jj+15] with row stride pstride.
    // Requires: rows iy0..iy0+3 and columns ix0..ix0+33 inside the image, and jj+16 <= 64.
    void (*wino_in16)(const float* src, int iw, int ix0, float* v, long long pstride, int jj) = nullptr;
    // Phase 3: inverse transform for 16 tiles of ONE output channel, writing the 32
    // interleaved pixels of two output rows (y and y+ow) starting at y[0].
    void (*wino_out16)(const float* m, long long pstride, long long t, float* y, long long ow,
                       float bias) = nullptr;
    // Batched attention GEMM rows: C[i][j] = sum_k A[i][k] * B[k][j] for i in [i0, i1).
    // A/C are row-major [M,K]/[M,N], B is row-major [K,N]. nullptr => generic loop.
    void (*matmul_rows)(const float* a, const float* b, float* c, int M, int K, int N, int i0, int i1) = nullptr;
    // True when gemm/conv_gemm use masked AVX-512 loads/stores for the sub-16 lane tail.
    bool has_masked_tail = false;
    // Stride-2 row preparation: pe[0]=po[0]=0, then even/odd input columns for i>=1,
    // zero-filled outside iw through nh entries. nullptr => scalar reference loop.
    void (*deinterleave_row)(const float* src, int iw, float* pe, float* po, int nh) = nullptr;
    // Depthwise 3x3 stride-1 pad-1 channel: x/w/bias -> y, y shape [H][W].
    void (*dw3x3_channel)(const float* x, const float* w9, float bias, float* y, int H, int W, int act) = nullptr;
};

// ISA variants (compiled in separate translation units with the matching target ISA)
const CpuKernels& kernels_avx2();
const CpuKernels& kernels_avx512();
const CpuKernels& kernels_sse42();

// Enforceable CPU targets. The useful attributes are cumulative: AVX-512 also provides
// AVX2/SSE4.2, AVX2 also provides SSE4.2.
struct CpuFeatures {
    bool sse42 = false;
    bool avx2 = false;
    bool avx512 = false;
};

// CPU target indices used by list_devices(), the C ABI "device" argument, and make_cpu_backend():
//   -1 = auto, 0 = AVX-512, 1 = AVX2, 2 = SSE4.2.
constexpr int kCpuTargetAuto = -1;
constexpr int kCpuTargetAvx512 = 0;
constexpr int kCpuTargetAvx2 = 1;
constexpr int kCpuTargetSse42 = 2;

// Detect capabilities without privileged OS APIs.
CpuFeatures cpu_detect_features();
std::string cpu_isa_report(const CpuFeatures& features);
std::string cpu_isa_report();

// Pure target selection for tests and capability injection. Throws when the requested target
// cannot be satisfied; there is no scalar fallback.
const CpuKernels& cpu_select_kernels(int cpu_target, const CpuFeatures& features);

// Runtime selection for a backend instance. Explicit targets use detected hardware directly;
// YOLO_CPU is consulted only for auto (-1). An undocumented/invalid target is an error.
const CpuKernels& cpu_select_kernels(int cpu_target);

}  // namespace yolo
