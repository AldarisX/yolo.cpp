// cpu_kernels.h - ISA-specific SIMD kernel selection
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace yolo {

// Conv GEMM works on an im2col matrix stored as 64-wide m-tiles:
//   A_tile[k * 64 + j]  (one contiguous K x 64 block per output-position tile)
//
// T is the storage type: float for the fp32 kernels and uint16_t (IEEE binary16) for the
// AArch64 fp16-storage kernels. The fp16 kernels accumulate in float by default and only
// write T back at the end.
template <typename T>
struct CpuKernelsT {
    const char* name = "unknown";
    // C[oc][m0 + j] = act( sum_k W[oc][k] * A_tile[k*a_stride + j] + bias[oc] ), j in [0, mn)
    // a_stride = 64 for the packed 64-wide im2col tiles; for a 1x1 stride-1 convolution the
    // activation is already in [ic][H*W] layout, so passing a_stride = H*W and a_tile = x + m0
    // lets the GEMM read the input tensor directly and skip im2col entirely.
    void (*gemm)(const T* w, const T* a_tile, T* c, int oc, int m, int k, const T* bias, int m0,
                 int mn, int act, int a_stride) = nullptr;
    // y = silu(y) in place; used by paths whose epilogue cannot fold it into the GEMM
    // (Winograd's output transform produces four values per thread, so the activation
    // runs as a separate vectorised sweep instead of a scalar std::exp per element).
    void (*silu_inplace)(T* y, int64_t n) = nullptr;

    // Implicit GEMM for stride-1 convolutions: instead of materialising the im2col matrix,
    // the kernel indexes the padded input directly through a per-layer offset table. `koff[k]`
    // is the element offset of im2col row k from `src` (which points at the tile's first input
    // row), so the A row for tap k is `src + koff[k]`. Saves the whole 274 MB/inference of
    // im2col write+read traffic that dominates our memory budget.
    // k = ci*kh*kw + ky*kw + kx, matching the weight layout.
    void (*conv_gemm)(const T* w, const T* src, const int* koff, int nk, T* c, int oc, int m,
                      const T* bias, int mn, int act) = nullptr;

    // ---- Winograd helpers (nullptr => use the generic loop in backend_cpu.cpp) ----
    // Phase 1: transform 16 tiles of ONE input channel that share a tile row.
    // `src` is row iy0 column 0, `iw` the row stride; tile j needs the 4x4 window at
    // columns ix0+2j .. ix0+2j+3, which is gathered as a stride-2 deinterleave of two
    // 16-float loads per column. Writes V[p][jj..jj+15] with row stride pstride.
    // Requires: rows iy0..iy0+3 and columns ix0..ix0+33 inside the image, and jj+16 <= 64.
    void (*wino_in16)(const T* src, int iw, int ix0, T* v, long long pstride, int jj) = nullptr;
    // Phase 3: inverse transform for 16 tiles of ONE output channel, writing the 32
    // interleaved pixels of two output rows (y and y+ow) starting at y[0].
    void (*wino_out16)(const T* m, long long pstride, long long t, T* y, long long ow,
                       T bias) = nullptr;
    // Winograd F(4,3) (alpha=6, 36 planes): 8 adjacent x-tiles of one channel.
    // wino4_in8: src = row iy0 column 0, ix0 = window left column (4*tx - pw), requires rows
    // iy0..iy0+5 and columns ix0..ix0+33 inside the image, jj+8 <= 64.
    void (*wino4_in8)(const T* src, int iw, int ix0, T* v, long long pstride, int jj) = nullptr;
    // wino4_out8: inverse transform of 8 tiles for one output channel, writing 32 contiguous
    // pixels of four output rows starting at y; requires 4*ty+3 < oh and 4*tx+31 < ow.
    void (*wino4_out8)(const T* m, long long pstride, long long t, T* y, long long ow,
                       T bias) = nullptr;

    // Set by the fp16-arithmetic kernels: they accumulate in fp16 (vfmaq_f16) instead of
    // converting to float and accumulating there.
    bool f16_acc = false;

    // Batched MatMul block: C[i0..i0+nr)[N] = A[i0..i0+nr)[K] * B[K][N] for one batch
    // (nr <= 4). `scratch` is a float buffer of at least nr*K elements for the fp16 kernels
    // and is ignored by the fp32 kernels. nullptr => the generic loop in backend_cpu.cpp.
    void (*matmul_block)(const T* a, const T* b, T* c, int K, int N, int i0, int nr,
                         float* scratch) = nullptr;

    // True when gemm/conv_gemm expect weights packed by pack_conv_weights_f16() instead of
    // the natural [oc][k] layout (currently the fp16-accumulate kernels).
    bool w_packed = false;
};

using CpuKernels = CpuKernelsT<float>;
using CpuKernels16 = CpuKernelsT<uint16_t>;

// x86 ISA variants (compiled in separate translation units with the matching target ISA)
const CpuKernels& kernels_avx2();
const CpuKernels& kernels_avx512();
const CpuKernels& kernels_sse42();

// AArch64 NEON variants. The project targets Armv8.2-A + FEAT_FP16 as its floor (minimum
// Cortex-A55), so these objects may contain FP16 arithmetic instructions.
const CpuKernels& kernels_neon();        // fp32 storage and accumulate
const CpuKernels16& kernels_neon_f16();  // fp16 storage, fp32 accumulate
const CpuKernels16& kernels_neon_f16acc();  // fp16 storage, fp16 FMA accumulate

// Pack fp16 conv weights [groups][ocg][k] into the oc-blocked layout used by the fp16-accumulate
// kernels: per group, block b holds 8 output channels for each k as out[((g*oc_pad) + b*k)*8 + k*8 + o].
// Rows beyond ocg in the last block are zero-padded.
inline std::vector<uint16_t> pack_conv_weights_f16(const uint16_t* w, int oc, int k, int groups) {
    const int ocg = oc / groups;
    const int oc_pad = ((ocg + 7) / 8) * 8;
    std::vector<uint16_t> out((size_t)groups * (size_t)oc_pad * (size_t)k, 0);
    for (int g = 0; g < groups; g++) {
        for (int o = 0; o < ocg; o++) {
            const uint16_t* src = w + ((size_t)(g * ocg + o) * (size_t)k);
            uint16_t* dst = out.data() + (size_t)g * (size_t)oc_pad * (size_t)k +
                            (size_t)(o / 8) * (size_t)k * 8 + (size_t)(o % 8);
            for (int kk = 0; kk < k; kk++) dst[(size_t)kk * 8] = src[kk];
        }
    }
    return out;
}

// fp32 equivalent, packing 4 output channels per block (one float32x4 weight vector per k).
inline std::vector<float> pack_conv_weights_f32(const float* w, int oc, int k, int groups) {
    const int ocg = oc / groups;
    const int oc_pad = ((ocg + 3) / 4) * 4;
    std::vector<float> out((size_t)groups * (size_t)oc_pad * (size_t)k, 0.f);
    for (int g = 0; g < groups; g++) {
        for (int o = 0; o < ocg; o++) {
            const float* src = w + ((size_t)(g * ocg + o) * (size_t)k);
            float* dst = out.data() + (size_t)g * (size_t)oc_pad * (size_t)k +
                         (size_t)(o / 4) * (size_t)k * 4 + (size_t)(o % 4);
            for (int kk = 0; kk < k; kk++) dst[(size_t)kk * 4] = src[kk];
        }
    }
    return out;
}

// Enforceable CPU targets. The useful attributes are cumulative: AVX-512 also provides
// AVX2/SSE4.2, AVX2 also provides SSE4.2. On AArch64 both neon (ASIMD) and fp16 (FEAT_FP16
// vector arithmetic) are part of the build target and therefore always present.
struct CpuFeatures {
    bool sse42 = false;
    bool avx2 = false;
    bool avx512 = false;
    bool avx512vnni = false;
    bool neon = false;
    bool fp16 = false;
};

// CPU target indices used by list_devices(), the C ABI "device" argument, and make_cpu_backend():
//   x86:    -1 = auto, 0 = AVX-512, 1 = AVX2, 2 = SSE4.2.
//   AArch64: -1 = auto, 0 = NEON.
// Use cpu_target_count()/cpu_target_name()/cpu_target_isa() to enumerate the targets of the
// current binary instead of hardcoding one architecture's indices.
constexpr int kCpuTargetAuto = -1;
constexpr int kCpuTargetAvx512 = 0;
constexpr int kCpuTargetAvx2 = 1;
constexpr int kCpuTargetSse42 = 2;
constexpr int kCpuTargetNeon = 0;

int cpu_target_count();
const char* cpu_target_name(int index);  // short display name, nullptr if out of range
const char* cpu_target_isa(int index);   // lowercase ISA key, nullptr if out of range
int cpu_target_from_name(const char* name);  // case-insensitive isa/name lookup, -1 if unknown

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

// AArch64 fp16-storage selection (there is no fp16 fallback on x86). want_f16acc requests the
// native fp16-accumulate kernels; without support from the toolchain they alias the
// fp32-accumulate kernels. The runtime overload consults YOLO_CPU_F16_ACC (default on,
// "0" selects fp32 accumulation).
const CpuKernels16& cpu_select_kernels16(int cpu_target, const CpuFeatures& features, bool want_f16acc);
const CpuKernels16& cpu_select_kernels16(int cpu_target);

}  // namespace yolo
