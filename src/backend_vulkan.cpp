// backend_vulkan.cpp - native Vulkan compute backend for the yolo.cpp IR.
//
// Storage model (mirrors the HIP backend so the two can be compared op for op):
//   * every tensor gets one device-local VkBuffer, sub-allocated from a single allocation
//     (VK_EXT_memory_priority is used when the driver exposes it);
//   * host <-> device traffic goes through one host-visible staging buffer;
//   * activations are NCHW and either fp32 or fp16, chosen by --fp16. The fp16 path can use
//     VK_KHR_cooperative_matrix (the extension only advertises f16 inputs on the devices we
//     target); fp32 falls back to a tiled SIMT GEMM.
//
// Every node is lowered once, in prepare(), into a Cmd: pipeline + descriptor set + push
// constants + workgroup counts. run() then replays them, so the per-frame CPU cost is one
// bind/push/dispatch triple per node.
//
// Convolution is implicit GEMM: Y[OC][M] = Wt[K][OC]^T * A[K][M], where A is gathered from
// the NCHW input with a per-k offset table (`kof[k] = (ci*IH*IW, ky, kx)`), so no im2col
// buffer is ever materialised. Weights are transposed to [K][OC] at prepare time, which is
// what makes the cooperative-matrix B tile load coalesced.
#include "graph.h"
#include "lowering.h"
#include "spv_shaders.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace yolo {
namespace {

constexpr uint32_t kPushInts = 32;  // 128 bytes: the only push-constant size Vulkan guarantees

const char* vk_str(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
        case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
        case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
        case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
        case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
        case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
        default: return "VkResult(?)";
    }
}

#define VK_CHECK(x)                                                                              \
    do {                                                                                         \
        VkResult vk_res_ = (x);                                                                  \
        if (vk_res_ != VK_SUCCESS) fail(std::string("vulkan: ") + #x + " -> " + vk_str(vk_res_)); \
    } while (0)

// float -> half, round to nearest even (used for weight/activation uploads)
uint16_t f2h(float fl) {
    uint32_t x;
    std::memcpy(&x, &fl, 4);
    const uint32_t sign = (x >> 31) << 15;
    const int32_t e = (int32_t)((x >> 23) & 0xff) - 127;
    const uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00u | (m ? 0x200u : 0u));
    if (e > 15) return (uint16_t)(sign | 0x7c00u);
    if (e >= -14) {
        uint32_t mh = m >> 13;
        const uint32_t rem = m & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (mh & 1u))) mh++;
        // must be an add, not an or: when rounding carries out of the 10-bit mantissa (mh == 0x400)
        // the carry has to propagate into the exponent field, otherwise the result halves the value
        uint32_t h = ((uint32_t)(e + 15) << 10) + mh;
        if ((h & 0x7c00u) >= 0x7c00u) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | h);
    }
    // subnormal range: values in [2^-25, 2^-24) still round up to the smallest subnormal, so the
    // cut-off has to reach e == -25 (shift 24); anything smaller rounds to signed zero
    if (e >= -25) {
        const uint32_t mm = m | 0x800000u;
        const int shift = -1 - e;
        uint32_t h = mm >> shift;
        const uint32_t rem = mm & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) h++;
        return (uint16_t)(sign | h);
    }
    return (uint16_t)sign;
}

// Bulk float -> half. The scalar f2h above is only the portable fallback: converting one 640x640
// frame is 1.2M values and the branchy bit twiddle was several milliseconds per call, which the
// per-image path paid in full every frame.
static void floats_to_half(const float* __restrict src, uint16_t* __restrict dst, size_t n) {
#if defined(__AVX2__)
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        _mm_storeu_si128((__m128i*)(dst + i), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    for (; i < n; i++) dst[i] = f2h(src[i]);
#else
    for (size_t i = 0; i < n; i++) dst[i] = f2h(src[i]);
#endif
}

// ------------------------------------------------------------------ shaders
enum ShId {
    S_CONV_CM = 0,
    S_CONV_CM_32X256,
    S_CONV_CM_128X128,
    S_CONV_CM_256X128,
    S_CONV_SIMT,
    S_CONV_SIMT_F32SHARED,
    S_CONV_SIMT_F16ACC,
    S_CONV_SIMT_T256_1X1_F16ACC,
    S_CONV_SIMT_T256_1X1_F32,
    S_CONV_SIMT_T128_F16ACC,
    S_CONV_SIMT_T128_BK32_F16ACC,
    S_CONV_SIMT_T128_F16,
    S_CONV_SIMT_T128_F32,
    S_CONV_SIMT_T128_1X1_F16ACC,
    S_CONV_SIMT_T128_1X1_F32,
    S_CONV_SIMT_N32_F16ACC,
    S_CONV_SIMT_N32_T64_F16ACC,
    S_CONV_SIMT_N32_T64_F16,
    S_CONV_SIMT_N32_T64_F32,
    S_CONV_SIMT_VEC_T128_F16ACC,
    S_CONV_SIMT_VEC_T128_F32,
    S_CONV_SIMT_VEC_T256_F16ACC,
    S_CONV_SIMT_VEC_T256_F32,
    S_CONV_SIMT_VEC_T64_1X1_F16ACC,
    S_CONV_SIMT_VEC_T64_1X1_F32,
    S_CONV_SIMT_VEC_T128_1X1_F16ACC,
    S_CONV_SIMT_VEC_T128_1X1_F32,
    S_CONV_SIMT_VEC_T256_1X1_F16ACC,
    S_CONV_SIMT_VEC_T256_1X1_F32,
    S_CONV_SIMT_T64_1X1_F16ACC,
    S_CONV_SIMT_T64_1X1_F32,
    S_CONV_SIMT_N32_F16,
    S_CONV_SIMT_N32_F32,
    S_CONV_SIMT_N32_BK32_F16ACC,
    S_CONV_SIMT_N32_BK32_F16,
    S_CONV_SIMT_N32_BK32_F32,
    S_CONV_SIMT_BK32_F16ACC,
    S_CONV_SIMT_BK32_F16,
    S_CONV_SIMT_BK32_F32,
    S_CONV_SIMT_32X256_F16ACC,
    S_CONV_SIMT_32X256_F32,
    S_CONV_SIMT_64X128_F16ACC,
    S_CONV_SIMT_64X128_F32,
    S_CONV_SIMT_128X128_F16ACC,
    S_CONV_SIMT_128X128_F32,
    S_CONV_SIMT_256X128_F16ACC,
    S_CONV_SIMT_NOGATHER,    // attribution experiment: A staging reads a constant
    S_CONV_SIMT_NOBSTAGE,    // attribution experiment: B staging reads a constant
    S_CONV_DW,
    S_CONV_DW_VEC4,
    S_CONV_DW_K3S1,
    S_CONV_PATCH_C4_T128,
    S_CONV_PATCH_C4_T128_VEC,
    S_CONV_PATCH_C4_T256,
    S_CONV_PATCH_C4_T256_VEC,
    S_CONV_PATCH_C16_T128,
    S_CONV_PATCH_C16_T128_VEC,
    S_CONV_PATCH_C16_T256,
    S_CONV_PATCH_C16_T256_VEC,
    S_CONV_PATCH_S2_C4_T128,
    S_CONV_PATCH_S2_C4_T128_VEC,
    S_CONV_PATCH_S2_C4_T256,
    S_CONV_PATCH_S2_C4_T256_VEC,
    S_CONV_PATCH_S2_C16_T128,
    S_CONV_PATCH_S2_C16_T128_VEC,
    S_CONV_PATCH_S2_C16_T256,
    S_CONV_PATCH_S2_C16_T256_VEC,
    S_ELEM1,
    S_ELEM2,
    S_ELEM2_128,
    S_ELEM2_512,
    S_MAXPOOL,
    S_MAXPOOL_VEC4,
    S_MAXPOOL_CHAIN_64,
    S_MAXPOOL_CHAIN_128,
    S_MAXPOOL_CHAIN_256,
    S_UPSAMPLE,
    S_UPSAMPLE_VEC4,
    S_COPY,
    S_TRANSPOSE,
    S_SOFTMAX,
    S_SOFTMAX_SG,
    S_MATMUL,
    S_MATMUL32,
    S_MATMUL32_HS,
    S_MATMUL32_TB,
    S_COUNT
};

struct Blob {
    const uint8_t* p;
    size_t n;
};

Blob shader_blob(ShId id, bool f16) {
    switch (id) {
        case S_CONV_CM: return Blob{spv::conv_gemm_cm_f16, spv::conv_gemm_cm_f16_size};
        case S_CONV_CM_32X256:
            return Blob{spv::conv_gemm_cm_32x256_f16, spv::conv_gemm_cm_32x256_f16_size};
        case S_CONV_CM_128X128:
            return Blob{spv::conv_gemm_cm_128x128_f16, spv::conv_gemm_cm_128x128_f16_size};
        case S_CONV_CM_256X128:
            return Blob{spv::conv_gemm_cm_256x128_f16, spv::conv_gemm_cm_256x128_f16_size};
        case S_CONV_SIMT:
            return f16 ? Blob{spv::conv_gemm_simt_f16, spv::conv_gemm_simt_f16_size}
                       : Blob{spv::conv_gemm_simt_f32, spv::conv_gemm_simt_f32_size};
        case S_CONV_SIMT_F32SHARED:
            return Blob{spv::conv_gemm_simt_f32shared_f16, spv::conv_gemm_simt_f32shared_f16_size};
        case S_CONV_SIMT_F16ACC:
            return Blob{spv::conv_gemm_simt_f16acc_f16, spv::conv_gemm_simt_f16acc_f16_size};
        case S_CONV_SIMT_T256_1X1_F16ACC:
            return Blob{spv::conv_gemm_simt_t256_1x1_f16acc_f16, spv::conv_gemm_simt_t256_1x1_f16acc_f16_size};
        case S_CONV_SIMT_T256_1X1_F32:
            return Blob{spv::conv_gemm_simt_t256_1x1_f32, spv::conv_gemm_simt_t256_1x1_f32_size};
        case S_CONV_SIMT_T128_F16ACC:
            return Blob{spv::conv_gemm_simt_t128_f16acc_f16, spv::conv_gemm_simt_t128_f16acc_f16_size};
        case S_CONV_SIMT_T128_BK32_F16ACC:
            return Blob{spv::conv_gemm_simt_t128_bk32_f16acc_f16, spv::conv_gemm_simt_t128_bk32_f16acc_f16_size};
        case S_CONV_SIMT_T128_F16:
            return Blob{spv::conv_gemm_simt_t128_f16, spv::conv_gemm_simt_t128_f16_size};
        case S_CONV_SIMT_T128_F32:
            return Blob{spv::conv_gemm_simt_t128_f32, spv::conv_gemm_simt_t128_f32_size};
        case S_CONV_SIMT_T128_1X1_F16ACC:
            return Blob{spv::conv_gemm_simt_t128_1x1_f16acc_f16, spv::conv_gemm_simt_t128_1x1_f16acc_f16_size};
        case S_CONV_SIMT_T128_1X1_F32:
            return Blob{spv::conv_gemm_simt_t128_1x1_f32, spv::conv_gemm_simt_t128_1x1_f32_size};

        case S_CONV_SIMT_VEC_T128_F16ACC:
            return Blob{spv::conv_gemm_simt_vec_t128_f16acc_f16, spv::conv_gemm_simt_vec_t128_f16acc_f16_size};
        case S_CONV_SIMT_VEC_T128_F32:
            return Blob{spv::conv_gemm_simt_vec_t128_f32, spv::conv_gemm_simt_vec_t128_f32_size};
        case S_CONV_SIMT_VEC_T256_F16ACC:
            return Blob{spv::conv_gemm_simt_vec_t256_f16acc_f16, spv::conv_gemm_simt_vec_t256_f16acc_f16_size};
        case S_CONV_SIMT_VEC_T256_F32:
            return Blob{spv::conv_gemm_simt_vec_t256_f32, spv::conv_gemm_simt_vec_t256_f32_size};
        case S_CONV_SIMT_VEC_T64_1X1_F16ACC:
            return Blob{spv::conv_gemm_simt_vec_t64_1x1_f16acc_f16, spv::conv_gemm_simt_vec_t64_1x1_f16acc_f16_size};
        case S_CONV_SIMT_VEC_T64_1X1_F32:
            return Blob{spv::conv_gemm_simt_vec_t64_1x1_f32, spv::conv_gemm_simt_vec_t64_1x1_f32_size};
        case S_CONV_SIMT_VEC_T128_1X1_F16ACC:
            return Blob{spv::conv_gemm_simt_vec_t128_1x1_f16acc_f16, spv::conv_gemm_simt_vec_t128_1x1_f16acc_f16_size};
        case S_CONV_SIMT_VEC_T128_1X1_F32:
            return Blob{spv::conv_gemm_simt_vec_t128_1x1_f32, spv::conv_gemm_simt_vec_t128_1x1_f32_size};
        case S_CONV_SIMT_VEC_T256_1X1_F16ACC:
            return Blob{spv::conv_gemm_simt_vec_t256_1x1_f16acc_f16, spv::conv_gemm_simt_vec_t256_1x1_f16acc_f16_size};
        case S_CONV_SIMT_VEC_T256_1X1_F32:
            return Blob{spv::conv_gemm_simt_vec_t256_1x1_f32, spv::conv_gemm_simt_vec_t256_1x1_f32_size};
        case S_CONV_SIMT_N32_F16ACC:
            return Blob{spv::conv_gemm_simt_n32_f16acc_f16, spv::conv_gemm_simt_n32_f16acc_f16_size};
        case S_CONV_SIMT_N32_T64_F16ACC:
            return Blob{spv::conv_gemm_simt_n32_t64_f16acc_f16, spv::conv_gemm_simt_n32_t64_f16acc_f16_size};
        case S_CONV_SIMT_N32_T64_F16:
            return Blob{spv::conv_gemm_simt_n32_t64_f16, spv::conv_gemm_simt_n32_t64_f16_size};
        case S_CONV_SIMT_N32_T64_F32:
            return Blob{spv::conv_gemm_simt_n32_t64_f32, spv::conv_gemm_simt_n32_t64_f32_size};
        case S_CONV_SIMT_T64_1X1_F16ACC:
            return Blob{spv::conv_gemm_simt_t64_1x1_f16acc_f16, spv::conv_gemm_simt_t64_1x1_f16acc_f16_size};
        case S_CONV_SIMT_T64_1X1_F32:
            return Blob{spv::conv_gemm_simt_t64_1x1_f32, spv::conv_gemm_simt_t64_1x1_f32_size};
        case S_CONV_SIMT_N32_F16:
            return Blob{spv::conv_gemm_simt_n32_f16, spv::conv_gemm_simt_n32_f16_size};
        case S_CONV_SIMT_N32_F32:
            return Blob{spv::conv_gemm_simt_n32_f32, spv::conv_gemm_simt_n32_f32_size};
        case S_CONV_SIMT_N32_BK32_F16ACC:
            return Blob{spv::conv_gemm_simt_n32_bk32_f16acc_f16, spv::conv_gemm_simt_n32_bk32_f16acc_f16_size};
        case S_CONV_SIMT_N32_BK32_F16:
            return Blob{spv::conv_gemm_simt_n32_bk32_f16, spv::conv_gemm_simt_n32_bk32_f16_size};
        case S_CONV_SIMT_N32_BK32_F32:
            return Blob{spv::conv_gemm_simt_n32_bk32_f32, spv::conv_gemm_simt_n32_bk32_f32_size};
        case S_CONV_SIMT_BK32_F16ACC:
            return Blob{spv::conv_gemm_simt_bk32_f16acc_f16, spv::conv_gemm_simt_bk32_f16acc_f16_size};
        case S_CONV_SIMT_BK32_F16:
            return Blob{spv::conv_gemm_simt_bk32_f16, spv::conv_gemm_simt_bk32_f16_size};
        case S_CONV_SIMT_BK32_F32:
            return Blob{spv::conv_gemm_simt_bk32_f32, spv::conv_gemm_simt_bk32_f32_size};
        case S_CONV_SIMT_32X256_F16ACC:
            return Blob{spv::conv_gemm_simt_32x256_f16acc_f16, spv::conv_gemm_simt_32x256_f16acc_f16_size};
        case S_CONV_SIMT_32X256_F32:
            return Blob{spv::conv_gemm_simt_32x256_f32, spv::conv_gemm_simt_32x256_f32_size};
        case S_CONV_SIMT_64X128_F16ACC:
            return Blob{spv::conv_gemm_simt_64x128_f16acc_f16, spv::conv_gemm_simt_64x128_f16acc_f16_size};
        case S_CONV_SIMT_64X128_F32:
            return Blob{spv::conv_gemm_simt_64x128_f32, spv::conv_gemm_simt_64x128_f32_size};
        case S_CONV_SIMT_128X128_F16ACC:
            return Blob{spv::conv_gemm_simt_128x128_f16acc_f16, spv::conv_gemm_simt_128x128_f16acc_f16_size};
        case S_CONV_SIMT_128X128_F32:
            return Blob{spv::conv_gemm_simt_128x128_f32, spv::conv_gemm_simt_128x128_f32_size};
        case S_CONV_SIMT_256X128_F16ACC:
            return Blob{spv::conv_gemm_simt_256x128_f16acc_f16, spv::conv_gemm_simt_256x128_f16acc_f16_size};
        case S_CONV_SIMT_NOGATHER:
            return Blob{spv::conv_gemm_simt_conv_nogather_f32, spv::conv_gemm_simt_conv_nogather_f32_size};
        case S_CONV_SIMT_NOBSTAGE:
            return Blob{spv::conv_gemm_simt_conv_nobstage_f32, spv::conv_gemm_simt_conv_nobstage_f32_size};
        case S_CONV_DW:
            return f16 ? Blob{spv::conv_dw_f16, spv::conv_dw_f16_size}
                       : Blob{spv::conv_dw_f32, spv::conv_dw_f32_size};
        case S_CONV_DW_VEC4:
            return f16 ? Blob{spv::conv_dw_vec4_f16, spv::conv_dw_vec4_f16_size}
                       : Blob{spv::conv_dw_vec4_f32, spv::conv_dw_vec4_f32_size};
        case S_CONV_DW_K3S1:
            return f16 ? Blob{spv::conv_dw_k3s1_f16, spv::conv_dw_k3s1_f16_size}
                       : Blob{spv::conv_dw_k3s1_f32, spv::conv_dw_k3s1_f32_size};
        case S_CONV_PATCH_C4_T128:
            return Blob{spv::conv_gemm_patch_c4_t128_f16acc_f16, spv::conv_gemm_patch_c4_t128_f16acc_f16_size};
        case S_CONV_PATCH_C4_T128_VEC:
            return Blob{spv::conv_gemm_patch_c4_t128_vec_f16acc_f16, spv::conv_gemm_patch_c4_t128_vec_f16acc_f16_size};
        case S_CONV_PATCH_C4_T256:
            return Blob{spv::conv_gemm_patch_c4_t256_f16acc_f16, spv::conv_gemm_patch_c4_t256_f16acc_f16_size};
        case S_CONV_PATCH_C4_T256_VEC:
            return Blob{spv::conv_gemm_patch_c4_t256_vec_f16acc_f16, spv::conv_gemm_patch_c4_t256_vec_f16acc_f16_size};
        case S_CONV_PATCH_C16_T128:
            return Blob{spv::conv_gemm_patch_c16_t128_f16acc_f16, spv::conv_gemm_patch_c16_t128_f16acc_f16_size};
        case S_CONV_PATCH_C16_T128_VEC:
            return Blob{spv::conv_gemm_patch_c16_t128_vec_f16acc_f16, spv::conv_gemm_patch_c16_t128_vec_f16acc_f16_size};
        case S_CONV_PATCH_C16_T256:
            return Blob{spv::conv_gemm_patch_c16_t256_f16acc_f16, spv::conv_gemm_patch_c16_t256_f16acc_f16_size};
        case S_CONV_PATCH_C16_T256_VEC:
            return Blob{spv::conv_gemm_patch_c16_t256_vec_f16acc_f16, spv::conv_gemm_patch_c16_t256_vec_f16acc_f16_size};
        case S_CONV_PATCH_S2_C4_T128:
            return Blob{spv::conv_gemm_patch_s2_c4_t128_f16acc_f16, spv::conv_gemm_patch_s2_c4_t128_f16acc_f16_size};
        case S_CONV_PATCH_S2_C4_T128_VEC:
            return Blob{spv::conv_gemm_patch_s2_c4_t128_vec_f16acc_f16, spv::conv_gemm_patch_s2_c4_t128_vec_f16acc_f16_size};
        case S_CONV_PATCH_S2_C4_T256:
            return Blob{spv::conv_gemm_patch_s2_c4_t256_f16acc_f16, spv::conv_gemm_patch_s2_c4_t256_f16acc_f16_size};
        case S_CONV_PATCH_S2_C4_T256_VEC:
            return Blob{spv::conv_gemm_patch_s2_c4_t256_vec_f16acc_f16, spv::conv_gemm_patch_s2_c4_t256_vec_f16acc_f16_size};
        case S_CONV_PATCH_S2_C16_T128:
            return Blob{spv::conv_gemm_patch_s2_c16_t128_f16acc_f16, spv::conv_gemm_patch_s2_c16_t128_f16acc_f16_size};
        case S_CONV_PATCH_S2_C16_T128_VEC:
            return Blob{spv::conv_gemm_patch_s2_c16_t128_vec_f16acc_f16, spv::conv_gemm_patch_s2_c16_t128_vec_f16acc_f16_size};
        case S_CONV_PATCH_S2_C16_T256:
            return Blob{spv::conv_gemm_patch_s2_c16_t256_f16acc_f16, spv::conv_gemm_patch_s2_c16_t256_f16acc_f16_size};
        case S_CONV_PATCH_S2_C16_T256_VEC:
            return Blob{spv::conv_gemm_patch_s2_c16_t256_vec_f16acc_f16, spv::conv_gemm_patch_s2_c16_t256_vec_f16acc_f16_size};
        case S_ELEM1:
            return f16 ? Blob{spv::elem1_f16, spv::elem1_f16_size} : Blob{spv::elem1_f32, spv::elem1_f32_size};
        case S_ELEM2:
            return f16 ? Blob{spv::elem2_f16, spv::elem2_f16_size} : Blob{spv::elem2_f32, spv::elem2_f32_size};
        case S_ELEM2_128:
            return f16 ? Blob{spv::elem2_128_f16, spv::elem2_128_f16_size}
                       : Blob{spv::elem2_128_f32, spv::elem2_128_f32_size};
        case S_ELEM2_512:
            return f16 ? Blob{spv::elem2_512_f16, spv::elem2_512_f16_size}
                       : Blob{spv::elem2_512_f32, spv::elem2_512_f32_size};
        case S_MAXPOOL:
            return f16 ? Blob{spv::maxpool_f16, spv::maxpool_f16_size}
                       : Blob{spv::maxpool_f32, spv::maxpool_f32_size};
        case S_MAXPOOL_VEC4:
            return f16 ? Blob{spv::maxpool_vec4_f16, spv::maxpool_vec4_f16_size}
                       : Blob{spv::maxpool_vec4_f32, spv::maxpool_vec4_f32_size};
        case S_MAXPOOL_CHAIN_64:
            return f16 ? Blob{spv::maxpool_chain_t64_f16, spv::maxpool_chain_t64_f16_size}
                       : Blob{spv::maxpool_chain_t64_f32, spv::maxpool_chain_t64_f32_size};
        case S_MAXPOOL_CHAIN_128:
            return f16 ? Blob{spv::maxpool_chain_t128_f16, spv::maxpool_chain_t128_f16_size}
                       : Blob{spv::maxpool_chain_t128_f32, spv::maxpool_chain_t128_f32_size};
        case S_MAXPOOL_CHAIN_256:
            return f16 ? Blob{spv::maxpool_chain_t256_f16, spv::maxpool_chain_t256_f16_size}
                       : Blob{spv::maxpool_chain_t256_f32, spv::maxpool_chain_t256_f32_size};
        case S_UPSAMPLE:
            return f16 ? Blob{spv::upsample_f16, spv::upsample_f16_size}
                       : Blob{spv::upsample_f32, spv::upsample_f32_size};
        case S_UPSAMPLE_VEC4:
            return f16 ? Blob{spv::upsample_vec4_f16, spv::upsample_vec4_f16_size}
                       : Blob{spv::upsample_vec4_f32, spv::upsample_vec4_f32_size};
        case S_COPY:
            return f16 ? Blob{spv::copy_blk_f16, spv::copy_blk_f16_size}
                       : Blob{spv::copy_blk_f32, spv::copy_blk_f32_size};
        case S_TRANSPOSE:
            return f16 ? Blob{spv::transpose_f16, spv::transpose_f16_size}
                       : Blob{spv::transpose_f32, spv::transpose_f32_size};
        case S_SOFTMAX:
            return f16 ? Blob{spv::softmax_f16, spv::softmax_f16_size}
                       : Blob{spv::softmax_f32, spv::softmax_f32_size};
        case S_SOFTMAX_SG:
            return f16 ? Blob{spv::softmax_sg_f16, spv::softmax_sg_f16_size}
                       : Blob{spv::softmax_sg_f32, spv::softmax_sg_f32_size};
        case S_MATMUL:
            return f16 ? Blob{spv::matmul_f16, spv::matmul_f16_size}
                       : Blob{spv::matmul_f32, spv::matmul_f32_size};
        case S_MATMUL32:
            return f16 ? Blob{spv::matmul32_f16, spv::matmul32_f16_size}
                       : Blob{spv::matmul32_f32, spv::matmul32_f32_size};
        case S_MATMUL32_HS:
            return Blob{spv::matmul32_halfshared_f16, spv::matmul32_halfshared_f16_size};
        case S_MATMUL32_TB:
            return Blob{spv::matmul32_tb_f16, spv::matmul32_tb_f16_size};
        default: break;
    }
    fail("vulkan: bad shader id");
}

const char* shader_name(ShId id) {
    switch (id) {
        case S_CONV_CM: return "conv_gemm_cm_64x128";
        case S_CONV_CM_32X256: return "conv_gemm_cm_32x256";
        case S_CONV_CM_128X128: return "conv_gemm_cm_128x128";
        case S_CONV_CM_256X128: return "conv_gemm_cm_256x128";
        case S_CONV_SIMT: return "conv_gemm_simt";
        case S_CONV_SIMT_F32SHARED: return "conv_gemm_simt_f32shared";
        case S_CONV_SIMT_F16ACC: return "conv_gemm_simt_f16acc";
        case S_CONV_SIMT_T256_1X1_F16ACC: return "conv_gemm_simt_t256_1x1_f16acc";
        case S_CONV_SIMT_T256_1X1_F32: return "conv_gemm_simt_t256_1x1_f32";
        case S_CONV_SIMT_T128_F16ACC: return "conv_gemm_simt_t128_f16acc";
        case S_CONV_SIMT_T128_BK32_F16ACC: return "conv_gemm_simt_t128_bk32_f16acc";
        case S_CONV_SIMT_T128_F16: return "conv_gemm_simt_t128_f16";
        case S_CONV_SIMT_T128_F32: return "conv_gemm_simt_t128_f32";
        case S_CONV_SIMT_T128_1X1_F16ACC: return "conv_gemm_simt_t128_1x1_f16acc";
        case S_CONV_SIMT_T128_1X1_F32: return "conv_gemm_simt_t128_1x1_f32";
        case S_CONV_SIMT_VEC_T128_F16ACC: return "conv_gemm_simt_vec_t128_f16acc";
        case S_CONV_SIMT_VEC_T128_F32: return "conv_gemm_simt_vec_t128_f32";
        case S_CONV_SIMT_VEC_T256_F16ACC: return "conv_gemm_simt_vec_t256_f16acc";
        case S_CONV_SIMT_VEC_T256_F32: return "conv_gemm_simt_vec_t256_f32";
        case S_CONV_SIMT_VEC_T64_1X1_F16ACC: return "conv_gemm_simt_vec_t64_1x1_f16acc";
        case S_CONV_SIMT_VEC_T64_1X1_F32: return "conv_gemm_simt_vec_t64_1x1_f32";
        case S_CONV_SIMT_VEC_T128_1X1_F16ACC: return "conv_gemm_simt_vec_t128_1x1_f16acc";
        case S_CONV_SIMT_VEC_T128_1X1_F32: return "conv_gemm_simt_vec_t128_1x1_f32";
        case S_CONV_SIMT_VEC_T256_1X1_F16ACC: return "conv_gemm_simt_vec_t256_1x1_f16acc";
        case S_CONV_SIMT_VEC_T256_1X1_F32: return "conv_gemm_simt_vec_t256_1x1_f32";

        case S_CONV_SIMT_N32_F16ACC: return "conv_gemm_simt_n32_f16acc";
        case S_CONV_SIMT_N32_T64_F16ACC: return "conv_gemm_simt_n32_t64_f16acc";
        case S_CONV_SIMT_N32_T64_F16: return "conv_gemm_simt_n32_t64_f16";
        case S_CONV_SIMT_N32_T64_F32: return "conv_gemm_simt_n32_t64_f32";
        case S_CONV_SIMT_T64_1X1_F16ACC: return "conv_gemm_simt_t64_1x1_f16acc";
        case S_CONV_SIMT_T64_1X1_F32: return "conv_gemm_simt_t64_1x1_f32";
        case S_CONV_SIMT_N32_F16: return "conv_gemm_simt_n32_f16";
        case S_CONV_SIMT_N32_F32: return "conv_gemm_simt_n32_f32";
        case S_CONV_SIMT_N32_BK32_F16ACC: return "conv_gemm_simt_n32_bk32_f16acc";
        case S_CONV_SIMT_N32_BK32_F16: return "conv_gemm_simt_n32_bk32_f16";
        case S_CONV_SIMT_N32_BK32_F32: return "conv_gemm_simt_n32_bk32_f32";
        case S_CONV_SIMT_BK32_F16ACC: return "conv_gemm_simt_bk32_f16acc";
        case S_CONV_SIMT_BK32_F16: return "conv_gemm_simt_bk32_f16";
        case S_CONV_SIMT_BK32_F32: return "conv_gemm_simt_bk32_f32";
        case S_CONV_SIMT_32X256_F16ACC: return "conv_gemm_simt_32x256_f16acc";
        case S_CONV_SIMT_32X256_F32: return "conv_gemm_simt_32x256_f32";
        case S_CONV_SIMT_64X128_F16ACC: return "conv_gemm_simt_64x128_f16acc";
        case S_CONV_SIMT_64X128_F32: return "conv_gemm_simt_64x128_f32";
        case S_CONV_SIMT_128X128_F16ACC: return "conv_gemm_simt_128x128_f16acc";
        case S_CONV_SIMT_128X128_F32: return "conv_gemm_simt_128x128_f32";
        case S_CONV_SIMT_256X128_F16ACC: return "conv_gemm_simt_256x128_f16acc";
        case S_CONV_DW: return "conv_dw";
        case S_CONV_DW_VEC4: return "conv_dw_vec4";
        case S_CONV_DW_K3S1: return "conv_dw_k3s1";
        case S_CONV_PATCH_C4_T128: return "conv_gemm_patch_c4_t128";
        case S_CONV_PATCH_C4_T128_VEC: return "conv_gemm_patch_c4_t128_vec";
        case S_CONV_PATCH_C4_T256: return "conv_gemm_patch_c4_t256";
        case S_CONV_PATCH_C4_T256_VEC: return "conv_gemm_patch_c4_t256_vec";
        case S_CONV_PATCH_C16_T128: return "conv_gemm_patch_c16_t128";
        case S_CONV_PATCH_C16_T128_VEC: return "conv_gemm_patch_c16_t128_vec";
        case S_CONV_PATCH_C16_T256: return "conv_gemm_patch_c16_t256";
        case S_CONV_PATCH_C16_T256_VEC: return "conv_gemm_patch_c16_t256_vec";
        case S_CONV_PATCH_S2_C4_T128: return "conv_gemm_patch_s2_c4_t128";
        case S_CONV_PATCH_S2_C4_T128_VEC: return "conv_gemm_patch_s2_c4_t128_vec";
        case S_CONV_PATCH_S2_C4_T256: return "conv_gemm_patch_s2_c4_t256";
        case S_CONV_PATCH_S2_C4_T256_VEC: return "conv_gemm_patch_s2_c4_t256_vec";
        case S_CONV_PATCH_S2_C16_T128: return "conv_gemm_patch_s2_c16_t128";
        case S_CONV_PATCH_S2_C16_T128_VEC: return "conv_gemm_patch_s2_c16_t128_vec";
        case S_CONV_PATCH_S2_C16_T256: return "conv_gemm_patch_s2_c16_t256";
        case S_CONV_PATCH_S2_C16_T256_VEC: return "conv_gemm_patch_s2_c16_t256_vec";
        case S_CONV_SIMT_NOGATHER: return "conv_gemm_simt_nogather";
        case S_CONV_SIMT_NOBSTAGE: return "conv_gemm_simt_nobstage";
        case S_ELEM1: return "elem1";
        case S_ELEM2: return "elem2";
        case S_ELEM2_128: return "elem2_128";
        case S_ELEM2_512: return "elem2_512";
        case S_MAXPOOL: return "maxpool";
        case S_MAXPOOL_VEC4: return "maxpool_vec4";
        case S_MAXPOOL_CHAIN_64: return "maxpool_chain_t64";
        case S_MAXPOOL_CHAIN_128: return "maxpool_chain_t128";
        case S_MAXPOOL_CHAIN_256: return "maxpool_chain_t256";
        case S_UPSAMPLE: return "upsample";
        case S_UPSAMPLE_VEC4: return "upsample_vec4";
        case S_COPY: return "copy_blk";
        case S_TRANSPOSE: return "transpose";
        case S_SOFTMAX: return "softmax";
        case S_SOFTMAX_SG: return "softmax_sg";
        case S_MATMUL: return "matmul";
        case S_MATMUL32: return "matmul32";
        case S_MATMUL32_HS: return "matmul32_halfshared";
        case S_MATMUL32_TB: return "matmul32_transposed_b";
        default: return "?";
    }
}

// ------------------------------------------------------------------ device probing
struct Probe {
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    uint32_t qfam = UINT32_MAX;
    uint32_t subgroup = 0;
    bool ext_coopmat = false, ext_rotate = false, ext_memprio = false, ext_subgroup_size = false;
    bool coopmat = false, cm_f32acc = false, cm_f16acc = false;
    bool f16 = false, s16 = false, rotate = false, memprio = false;
    bool subgroup_size_control = false, compute_full_subgroups = false;
    bool subgroup_arithmetic = false;
    uint32_t min_subgroup = 0, max_subgroup = 0;
    VkShaderStageFlags subgroup_stages = 0;
    bool memmodel = false, device_scope = false, timestamps = false;
    // VK_AMD_shader_core_properties: the only portable way to learn the CU count. Absent on
    // NVIDIA, where we fall back to the advertised device type.
    bool ext_coreprops = false;
    uint32_t compute_units = 0;
    double vram = 0;
};

bool ext_present(VkPhysicalDevice pd, const char* name) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr) != VK_SUCCESS || n == 0) return false;
    std::vector<VkExtensionProperties> props(n);
    if (vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, props.data()) != VK_SUCCESS) return false;
    for (auto& e : props)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

void probe_device(VkInstance inst, VkPhysicalDevice pd, Probe& p) {
    p.pd = pd;
    vkGetPhysicalDeviceProperties(pd, &p.props);

    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderSubgroupRotateFeatures rot{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES};
    VkPhysicalDeviceMemoryPriorityFeaturesEXT mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT ssp{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &cm;
    cm.pNext = &rot;
    rot.pNext = &mp;
    mp.pNext = &ssf;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &sg;
    sg.pNext = &ssp;
    vkGetPhysicalDeviceProperties2(pd, &p2);

    p.subgroup = sg.subgroupSize;
    p.ext_coopmat = ext_present(pd, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    p.ext_rotate = ext_present(pd, "VK_KHR_shader_subgroup_rotate");
    p.ext_memprio = ext_present(pd, VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
    p.ext_subgroup_size = ext_present(pd, "VK_EXT_subgroup_size_control");
    p.f16 = f12.shaderFloat16 != 0;
    p.s16 = f11.storageBuffer16BitAccess != 0;
    p.memmodel = f12.vulkanMemoryModel != 0;
    p.device_scope = f12.vulkanMemoryModelDeviceScope != 0;
    p.coopmat = p.ext_coopmat && cm.cooperativeMatrix != 0;
    p.rotate = p.ext_rotate && rot.shaderSubgroupRotate != 0;
    p.memprio = p.ext_memprio && mp.memoryPriority != 0;
    p.subgroup_size_control = p.ext_subgroup_size && ssf.subgroupSizeControl != 0;
    p.compute_full_subgroups = p.subgroup_size_control && ssf.computeFullSubgroups != 0;
    p.min_subgroup = ssp.minSubgroupSize;
    p.max_subgroup = ssp.maxSubgroupSize;
    p.subgroup_stages = ssp.requiredSubgroupSizeStages;
    p.subgroup_arithmetic = (sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;

    // CU count is reported as a capability diagnostic when the vendor exposes it. The
    // convolution tile is selected from integrated/discrete memory behavior instead.
    p.ext_coreprops = ext_present(pd, "VK_AMD_shader_core_properties");
    if (p.ext_coreprops) {
        VkPhysicalDeviceShaderCorePropertiesAMD sc{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD};
        VkPhysicalDeviceProperties2 p2c{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2c.pNext = &sc;
        vkGetPhysicalDeviceProperties2(pd, &p2c);
        p.compute_units = sc.shaderEngineCount * sc.shaderArraysPerEngineCount * sc.computeUnitsPerShaderArray;
    } else if (ext_present(pd, "VK_NV_shader_sm_builtins")) {
        VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sm{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
        VkPhysicalDeviceProperties2 p2n{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2n.pNext = &sm;
        vkGetPhysicalDeviceProperties2(pd, &p2n);
        p.compute_units = sm.shaderSMCount;
    }

    if (p.coopmat) {
        auto get_cm_props = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        uint32_t nc = 0;
        if (get_cm_props && get_cm_props(pd, &nc, nullptr) == VK_SUCCESS && nc) {
            std::vector<VkCooperativeMatrixPropertiesKHR> cmprops(nc);
            for (auto& c : cmprops) c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            if (get_cm_props(pd, &nc, cmprops.data()) == VK_SUCCESS) {
                for (const auto& c : cmprops) {
                    if (c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        c.MSize == 16 && c.NSize == 16 && c.KSize == 16 && c.scope == VK_SCOPE_SUBGROUP_KHR) {
                        if (c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                            p.cm_f32acc = true;
                        if (c.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR)
                            p.cm_f16acc = true;
                    }
                }
            }
        }
    }

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> q(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, q.data());
    for (uint32_t i = 0; i < nq; i++)
        if ((q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && q[i].queueCount > 0) {
            p.qfam = i;
            p.timestamps = q[i].timestampValidBits > 0;
            break;
        }

    VkPhysicalDeviceMemoryProperties mm{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mm);
    for (uint32_t i = 0; i < mm.memoryHeapCount; i++)
        if (mm.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            p.vram += (double)mm.memoryHeaps[i].size / (1024.0 * 1024.0 * 1024.0);
}

VkInstance create_instance(bool validation) {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.pApplicationName = "yolo.cpp";
    ai.pEngineName = "yolo.cpp";
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &ai;
    std::vector<const char*> layers;
    if (validation) layers.push_back("VK_LAYER_KHRONOS_validation");
    ci.enabledLayerCount = (uint32_t)layers.size();
    ci.ppEnabledLayerNames = layers.data();
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ci, nullptr, &inst);
    if (r != VK_SUCCESS && validation) {  // the layer may simply not be installed
        ci.enabledLayerCount = 0;
        ci.ppEnabledLayerNames = nullptr;
        r = vkCreateInstance(&ci, nullptr, &inst);
    }
    if (r != VK_SUCCESS) fail(std::string("vulkan: vkCreateInstance -> ") + vk_str(r));
    return inst;
}

// ------------------------------------------------------------------ phase timing
// Whole-folder throughput is ~19 ms/call worse than run() alone on the dGPU (local benchmark) and
// two hypotheses have already been measured wrong. These stamps split the remainder instead of
// guessing again: set_input / run / get accumulate into members and print one line per frame
// when YOLO_VK_TIME is set. RAII so no end-of-function anchors are needed.
static double now_ms() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}
struct PhaseTimer {
    double t0;
    double* acc;
    explicit PhaseTimer(double* a) : t0(now_ms()), acc(a) {}
    ~PhaseTimer() { *acc += now_ms() - t0; }
};

// Half -> float for the readback. The scalar bit-twiddle in core.h costs ~2 ms per 921k-element
// head, and the three heads made get() 21 of the 35 ms a frame costs (local benchmark); F16C does
// 8 lanes per instruction.
#if defined(__AVX2__)
static void half_to_float(const uint16_t* __restrict src, float* __restrict dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i*)(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    for (; i < n; i++) dst[i] = fp16_to_fp32(src[i]);
}
#else
static void half_to_float(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = fp16_to_fp32(src[i]);
}
#endif

// ------------------------------------------------------------------ backend
struct Cmd {
    ShId sh = S_ELEM1;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    int push[kPushInts] = {0};
    uint32_t gx = 0, gy = 1, gz = 1;  // gx == 0 means "plain buffer copy" (csrc -> cdst)
    VkBuffer csrc = VK_NULL_HANDLE;
    VkBuffer cdst = VK_NULL_HANDLE;
    VkDeviceSize csrc_off = 0, cdst_off = 0;
    VkDeviceSize cbytes = 0;
    // Several disjoint ranges can ride in one transfer command: a channel-wise Concat/Split
    // emits one range per sample, and 256 one-channel copies used to cost more than the work.
    std::vector<VkBufferCopy> regions;
    // Barrier bookkeeping: which buffers this command reads and which it writes. The command
    // list only needs a pipeline barrier where a real dependency exists.
    std::vector<VkBuffer> reads;
    std::vector<VkBuffer> writes;
    int node = -1;  // graph node this command was lowered from (timings aggregation)
    std::string label;
};

class VkBackend : public Backend {
public:
    explicit VkBackend(int dev) : want_dev_(dev) {}
    ~VkBackend() override { teardown(); }

    const char* name() const override { return name_.c_str(); }
    void prepare(Model& m) override;
    void set_input(int tid, const float* data) override;
    void run() override;
    void get(int tid, float* dst) override;
    void record_output_copies();
    void request_timings(bool on) override { want_time_ = on; }
    std::vector<Timing> timings() const override { return timings_; }

private:
    uint32_t esz() const { return fp16_ ? 2u : 4u; }
    const TensorDesc& D(int tid) const { return model_->D(tid); }
    static VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) { return a ? ((v + a - 1) / a) * a : v; }

    void create_device();
    void create_cmd();
    void create_layouts();
    VkBuffer make_buffer(VkDeviceSize bytes, VkDeviceSize* off_out = nullptr);
    VkPipeline pipeline(ShId id);
    VkDescriptorSet alloc_ds();
    void write_ds(VkDescriptorSet ds, std::initializer_list<VkBuffer> bufs, int output_binding = -1);
    bool find_memory(VkDeviceSize bytes, VkMemoryPropertyFlags flags, uint32_t* out) const;
    void alloc_stage(VkDeviceSize cap);

    void stage_begin();
    void stage_submit();
    void stage_push(const void* src, VkDeviceSize bytes, VkBuffer dst);
    void download(VkBuffer src, void* dst, VkDeviceSize bytes);

    void upload_weights();
    void build_concat_alias();
    void build_views();
    void build_add_fusion();
    void build_reshape_views();
    void build_transpose_matmul_fusion();
    void build_maxpool_chain_fusion();
    bool resolve_view(int tid, VkBuffer& buf, int64_t& off) const;
    void build_commands();
    Cmd& new_cmd(ShId id, const std::string& label);
    void lower(const Node& nd, int ni);
    void lower_conv(const Node& nd, int ni);
    void lower_maxpool_chain(const Node& nd, const std::vector<int>& outputs);
    void lower_matmul(const Node& nd, int ni);
    void emit_copy(const Node& nd, const CopyRun& r);
    void teardown();

    Model* model_ = nullptr;
    int want_dev_ = -1;
    std::string name_ = "vulkan", info_;
    bool fp16_ = false;
    bool cm_conv_ = false;
    ShId cm_sh_ = S_CONV_CM;
    int cm_tile_oc_ = 64;
    int cm_tile_pq_ = 128;
    bool cm_auto_tile_ = true;
    bool f32_shared_ = false;
    bool f16_acc_ = false;
    bool narrow_conv_ = false;
    bool conv_bk32_ = false;
    bool conv_direct_1x1_ = true;
    bool conv_patch_ = true;
    bool conv_patch_s2_ = false;
    int conv_patch_chb_ = 0;
    int conv_threads_ = 0;
    int conv_patch_threads_ = 0;
    uint32_t required_subgroup_ = 0;
    int narrow_max_oc_ = 32;
    bool scalar_elem_ = false;
    int elem2_threads_ = 256;
    int matmul_tile_ = 32;
    bool matmul_half_shared_ = true;
    bool upsample_vec4_ = true;
    bool softmax_subgroup_ = true;
    bool dw_vec4_ = true;
    bool dw_k3s1_ = false;
    bool conv_vec_store_ = false;
    bool maxpool_vec4_ = true;
    int maxpool_chain_threads_ = 0;
    uint32_t nsub_ = 1;
    bool want_time_ = false;
    int cur_node_ = -1;  // node currently being lowered; new_cmd() tags commands with it
    Cmd* cur_cmd_ = nullptr;  // last command created; write_ds() records its read/write buffers
    // A channel-axis Split output is just a slice of its input, so it does not need a buffer of its
    // own: consumers read the source buffer at an element offset instead. This removes the copy
    // commands (and the barrier pair each one dragged in) for every C2f/C3k2 chunk.
    struct View {
        int base = -1;
        int64_t off = 0;
    };
    std::map<int, View> view_;
    struct FusedAdd {
        int target = -1;
        int residual = -1;
    };
    std::map<int, FusedAdd> fused_add_;
    std::map<int, std::vector<int>> fused_maxpool_chain_;
    std::map<int, int> transpose_matmul_b_;
    std::vector<char> skip_node_;


    VkInstance inst_ = VK_NULL_HANDLE;
    Probe probe_;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool cmdpool_ = VK_NULL_HANDLE;
    VkCommandBuffer cb_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkCommandBuffer frame_cb_ = VK_NULL_HANDLE;
    VkFence frame_fence_ = VK_NULL_HANDLE;
    bool frame_recorded_ = false;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout playout_ = VK_NULL_HANDLE;
    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkQueryPool qpool_ = VK_NULL_HANDLE;

    VkDeviceMemory mem_ = VK_NULL_HANDLE;
    VkDeviceSize mem_size_ = 0;
    bool uma_mem_ = false;
    char* arena_map_ = nullptr;
    VkDeviceSize granularity_ = 256;
    std::vector<std::pair<VkBuffer, VkDeviceSize>> binds_;
    std::vector<VkBuffer> owned_;
    std::vector<VkBuffer> tensor_buf_;
    // One buffer spanning the whole device-local allocation. Every tensor already lives inside
    // it, so reading a Concat through this buffer with per-channel offsets makes the copy that
    // used to materialise it unnecessary (see build_concat_alias).
    VkBuffer arena_ = VK_NULL_HANDLE;
    std::vector<VkDeviceSize> tensor_off_;  // byte offset of each tensor inside that allocation
    std::map<int, std::vector<int32_t>> cat_base_;  // concat tensor -> absolute plane offset per channel
    std::map<int, std::vector<int>> cat_src_;       // concat tensor -> the tensors it really reads
    std::map<int, std::vector<uint8_t>> cat_up2_;   // concat tensor -> channel comes from a virtual 2x upsample
    std::map<int, int> virtual_upsample_;           // upsample output -> real source tensor
    bool fuse_upsample_ = false;
    VkBuffer dummy_ = VK_NULL_HANDLE;

    VkDeviceMemory stage_mem_ = VK_NULL_HANDLE;
    VkBuffer stage_ = VK_NULL_HANDLE;
    char* stage_map_ = nullptr;
    VkDeviceSize stage_cap_ = 0, stage_used_ = 0;
    VkDeviceSize output_stage_base_ = 0, input_stage_bytes_ = 0;
    int input_stage_tid_ = -1;
    bool fuse_input_ = false;

    std::map<int, VkPipeline> pipes_;
    std::map<int, VkBuffer> wt_, kof_;
    std::map<std::string, std::string> simt_node_tiles_;
    std::vector<Cmd> cmds_;
    bool staged_ok_ = false;
    std::map<int, VkDeviceSize> stage_off_;
    double acc_set_ = 0, acc_run_ = 0, acc_get_ = 0;
    int nfr_ = 0;
    int nget_ = 0;  // get() calls this frame, to tell 'few slow calls' from 'many fast ones'
    std::vector<Timing> timings_;
    std::vector<double> timing_sum_;
    std::vector<int> timing_count_;
};

// ---------------------------------------------------------------- memory
VkBuffer VkBackend::make_buffer(VkDeviceSize bytes, VkDeviceSize* off_out) {
    if (bytes < 4) bytes = 4;
    // Elementwise shaders use vec4 SSBOs. Padding every tensor to 16 bytes lets the final
    // partial vector be loaded/stored safely; the predicates below only operate on live lanes.
    bytes = align_up(bytes, 16);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes;
    bi.usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(dev_, &bi, nullptr, &buf));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev_, buf, &mr);
    const VkDeviceSize off = align_up(mem_size_, std::max<VkDeviceSize>(mr.alignment, granularity_));
    mem_size_ = off + mr.size;
    binds_.push_back({buf, off});
    owned_.push_back(buf);
    if (off_out) *off_out = off;
    return buf;
}

bool VkBackend::find_memory(VkDeviceSize bytes, VkMemoryPropertyFlags flags, uint32_t* out) const {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(probe_.pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mp.memoryTypes[i].propertyFlags & flags) != flags) continue;
        if (mp.memoryHeaps[mp.memoryTypes[i].heapIndex].size < bytes) continue;
        *out = i;
        return true;
    }
    return false;
}

void VkBackend::alloc_stage(VkDeviceSize cap) {
    stage_cap_ = align_up(std::max<VkDeviceSize>(cap, 4u << 20), 4096);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = stage_cap_;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev_, &bi, nullptr, &stage_));
    VkMemoryRequirements mr{};
    vkGetBufferMemoryRequirements(dev_, stage_, &mr);
    uint32_t mt = 0;
    // HOST_CACHED first, and therefore *system* memory rather than the device-local ReBAR heap:
    // staging is read by the CPU (readback memcpy), and uncached VRAM reads run at a few hundred
    // MB/s - that alone made a 4.6 MB readback cost ~19 ms and sent me chasing synchronisation
    // bugs for several rounds.
    if (!find_memory(mr.size,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                     &mt)) {
        if (!find_memory(mr.size, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &mt))
            fail("vulkan: no host-visible memory type for the staging buffer");
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mt;
    VK_CHECK(vkAllocateMemory(dev_, &ai, nullptr, &stage_mem_));
    VK_CHECK(vkBindBufferMemory(dev_, stage_, stage_mem_, 0));
    VK_CHECK(vkMapMemory(dev_, stage_mem_, 0, VK_WHOLE_SIZE, 0, (void**)&stage_map_));
}

void VkBackend::stage_begin() {
    VK_CHECK(vkResetCommandBuffer(cb_, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cb_, &bi));
    stage_used_ = 0;
}

void VkBackend::stage_submit() {
    VK_CHECK(vkEndCommandBuffer(cb_));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb_;
    VK_CHECK(vkResetFences(dev_, 1, &fence_));
    VK_CHECK(vkQueueSubmit(queue_, 1, &si, fence_));
    VK_CHECK(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, UINT64_MAX));
}

void VkBackend::stage_push(const void* src, VkDeviceSize bytes, VkBuffer dst) {
    if (bytes == 0) return;
    const VkDeviceSize need = align_up(bytes, 4);
    if (stage_used_ + need > stage_cap_) {
        if (need > stage_cap_) fail("vulkan: single upload larger than the staging buffer");
        stage_submit();
        stage_begin();
    }
    std::memcpy(stage_map_ + stage_used_, src, (size_t)bytes);
    VkBufferCopy bc{};
    bc.srcOffset = stage_used_;
    bc.dstOffset = 0;
    bc.size = bytes;
    vkCmdCopyBuffer(cb_, stage_, dst, 1, &bc);
    stage_used_ += need;
}

void VkBackend::download(VkBuffer src, void* dst, VkDeviceSize bytes) {
    if (bytes == 0) return;
    if (bytes > stage_cap_) fail("vulkan: readback larger than the staging buffer");
    stage_begin();
    VkBufferCopy bc{};
    bc.srcOffset = 0;
    bc.dstOffset = 0;
    bc.size = bytes;
    vkCmdCopyBuffer(cb_, src, stage_, 1, &bc);
    {
        const double tw = now_ms();
        stage_submit();  // <-- the suspect: submit + vkWaitForFences for ONE small copy
        if (getenv("YOLO_INFO"))
            fprintf(stderr, "vk download %.2f MB: submit+wait = %.2f ms\n", bytes / 1048576.0, now_ms() - tw);
    }
    std::memcpy(dst, stage_map_, (size_t)bytes);
}

// ---------------------------------------------------------------- device setup
void VkBackend::create_device() {
    inst_ = create_instance(getenv("YOLO_VK_VALIDATION") != nullptr);

    uint32_t n = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst_, &n, nullptr));
    if (n == 0) fail("vulkan: no Vulkan device found");
    std::vector<VkPhysicalDevice> pds(n);
    VK_CHECK(vkEnumeratePhysicalDevices(inst_, &n, pds.data()));

    std::vector<Probe> probes(n);
    for (uint32_t i = 0; i < n; i++) probe_device(inst_, pds[i], probes[i]);

    int pick = -1;
    if (want_dev_ >= 0) {
        if ((uint32_t)want_dev_ >= n) fail(strfmt("vulkan: device index %d out of range (%u device(s))", want_dev_, n));
        pick = want_dev_;
    } else if (const char* e = getenv("YOLO_VK_DEVICE")) {
        const std::string want = e;
        char* end = nullptr;
        const long idx = std::strtol(want.c_str(), &end, 10);
        if (end && *end == '\0' && idx >= 0 && (uint32_t)idx < n) {
            pick = (int)idx;
        } else {
            for (uint32_t i = 0; i < n; i++)
                if (std::string(probes[i].props.deviceName).find(want) != std::string::npos) {
                    pick = (int)i;
                    break;
                }
            if (pick < 0) fail("vulkan: no device matches YOLO_VK_DEVICE=" + want);
        }
    }
    if (pick < 0) {
        int best = -1;
        for (uint32_t i = 0; i < n; i++) {
            if (probes[i].qfam == UINT32_MAX) continue;
            if (best < 0) {
                best = (int)i;
                continue;
            }
            const bool dgpu = probes[i].props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            const bool best_dgpu = probes[best].props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            if (dgpu && !best_dgpu) best = (int)i;
        }
        pick = best < 0 ? 0 : best;
    }
    probe_ = probes[(size_t)pick];
    if (probe_.qfam == UINT32_MAX) fail("vulkan: the selected device exposes no compute queue");

    // NVIDIA defaults to a 32-lane subgroup when the standard Khronos subgroup-size-control
    // extension permits it; other vendors keep their native width. YOLO_VK_SUBGROUP=0 restores
    // the native width, and 32|64 requests an explicit width when supported.
    uint32_t want_subgroup = 32;
    // Only NVIDIA benefits measurably. RDNA2 wave64 is slightly faster for this packed-fp16
    // SIMT kernel (610M: 25.4 ms vs 25.7 ms) and neutral on a 72-CU 6800 XT (9.75 ms vs
    // 9.79 ms), so AMD keeps its native width. Intel Xe is the opposite case: requesting a
    // 32-lane subgroup makes the driver compile a narrower SIMD, and on an Arc A380 the
    // default path measured 3-11x slower (yolo11n fp16 29.8 -> 10.2 ms, yolo11m fp16
    // 207.7 -> 51.0 ms) than the native width. YOLO_VK_SUBGROUP overrides either way.
    if (probe_.props.vendorID != 0x10de) want_subgroup = 0;
    if (const char* sub = getenv("YOLO_VK_SUBGROUP")) want_subgroup = (uint32_t)std::max(0, std::atoi(sub));
    if (want_subgroup && probe_.subgroup_size_control &&
        (probe_.subgroup_stages & VK_SHADER_STAGE_COMPUTE_BIT) && want_subgroup >= probe_.min_subgroup &&
        want_subgroup <= probe_.max_subgroup) {
        required_subgroup_ = want_subgroup;
    } else if (want_subgroup && probe_.subgroup_size_control && getenv("YOLO_VK_SUBGROUP")) {
        fprintf(stderr, "note: %s cannot force subgroup %u (supported %u..%u)\n", probe_.props.deviceName,
                want_subgroup, probe_.min_subgroup, probe_.max_subgroup);
    }

    std::vector<const char*> exts;
    if (probe_.ext_coopmat) exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (probe_.ext_rotate) exts.push_back("VK_KHR_shader_subgroup_rotate");
    if (probe_.ext_memprio) exts.push_back(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
    if (probe_.subgroup_size_control) exts.push_back("VK_EXT_subgroup_size_control");

    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.storageBuffer16BitAccess = probe_.s16 ? VK_TRUE : VK_FALSE;
    f11.uniformAndStorageBuffer16BitAccess = probe_.s16 ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = probe_.f16 ? VK_TRUE : VK_FALSE;
    f12.vulkanMemoryModel = probe_.memmodel ? VK_TRUE : VK_FALSE;
    f12.vulkanMemoryModelDeviceScope = probe_.device_scope ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    cm.cooperativeMatrix = VK_TRUE;
    VkPhysicalDeviceShaderSubgroupRotateFeatures rot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES};
    rot.shaderSubgroupRotate = VK_TRUE;
    VkPhysicalDeviceMemoryPriorityFeaturesEXT mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
    mp.memoryPriority = VK_TRUE;
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
    ssf.subgroupSizeControl = probe_.compute_full_subgroups || probe_.subgroup_size_control ? VK_TRUE : VK_FALSE;
    ssf.computeFullSubgroups = probe_.compute_full_subgroups ? VK_TRUE : VK_FALSE;

    // build the pNext chain in the order the structs were chained during the probe
    void* chain = nullptr;
    if (probe_.subgroup_size_control) {
        ssf.pNext = chain;
        chain = &ssf;
    }
    if (probe_.memprio) {
        mp.pNext = chain;
        chain = &mp;
    }
    if (probe_.rotate) {
        rot.pNext = chain;
        chain = &rot;
    }
    if (probe_.coopmat) {
        cm.pNext = chain;
        chain = &cm;
    }
    f11.pNext = chain;
    f12.pNext = &f11;

    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f12;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = probe_.qfam;
    q.queueCount = 1;
    q.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &q;
    dci.enabledExtensionCount = (uint32_t)exts.size();
    dci.ppEnabledExtensionNames = exts.data();
    VkResult r = vkCreateDevice(probe_.pd, &dci, nullptr, &dev_);
    if (r != VK_SUCCESS) {
        // retry with the bare minimum so a partial driver still runs
        exts.clear();
        dci.enabledExtensionCount = 0;
        dci.ppEnabledExtensionNames = nullptr;
        dci.pNext = nullptr;
        required_subgroup_ = 0;
        r = vkCreateDevice(probe_.pd, &dci, nullptr, &dev_);
        if (r != VK_SUCCESS) fail(std::string("vulkan: vkCreateDevice -> ") + vk_str(r));
    }
    vkGetDeviceQueue(dev_, probe_.qfam, 0, &queue_);
    granularity_ = std::max<VkDeviceSize>(256, probe_.props.limits.bufferImageGranularity);
    nsub_ = probe_.subgroup ? std::max(1u, 128u / probe_.subgroup) : 1u;
}

void VkBackend::create_cmd() {
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = probe_.qfam;
    VK_CHECK(vkCreateCommandPool(dev_, &pci, nullptr, &cmdpool_));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = cmdpool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 2;
    VkCommandBuffer cbs[2]{};
    VK_CHECK(vkAllocateCommandBuffers(dev_, &ai, cbs));
    cb_ = cbs[0];
    frame_cb_ = cbs[1];
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(dev_, &fci, nullptr, &fence_));
    VK_CHECK(vkCreateFence(dev_, &fci, nullptr, &frame_fence_));
}

void VkBackend::create_layouts() {
    VkDescriptorSetLayoutBinding b[6]{};
    for (uint32_t i = 0; i < 6; i++) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 6;
    li.pBindings = b;
    VK_CHECK(vkCreateDescriptorSetLayout(dev_, &li, nullptr, &dsl_));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = kPushInts * 4;
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl_;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(dev_, &pli, nullptr, &playout_));
}

VkPipeline VkBackend::pipeline(ShId id) {
    auto it = pipes_.find((int)id);
    if (it != pipes_.end()) return it->second;
    const Blob b = shader_blob(id, fp16_);
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = b.n;
    smi.pCode = (const uint32_t*)b.p;
    VkShaderModule mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev_, &smi, nullptr, &mod));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT rss{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};
    rss.requiredSubgroupSize = required_subgroup_;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.stage.pNext = required_subgroup_ ? &rss : nullptr;
    ci.layout = playout_;
    VkPipeline p = VK_NULL_HANDLE;
    const VkResult r = vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
    vkDestroyShaderModule(dev_, mod, nullptr);
    if (r != VK_SUCCESS)
        fail(std::string("vulkan: vkCreateComputePipelines(") + shader_name(id) + (fp16_ ? ", f16" : ", f32") +
             ") -> " + vk_str(r) + " (" + std::to_string((int)r) + ")");
    pipes_[(int)id] = p;
    return p;
}

VkDescriptorSet VkBackend::alloc_ds() {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = dpool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl_;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev_, &ai, &ds));
    return ds;
}

void VkBackend::write_ds(VkDescriptorSet ds, std::initializer_list<VkBuffer> bufs, int output_binding) {
    VkDescriptorBufferInfo inf[6];
    VkWriteDescriptorSet w[6];
    int i = 0;
    for (VkBuffer b : bufs) {
        inf[i].buffer = b ? b : dummy_;
        inf[i].offset = 0;
        inf[i].range = VK_WHOLE_SIZE;
        i++;
    }
    // the lowering convention is "all bindings read except the last one, which is the output";
    // the few commands with more than one output patch `writes` right after this call
    if (cur_cmd_) {
        cur_cmd_->reads.clear();
        cur_cmd_->writes.clear();
        const int outb = output_binding >= 0 ? output_binding : i - 1;
        int k = 0;
        for (VkBuffer b : bufs) {
            if (k != outb) cur_cmd_->reads.push_back(b);
            else cur_cmd_->writes.push_back(b);
            k++;
        }
    }
    for (; i < 6; i++) {
        inf[i].buffer = dummy_;
        inf[i].offset = 0;
        inf[i].range = VK_WHOLE_SIZE;
    }
    for (i = 0; i < 6; i++) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].pNext = nullptr;
        w[i].dstSet = ds;
        w[i].dstBinding = (uint32_t)i;
        w[i].dstArrayElement = 0;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pImageInfo = nullptr;
        w[i].pBufferInfo = &inf[i];
        w[i].pTexelBufferView = nullptr;
    }
    vkUpdateDescriptorSets(dev_, 6, w, 0, nullptr);
}

void VkBackend::teardown() {
    if (dev_ != VK_NULL_HANDLE) vkDeviceWaitIdle(dev_);
    for (auto& kv : pipes_)
        if (kv.second) vkDestroyPipeline(dev_, kv.second, nullptr);
    pipes_.clear();
    if (qpool_) vkDestroyQueryPool(dev_, qpool_, nullptr);
    if (dpool_) vkDestroyDescriptorPool(dev_, dpool_, nullptr);
    if (playout_) vkDestroyPipelineLayout(dev_, playout_, nullptr);
    if (dsl_) vkDestroyDescriptorSetLayout(dev_, dsl_, nullptr);
    if (stage_mem_) vkFreeMemory(dev_, stage_mem_, nullptr);
    if (stage_) vkDestroyBuffer(dev_, stage_, nullptr);
    if (arena_map_) {
        vkUnmapMemory(dev_, mem_);
        arena_map_ = nullptr;
    }
    if (mem_) vkFreeMemory(dev_, mem_, nullptr);
    for (VkBuffer b : owned_)
        if (b) vkDestroyBuffer(dev_, b, nullptr);
    if (fence_) vkDestroyFence(dev_, fence_, nullptr);
    if (frame_fence_) vkDestroyFence(dev_, frame_fence_, nullptr);
    if (cmdpool_) vkDestroyCommandPool(dev_, cmdpool_, nullptr);
    if (dev_) vkDestroyDevice(dev_, nullptr);
    if (inst_) vkDestroyInstance(inst_, nullptr);
}

// ---------------------------------------------------------------- prepare
void VkBackend::prepare(Model& m) {
    model_ = &m;
    want_time_ = want_time_ || getenv("YOLO_VK_TIME") != nullptr;

    create_device();
    // fp16 storage needs storageBuffer16BitAccess in every shader variant; without it the
    // pipelines would fail to create, so degrade to fp32 and say so instead of crashing.
    fp16_ = m.meta.fp16 && probe_.s16;
    const bool large_amd_igpu =
        probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
        probe_.props.vendorID == 0x1002 && probe_.compute_units >= 8;
    f32_shared_ = fp16_ && getenv("YOLO_VK_F32_SHARED") != nullptr &&
                  std::string(getenv("YOLO_VK_F32_SHARED")) != "0";
    // --fp16 opts into half storage. On devices with shaderFloat16, also use packed
    // half2 arithmetic by default; YOLO_VK_F16_ACC=0 keeps the more accurate f32
    // accumulation path for validation/debugging.
    const char* f16_acc_env = getenv("YOLO_VK_F16_ACC");
    f16_acc_ = fp16_ && probe_.f16 && !(f16_acc_env && std::string(f16_acc_env) == "0");
    const char* narrow_env = getenv("YOLO_VK_NARROW_CONV");
    narrow_conv_ = narrow_env ? std::string(narrow_env) != "0"
                             : probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    if (const char* uv = getenv("YOLO_VK_UPSAMPLE_VEC4")) upsample_vec4_ = std::string(uv) != "0";
    fuse_upsample_ = probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    if (const char* fu = getenv("YOLO_VK_FUSE_UPSAMPLE")) fuse_upsample_ = std::string(fu) != "0";
    if (const char* dv = getenv("YOLO_VK_DW_VEC4")) dw_vec4_ = std::string(dv) != "0";
    if (const char* dk = getenv("YOLO_VK_DW_K3S1")) dw_k3s1_ = std::string(dk) != "0";
    if (const char* cp = getenv("YOLO_VK_CONV_PATCH")) conv_patch_ = std::string(cp) != "0";
    conv_patch_s2_ = probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    if (const char* cp2 = getenv("YOLO_VK_CONV_PATCH_S2")) conv_patch_s2_ = std::string(cp2) != "0";
    if (const char* cpb = getenv("YOLO_VK_CONV_PATCH_CHB")) {
        const int v = std::atoi(cpb);
        if (v == 4 || v == 16) conv_patch_chb_ = v;
    }
    // Packed conv stores benefit from the vec-store kernels on the 780M as well: measured
    // incremental -0.3..-1.0% on 8 of 10 fp16 models over the split 256/128 schedule, neutral
    // on yolo11x, +0.4% on yolov8x. Kept only for fp16 on the large AMD integrated target.
    if (const char* vs = getenv("YOLO_VK_CONV_VEC_STORE")) conv_vec_store_ = std::string(vs) != "0";
    else conv_vec_store_ = probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                           (large_amd_igpu && fp16_);
    if (const char* mv = getenv("YOLO_VK_MAXPOOL_VEC4")) maxpool_vec4_ = std::string(mv) != "0";
    maxpool_chain_threads_ = probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 128 : 256;
    if (const char* mt = getenv("YOLO_VK_MAXPOOL_CHAIN_THREADS")) {
        const int v = std::atoi(mt);
        if (v == 64 || v == 128 || v == 256) maxpool_chain_threads_ = v;
    }
    if (const char* ss = getenv("YOLO_VK_SOFTMAX_SUBGROUP"))
        softmax_subgroup_ = std::string(ss) != "0";
    if (const char* mh = getenv("YOLO_VK_MATMUL_HALF_SHARED"))
        matmul_half_shared_ = std::string(mh) != "0";
    if (const char* mt = getenv("YOLO_VK_MATMUL_TILE")) {
        const int v = std::atoi(mt);
        if (v == 16 || v == 32) matmul_tile_ = v;
    }
    if (const char* et = getenv("YOLO_VK_ELEM2_THREADS")) {
        const int v = std::atoi(et);
        if (v == 128 || v == 256 || v == 512) elem2_threads_ = v;
    }
    if (const char* max_oc = getenv("YOLO_VK_NARROW_MAX_OC")) narrow_max_oc_ = std::max(0, std::atoi(max_oc));
    // Small integrated GPUs (the 2-CU 610M class) run the narrow path with 64 lanes and the
    // other paths with 128 lanes. AMD integrated GPUs with at least 8 CUs have enough parallel
    // work for 256-lane generic blocks: on the 12-CU Radeon 780M forcing 256 lanes cut
    // yolo11n fp16 from 5.64 to 4.55 ms and improved stride-2 / 1x1 layers by 8-20%
    // (packed-fp16 kernels, Radeon driver 32.0.32029.2010). The halo-sharing 3x3s1 patch
    // kernel is different: 256 lanes regressed yolo11x fp16 by 6.7% and yolov8l/x by 7.6/8.6%
    // in that larger block, so that path keeps 128 lanes. The same generic-256 default regressed
    // the largest fp32 models (yolo11x/yolo26x about 1.6-1.7%), so fp32 keeps its old integrated
    // default and only fp16 opts into this schedule. Discrete GPUs retain 256 lanes on both paths.
    // YOLO_VK_CONV_THREADS=0|64|128 still overrides both.
    const bool old_igpu_default =
        probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
        (!large_amd_igpu || !fp16_);
    conv_threads_ = old_igpu_default ? -1 : 0;
    conv_patch_threads_ = large_amd_igpu ? 128 : (conv_threads_ == 0 ? 256 : 128);
    simt_node_tiles_.clear();
    if (const char* node_tiles = getenv("YOLO_VK_SIMT_NODE_TILES")) {
        std::string spec = node_tiles;
        size_t pos = 0;
        while (pos <= spec.size()) {
            const size_t end = spec.find_first_of(";,", pos);
            const std::string item = spec.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
            const size_t eq = item.find('=');
            if (eq != std::string::npos && eq > 0 && eq + 1 < item.size())
                simt_node_tiles_[item.substr(0, eq)] = item.substr(eq + 1);
            if (end == std::string::npos) break;
            pos = end + 1;
        }
    }    if (const char* ct = getenv("YOLO_VK_CONV_THREADS")) {
        const int v = std::atoi(ct);
        if (v == 0 || v == 64 || v == 128) {
            conv_threads_ = v;
            conv_patch_threads_ = v == 128 ? 128 : 256;  // keep the old override semantics
        }
    }
    // Default to a 16-deep K tile; YOLO_VK_CONV_BK=16|32 overrides it.
    conv_bk32_ = false;
    if (const char* d1 = getenv("YOLO_VK_CONV_DIRECT_1X1"))
        conv_direct_1x1_ = std::string(d1) != "0";
    if (const char* bk = getenv("YOLO_VK_CONV_BK")) {
        const int v = std::atoi(bk);
        if (v == 16 || v == 32) conv_bk32_ = v == 32;
    }
    scalar_elem_ = getenv("YOLO_VK_SCALAR_ELEM") != nullptr && std::string(getenv("YOLO_VK_SCALAR_ELEM")) != "0";
    if (m.meta.fp16 && !probe_.s16)
        fprintf(stderr, "note: %s lacks 16-bit storage; --fp16 ignored, running fp32\n", probe_.props.deviceName);
    create_cmd();
    create_layouts();
    // KHR cooperative-matrix remains an explicit opt-in: its win is highly shape and
    // driver dependent, and on the current RTX target it is slower than the tuned SIMT
    // convolution. gfx1036 (64-lane subgroup) always stays on SIMT.
    cm_conv_ = false;    // Per-hardware tile selection was measured and dropped: an interleaved A/B with cooldowns
    // showed the same 64x64 SIMT shape wins on both GPUs here - RTX 5070 8.28 vs 12.2..13.8 ms
    // for 64x128/128x64, and the 2-CU 610M iGPU 67.5 vs 79 ms (the earlier "wide wins on the
    // iGPU" was run-to-run noise on a part that shares DRAM with the desktop compositor).
    // The remaining knobs are the queried capabilities below; nothing is chosen by device name.
    if (getenv("YOLO_INFO"))
        fprintf(stderr, "vk: compute_units=%u shared=%uKiB subgroup=%u required_subgroup=%u f16=%d cm=%d\n",
                probe_.compute_units, probe_.props.limits.maxComputeSharedMemorySize / 1024, probe_.subgroup,
                required_subgroup_, (int)probe_.f16, (int)probe_.coopmat);
    const char* cm_env = getenv("YOLO_VK_COOPMAT");
    const bool want_cm = cm_env && *cm_env && std::string(cm_env) != "0";
    if (want_cm && fp16_ && probe_.coopmat) {
        if (probe_.cm_f16acc) {
            cm_conv_ = true;
        } else {
            fprintf(stderr, "note: %s has no 16x16x16 fp16-accumulator cooperative matrix; CM disabled\n",
                    probe_.props.deviceName);
        }
    }
    if (cm_conv_) {
        const auto& lim = probe_.props.limits;
        cm_auto_tile_ = getenv("YOLO_VK_CM_TILE") == nullptr;
        if (const char* tile = getenv("YOLO_VK_CM_TILE")) {
            const std::string t = tile;
            if (t == "32x256") { cm_sh_ = S_CONV_CM_32X256; cm_tile_oc_ = 32; cm_tile_pq_ = 256; }
            else if (t == "64x128") { cm_sh_ = S_CONV_CM; cm_tile_oc_ = 64; cm_tile_pq_ = 128; }
            else if (t == "128x128") { cm_sh_ = S_CONV_CM_128X128; cm_tile_oc_ = 128; cm_tile_pq_ = 128; }
            else if (t == "256x128") { cm_sh_ = S_CONV_CM_256X128; cm_tile_oc_ = 256; cm_tile_pq_ = 128; }
        }
        auto cm_shared_bytes = [](int oc, int pq) {
            return (uint32_t)(oc * 24 * 2 + 16 * (pq + 8) * 2 + oc * (pq + 8) * 2 + 2 * pq * sizeof(int));
        };
        if (probe_.subgroup != 32) {
            fprintf(stderr, "note: %s subgroup is %u; the KHR CM block requires a 32-lane subgroup\n",
                    probe_.props.deviceName, probe_.subgroup);
            cm_conv_ = false;
        } else if (256 > lim.maxComputeWorkGroupInvocations || 256 > lim.maxComputeWorkGroupSize[0]) {
            fprintf(stderr, "note: %s cannot run a 256-thread KHR CM block\n", probe_.props.deviceName);
            cm_conv_ = false;
        } else {
            uint32_t cm_bytes = cm_shared_bytes(cm_tile_oc_, cm_tile_pq_);
            if (cm_bytes > lim.maxComputeSharedMemorySize) {
                fprintf(stderr, "note: %s cannot fit KHR CM %dx%d (%u KiB shared), falling back to 64x128\n",
                        probe_.props.deviceName, cm_tile_oc_, cm_tile_pq_, cm_bytes / 1024);
                cm_sh_ = S_CONV_CM;
                cm_tile_oc_ = 64;
                cm_tile_pq_ = 128;
                cm_bytes = cm_shared_bytes(cm_tile_oc_, cm_tile_pq_);
            }
            if (cm_bytes > lim.maxComputeSharedMemorySize) {
                fprintf(stderr, "note: %s cannot fit the KHR CM fallback either\n", probe_.props.deviceName);
                cm_conv_ = false;
            }
        }
    }
    // ---- one VkBuffer per tensor, plus the transposed weights and offset tables
    const size_t nt = m.tensors.size();
    tensor_buf_.assign(nt, VK_NULL_HANDLE);
    tensor_off_.assign(nt, 0);
    dummy_ = make_buffer(16);
    VkDeviceSize max_single = 0, weight_bytes = 0;
    for (size_t i = 0; i < nt; i++) {
        const VkDeviceSize bytes = (VkDeviceSize)m.tensors[i].desc.elems() * esz();
        tensor_buf_[i] = make_buffer(bytes, &tensor_off_[i]);
        max_single = std::max(max_single, bytes);
        if (m.tensors[i].kind == TensorKind::Weight || m.tensors[i].kind == TensorKind::Bias)
            weight_bytes += align_up(bytes, 4);
    }

    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        const Node& nd = m.g.nodes[ni];
        if (nd.op != Op::Conv) continue;
        const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
        const ConvAttrs a = nd.conv;
        if (a.groups == in.c && a.groups == od.c) continue;  // depthwise keeps the raw layout
        const int icg = in.c / a.groups, ocg = od.c / a.groups;
        const int64_t K = (int64_t)icg * a.kh * a.kw;
        const int KpadW = ((K + 63) / 64) * 64 + 64;  // slack for the 16x16 k-tiles the CM path loads directly
        // The SIMT and patch kernels load weights as vec4, so the transposed [K][OC] rows must
        // start on a 4-element boundary. A detect head with nc not a multiple of 4 (e.g. 14
        // classes -> 4*16+14 = 78 output channels) would otherwise misalign every odd row.
        const int oc_pad = (ocg + 3) & ~3;
        const VkDeviceSize wbytes = (VkDeviceSize)KpadW * oc_pad * esz();
        const VkDeviceSize kbytes = (VkDeviceSize)K * 8;
        wt_[ni] = make_buffer(wbytes);
        kof_[ni] = make_buffer(kbytes);
        max_single = std::max(max_single, std::max(wbytes, kbytes));
        weight_bytes += wbytes + kbytes;
    }

    // ---- one device-local allocation for everything
    // On UMA/integrated devices, prefer a coherent device-local memory type that the CPU can
    // map directly. This removes the per-frame input and output staging copies; discrete GPUs
    // keep staging so shaders never read or write over PCIe.
    uint32_t mt = 0;
    const VkMemoryPropertyFlags uma_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const bool want_uma = !getenv("YOLO_VK_UMA") || std::string(getenv("YOLO_VK_UMA")) != "0";
    const VkMemoryPropertyFlags cached_flags = uma_flags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const bool cached_ok = find_memory(mem_size_, cached_flags, &mt);
    if (want_uma && probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
        (cached_ok || find_memory(mem_size_, uma_flags, &mt))) {
        uma_mem_ = true;
    } else if (!find_memory(mem_size_, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &mt)) {
        fail(strfmt("vulkan: no device-local heap large enough (%.1f MiB)", mem_size_ / 1048576.0));
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mem_size_;
    ai.memoryTypeIndex = mt;
    VkMemoryPriorityAllocateInfoEXT mpi{VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT};
    if (probe_.memprio) {
        mpi.priority = 1.0f;
        ai.pNext = &mpi;
    }
    VkResult ar = vkAllocateMemory(dev_, &ai, nullptr, &mem_);
    if (ar != VK_SUCCESS) fail(std::string("vulkan: vkAllocateMemory(device) -> ") + vk_str(ar));
    for (auto& b : binds_) VK_CHECK(vkBindBufferMemory(dev_, b.first, mem_, b.second));
    if (uma_mem_) VK_CHECK(vkMapMemory(dev_, mem_, 0, VK_WHOLE_SIZE, 0, (void**)&arena_map_));
    {
        // A second view of the same memory, spanning all of it: convolution reads go through
        // this one so that a channel can come from any tensor (concat without the copy).
        VkBufferCreateInfo abi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        abi.size = mem_size_;
        abi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        abi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(dev_, &abi, nullptr, &arena_));
        VK_CHECK(vkBindBufferMemory(dev_, arena_, mem_, 0));
        owned_.push_back(arena_);
    }

    {
        // Must hold every head at once: the readback is staged in one go (11.06 MB for the
        // three fp32 heads of yolov8n, which is why the earlier 8 MB buffer silently disabled
        // the batched path).
        const char* fuse_input_env = getenv("YOLO_VK_FUSE_INPUT");
        fuse_input_ = (!fuse_input_env || std::string(fuse_input_env) != "0") && m.g.inputs.size() == 1 && !uma_mem_;
        input_stage_tid_ = fuse_input_ ? m.g.inputs[0] : -1;
        input_stage_bytes_ = fuse_input_ ? (VkDeviceSize)m.D(input_stage_tid_).elems() * esz() : 0;
        output_stage_base_ = align_up(input_stage_bytes_, 4);
        VkDeviceSize out_bytes = 0;
        for (int t : m.g.outputs) out_bytes += (VkDeviceSize)m.D(t).elems() * esz();
        alloc_stage(std::max<VkDeviceSize>(std::max<VkDeviceSize>(max_single + 256, output_stage_base_ + out_bytes + 256), 8u << 20));
    }

    // ---- descriptor pool: one set per command, and Split/Concat lower into several commands
    // per node, so budget generously (a set is 6 storage-buffer descriptors)
    const uint32_t max_sets = (uint32_t)m.g.nodes.size() * 4 + 64;
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets * 6};
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.maxSets = max_sets;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = &ps;
    VK_CHECK(vkCreateDescriptorPool(dev_, &pci, nullptr, &dpool_));

    build_views();
    build_concat_alias();  // before upload_weights: the koff tables depend on it
    build_add_fusion();
    build_reshape_views();
    build_transpose_matmul_fusion();
    build_maxpool_chain_fusion();
    upload_weights();
    build_commands();
    (void)weight_bytes;
    if (want_time_ && probe_.timestamps) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        // one begin/end pair per lowered command, not per node: Concat/Split and grouped
        // convolution expand a single node into several dispatches
        qi.queryCount = (uint32_t)cmds_.size() * 2;
        VK_CHECK(vkCreateQueryPool(dev_, &qi, nullptr, &qpool_));
    }

    name_ = std::string("vulkan (") + probe_.props.deviceName + ", " + (fp16_ ? "fp16" : "fp32") + " storage, " +
            (cm_conv_ ? "cooperative_matrix 16x16x16 f16acc"
                      : (!fp16_ ? "simt gemm"
                                : (f16_acc_ ? "simt gemm packed fp16 acc"
                                           : (f32_shared_ ? "simt gemm fp32 shared" : "simt gemm fp16 shared")))) + ")";
    info_ = strfmt("%s | %s | subgroup=%u | coopmat=%s | f16=%s | 16bit_storage=%s | subgroup_rotate=%s | "
                   "memory_priority=%s | vram=%.1f GiB | storage=%s | conv=%s",
                   probe_.props.deviceName,
                   probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? "discrete" : "integrated",
                   probe_.subgroup, probe_.coopmat ? "yes" : "no", probe_.f16 ? "yes" : "no",
                   probe_.s16 ? "yes" : "no", probe_.rotate ? "yes" : "no", probe_.memprio ? "yes" : "no",
                   probe_.vram, fp16_ ? "fp16" : "fp32",
                   shader_name(cm_conv_ ? S_CONV_CM
                                      : (f16_acc_ ? S_CONV_SIMT_F16ACC
                                                 : (f32_shared_ ? S_CONV_SIMT_F32SHARED : S_CONV_SIMT))));
    if (getenv("YOLO_INFO")) fprintf(stderr, "vulkan: %s\n", info_.c_str());
}

// A Concat is only ever materialised so that its consumer can read one contiguous tensor.
// Every input of it already lives in the same device-local allocation, so if the only consumer
// is a convolution we can skip the copy and let the koff table point at the original planes.
// That removes ~42 commands and their dependency points per yolov8n frame; on this GPU each of
// those costs ~45 us of serialisation, i.e. ~1.9 ms of an 8.5 ms frame.
void VkBackend::build_concat_alias() {
    static const bool off = getenv("YOLO_VK_NO_CAT_ALIAS") != nullptr;
    if (off) return;
    Model& m = *model_;
    const int64_t esz_ = esz();

    // element offset of a tensor's plane 0, following split views through to the real buffer
    auto plane0 = [&](int tid, int& real_buf) {
        auto it = view_.find(tid);
        if (it != view_.end()) {
            real_buf = it->second.base;
            return (int64_t)tensor_off_[(size_t)it->second.base] / esz_ + it->second.off;
        }
        real_buf = tid;
        return (int64_t)tensor_off_[(size_t)tid] / esz_;
    };

    auto alias_eligible = [&](const Node& nd) {
        if (nd.op != Op::Concat || nd.out.empty()) return false;
        const int tid = nd.out[0];
        if (tid < 0 || tid >= (int)tensor_buf_.size()) return false;
        if (std::find(m.g.outputs.begin(), m.g.outputs.end(), tid) != m.g.outputs.end()) return false;
        int ncons = 0;
        for (const Node& c : m.g.nodes)
            for (int in : c.in) {
                if (in != tid) continue;
                ncons++;
                if (c.op != Op::Conv || c.conv.groups != 1 || c.in[0] != tid) return false;
            }
        return ncons != 0;
    };

    // A 2x nearest upsample whose only consumers are aliasable Concat nodes can be folded into
    // the consuming convolution's A gather. The upsample output is then never materialised.
    if (fuse_upsample_) {
        for (const Node& up : m.g.nodes) {
            if (up.op != Op::Upsample || up.out.empty() || std::abs(up.scale - 2.0f) > 1e-6f) continue;
            const int tid = up.out[0];
            if (std::find(m.g.outputs.begin(), m.g.outputs.end(), tid) != m.g.outputs.end()) continue;
            bool all_aliasable = true;
            int ncons = 0;
            for (const Node& c : m.g.nodes)
                for (int in : c.in) {
                    if (in != tid) continue;
                    ncons++;
                    if (c.op != Op::Concat || !alias_eligible(c)) all_aliasable = false;
                }
            if (ncons && all_aliasable) virtual_upsample_[tid] = up.in[0];
        }
    }

    for (const Node& nd : m.g.nodes) {
        if (!alias_eligible(nd)) continue;
        const int tid = nd.out[0];
        const TensorDesc od = m.D(tid);
        const int64_t cat_hw = (int64_t)od.h * od.w;
        const int64_t cat0 = (int64_t)tensor_off_[(size_t)tid] / esz_;
        std::vector<int32_t> base((size_t)od.c, 0);
        std::vector<uint8_t> up2((size_t)od.c, 0);
        std::vector<int> srcs;
        int64_t c0 = 0;
        for (int k = 0; k < (int)nd.in.size(); k++) {
            const int s = nd.in[(size_t)k];
            const TensorDesc sd = m.D(s);
            int real = s;
            if (has_index(nd.skip_in, k)) {
                // the producer was sunk into the concat buffer itself
                for (int c = 0; c < sd.c; c++) base[(size_t)(c0 + c)] = (int32_t)(cat0 + (c0 + c) * cat_hw);
                srcs.push_back(tid);
            } else {
                const auto up_it = virtual_upsample_.find(s);
                const int source = up_it == virtual_upsample_.end() ? s : up_it->second;
                const TensorDesc source_desc = m.D(source);
                const int64_t source_hw = (int64_t)source_desc.h * source_desc.w;
                const int64_t p0 = plane0(source, real);
                for (int c = 0; c < sd.c; c++) {
                    base[(size_t)(c0 + c)] = (int32_t)(p0 + (int64_t)c * source_hw);
                    up2[(size_t)(c0 + c)] = up_it == virtual_upsample_.end() ? 0 : 1;
                }
                srcs.push_back(real);
            }
            c0 += sd.c;
        }
        cat_base_[tid] = std::move(base);
        cat_src_[tid] = std::move(srcs);
        cat_up2_[tid] = std::move(up2);
    }
    if (!cat_base_.empty())
        fprintf(stderr, "vk: %zu concat tensors read in place (no copy, no barrier), %zu virtual upsamples\n",
                cat_base_.size(), virtual_upsample_.size());
}
void VkBackend::upload_weights() {
    Model& m = *model_;
    stage_begin();
    std::vector<uint16_t> h16;
    for (size_t i = 0; i < m.tensors.size(); i++) {
        const Tensor& t = m.tensors[i];
        if (t.kind != TensorKind::Weight && t.kind != TensorKind::Bias) continue;
        const size_t n = (size_t)t.desc.elems();
        if (fp16_) {
            h16.resize(n);
            floats_to_half(t.host.data(), h16.data(), n);
            stage_push(h16.data(), (VkDeviceSize)n * 2, tensor_buf_[i]);
        } else {
            stage_push(t.host.data(), (VkDeviceSize)n * 4, tensor_buf_[i]);
        }
    }

    // transposed convolution weights ([K][OC] per group) and the per-k offset tables
    std::vector<int32_t> ktab;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        const Node& nd = m.g.nodes[ni];
        if (nd.op != Op::Conv) continue;
        const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
        const ConvAttrs a = nd.conv;
        if (a.groups == in.c && a.groups == od.c) continue;
        const int icg = in.c / a.groups, ocg = od.c / a.groups;
        const int K = icg * a.kh * a.kw;
        const int oc_pad = (ocg + 3) & ~3;
        const int64_t ksize = (int64_t)icg * a.kh * a.kw;
        const std::vector<float>& w = m.tensors[(size_t)nd.in[1]].host;

        const size_t total = (size_t)a.groups * (size_t)K * (size_t)oc_pad;
        if (fp16_) {
            h16.assign(total, 0);
            for (int g = 0; g < a.groups; g++)
                for (int k = 0; k < K; k++)
                    for (int oc = 0; oc < ocg; oc++)
                        h16[((size_t)g * K + k) * oc_pad + oc] =
                            f2h(w[((size_t)g * ocg + oc) * ksize + k]);
            stage_push(h16.data(), (VkDeviceSize)total * 2, wt_[ni]);
        } else {
            std::vector<float> wf(total, 0.0f);
            for (int g = 0; g < a.groups; g++)
                for (int k = 0; k < K; k++)
                    for (int oc = 0; oc < ocg; oc++)
                        wf[((size_t)g * K + k) * oc_pad + oc] = w[((size_t)g * ocg + oc) * ksize + k];
            stage_push(wf.data(), (VkDeviceSize)total * 4, wt_[ni]);
        }

        // Pack each tap into (plane, ky | kx << 16) so A staging reads 8 bytes, not 16.
        ktab.resize((size_t)K * 2);
        // A Concat input is read in place: the per-k base becomes the absolute plane offset
        // the channel really lives at, so the copy that used to materialise the concat is gone.
        const auto cat_it = cat_base_.find(nd.in[0]);
        const auto up_it = cat_up2_.find(nd.in[0]);
        for (int k = 0; k < K; k++) {
            const int ci = k / (a.kh * a.kw);
            const int r = k % (a.kh * a.kw);
            const int plane = cat_it != cat_base_.end() ? cat_it->second[(size_t)ci]
                                                        : ci * in.h * in.w;
            uint32_t tap = (uint32_t)(r / a.kw) | ((uint32_t)(r % a.kw) << 16);
            if (up_it != cat_up2_.end() && up_it->second[(size_t)ci]) tap |= 0x80000000u;
            ktab[(size_t)k * 2 + 0] = plane;
            ktab[(size_t)k * 2 + 1] = (int32_t)tap;
        }
        stage_push(ktab.data(), (VkDeviceSize)K * 8, kof_[ni]);

    }
    stage_submit();
}

// ---------------------------------------------------------------- lowering
Cmd& VkBackend::new_cmd(ShId id, const std::string& label) {
    cmds_.emplace_back();
    Cmd& c = cmds_.back();
    c.sh = id;
    c.label = label;
    c.node = cur_node_;
    c.pipe = pipeline(id);
    c.ds = alloc_ds();
    cur_cmd_ = &c;
    return c;
}

void VkBackend::lower_conv(const Node& nd, int ni) {
    const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
    const ConvAttrs a = nd.conv;
    const int M = od.h * od.w;
    const int groups = a.groups;
    const int ocg = od.c / groups, icg = in.c / groups;
    const int oc_pad = (ocg + 3) & ~3;  // weight row stride, see prepare()
    const int K = icg * a.kh * a.kw;
    const auto add_it = fused_add_.find(ni);
    const bool fuse_add = add_it != fused_add_.end() && !cm_conv_;
    const WriteTarget wt = fuse_add ? WriteTarget{add_it->second.target, 0} : conv_write_target(*model_, nd);
    const int ybase = (int)wt.elem_off;
    VkBuffer ybuf = tensor_buf_[(size_t)wt.tid];
    VkBuffer rbuf = dummy_;
    int64_t rview = 0;
    if (fuse_add) {
        rbuf = tensor_buf_[(size_t)add_it->second.residual];
        resolve_view(add_it->second.residual, rbuf, rview);
    }

    if (groups == in.c && groups == od.c) {  // depthwise
        VkBuffer xbuf = tensor_buf_[(size_t)nd.in[0]];
        int64_t xoff = 0;
        resolve_view(nd.in[0], xbuf, xoff);
        const long long total = (long long)od.c * M;
        const bool vec4 = dw_vec4_ && (total % 4 == 0) && (od.w % 4 == 0);
        const bool k3s1 = vec4 && dw_k3s1_ && a.kh == 3 && a.kw == 3 && a.sh == 1 && a.sw == 1 &&
                          a.ph == 1 && a.pw == 1 && od.h == in.h && od.w == in.w;
        Cmd& c = new_cmd(k3s1 ? S_CONV_DW_K3S1 : (vec4 ? S_CONV_DW_VEC4 : S_CONV_DW), nd.name);
        c.gx = (uint32_t)std::min<long long>(((vec4 ? total / 4 : total) + 255) / 256, 65535);
        if (k3s1) {
            c.push[0] = in.h;
            c.push[1] = in.w;
            c.push[2] = od.h;
            c.push[3] = od.w;
            c.push[4] = od.c;
            c.push[5] = (int)xoff;
            c.push[6] = 0;
            c.push[7] = ybase;
            c.push[8] = 0;
            c.push[9] = a.act;
            c.push[10] = (int)std::min<long long>(total, INT32_MAX);
        } else {
            c.push[0] = in.h;
            c.push[1] = in.w;
            c.push[2] = od.h;
            c.push[3] = od.w;
            c.push[4] = od.c;
            c.push[5] = a.kh;
            c.push[6] = a.kw;
            c.push[7] = a.sh;
            c.push[8] = a.sw;
            c.push[9] = a.ph;
            c.push[10] = a.pw;
            c.push[11] = a.act;
            c.push[12] = (int)xoff;
            c.push[13] = 0;
            c.push[14] = ybase;
            c.push[15] = 0;
            c.push[16] = (int)std::min<long long>(total, INT32_MAX);
        }
        write_ds(c.ds, {xbuf, tensor_buf_[(size_t)nd.in[1]], tensor_buf_[(size_t)nd.in[2]], ybuf});
        return;
    }


    // KHR CM schedule table. Explicit YOLO_VK_CM_TILE overrides it for experiments.
    ShId node_cm_sh = cm_sh_;
    int node_cm_oc = cm_tile_oc_, node_cm_pq = cm_tile_pq_;
    if (cm_conv_ && cm_auto_tile_) {
        const uint32_t shared_limit = probe_.props.limits.maxComputeSharedMemorySize;
        auto cm_bytes = [](int oc, int pq) {
            return (uint32_t)(oc * 24 * 2 + 16 * (pq + 8) * 2 + oc * (pq + 8) * 2 + 2 * pq * sizeof(int));
        };
        auto fits = [&](int oc, int pq) { return cm_bytes(oc, pq) <= shared_limit; };
        auto tile_count = [&](int oc, int pq) {
            return (int64_t)((ocg + oc - 1) / oc) * ((M + pq - 1) / pq);
        };
        const uint32_t units = probe_.compute_units
                                   ? probe_.compute_units
                                   : (probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 16u : 2u);
        const bool tiny_spatial = M <= 512;
        if (ocg <= 32 && fits(32, 256)) {
            node_cm_sh = S_CONV_CM_32X256; node_cm_oc = 32; node_cm_pq = 256;
        } else if (ocg <= 64 && fits(64, 128)) {
            node_cm_sh = S_CONV_CM; node_cm_oc = 64; node_cm_pq = 128;
        } else if (ocg >= 128 && tiny_spatial && fits(256, 128)) {
            node_cm_sh = S_CONV_CM_256X128; node_cm_oc = 256; node_cm_pq = 128;
        } else if (ocg > 64 && tile_count(128, 128) >= units && fits(128, 128)) {
            node_cm_sh = S_CONV_CM_128X128; node_cm_oc = 128; node_cm_pq = 128;
        } else if (fits(64, 128)) {
            node_cm_sh = S_CONV_CM; node_cm_oc = 64; node_cm_pq = 128;
        }
    }
    VkBuffer xbuf = tensor_buf_[(size_t)nd.in[0]];
    int64_t xview = 0;
    const bool cat_in = cat_base_.count(nd.in[0]) != 0;
    if (cat_in) {
        xbuf = arena_;  // every input plane is somewhere in the arena, see build_concat_alias
    } else {
        resolve_view(nd.in[0], xbuf, xview);  // channel-slice view: read the source buffer at an offset
    }
    const bool is1x1 = !cat_in && a.kh == 1 && a.kw == 1 && a.sh == 1 && a.sw == 1 &&
                     a.ph == 0 && a.pw == 0 && (M % 4 == 0);

    // 3x3 FP16: reuse a shared input halo across all taps for stride1/stride2.
    const bool patch_s2 = a.sh == 2 && a.sw == 2;
    const bool patch_ok = conv_patch_ && !cm_conv_ && !cat_in && fp16_ && f16_acc_ && groups == 1 &&
                          !is1x1 && a.kh == 3 && a.kw == 3 && (patch_s2 || (a.sh == 1 && a.sw == 1)) &&
                          (!patch_s2 || conv_patch_s2_) &&
                          a.ph == 1 && a.pw == 1 && a.dh == 1 && a.dw == 1 &&
                          in.c >= 64 && ocg >= 64 && (od.w % 4 == 0);
    if (patch_ok) {
        const bool t128 = conv_patch_threads_ == 128;
        const bool vec_store = conv_vec_store_ && (ybase % 4 == 0);
        const int chb = conv_patch_chb_ ? conv_patch_chb_
                            : (probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 4 : 16);
        ShId ps;
        if (patch_s2) {
            ps = chb == 4
                     ? (t128 ? (vec_store ? S_CONV_PATCH_S2_C4_T128_VEC : S_CONV_PATCH_S2_C4_T128)
                             : (vec_store ? S_CONV_PATCH_S2_C4_T256_VEC : S_CONV_PATCH_S2_C4_T256))
                     : (t128 ? (vec_store ? S_CONV_PATCH_S2_C16_T128_VEC : S_CONV_PATCH_S2_C16_T128)
                             : (vec_store ? S_CONV_PATCH_S2_C16_T256_VEC : S_CONV_PATCH_S2_C16_T256));
        } else {
            ps = chb == 4
                     ? (t128 ? (vec_store ? S_CONV_PATCH_C4_T128_VEC : S_CONV_PATCH_C4_T128)
                             : (vec_store ? S_CONV_PATCH_C4_T256_VEC : S_CONV_PATCH_C4_T256))
                     : (t128 ? (vec_store ? S_CONV_PATCH_C16_T128_VEC : S_CONV_PATCH_C16_T128)
                             : (vec_store ? S_CONV_PATCH_C16_T256_VEC : S_CONV_PATCH_C16_T256));
        }
        const int patch_tx = (od.w + 7) / 8;
        const int patch_ty = (od.h + 7) / 8;
        const int patch_nt = (ocg + 63) / 64;
        const long long patch_tiles = (long long)patch_tx * patch_ty * patch_nt;
        Cmd& c = new_cmd(ps, nd.name);
        c.gx = (uint32_t)std::min<long long>(patch_tiles, 65535);
        c.push[0] = in.h;
        c.push[1] = in.w;
        c.push[2] = od.w;
        c.push[3] = ocg;
        c.push[4] = K;
        c.push[5] = patch_tx;
        c.push[6] = patch_ty;
        c.push[7] = M;
        c.push[8] = a.act;
        c.push[9] = (int)xview;
        c.push[10] = 0;
        c.push[11] = ybase;
        c.push[12] = 0;
        c.push[13] = patch_nt;
        c.push[14] = a.sh;
        c.push[15] = a.sw;
        c.push[16] = a.ph;
        c.push[17] = a.pw;
        c.push[18] = fuse_add ? (int)rview : -1;
        c.push[19] = oc_pad;
        write_ds(c.ds, {xbuf, wt_[(int)ni], kof_[(int)ni], tensor_buf_[(size_t)nd.in[2]], ybuf, rbuf}, 4);
        return;
    }

    // SIMT OC x NPQ schedule table. It currently targets 3x3 convolutions; 1x1 keeps
    // the dedicated direct-A path, which has a different staging optimum.
    int simt_tile_m = 64, simt_tile_n = 64;
    ShId node_sched_sh = S_COUNT;
    {
        const char* sched = getenv("YOLO_VK_SIMT_TILE");
        std::string v = sched ? sched : "auto";
        const auto node_tile = simt_node_tiles_.find(nd.name);
        if (node_tile != simt_node_tiles_.end()) v = node_tile->second;
        const bool eligible = !cm_conv_ && !is1x1 && a.kh == 3 && a.kw == 3 &&
                              (!fp16_ || f16_acc_);
        auto select_table = [&]() {
            const bool use_128 = ocg > 64 && (int64_t)((ocg + 127) / 128) * ((M + 127) / 128) >= 4;
            simt_tile_m = 128;
            if (fp16_ && ocg >= 128 && M <= 512) {
                simt_tile_n = 256;
                node_sched_sh = S_CONV_SIMT_256X128_F16ACC;
            } else if (ocg <= 32) {
                simt_tile_m = 256; simt_tile_n = 32;
                node_sched_sh = fp16_ ? S_CONV_SIMT_32X256_F16ACC : S_CONV_SIMT_32X256_F32;
            } else if (ocg <= 64 || !use_128) {
                simt_tile_n = 64;
                node_sched_sh = fp16_ ? S_CONV_SIMT_64X128_F16ACC : S_CONV_SIMT_64X128_F32;
            } else {
                simt_tile_n = 128;
                node_sched_sh = fp16_ ? S_CONV_SIMT_128X128_F16ACC : S_CONV_SIMT_128X128_F32;
            }
        };
        (void)select_table;  // auto keeps 64x64; see the measurement note below
        if (eligible && v == "auto") {
            // Measured shape rule: the YOLOv8 detection-head 80x80 3x3 conv is slower with
            // 64x64 on the 2-CU AMD integrated path, but faster with a 128x128 output tile.
            const bool amd_igpu_head = fp16_ && probe_.props.vendorID == 0x1002 &&
                                       probe_.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
                                       ocg == 80 && K == 720 && M == 6400;
            if (amd_igpu_head) {
                simt_tile_m = 128; simt_tile_n = 128;
                node_sched_sh = S_CONV_SIMT_128X128_F16ACC;
            }
            // Everything else keeps the plain 64x64 tile. The shape table above was tuned on
            // a discrete NVIDIA part, and on the hardware we can measure now it never wins:
            // RX 6800 XT fp16 auto vs 64x64 = yolo11n 3.16 -> 2.93, yolov8n 3.02 -> 2.90,
            // yolo26n 3.63 -> 3.01, yolo11s 4.94 -> 4.82, yolo11m 9.80 -> 9.79; Arc A380
            // 10.13 -> 9.82 / 19.72 -> 19.40 / 11.27 -> 10.33, with 128x128 at 22.2 ms.
            // YOLO_VK_SIMT_TILE still forces any table entry for experiments.
        } else if (eligible && v == "32x256") {
            simt_tile_m = 256; simt_tile_n = 32;
            node_sched_sh = fp16_ ? S_CONV_SIMT_32X256_F16ACC : S_CONV_SIMT_32X256_F32;
        } else if (eligible && v == "64x128") {
            simt_tile_m = 128; simt_tile_n = 64;
            node_sched_sh = fp16_ ? S_CONV_SIMT_64X128_F16ACC : S_CONV_SIMT_64X128_F32;
        } else if (eligible && v == "128x128") {
            simt_tile_m = 128; simt_tile_n = 128;
            node_sched_sh = fp16_ ? S_CONV_SIMT_128X128_F16ACC : S_CONV_SIMT_128X128_F32;
        } else if (eligible && v == "256x128" && fp16_) {
            simt_tile_m = 128; simt_tile_n = 256;
            node_sched_sh = S_CONV_SIMT_256X128_F16ACC;
        }
    }
    const bool use_sched = node_sched_sh != S_COUNT;
    const int tile = cm_conv_ ? node_cm_pq : simt_tile_m;
    const int tilesX = (M + tile - 1) / tile;
    const bool use_n32 = !cm_conv_ && !use_sched && narrow_conv_ && ocg <= narrow_max_oc_;
    if (!use_sched) simt_tile_n = use_n32 ? 32 : 64;
    const int tilesY = cm_conv_ ? (ocg + node_cm_oc - 1) / node_cm_oc
                                 : (ocg + simt_tile_n - 1) / simt_tile_n;
    const long long tiles = (long long)tilesX * tilesY;

    for (int g = 0; g < groups; g++) {
        // Attribution experiments (YOLO_VK_EXP=1: A staging, =2: B staging replaced by a
        // constant). Results are wrong by construction; only the timing matters.
        static const int exp = [] {
            const char* v = getenv("YOLO_VK_EXP");
            return (v && *v) ? std::atoi(v) : 0;
        }();
        const bool direct_a = conv_direct_1x1_ && is1x1 && (!fp16_ || f16_acc_);
        ShId simt;
        if (use_n32) {
            simt = (conv_threads_ == 64 || conv_threads_ == -1)
                       ? (direct_a ? (fp16_ ? S_CONV_SIMT_T64_1X1_F16ACC : S_CONV_SIMT_T64_1X1_F32)
                                   : (fp16_ ? (f16_acc_ ? S_CONV_SIMT_N32_T64_F16ACC : S_CONV_SIMT_N32_T64_F16)
                                            : S_CONV_SIMT_N32_T64_F32))
                       : (conv_bk32_
                              ? (fp16_ ? (f16_acc_ ? S_CONV_SIMT_N32_BK32_F16ACC : S_CONV_SIMT_N32_BK32_F16)
                                       : S_CONV_SIMT_N32_BK32_F32)
                              : (fp16_ ? (f16_acc_ ? S_CONV_SIMT_N32_F16ACC : S_CONV_SIMT_N32_F16)
                                       : S_CONV_SIMT_N32_F32));
        } else if (conv_threads_ == 128 || conv_threads_ == -1) {
            simt = direct_a ? (fp16_ ? S_CONV_SIMT_T128_1X1_F16ACC : S_CONV_SIMT_T128_1X1_F32)
                            : (fp16_ ? (f16_acc_ ? (conv_bk32_ ? S_CONV_SIMT_T128_BK32_F16ACC : S_CONV_SIMT_T128_F16ACC)
                                               : S_CONV_SIMT_T128_F16)
                                      : S_CONV_SIMT_T128_F32);
        } else {
            simt = direct_a ? (fp16_ ? S_CONV_SIMT_T256_1X1_F16ACC : S_CONV_SIMT_T256_1X1_F32)
                            : (conv_bk32_
                                  ? (fp16_ ? (f16_acc_ ? S_CONV_SIMT_BK32_F16ACC : S_CONV_SIMT_BK32_F16)
                                           : S_CONV_SIMT_BK32_F32)
                                  : (f16_acc_ ? S_CONV_SIMT_F16ACC
                                             : (f32_shared_ ? S_CONV_SIMT_F32SHARED : S_CONV_SIMT)));
        }
        if (conv_vec_store_ && !use_sched && (M % 4 == 0) && (ybase % 4 == 0) &&
            (!fp16_ || f16_acc_)) {
            if (direct_a) {
                if (use_n32 || conv_threads_ == 64)
                    simt = fp16_ ? S_CONV_SIMT_VEC_T64_1X1_F16ACC : S_CONV_SIMT_VEC_T64_1X1_F32;
                else if (conv_threads_ == 128 || conv_threads_ == -1)
                    simt = fp16_ ? S_CONV_SIMT_VEC_T128_1X1_F16ACC : S_CONV_SIMT_VEC_T128_1X1_F32;
                else
                    simt = fp16_ ? S_CONV_SIMT_VEC_T256_1X1_F16ACC : S_CONV_SIMT_VEC_T256_1X1_F32;
            } else if (!use_n32) {
                if (conv_threads_ == 128 || conv_threads_ == -1)
                    simt = fp16_ ? S_CONV_SIMT_VEC_T128_F16ACC : S_CONV_SIMT_VEC_T128_F32;
                else
                    simt = fp16_ ? S_CONV_SIMT_VEC_T256_F16ACC : S_CONV_SIMT_VEC_T256_F32;
            }
        }
        if (!fp16_ && exp == 1) simt = S_CONV_SIMT_NOGATHER;
        if (!fp16_ && exp == 2) simt = S_CONV_SIMT_NOBSTAGE;
        Cmd& c = new_cmd(cm_conv_ ? node_cm_sh : (use_sched ? node_sched_sh : simt), nd.name);
        if (cm_conv_) {
            c.gx = (uint32_t)std::min<long long>((long long)tilesX, 65535);
            c.gy = (uint32_t)std::min<long long>((long long)tilesY, 65535);
            c.push[0] = in.h;
            c.push[1] = in.w;
            c.push[2] = od.w;
            c.push[3] = ocg;
            c.push[4] = K;
            c.push[5] = M;
            c.push[6] = a.act;
            c.push[7] = (int)(xview + g * icg * in.h * in.w);
            c.push[8] = g * K * oc_pad;
            c.push[9] = ybase + g * ocg * M;
            c.push[10] = g * ocg;
            c.push[11] = a.sh;
            c.push[12] = a.sw;
            c.push[13] = a.ph;
            c.push[14] = a.pw;
        } else {
            c.gx = (uint32_t)std::min<long long>(tiles, 65535);
            c.push[0] = in.h;
            c.push[1] = in.w;
            c.push[2] = od.w;
            c.push[3] = ocg;
            c.push[4] = K;
            c.push[5] = tilesX;
            c.push[6] = tilesY;
            c.push[7] = M;
            c.push[8] = a.act;
            c.push[9] = (int)(xview + g * icg * in.h * in.w);
            c.push[10] = g * K * oc_pad;
            c.push[11] = ybase + g * ocg * M;
            c.push[12] = g * ocg;
            c.push[13] = (int)nsub_;
            c.push[14] = a.sh;
            c.push[15] = a.sw;
            c.push[16] = a.ph;
            c.push[17] = a.pw;
        }
        c.push[18] = fuse_add ? (int)rview : -1;
        c.push[19] = oc_pad;
        write_ds(c.ds, {xbuf, wt_[(int)ni], kof_[(int)ni], tensor_buf_[(size_t)nd.in[2]], ybuf, rbuf}, 4);
        if (cat_in) {
            // the descriptor binds the arena, but the frame's dependency tracking has to know
            // which tensors are really read - otherwise the barrier before this dispatch is lost
            c.reads.clear();
            for (int t : cat_src_[nd.in[0]]) c.reads.push_back(tensor_buf_[(size_t)t]);
            c.reads.push_back(wt_[(int)ni]);
            c.reads.push_back(kof_[(int)ni]);
            c.reads.push_back(tensor_buf_[(size_t)nd.in[2]]);
            if (fuse_add) c.reads.push_back(rbuf);
            c.writes = {ybuf};
        }
    }

}

void VkBackend::lower_matmul(const Node& nd, int ni) {
    const TensorDesc da = D(nd.in[0]), db = D(nd.in[1]), dc = D(nd.out[0]);
    const int batch = da.n * da.c, M = da.h, K = da.w, N = db.w;
    const auto tb = transpose_matmul_b_.find(ni);
    const bool transposed_b = tb != transpose_matmul_b_.end();
    const int tile = transposed_b ? 32 : matmul_tile_;
    const ShId mm = transposed_b ? S_MATMUL32_TB
                                : (tile == 32 ? (fp16_ && matmul_half_shared_ ? S_MATMUL32_HS : S_MATMUL32) : S_MATMUL);
    Cmd& c = new_cmd(mm, nd.name);
    c.gx = (uint32_t)((N + tile - 1) / tile);
    c.gy = (uint32_t)((M + tile - 1) / tile);
    c.gz = (uint32_t)batch;
    c.push[0] = M;
    c.push[1] = N;
    c.push[2] = K;
    VkBuffer ab, bb, cb; int64_t ao = 0, bo = 0, co = 0;
    const int btid = transposed_b ? tb->second : nd.in[1];
    ab = tensor_buf_[(size_t)nd.in[0]];
    bb = tensor_buf_[(size_t)btid];
    cb = tensor_buf_[(size_t)nd.out[0]];
    resolve_view(nd.in[0], ab, ao);
    resolve_view(btid, bb, bo);
    resolve_view(nd.out[0], cb, co);
    c.push[3] = (int)ao;
    c.push[4] = (int)bo;
    c.push[5] = (int)co;
    if (transposed_b) write_ds(c.ds, {ab, bb, bb, cb}, 3);
    else write_ds(c.ds, {ab, bb, cb});
    (void)dc;
}

void VkBackend::lower(const Node& nd, int ni) {
    const ShId elem2_sh = elem2_threads_ == 128 ? S_ELEM2_128
                            : (elem2_threads_ == 512 ? S_ELEM2_512 : S_ELEM2);
    const long long elem2_per_wg = (long long)elem2_threads_ * 4;
    auto bind = [&](int tid, VkBuffer& buf, int64_t& off) {
        buf = tensor_buf_[(size_t)tid];
        off = 0;
        resolve_view(tid, buf, off);
    };
    switch (nd.op) {
        case Op::Conv: lower_conv(nd, ni); break;
        case Op::Silu: {
            const long long n = D(nd.out[0]).elems();
            Cmd& c = new_cmd(S_ELEM1, nd.name);
            c.gx = (uint32_t)std::min<long long>((n + 255) / 256, 65535);
            c.push[0] = (int)n;
            c.push[1] = 0;
            c.push[2] = 0;
            c.push[3] = 0;
            c.push[5] = scalar_elem_ ? 1 : 0;
            write_ds(c.ds, {tensor_buf_[(size_t)nd.in[0]], tensor_buf_[(size_t)nd.out[0]]});
            break;
        }
        case Op::Sigmoid: {
            const long long n = D(nd.out[0]).elems();
            Cmd& c = new_cmd(S_ELEM1, nd.name);
            c.gx = (uint32_t)std::min<long long>((n + 255) / 256, 65535);
            c.push[0] = (int)n;
            c.push[1] = 1;
            c.push[5] = scalar_elem_ ? 1 : 0;
            write_ds(c.ds, {tensor_buf_[(size_t)nd.in[0]], tensor_buf_[(size_t)nd.out[0]]});
            break;
        }
        case Op::Mul: {
            const long long n = D(nd.out[0]).elems();
            if (nd.in.size() == 2) {
                VkBuffer ab, bb, yb; int64_t ao, bo, yo;
                bind(nd.in[0], ab, ao);
                bind(nd.in[1], bb, bo);
                bind(nd.out[0], yb, yo);
                Cmd& c = new_cmd(elem2_sh, nd.name);
                c.gx = (uint32_t)std::min<long long>((n + elem2_per_wg - 1) / elem2_per_wg, 65535);
                c.push[0] = (int)n;
                c.push[1] = 2;
                c.push[2] = (int)ao;
                c.push[3] = (int)yo;
                c.push[4] = (int)bo;
                c.push[5] = scalar_elem_ ? 1 : 0;
                write_ds(c.ds, {ab, bb, yb});
            } else {
                Cmd& c = new_cmd(S_ELEM1, nd.name);
                c.gx = (uint32_t)std::min<long long>((n + 255) / 256, 65535);
                c.push[0] = (int)n;
                c.push[1] = 2;
                c.push[5] = scalar_elem_ ? 1 : 0;
                int bits;
                const float s = nd.scale;
                std::memcpy(&bits, &s, 4);
                c.push[4] = bits;
                write_ds(c.ds, {tensor_buf_[(size_t)nd.in[0]], tensor_buf_[(size_t)nd.out[0]]});
            }
            break;
        }
        case Op::Add:
        case Op::Sub:
        case Op::Div: {
            VkBuffer ab, bb, yb; int64_t ao, bo, yo;
            bind(nd.in[0], ab, ao);
            bind(nd.in[1], bb, bo);
            bind(nd.out[0], yb, yo);
            const long long n = D(nd.out[0]).elems();
            Cmd& c = new_cmd(elem2_sh, nd.name);
            c.gx = (uint32_t)std::min<long long>((n + elem2_per_wg - 1) / elem2_per_wg, 65535);
            c.push[0] = (int)n;
            c.push[1] = nd.op == Op::Add ? 0 : (nd.op == Op::Sub ? 1 : 3);
            c.push[2] = (int)ao;
            c.push[3] = (int)yo;
            c.push[4] = (int)bo;
            c.push[5] = scalar_elem_ ? 1 : 0;
            write_ds(c.ds, {ab, bb, yb});
            break;
        }
        case Op::MaxPool: {
            const auto chain = fused_maxpool_chain_.find(ni);
            if (chain != fused_maxpool_chain_.end()) {
                lower_maxpool_chain(nd, chain->second);
                break;
            }
            const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
            const long long total = (long long)od.c * od.h * od.w;
            const bool vec4 = maxpool_vec4_ && (total % 4 == 0) && (od.w % 4 == 0);
            Cmd& c = new_cmd(vec4 ? S_MAXPOOL_VEC4 : S_MAXPOOL, nd.name);
            c.gx = (uint32_t)std::min<long long>(((vec4 ? total / 4 : total) + 255) / 256, 65535);
            c.push[0] = in.h;
            c.push[1] = in.w;
            c.push[2] = od.h;
            c.push[3] = od.w;
            c.push[4] = od.c;
            c.push[5] = nd.k;
            c.push[6] = nd.s;
            c.push[7] = nd.p;
            c.push[10] = (int)total;
            write_ds(c.ds, {tensor_buf_[(size_t)nd.in[0]], tensor_buf_[(size_t)nd.out[0]]});
            break;
        }
        case Op::Upsample: {
            if (virtual_upsample_.count(nd.out[0])) break;
            const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
            const long long total = (long long)od.c * od.h * od.w;
            const bool vec4 = upsample_vec4_ && (total % 4 == 0) && (od.w % 4 == 0);
            Cmd& c = new_cmd(vec4 ? S_UPSAMPLE_VEC4 : S_UPSAMPLE, nd.name);
            c.gx = (uint32_t)std::min<long long>(((vec4 ? total / 4 : total) + 255) / 256, 65535);
            c.push[0] = in.h;
            c.push[1] = in.w;
            c.push[2] = od.h;
            c.push[3] = od.w;
            c.push[4] = od.c;
            c.push[7] = (int)total;
            write_ds(c.ds, {tensor_buf_[(size_t)nd.in[0]], tensor_buf_[(size_t)nd.out[0]]});
            break;
        }
        case Op::Concat: {
            // aliased concats are read straight out of their inputs by the consumer conv
            if (!cat_base_.count(nd.out[0]))
                for (const CopyRun& r : concat_runs(*model_, nd)) emit_copy(nd, r);
            break;
        }
        case Op::Split: {
            for (const CopyRun& r : split_runs(*model_, nd))
                if (!view_.count(r.dst)) emit_copy(nd, r);  // aliased outputs need no copy
            break;
        }
        case Op::Reshape: {
            const long long n = D(nd.out[0]).elems();
            Cmd& c = new_cmd(S_ELEM1, nd.name);
            c.gx = 0;
            c.csrc = tensor_buf_[(size_t)nd.in[0]];
            c.cdst = tensor_buf_[(size_t)nd.out[0]];
            int64_t soff = 0, doff = 0;
            resolve_view(nd.in[0], c.csrc, soff);
            resolve_view(nd.out[0], c.cdst, doff);
            c.csrc_off = (VkDeviceSize)soff * esz();
            c.cdst_off = (VkDeviceSize)doff * esz();
            c.cbytes = (VkDeviceSize)n * esz();
            c.reads = {c.csrc};
            c.writes = {c.cdst};
            break;
        }
        case Op::Transpose: {
            const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
            const int dims[4] = {in.n, in.c, in.h, in.w};
            long long istride[4] = {1, 1, 1, 1};
            for (int i = 2; i >= 0; i--) istride[i] = istride[i + 1] * dims[i + 1];
            const int perm[4] = {nd.sizes[0], nd.sizes[1], nd.sizes[2], nd.sizes[3]};
            const long long total = od.elems();
            VkBuffer xb, yb; int64_t xo, yo;
            bind(nd.in[0], xb, xo);
            bind(nd.out[0], yb, yo);
            Cmd& c = new_cmd(S_TRANSPOSE, nd.name);
            c.gx = (uint32_t)std::min<long long>((total + 255) / 256, 65535);
            c.push[0] = od.n;
            c.push[1] = od.c;
            c.push[2] = od.h;
            c.push[3] = od.w;
            c.push[4] = od.c * od.h * od.w;
            c.push[5] = od.h * od.w;
            c.push[6] = od.w;
            c.push[7] = 1;
            c.push[8] = (int)istride[perm[0]];
            c.push[9] = (int)istride[perm[1]];
            c.push[10] = (int)istride[perm[2]];
            c.push[11] = (int)istride[perm[3]];
            c.push[12] = (int)xo;
            c.push[13] = (int)yo;
            c.push[14] = (int)total;
            write_ds(c.ds, {xb, yb});
            break;
        }
        case Op::Softmax: {
            const TensorDesc od = D(nd.out[0]);
            const int W = od.w;
            const long long rows = od.elems() / std::max(1, W);
            Cmd& c = new_cmd(softmax_subgroup_ && probe_.subgroup_arithmetic ? S_SOFTMAX_SG : S_SOFTMAX, nd.name);
            c.gx = (uint32_t)std::min<long long>(rows, 65535);
            c.push[0] = W;
            c.push[1] = (int)rows;
            write_ds(c.ds, {tensor_buf_[(size_t)nd.in[0]], tensor_buf_[(size_t)nd.out[0]]});
            break;
        }
        case Op::MatMul: lower_matmul(nd, ni); break;
        case Op::Identity: break;
    }
}

void VkBackend::emit_copy(const Node& nd, const CopyRun& r) {
    const long long total = r.outer * r.count;
    if (total <= 0) return;
    const VkDeviceSize es = esz();
    // a channel-slice Split has no buffer of its own, so a Concat reading it reads the source
    VkBuffer sbuf = tensor_buf_[(size_t)r.src], dbuf = tensor_buf_[(size_t)r.dst];
    int64_t sbase = r.src_base, dbase = r.dst_base;
    int64_t sview = 0, dview = 0;
    if (resolve_view(r.src, sbuf, sview)) sbase += sview;
    if (resolve_view(r.dst, dbuf, dview)) dbase += dview;
    // Every run is one contiguous block per outer item, so a buffer-to-buffer copy is a
    // candidate; whether the transfer engine or the gather shader wins is shape dependent
    // (many small channel copies favour neither universally), so keep a force switch.
    static const bool buffer_copy = [] {
        const char* v = getenv("YOLO_VK_COPY");
        return !(v && std::string(v) == "shader");
    }();
    const bool direct = buffer_copy && (sbase * es) % 4 == 0 && (dbase * es) % 4 == 0 &&
                        (r.src_stride * es) % 4 == 0 && (r.dst_stride * es) % 4 == 0 && (r.count * es) % 4 == 0;
    if (direct) {
        // One transfer command carries every sample's range. Emitting a command per channel made
        // Concat/Split cost more than the convolutions on a fast GPU.
        const int64_t per_cmd = 4096;
        for (int64_t q0 = 0; q0 < r.outer; q0 += per_cmd) {
            const int64_t q1 = std::min<int64_t>(r.outer, q0 + per_cmd);
            Cmd& c = new_cmd(S_COPY, nd.name);
            c.gx = 0;  // transfer, not a dispatch
            c.csrc = sbuf;
            c.cdst = dbuf;
            c.regions.reserve((size_t)(q1 - q0));
            for (int64_t q = q0; q < q1; q++) {
                VkBufferCopy bc{};
                bc.srcOffset = (VkDeviceSize)(sbase + q * r.src_stride) * es;
                bc.dstOffset = (VkDeviceSize)(dbase + q * r.dst_stride) * es;
                bc.size = (VkDeviceSize)r.count * es;
                c.regions.push_back(bc);
            }
            c.reads = {c.csrc};
            c.writes = {c.cdst};
        }
        return;
    }
    Cmd& c = new_cmd(S_COPY, nd.name);
    c.gx = (uint32_t)std::min<long long>((total + 255) / 256, 65535);
    // copy_blk.comp walks outer x axis x inner, with the same stride on both sides of a
    // contiguous block; CopyRun already did the axis/offset bookkeeping for us.
    c.push[0] = (int)r.outer;
    c.push[1] = (int)r.axis;
    c.push[2] = (int)r.inner;
    c.push[3] = (int)sbase;
    c.push[4] = (int)dbase;
    c.push[5] = (int)r.inner;
    c.push[6] = (int)r.inner;
    c.push[7] = (int)r.src_stride;
    c.push[8] = (int)r.dst_stride;
    c.push[9] = (int)total;
    write_ds(c.ds, {sbuf, dbuf});
}

// A Split on the channel axis only reinterprets the buffer: output o starts at channel_offset*H*W.
// Turn every output into a view of the source tensor when nothing downstream needs it materialised
// (consumers must be view-aware Convs, Concats, MatMul/Transpose, Reshape, or elementwise ops).
void VkBackend::build_views() {
    view_.clear();
    Model& m = *model_;

    std::map<int, std::vector<const Node*>> consumers;
    for (const Node& nd : m.g.nodes)
        for (int t : nd.in) consumers[(size_t)t].push_back(&nd);
    const auto is_output = [&](int t) {
        return std::find(m.g.outputs.begin(), m.g.outputs.end(), t) != m.g.outputs.end();
    };

    for (const Node& nd : m.g.nodes) {
        if (getenv("YOLO_VK_DEBUG_VIEWS") && nd.op == Op::Split)
            fprintf(stderr, "split-node %s axis=%d in=%s\n", nd.name.c_str(), nd.axis, m.D(nd.in[0]).str().c_str());
        if (nd.op != Op::Split || nd.axis != 1) continue;
        const TensorDesc in = m.D(nd.in[0]);
        if (in.n != 1) {
            if (getenv("YOLO_VK_DEBUG_VIEWS")) fprintf(stderr, "split %s skipped n=%d %s\n", nd.name.c_str(), in.n, in.str().c_str());
            continue;  // only a single contiguous channel block per output
        }

        bool ok = true;
        for (int o : nd.out) {
            if (is_output(o)) {
                ok = false;
                break;
            }
            if (getenv("YOLO_VK_DEBUG_VIEWS")) {
                fprintf(stderr, "split %s out=%d consumers:", nd.name.c_str(), o);
                for (const Node* c : consumers[(size_t)o]) fprintf(stderr, " %s(%s)", op_name(c->op), c->name.c_str());
                fprintf(stderr, "\n");
            }
            for (const Node* c : consumers[(size_t)o]) {
                if (c->op == Op::Concat) continue;  // handled through the copy-run offsets
                if (c->op == Op::Add || c->op == Op::Sub || c->op == Op::Div || c->op == Op::Transpose ||
                    c->op == Op::MatMul || c->op == Op::Reshape)
                    continue;
                if (c->op != Op::Conv || c->in[0] != o) {
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
        }
        // Split aliases keep a raw element offset into the source tensor. The vectorised
        // elementwise and 1x1 direct-A kernels load four elements at a time, so only alias
        // offsets that are 4-element aligned; anything else stays a materialised copy.
        for (const CopyRun& r : split_runs(m, nd))
            if (r.src_base % 4 != 0) { ok = false; break; }
        if (!ok) continue;

        for (const CopyRun& r : split_runs(m, nd)) {
            View v;
            v.base = nd.in[0];
            v.off = r.src_base;
            auto parent = view_.find(nd.in[0]);
            if (parent != view_.end()) {  // chained split: fold into the root buffer
                v.base = parent->second.base;
                v.off += parent->second.off;
            }
            view_[(size_t)r.dst] = v;
        }
    }
    if (!view_.empty()) fprintf(stderr, "vk: %zu split tensors aliased instead of copied\n", view_.size());
}

// Residual Add fusion is Vulkan-local: replace Conv -> Add with a Conv epilogue that reads
// the shortcut directly. The graph itself stays unchanged, so the CPU/HIP backends retain
// their normal two-node lowering.
void VkBackend::build_add_fusion() {
    Model& m = *model_;
    fused_add_.clear();
    skip_node_.assign(m.g.nodes.size(), 0);
    const char* env = getenv("YOLO_VK_FUSE_ADD");
    if ((env && std::string(env) == "0") || cm_conv_) return;
    // Keep the residual read in the conv epilogue on integrated GPUs too: it removes the Add
    // dispatch plus one full activation write/read, which matters more while the iGPU is also
    // driving the display. The longer A/B is within measurement noise in wall time.

    std::vector<int> uses(m.g.descs.size(), 0), producer(m.g.descs.size(), -1);
    for (size_t i = 0; i < m.g.nodes.size(); i++) {
        for (int t : m.g.nodes[i].in) uses[(size_t)t]++;
        for (int t : m.g.nodes[i].out) producer[(size_t)t] = (int)i;
    }
    for (int t : m.g.outputs) uses[(size_t)t]++;
    std::vector<char> keep(m.g.descs.size(), 0);
    for (int t : m.layer_out)
        if (t >= 0) keep[(size_t)t] = 1;

    int fused = 0;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        const Node& add = m.g.nodes[ni];
        if (add.op != Op::Add || add.in.size() != 2 || add.out.size() != 1) continue;
        const TensorDesc od = m.D(add.out[0]);
        for (int side = 0; side < 2; side++) {
            const int ct = add.in[(size_t)side];
            const int residual = add.in[(size_t)(1 - side)];
            const int pn = producer[(size_t)ct];
            if (pn < 0 || fused_add_.count(pn) || uses[(size_t)ct] != 1 || keep[(size_t)ct]) continue;
            const Node& conv = m.g.nodes[(size_t)pn];
            if (conv.op != Op::Conv || conv.out.size() != 1 || conv.out[0] != ct || conv.sink_tid >= 0) continue;
            const TensorDesc cd = m.D(ct), rd = m.D(residual);
            if (cd.n != od.n || cd.c != od.c || cd.h != od.h || cd.w != od.w ||
                rd.n != od.n || rd.c != od.c || rd.h != od.h || rd.w != od.w)
                continue;
            // The residual shader reads a linear NCHW view; Concat aliases are not contiguous.
            if (cat_base_.count(residual)) continue;
            const TensorDesc pin = m.D(conv.in[0]), pout = m.D(conv.out[0]);
            if (conv.conv.groups == pin.c && conv.conv.groups == pout.c) continue;  // depthwise path
            fused_add_[pn] = {add.out[0], residual};
            skip_node_[ni] = 1;
            fused++;
            break;
        }
    }
    if (!fused_add_.empty())
        fprintf(stderr, "vk: %d residual Add nodes fused into Conv epilogues\n", fused);
}
// Reshape is a pure reinterpretation when the element count is unchanged. Attention reshapes
// q/k/v into MatMul, Split, Add and depthwise-Conv inputs; those consumers are view-aware, so a
// materialised copy would only add a dispatch, a barrier and a full buffer round trip.
void VkBackend::build_reshape_views() {
    const char* env = getenv("YOLO_VK_RESHAPE_ALIAS");
    if (env && std::string(env) == "0") return;
    Model& m = *model_;
    if (skip_node_.size() != m.g.nodes.size()) skip_node_.assign(m.g.nodes.size(), 0);
    std::map<int, std::vector<const Node*>> consumers;
    for (const Node& nd : m.g.nodes)
        for (int t : nd.in) consumers[(size_t)t].push_back(&nd);
    const auto is_sink = [&](int t) {
        if (std::find(m.g.outputs.begin(), m.g.outputs.end(), t) != m.g.outputs.end()) return true;
        return std::find(m.layer_out.begin(), m.layer_out.end(), t) != m.layer_out.end();
    };

    int aliased = 0;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        const Node& nd = m.g.nodes[ni];
        if (nd.op != Op::Reshape || nd.in.size() != 1 || nd.out.size() != 1 || skip_node_[ni]) continue;
        const int out = nd.out[0];
        if (is_sink(out) || m.D(nd.in[0]).elems() != m.D(out).elems()) continue;
        if (cat_base_.count(nd.in[0]) || virtual_upsample_.count(nd.in[0])) continue;
        bool safe = true;
        if (getenv("YOLO_VK_DEBUG_VIEWS")) {
            fprintf(stderr, "reshape %s out=%d consumers:", nd.name.c_str(), out);
            for (const Node* c : consumers[(size_t)out]) fprintf(stderr, " %s(%s)", op_name(c->op), c->name.c_str());
            fprintf(stderr, "\n");
        }
        for (const Node* c : consumers[(size_t)out]) {
            if (c->op == Op::Conv && c->in[0] != out) {
                safe = false;
                break;
            }
            if (c->op != Op::MatMul && c->op != Op::Transpose && c->op != Op::Conv &&
                c->op != Op::Add && c->op != Op::Split) {
                safe = false;
                break;
            }
        }
        if (!safe) continue;
        View v;
        v.base = nd.in[0];
        v.off = 0;
        auto parent = view_.find(nd.in[0]);
        if (parent != view_.end()) {
            v.base = parent->second.base;
            v.off = parent->second.off;
        }
        view_[out] = v;
        skip_node_[ni] = 1;
        aliased++;
    }
    if (aliased) fprintf(stderr, "vk: %d Reshape tensors aliased instead of copied\n", aliased);
}

// Attention uses Transpose(last two dims) purely as the right operand of MatMul. Fold that
// transpose into the MatMul B staging so the N*N temporary is never written or re-read.
void VkBackend::build_transpose_matmul_fusion() {
    transpose_matmul_b_.clear();
    const char* env = getenv("YOLO_VK_FUSE_MM_TRANSPOSE");
    if (!fp16_ || (env && std::string(env) == "0")) return;
    Model& m = *model_;
    if (skip_node_.size() != m.g.nodes.size()) skip_node_.assign(m.g.nodes.size(), 0);
    std::vector<int> uses(m.g.descs.size(), 0), producer(m.g.descs.size(), -1);
    for (size_t i = 0; i < m.g.nodes.size(); i++) {
        for (int t : m.g.nodes[i].in) uses[(size_t)t]++;
        for (int t : m.g.nodes[i].out) producer[(size_t)t] = (int)i;
    }
    for (int t : m.g.outputs) uses[(size_t)t]++;
    int fused = 0;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        const Node& mm = m.g.nodes[ni];
        if (mm.op != Op::MatMul || mm.in.size() != 2) continue;
        const int pn = producer[(size_t)mm.in[1]];
        if (pn < 0) continue;
        const Node& tr = m.g.nodes[(size_t)pn];
        if (tr.op != Op::Transpose || tr.in.size() != 1 || tr.out.size() != 1) continue;
        if (uses[(size_t)tr.out[0]] != 1) continue;
        if (std::find(m.g.outputs.begin(), m.g.outputs.end(), tr.out[0]) != m.g.outputs.end()) continue;
        if (tr.sizes != std::vector<int>{0, 1, 3, 2}) continue;
        const TensorDesc src = m.D(tr.in[0]), dst = m.D(tr.out[0]);
        if (dst.n != src.n || dst.c != src.c || dst.h != src.w || dst.w != src.h) continue;
        if (m.D(mm.in[0]).w != src.h) continue;
        if (view_.count(tr.in[0])) continue;
        transpose_matmul_b_[(int)ni] = tr.in[0];
        skip_node_[(size_t)pn] = 1;
        fused++;
    }
    if (fused) fprintf(stderr, "vk: %d Transpose nodes folded into MatMul B staging\n", fused);
}

// Consecutive same-shape stride-1 max-pools have an associative receptive field. SPPF uses
// three 5x5 pools (pad=2), so one workgroup can read the source plane once and emit all three
// results. This removes two global-memory round trips and two dependency points per SPPF.
void VkBackend::build_maxpool_chain_fusion() {
    Model& m = *model_;
    fused_maxpool_chain_.clear();
    const char* env = getenv("YOLO_VK_FUSE_MAXPOOL");
    if (env && std::string(env) == "0") return;
    if (skip_node_.size() != m.g.nodes.size()) skip_node_.assign(m.g.nodes.size(), 0);

    std::vector<std::vector<int>> mp_consumers(m.g.descs.size());
    for (size_t i = 0; i < m.g.nodes.size(); i++) {
        const Node& nd = m.g.nodes[i];
        if (nd.op == Op::MaxPool && nd.in.size() == 1) mp_consumers[(size_t)nd.in[0]].push_back((int)i);
    }

    int fused_chains = 0, fused_nodes = 0;
    for (size_t i = 0; i < m.g.nodes.size(); i++) {
        const Node& first = m.g.nodes[i];
        if (skip_node_[i] || first.op != Op::MaxPool || first.in.size() != 1 || first.out.size() != 1) continue;
        const TensorDesc in = m.D(first.in[0]), out = m.D(first.out[0]);
        if (in.n != 1 || out.n != 1 || in.c != out.c || in.h != out.h || in.w != out.w) continue;
        if (cat_base_.count(first.in[0]) || virtual_upsample_.count(first.in[0])) continue;
        if (first.s != 1 || first.k < 3 || (first.k & 1) == 0 || first.p != first.k / 2) continue;
        if ((int64_t)in.h * in.w > 1024) continue;

        std::vector<int> outputs{first.out[0]};
        int cur = (int)i;
        while (outputs.size() < 4) {
            const Node& prev = m.g.nodes[(size_t)cur];
            const int prev_out = prev.out[0];
            int next = -1, candidates = 0;
            for (int j : mp_consumers[(size_t)prev_out]) {
                const Node& cand = m.g.nodes[(size_t)j];
                if (cand.in.size() == 1 && cand.in[0] == prev_out && !skip_node_[(size_t)j]) {
                    next = j;
                    candidates++;
                }
            }
            if (candidates != 1 || next < 0) break;
            const Node& nd = m.g.nodes[(size_t)next];
            if (nd.out.size() != 1 || nd.k != first.k || nd.s != first.s || nd.p != first.p) break;
            const TensorDesc nd_in = m.D(nd.in[0]), nd_out = m.D(nd.out[0]);
            if (nd_in.n != in.n || nd_in.c != in.c || nd_in.h != in.h || nd_in.w != in.w ||
                nd_out.n != out.n || nd_out.c != out.c || nd_out.h != out.h || nd_out.w != out.w)
                break;
            outputs.push_back(nd.out[0]);
            skip_node_[(size_t)next] = 1;
            cur = next;
        }
        if (outputs.size() < 2) continue;
        fused_maxpool_chain_[(int)i] = std::move(outputs);
        fused_chains++;
        fused_nodes += (int)fused_maxpool_chain_[(int)i].size();
    }
    if (fused_chains)
        fprintf(stderr, "vk: %d maxpool chains fused (%d dispatches -> %d)\n", fused_chains, fused_nodes,
                fused_chains);
}

void VkBackend::lower_maxpool_chain(const Node& nd, const std::vector<int>& outputs) {
    const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
    VkBuffer xbuf = tensor_buf_[(size_t)nd.in[0]];
    int64_t xoff = 0;
    resolve_view(nd.in[0], xbuf, xoff);

    VkBuffer ybuf[4] = {dummy_, dummy_, dummy_, dummy_};
    int64_t yoff[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < outputs.size(); i++) {
        ybuf[i] = tensor_buf_[(size_t)outputs[i]];
        resolve_view(outputs[i], ybuf[i], yoff[i]);
    }

    const ShId sh = maxpool_chain_threads_ == 64 ? S_MAXPOOL_CHAIN_64
                         : (maxpool_chain_threads_ == 128 ? S_MAXPOOL_CHAIN_128 : S_MAXPOOL_CHAIN_256);
    Cmd& c = new_cmd(sh, nd.name);
    c.gx = (uint32_t)std::min<long long>(od.c, 65535);
    c.push[0] = in.h;
    c.push[1] = in.w;
    c.push[2] = od.h;
    c.push[3] = od.w;
    c.push[4] = nd.k;
    c.push[5] = nd.s;
    c.push[6] = nd.p;
    c.push[7] = (int)xoff;
    c.push[8] = (int)outputs.size();
    for (int i = 0; i < 4; i++) c.push[9 + i] = (int)yoff[i];
    write_ds(c.ds, {xbuf, ybuf[0], ybuf[1], ybuf[2], ybuf[3]}, 4);
    c.reads.clear();
    c.reads.push_back(xbuf);
    c.writes.clear();
    for (size_t i = 0; i < outputs.size(); i++) c.writes.push_back(ybuf[i]);
}

bool VkBackend::resolve_view(int tid, VkBuffer& buf, int64_t& off) const {
    auto it = view_.find(tid);
    if (it == view_.end()) return false;
    buf = tensor_buf_[(size_t)it->second.base];
    off = it->second.off;
    return true;
}

void VkBackend::build_commands() {
    // views are built in prepare(), before build_concat_alias() needs them
    cmds_.clear();
    Model& m = *model_;
    for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
        if (!skip_node_.empty() && skip_node_[ni]) continue;
        cur_node_ = (int)ni;
        lower(m.g.nodes[ni], (int)ni);
    }
    // Diagnostic: N tiny dispatches that all write the same tensor, so each one is separated by
    // the same dependency the real layers have. time/N is what one dispatch costs this driver.
    if (const char* probe = getenv("YOLO_VK_NOP")) {
        const int n = std::atoi(probe);
        const int tid = m.g.nodes.empty() ? -1 : m.g.nodes.front().out[0];
        if (tid >= 0) {
            for (int i = 0; i < n; i++) {
                cur_node_ = -1;
                Cmd& c = new_cmd(S_ELEM1, "nop");
                c.gx = 1;
                c.push[0] = 1024;
                c.push[1] = 0;
                write_ds(c.ds, {tensor_buf_[(size_t)tid], tensor_buf_[(size_t)tid]});
            }
            cur_node_ = -1;
        }
    }
    cur_node_ = -1;

    // Preserve buffer-level RAW/WAR/WAW edges, then schedule the longest remaining dependency
    // chain first. This interleaves independent detection branches without weakening ordering.
    const char* reorder_env = getenv("YOLO_VK_REORDER");
    if (!reorder_env || std::string(reorder_env) != "0") {
        const size_t n = cmds_.size();
        std::vector<std::vector<int>> succ(n);
        std::vector<int> indeg(n, 0), depth(n, 1);
        std::map<VkBuffer, int> last_writer;
        std::map<VkBuffer, std::vector<int>> readers;
        auto add_edge = [&](int a, int b) {
            if (a < 0 || b < 0 || a == b) return;
            succ[(size_t)a].push_back(b);
            indeg[(size_t)b]++;
        };
        for (size_t ci = 0; ci < n; ci++) {
            const Cmd& c = cmds_[ci];
            for (VkBuffer b : c.reads) {
                auto w = last_writer.find(b);
                if (w != last_writer.end()) add_edge(w->second, (int)ci);
                readers[b].push_back((int)ci);
            }
            for (VkBuffer b : c.writes) {
                auto w = last_writer.find(b);
                if (w != last_writer.end()) add_edge(w->second, (int)ci);
                for (int r : readers[b]) add_edge(r, (int)ci);
                readers[b].clear();
                last_writer[b] = (int)ci;
            }
        }
        for (size_t ri = n; ri-- > 0;)
            for (int s : succ[ri]) depth[ri] = std::max(depth[ri], depth[(size_t)s] + 1);
        std::vector<char> used(n, 0);
        std::vector<int> order;
        order.reserve(n);
        for (size_t step = 0; step < n; step++) {
            int best = -1;
            for (size_t ci = 0; ci < n; ci++) {
                if (used[ci] || indeg[ci] != 0) continue;
                if (best < 0 || depth[ci] > depth[(size_t)best] ||
                    (depth[ci] == depth[(size_t)best] && ci < (size_t)best))
                    best = (int)ci;
            }
            if (best < 0) {
                order.clear();
                break;
            }
            used[(size_t)best] = 1;
            order.push_back(best);
            for (int s : succ[(size_t)best]) indeg[(size_t)s]--;
        }
        if (order.size() == n) {
            std::vector<Cmd> ordered;
            ordered.reserve(n);
            for (int ci : order) ordered.push_back(std::move(cmds_[(size_t)ci]));
            cmds_ = std::move(ordered);
        } else fprintf(stderr, "vk: command reorder skipped (cycle)\\n");
    }
}

// ---------------------------------------------------------------- run
void VkBackend::set_input(int tid, const float* data) {
    PhaseTimer ph(&acc_set_);
    if (want_time_ && nfr_ > 0) {
        fprintf(stderr, "vk frame: set=%.2f run=%.2f get=%.2f ms | get calls/frame=%.1f get/call=%.2f frames=%d\n",
                acc_set_ / nfr_, acc_run_ / nfr_, acc_get_ / nfr_, (double)nget_ / nfr_,
                nget_ ? acc_get_ / nget_ : 0.0, nfr_);
        acc_set_ = acc_run_ = acc_get_ = 0;
        nfr_ = 0;
        nget_ = 0;
    }
    const size_t n = (size_t)model_->D(tid).elems();
    if (uma_mem_ && arena_map_) {
        char* dst = arena_map_ + tensor_off_[(size_t)tid];
        if (fp16_) {
            floats_to_half(data, reinterpret_cast<uint16_t*>(dst), n);
        } else {
            std::memcpy(dst, data, n * 4);
        }
        return;
    }
    if (fuse_input_ && tid == input_stage_tid_) {
        if (fp16_) {
            floats_to_half(data, reinterpret_cast<uint16_t*>(stage_map_), n);
        } else {
            std::memcpy(stage_map_, data, n * 4);
        }
        return;
    }
    stage_begin();
    if (fp16_) {
        std::vector<uint16_t> h(n);
        floats_to_half(data, h.data(), n);
        stage_push(h.data(), (VkDeviceSize)n * 2, tensor_buf_[(size_t)tid]);
    } else {
        stage_push(data, (VkDeviceSize)n * 4, tensor_buf_[(size_t)tid]);
    }
    stage_submit();
}

void VkBackend::run() {
    PhaseTimer ph(&acc_run_);
    nfr_++;
    // The lowered frame is static; record it once and submit the same command buffer with a fence.
    const char* static_env = getenv("YOLO_VK_STATIC_CMDS");
    static const bool static_cmds = !static_env || std::string(static_env) != "0";
    const bool replay = static_cmds && frame_recorded_;
    VkCommandBuffer saved_cb = cb_;
    VkFence saved_fence = fence_;
    if (replay) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &frame_cb_;
        VK_CHECK(vkResetFences(dev_, 1, &frame_fence_));
        VK_CHECK(vkQueueSubmit(queue_, 1, &si, frame_fence_));
        VK_CHECK(vkWaitForFences(dev_, 1, &frame_fence_, VK_TRUE, UINT64_MAX));
    } else {
        if (static_cmds) {
            cb_ = frame_cb_;
            fence_ = frame_fence_;
            VK_CHECK(vkResetCommandBuffer(cb_, 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(vkBeginCommandBuffer(cb_, &bi));
            stage_used_ = 0;
        } else {
            stage_begin();
        }
        if (qpool_) vkCmdResetQueryPool(cb_, qpool_, 0, (uint32_t)cmds_.size() * 2);
        if (fuse_input_ && input_stage_tid_ >= 0) {
            VkBufferCopy bc{};
            bc.srcOffset = 0;
            bc.dstOffset = 0;
            bc.size = input_stage_bytes_;
            vkCmdCopyBuffer(cb_, stage_, tensor_buf_[(size_t)input_stage_tid_], 1, &bc);
            VkBufferMemoryBarrier ib{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            ib.buffer = tensor_buf_[(size_t)input_stage_tid_];
            ib.offset = 0;
            ib.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 1, &ib, 0, nullptr);
        }
        // A barrier is only needed where a command really depends on an earlier one. The frame has
        // ~120 commands; before this, every one of them was preceded by a full barrier.
        std::vector<VkBuffer> dirty;    // written since the last barrier
        std::vector<VkBuffer> touched;  // read since the last barrier
        int barriers = 0;
        const bool serial_profile = qpool_ && getenv("YOLO_VK_PROFILE_SERIAL") != nullptr;
        // Diagnostic only: skipping the barriers measures the cost of the dependencies themselves
        // (the results are wrong, the timing is the ceiling for a perfectly overlapped frame).
        static const bool nosync = getenv("YOLO_VK_NOSYNC") != nullptr;
        static const bool trace_barriers = getenv("YOLO_VK_DEBUG_BARRIER") != nullptr;
        auto contains = [](const std::vector<VkBuffer>& v, VkBuffer b) {
            return b != VK_NULL_HANDLE && std::find(v.begin(), v.end(), b) != v.end();
        };

        for (size_t i = 0; i < cmds_.size(); i++) {
            const Cmd& c = cmds_[i];
            const bool is_dispatch = c.gx != 0;
            bool need_barrier = false;
            for (VkBuffer b : c.reads)
                if (contains(dirty, b)) {
                    need_barrier = true;
                    break;
                }
            for (VkBuffer b : c.writes) {
                if (contains(dirty, b) || contains(touched, b)) {  // write-after-write / write-after-read
                    need_barrier = true;
                    break;
                }
            }
            if (need_barrier) {
                // Precise barriers: only the buffers written since the last barrier have to be made
                // visible, and only to the stage that consumes them. A single global VkMemoryBarrier
                // (what this used to do) forces the driver to put the whole pipeline in between -
                // measured 100 of those per frame, ~40 us of gap per command.
                std::vector<VkBufferMemoryBarrier> bbs;
                bbs.reserve(dirty.size());
                for (VkBuffer b : dirty) {
                    VkBufferMemoryBarrier bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                    bb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                    bb.dstAccessMask = is_dispatch ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT)
                                                   : VK_ACCESS_TRANSFER_READ_BIT;
                    bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    bb.buffer = b;
                    bb.offset = 0;
                    bb.size = VK_WHOLE_SIZE;
                    bbs.push_back(bb);
                }
                if (!nosync) {
                    // YOLO_VK_STAGE_ONLY drops the memory-visibility part and keeps only the
                    // execution dependency: diagnostic for "is it the flush or the drain".
                    static const bool stage_only = getenv("YOLO_VK_STAGE_ONLY") != nullptr;
                    vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         is_dispatch ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                                     : VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         0, 0, nullptr, stage_only ? 0u : (uint32_t)bbs.size(), bbs.data(), 0, nullptr);
                }
                dirty.clear();
                touched.clear();
                barriers++;
            }
            if (serial_profile && i > 0) {
                VkMemoryBarrier profile_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                profile_mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                profile_mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                     &profile_mb, 0, nullptr, 0, nullptr);
            }
            if (qpool_) vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qpool_, (uint32_t)i * 2);
            if (c.gx == 0) {
                if (!c.regions.empty()) {
                    vkCmdCopyBuffer(cb_, c.csrc, c.cdst, (uint32_t)c.regions.size(), c.regions.data());
                } else {
                    VkBufferCopy bc{};
                    bc.srcOffset = c.csrc_off;
                    bc.dstOffset = c.cdst_off;
                    bc.size = c.cbytes;
                    vkCmdCopyBuffer(cb_, c.csrc, c.cdst, 1, &bc);
                }
            } else {
                vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe);
                vkCmdBindDescriptorSets(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, playout_, 0, 1, &c.ds, 0, nullptr);
                vkCmdPushConstants(cb_, playout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushInts * 4, c.push);
                vkCmdDispatch(cb_, c.gx, c.gy, c.gz);
            }
            if (qpool_) vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qpool_, (uint32_t)i * 2 + 1);
            for (VkBuffer b : c.writes)
                if (!contains(dirty, b)) dirty.push_back(b);
            for (VkBuffer b : c.reads)
                if (!contains(touched, b)) touched.push_back(b);
        }
        record_output_copies();
        stage_submit();
        if (trace_barriers) {
            int dispatches = 0, copies = 0;
            for (const Cmd& c : cmds_) (c.gx ? dispatches : copies)++;
            fprintf(stderr, "vk frame: cmds=%zu (dispatch=%d copy=%d) barriers=%d\n", cmds_.size(), dispatches, copies,
                    barriers);
            // which nodes the copies belong to - each one costs a dependency point, so this is the
            // list to shrink (YOLO_VK_DEBUG_BARRIER=1)
            if (model_) {
                for (const Cmd& c : cmds_) {
                    if (c.gx) continue;
                    const std::string nm = c.node >= 0 ? model_->g.nodes[(size_t)c.node].name : std::string("-");
                    size_t bytes = 0;
                    if (!c.regions.empty()) {
                        for (const auto& r : c.regions) bytes += r.size;
                    } else {
                        bytes = (size_t)c.cbytes;
                    }
                    fprintf(stderr, "  copy %-24s %7zu bytes  regions=%zu\n", nm.c_str(), bytes, c.regions.size());
                }
            }
        }
        if (static_cmds) {
            frame_recorded_ = true;
            cb_ = saved_cb;
            fence_ = saved_fence;
        }
    }
    if (qpool_) {
        const uint32_t count = (uint32_t)cmds_.size() * 2;
        std::vector<uint64_t> ts(count, 0);
        const VkResult qr =
            vkGetQueryPoolResults(dev_, qpool_, 0, count, count * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT);
        if (qr == VK_SUCCESS) {
            const double period = probe_.props.limits.timestampPeriod;
            const Model& m = *model_;
            // several commands can be lowered from one node (grouped conv, concat/split
            // copies), so aggregate by node index instead of reporting per dispatch
            std::vector<double> per_node(m.g.nodes.size(), 0.0);
            for (size_t i = 0; i < cmds_.size(); i++) {
                const double ms = (double)(ts[i * 2 + 1] - ts[i * 2]) * period / 1e6;
                if (cmds_[i].node >= 0) per_node[(size_t)cmds_[i].node] += ms;
            }
            timing_sum_.resize(m.g.nodes.size(), 0.0);
            timing_count_.resize(m.g.nodes.size(), 0);
            for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
                if (per_node[ni] > 0) {
                    timing_sum_[ni] += per_node[ni];
                    timing_count_[ni]++;
                }
            }
            timings_.clear();
            for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
                if (timing_count_[ni] > 0)
                    timings_.push_back({op_name(m.g.nodes[ni].op), m.g.nodes[ni].name,
                                        timing_sum_[ni] / timing_count_[ni]});
            }
        }
    }
}

// Recording the head copies into the frame's own command buffer: measurement showed the cost
// was not the copy, the submit nor the conversion, but vkResetCommandBuffer/vkBeginCommandBuffer
// running 3 extra times per frame. One reset/begin/submit per frame now.
void VkBackend::record_output_copies() {
    VkDeviceSize need = 0;
    for (int t : model_->g.outputs) need = align_up(need + (VkDeviceSize)model_->D(t).elems() * esz(), 4);
    staged_ok_ = need <= stage_cap_;
    if (!staged_ok_) return;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    VkDeviceSize off = output_stage_base_;
    stage_off_.clear();
    std::vector<VkBufferCopy> copies;
    copies.reserve(model_->g.outputs.size());
    for (int t : model_->g.outputs) {
        const VkDeviceSize bytes = (VkDeviceSize)model_->D(t).elems() * esz();
        stage_off_[t] = off;
        VkBufferCopy bc{};
        bc.srcOffset = tensor_off_[(size_t)t];
        bc.dstOffset = off;
        bc.size = bytes;
        copies.push_back(bc);
        off = align_up(off + bytes, 4);
    }
    if (!copies.empty())
        vkCmdCopyBuffer(cb_, arena_, stage_, (uint32_t)copies.size(), copies.data());
    if (uma_mem_) {
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    }
}

void VkBackend::get(int tid, float* dst) {
    // Under YOLO_VK_TIME, drain first: if the phase number collapses when the queue is already
    // idle, it was measuring GPU work still in flight from run() (i.e. a mis-attribution on the
    // host clock) rather than the readback itself.
    if (want_time_) vkDeviceWaitIdle(dev_);
    PhaseTimer ph(&acc_get_);
    nget_++;
    const size_t nn = (size_t)model_->D(tid).elems();
    const auto cat_it = cat_base_.find(tid);
    if (cat_it != cat_base_.end()) {
        // A Concat is represented as a list of source planes in arena_; its nominal tensor
        // region is never materialised. Gather the planes for dumps and other diagnostic
        // reads while keeping inference on the zero-copy alias path.
        const TensorDesc td = model_->D(tid);
        const size_t plane = (size_t)td.h * (size_t)td.w;
        const VkDeviceSize plane_bytes = (VkDeviceSize)plane * esz();
        std::vector<uint8_t> raw((size_t)nn * esz());
        if (uma_mem_ && arena_map_) {
            for (size_t c = 0; c < cat_it->second.size(); c++)
                std::memcpy(raw.data() + c * (size_t)plane_bytes,
                            arena_map_ + (size_t)cat_it->second[c] * esz(), (size_t)plane_bytes);
        } else {
            const VkDeviceSize total = (VkDeviceSize)nn * esz();
            if (total > stage_cap_) fail("vulkan: concat readback larger than the staging buffer");
            stage_begin();
            std::vector<VkBufferCopy> copies;
            copies.reserve(cat_it->second.size());
            for (size_t c = 0; c < cat_it->second.size(); c++) {
                VkBufferCopy bc{};
                bc.srcOffset = (VkDeviceSize)cat_it->second[c] * esz();
                bc.dstOffset = (VkDeviceSize)c * plane_bytes;
                bc.size = plane_bytes;
                copies.push_back(bc);
            }
            vkCmdCopyBuffer(cb_, arena_, stage_, (uint32_t)copies.size(), copies.data());
            stage_submit();
            std::memcpy(raw.data(), stage_map_, (size_t)total);
        }
        if (!fp16_) std::memcpy(dst, raw.data(), nn * 4);
        else half_to_float((const uint16_t*)raw.data(), dst, nn);
        return;
    }
    if (staged_ok_) {  // already copied into the staging buffer by run()
        auto it = stage_off_.find(tid);
        if (it != stage_off_.end()) {
            const size_t nn = (size_t)model_->D(tid).elems();
            const char* src = stage_map_ + it->second;
            if (!fp16_) std::memcpy(dst, src, nn * 4);
            else half_to_float((const uint16_t*)src, dst, nn);
            return;
        }
    }
    const size_t n = (size_t)model_->D(tid).elems();
    if (!fp16_) {
        download(tensor_buf_[(size_t)tid], dst, (VkDeviceSize)n * 4);
        return;
    }
    if (uma_mem_ && arena_map_) {
        const char* src = arena_map_ + tensor_off_[(size_t)tid];
        if (!fp16_) std::memcpy(dst, src, nn * 4);
        else half_to_float((const uint16_t*)src, dst, nn);
        return;
    }
    std::vector<uint16_t> h(n);
    download(tensor_buf_[(size_t)tid], h.data(), (VkDeviceSize)n * 2);
    half_to_float(h.data(), dst, n);
}

}  // namespace

// ---------------------------------------------------------------- public API
std::vector<VulkanDeviceInfo> vulkan_devices() {
    std::vector<VulkanDeviceInfo> out;
    VkInstance inst = VK_NULL_HANDLE;
    try {
        inst = create_instance(false);
    } catch (const std::exception&) {
        return out;
    }
    uint32_t n = 0;
    if (vkEnumeratePhysicalDevices(inst, &n, nullptr) == VK_SUCCESS && n) {
        std::vector<VkPhysicalDevice> pds(n);
        vkEnumeratePhysicalDevices(inst, &n, pds.data());
        for (uint32_t i = 0; i < n; i++) {
            Probe p;
            probe_device(inst, pds[i], p);
            VulkanDeviceInfo d;
            d.index = (int)i;
            d.name = p.props.deviceName;
            switch (p.props.deviceType) {
                case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: d.type = "discrete"; break;
                case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: d.type = "integrated"; break;
                case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: d.type = "virtual"; break;
                case VK_PHYSICAL_DEVICE_TYPE_CPU: d.type = "cpu"; break;
                default: d.type = "other"; break;
            }
            d.api = p.props.apiVersion;
            d.subgroup = p.subgroup;
            d.vram_gb = p.vram;
            d.cooperative_matrix = p.coopmat;
            d.shader_float16 = p.f16;
            d.storage_16bit = p.s16;
            d.subgroup_rotate = p.rotate;
            d.memory_priority = p.memprio;
            out.push_back(d);
        }
    }
    vkDestroyInstance(inst, nullptr);
    return out;
}

std::unique_ptr<Backend> make_vulkan_backend(int device_index) {
    return std::unique_ptr<Backend>(new VkBackend(device_index));
}

}  // namespace yolo
