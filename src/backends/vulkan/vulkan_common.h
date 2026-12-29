// vulkan_common.h - shared Vulkan types/helpers for the Vulkan backend modules.
#pragma once
#include "yolo/backend.h"
#include "core/base.h"
#include "graph/layout.h"

#include <vulkan/vulkan.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace yolo {

// Device capabilities reported by this backend's list_devices() hook.
struct VulkanDeviceInfo {
    int index = 0;
    std::string name;
    std::string type;
    uint32_t api = 0;
    uint32_t subgroup = 0;
    double vram_gb = 0;
    bool cooperative_matrix = false;
    bool shader_float16 = false;
    bool storage_16bit = false;
    bool subgroup_rotate = false;
    bool memory_priority = false;
};


constexpr uint32_t kPushInts = 32;  // 128 bytes: the only push-constant size Vulkan guarantees

inline const char* vk_str(VkResult r) {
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
inline uint16_t f2h(float fl) {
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
inline void floats_to_half(const float* __restrict src, uint16_t* __restrict dst, size_t n) {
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
    S_CONV_SIMT_T64_1X1_F16,
    S_CONV_SIMT_T128_1X1_F16,
    S_CONV_SIMT_T256_1X1_F16,
    S_CONV_SIMT_VEC_T128_F16,
    S_CONV_SIMT_VEC_T256_F16,
    S_CONV_SIMT_VEC_T64_1X1_F16,
    S_CONV_SIMT_VEC_T128_1X1_F16,
    S_CONV_SIMT_VEC_T256_1X1_F16,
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
    S_CONV_PATCH_C4_T128_F16,
    S_CONV_PATCH_C4_T128_VEC_F16,
    S_CONV_PATCH_C4_T256_F16,
    S_CONV_PATCH_C4_T256_VEC_F16,
    S_CONV_PATCH_C16_T128_F16,
    S_CONV_PATCH_C16_T128_VEC_F16,
    S_CONV_PATCH_C16_T256_F16,
    S_CONV_PATCH_C16_T256_VEC_F16,
    S_CONV_PATCH_S2_C4_T128_F16,
    S_CONV_PATCH_S2_C4_T128_VEC_F16,
    S_CONV_PATCH_S2_C4_T256_F16,
    S_CONV_PATCH_S2_C4_T256_VEC_F16,
    S_CONV_PATCH_S2_C16_T128_F16,
    S_CONV_PATCH_S2_C16_T128_VEC_F16,
    S_CONV_PATCH_S2_C16_T256_F16,
    S_CONV_PATCH_S2_C16_T256_VEC_F16,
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
    S_FP16_PROBE,
    // Winograd F(4,3)/F(2,3) 3x3s1 fp16-storage / fp32-accumulation kernels.
    S_CONV_WINO_IN,
    S_CONV_WINO_IN16,
    S_CONV_WINO_IN23,
    S_CONV_WINO_GEMM64,
    S_CONV_WINO_GEMM32,
    S_CONV_WINO_GEMM_M32_N64,
    S_CONV_WINO_GEMM_M32_N32,
    S_CONV_WINO_GEMM_CM8,
    S_CONV_WINO_GEMM_CM16,
    S_CONV_WINO_OUT,
    S_CONV_WINO_OUT23,
    // Dynamic W8A8: range reduction, affine-parameter finalisation, NCHW->packed-U8
    // conversion and the implicit-GEMM integer convolution.
    S_QUANT_RANGE,
    S_QUANT_FINALIZE,
    S_QUANT_PACK,
    S_CONV_I8,
    S_CONV_I8_SLOW,
    S_COUNT
};


struct Blob {
    const uint8_t* p;
    size_t n;
};


Blob shader_blob(ShId id, bool f16);
const char* shader_name(ShId id);

struct Probe {
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    uint32_t qfam = UINT32_MAX;
    uint32_t subgroup = 0;
    bool ext_coopmat = false, ext_rotate = false, ext_memprio = false, ext_subgroup_size = false;
    bool coopmat = false, cm_f32acc = false, cm_f16acc = false;
    bool cm_f32acc8 = false;  // 8x8x16 f16 inputs, f32 accumulator (Intel Xe)
    bool f16 = false, s16 = false, rotate = false, memprio = false;
    // Vulkan 1.3 shader integer dot product.  The packed 4x8 mixed-signedness form is what
    // the int8 convolution uses; dot_i8 is the portable integer fallback when acceleration
    // is not advertised.
    bool dot = false, dot_accel_i8 = false;
    bool i8 = false;  // shaderInt8, needed by the explicit 8-bit vector dot variant
    bool subgroup_size_control = false, compute_full_subgroups = false;
    bool subgroup_arithmetic = false;
    uint32_t min_subgroup = 0, max_subgroup = 0;
    VkShaderStageFlags subgroup_stages = 0;
    bool memmodel = false, device_scope = false, timestamps = false;
    bool rte_f16 = false;
    // VK_AMD_shader_core_properties: the only portable way to learn the CU count. Absent on
    // NVIDIA, where we fall back to the advertised device type.
    bool ext_coreprops = false;
    uint32_t compute_units = 0;
    double vram = 0;
};

bool ext_present(VkPhysicalDevice pd, const char* name);
void probe_device(VkInstance inst, VkPhysicalDevice pd, Probe& p);
VkInstance create_instance(bool validation);

struct Cmd {
    ShId sh = S_ELEM1;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkBuffer ds_bufs[6] = {};  // descriptors last written by write_ds(), for probe save/restore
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
    // list only needs a pipeline barrier where a real dependency exists (README 4.26).
    std::vector<VkBuffer> reads;
    std::vector<VkBuffer> writes;
    int node = -1;  // graph node this command was lowered from (timings aggregation)
    std::string label;
};

inline double now_ms() {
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
// head, and the three heads made get() 21 of the 35 ms a frame costs (README 4.17); F16C does
// 8 lanes per instruction.
#if defined(__AVX2__)
inline void half_to_float(const uint16_t* __restrict src, float* __restrict dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i*)(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    for (; i < n; i++) dst[i] = fp16_to_fp32(src[i]);
}
#else
inline void half_to_float(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = fp16_to_fp32(src[i]);
}
#endif


}  // namespace yolo
