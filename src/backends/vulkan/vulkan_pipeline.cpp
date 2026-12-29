// vulkan_pipeline.cpp - embedded SPIR-V lookup and shader names.
#include "backends/vulkan/vulkan_backend.h"
#include "spv_shaders.h"

namespace yolo {

Blob shader_blob(ShId id, bool f16) {
    switch (id) {
        case S_CONV_CM: return Blob{spv::conv_gemm_cm_f16, spv::conv_gemm_cm_f16_size};
        case S_CONV_CM_32X256:
            return Blob{spv::conv_gemm_cm_32x256_f16, spv::conv_gemm_cm_32x256_f16_size};
        case S_CONV_CM_128X128:
            return Blob{spv::conv_gemm_cm_128x128_f16, spv::conv_gemm_cm_128x128_f16_size};
        case S_CONV_CM_256X128:
            return Blob{spv::conv_gemm_cm_256x128_f16, spv::conv_gemm_cm_256x128_f16_size};
        case S_CONV_WINO_IN:
            return Blob{spv::conv_wino_in_f16, spv::conv_wino_in_f16_size};
        case S_CONV_WINO_IN16:
            return Blob{spv::conv_wino_in16_f16, spv::conv_wino_in16_f16_size};
        case S_CONV_WINO_IN23:
            return Blob{spv::conv_wino_in23_f16, spv::conv_wino_in23_f16_size};
        case S_CONV_WINO_GEMM64:
            return Blob{spv::conv_wino_gemm64_f16, spv::conv_wino_gemm64_f16_size};
        case S_CONV_WINO_GEMM32:
            return Blob{spv::conv_wino_gemm32_f16, spv::conv_wino_gemm32_f16_size};
        case S_CONV_WINO_GEMM_M32_N64:
            return Blob{spv::conv_wino_m32_n64_f16, spv::conv_wino_m32_n64_f16_size};
        case S_CONV_WINO_GEMM_M32_N32:
            return Blob{spv::conv_wino_m32_n32_f16, spv::conv_wino_m32_n32_f16_size};
        case S_CONV_WINO_GEMM_CM8:
            return Blob{spv::conv_wino_gemm_cm_8x8x16_f16, spv::conv_wino_gemm_cm_8x8x16_f16_size};
        case S_CONV_WINO_GEMM_CM16:
            return Blob{spv::conv_wino_gemm_cm_16x16x16_f16, spv::conv_wino_gemm_cm_16x16x16_f16_size};
        case S_CONV_WINO_OUT:
            return Blob{spv::conv_wino_out_f16, spv::conv_wino_out_f16_size};
        case S_CONV_WINO_OUT23:
            return Blob{spv::conv_wino_out23_f16, spv::conv_wino_out23_f16_size};
        case S_QUANT_RANGE:
            return f16 ? Blob{spv::range_i8_f16, spv::range_i8_f16_size}
                       : Blob{spv::range_i8_f32, spv::range_i8_f32_size};
        case S_QUANT_FINALIZE:
            return Blob{spv::range_finalize_i8, spv::range_finalize_i8_size};
        case S_QUANT_PACK:
            return f16 ? Blob{spv::pack_quantize_i8_f16, spv::pack_quantize_i8_f16_size}
                       : Blob{spv::pack_quantize_i8_f32, spv::pack_quantize_i8_f32_size};
        case S_CONV_I8:
            return f16 ? Blob{spv::conv_i8_f16, spv::conv_i8_f16_size}
                       : Blob{spv::conv_i8_f32, spv::conv_i8_f32_size};
        case S_CONV_I8_SLOW:
            return f16 ? Blob{spv::conv_i8_slow_f16, spv::conv_i8_slow_f16_size}
                       : Blob{spv::conv_i8_slow_f32, spv::conv_i8_slow_f32_size};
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
        case S_CONV_SIMT_T64_1X1_F16:
            return Blob{spv::conv_gemm_simt_t64_1x1_f16, spv::conv_gemm_simt_t64_1x1_f16_size};
        case S_CONV_SIMT_T128_1X1_F16:
            return Blob{spv::conv_gemm_simt_t128_1x1_f16, spv::conv_gemm_simt_t128_1x1_f16_size};
        case S_CONV_SIMT_T256_1X1_F16:
            return Blob{spv::conv_gemm_simt_t256_1x1_f16, spv::conv_gemm_simt_t256_1x1_f16_size};
        case S_CONV_SIMT_VEC_T128_F16:
            return Blob{spv::conv_gemm_simt_vec_t128_f16, spv::conv_gemm_simt_vec_t128_f16_size};
        case S_CONV_SIMT_VEC_T256_F16:
            return Blob{spv::conv_gemm_simt_vec_t256_f16, spv::conv_gemm_simt_vec_t256_f16_size};
        case S_CONV_SIMT_VEC_T64_1X1_F16:
            return Blob{spv::conv_gemm_simt_vec_t64_1x1_f16, spv::conv_gemm_simt_vec_t64_1x1_f16_size};
        case S_CONV_SIMT_VEC_T128_1X1_F16:
            return Blob{spv::conv_gemm_simt_vec_t128_1x1_f16, spv::conv_gemm_simt_vec_t128_1x1_f16_size};
        case S_CONV_SIMT_VEC_T256_1X1_F16:
            return Blob{spv::conv_gemm_simt_vec_t256_1x1_f16, spv::conv_gemm_simt_vec_t256_1x1_f16_size};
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
        case S_CONV_PATCH_C4_T128_F16:
            return Blob{spv::conv_gemm_patch_c4_t128_f16, spv::conv_gemm_patch_c4_t128_f16_size};
        case S_CONV_PATCH_C4_T128_VEC_F16:
            return Blob{spv::conv_gemm_patch_c4_t128_vec_f16, spv::conv_gemm_patch_c4_t128_vec_f16_size};
        case S_CONV_PATCH_C4_T256_F16:
            return Blob{spv::conv_gemm_patch_c4_t256_f16, spv::conv_gemm_patch_c4_t256_f16_size};
        case S_CONV_PATCH_C4_T256_VEC_F16:
            return Blob{spv::conv_gemm_patch_c4_t256_vec_f16, spv::conv_gemm_patch_c4_t256_vec_f16_size};
        case S_CONV_PATCH_C16_T128_F16:
            return Blob{spv::conv_gemm_patch_c16_t128_f16, spv::conv_gemm_patch_c16_t128_f16_size};
        case S_CONV_PATCH_C16_T128_VEC_F16:
            return Blob{spv::conv_gemm_patch_c16_t128_vec_f16, spv::conv_gemm_patch_c16_t128_vec_f16_size};
        case S_CONV_PATCH_C16_T256_F16:
            return Blob{spv::conv_gemm_patch_c16_t256_f16, spv::conv_gemm_patch_c16_t256_f16_size};
        case S_CONV_PATCH_C16_T256_VEC_F16:
            return Blob{spv::conv_gemm_patch_c16_t256_vec_f16, spv::conv_gemm_patch_c16_t256_vec_f16_size};
        case S_CONV_PATCH_S2_C4_T128_F16:
            return Blob{spv::conv_gemm_patch_s2_c4_t128_f16, spv::conv_gemm_patch_s2_c4_t128_f16_size};
        case S_CONV_PATCH_S2_C4_T128_VEC_F16:
            return Blob{spv::conv_gemm_patch_s2_c4_t128_vec_f16, spv::conv_gemm_patch_s2_c4_t128_vec_f16_size};
        case S_CONV_PATCH_S2_C4_T256_F16:
            return Blob{spv::conv_gemm_patch_s2_c4_t256_f16, spv::conv_gemm_patch_s2_c4_t256_f16_size};
        case S_CONV_PATCH_S2_C4_T256_VEC_F16:
            return Blob{spv::conv_gemm_patch_s2_c4_t256_vec_f16, spv::conv_gemm_patch_s2_c4_t256_vec_f16_size};
        case S_CONV_PATCH_S2_C16_T128_F16:
            return Blob{spv::conv_gemm_patch_s2_c16_t128_f16, spv::conv_gemm_patch_s2_c16_t128_f16_size};
        case S_CONV_PATCH_S2_C16_T128_VEC_F16:
            return Blob{spv::conv_gemm_patch_s2_c16_t128_vec_f16, spv::conv_gemm_patch_s2_c16_t128_vec_f16_size};
        case S_CONV_PATCH_S2_C16_T256_F16:
            return Blob{spv::conv_gemm_patch_s2_c16_t256_f16, spv::conv_gemm_patch_s2_c16_t256_f16_size};
        case S_CONV_PATCH_S2_C16_T256_VEC_F16:
            return Blob{spv::conv_gemm_patch_s2_c16_t256_vec_f16, spv::conv_gemm_patch_s2_c16_t256_vec_f16_size};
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
        case S_FP16_PROBE:
            return Blob{spv::fp16_probe_f16, spv::fp16_probe_f16_size};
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
        case S_CONV_SIMT_T64_1X1_F16: return "conv_gemm_simt_t64_1x1_f16";
        case S_CONV_SIMT_T128_1X1_F16: return "conv_gemm_simt_t128_1x1_f16";
        case S_CONV_SIMT_T256_1X1_F16: return "conv_gemm_simt_t256_1x1_f16";
        case S_CONV_SIMT_VEC_T128_F16: return "conv_gemm_simt_vec_t128_f16";
        case S_CONV_SIMT_VEC_T256_F16: return "conv_gemm_simt_vec_t256_f16";
        case S_CONV_SIMT_VEC_T64_1X1_F16: return "conv_gemm_simt_vec_t64_1x1_f16";
        case S_CONV_SIMT_VEC_T128_1X1_F16: return "conv_gemm_simt_vec_t128_1x1_f16";
        case S_CONV_SIMT_VEC_T256_1X1_F16: return "conv_gemm_simt_vec_t256_1x1_f16";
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
        case S_CONV_PATCH_C4_T128_F16: return "conv_gemm_patch_c4_t128_f16";
        case S_CONV_PATCH_C4_T128_VEC_F16: return "conv_gemm_patch_c4_t128_vec_f16";
        case S_CONV_PATCH_C4_T256_F16: return "conv_gemm_patch_c4_t256_f16";
        case S_CONV_PATCH_C4_T256_VEC_F16: return "conv_gemm_patch_c4_t256_vec_f16";
        case S_CONV_PATCH_C16_T128_F16: return "conv_gemm_patch_c16_t128_f16";
        case S_CONV_PATCH_C16_T128_VEC_F16: return "conv_gemm_patch_c16_t128_vec_f16";
        case S_CONV_PATCH_C16_T256_F16: return "conv_gemm_patch_c16_t256_f16";
        case S_CONV_PATCH_C16_T256_VEC_F16: return "conv_gemm_patch_c16_t256_vec_f16";
        case S_CONV_PATCH_S2_C4_T128_F16: return "conv_gemm_patch_s2_c4_t128_f16";
        case S_CONV_PATCH_S2_C4_T128_VEC_F16: return "conv_gemm_patch_s2_c4_t128_vec_f16";
        case S_CONV_PATCH_S2_C4_T256_F16: return "conv_gemm_patch_s2_c4_t256_f16";
        case S_CONV_PATCH_S2_C4_T256_VEC_F16: return "conv_gemm_patch_s2_c4_t256_vec_f16";
        case S_CONV_PATCH_S2_C16_T128_F16: return "conv_gemm_patch_s2_c16_t128_f16";
        case S_CONV_PATCH_S2_C16_T128_VEC_F16: return "conv_gemm_patch_s2_c16_t128_vec_f16";
        case S_CONV_PATCH_S2_C16_T256_F16: return "conv_gemm_patch_s2_c16_t256_f16";
        case S_CONV_PATCH_S2_C16_T256_VEC_F16: return "conv_gemm_patch_s2_c16_t256_vec_f16";
        case S_CONV_WINO_IN: return "conv_wino_in";
        case S_CONV_WINO_IN16: return "conv_wino_in16";
        case S_CONV_WINO_IN23: return "conv_wino_in23";
        case S_CONV_WINO_GEMM64: return "conv_wino_gemm64";
        case S_CONV_WINO_GEMM32: return "conv_wino_gemm32";
        case S_CONV_WINO_GEMM_M32_N64: return "conv_wino_gemm_m32_n64";
        case S_CONV_WINO_GEMM_M32_N32: return "conv_wino_gemm_m32_n32";
        case S_CONV_WINO_GEMM_CM8: return "conv_wino_gemm_cm_8x8x16";
        case S_CONV_WINO_GEMM_CM16: return "conv_wino_gemm_cm_16x16x16";
        case S_CONV_WINO_OUT: return "conv_wino_out";
        case S_CONV_WINO_OUT23: return "conv_wino_out23";
        case S_CONV_SIMT_NOGATHER: return "conv_gemm_simt_nogather";
        case S_CONV_SIMT_NOBSTAGE: return "conv_gemm_simt_nobstage";
        case S_QUANT_RANGE: return "range_i8";
        case S_QUANT_FINALIZE: return "range_finalize_i8";
        case S_QUANT_PACK: return "pack_quantize_i8";
        case S_CONV_I8: return "conv_i8";
        case S_CONV_I8_SLOW: return "conv_i8_slow";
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
        case S_FP16_PROBE: return "fp16_probe";
        default: return "?";
    }
}


}  // namespace yolo
