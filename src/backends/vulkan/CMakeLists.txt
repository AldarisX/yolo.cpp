# ---------------------------------------------------------------------- Vulkan
# The SDK location comes from the environment (the LunarG installer sets VULKAN_SDK); nothing
# is baked in, so the same source tree builds on any machine that has the SDK installed.
set(YOLO_VULKAN_SDK "" CACHE PATH "Vulkan SDK root (defaults to the VULKAN_SDK environment variable)")

if(YOLO_HAS_VULKAN)
  if(NOT YOLO_VULKAN_SDK)
    set(YOLO_VULKAN_SDK "$ENV{VULKAN_SDK}")
  endif()
  if(YOLO_VULKAN_SDK)
    file(TO_CMAKE_PATH "${YOLO_VULKAN_SDK}" YOLO_VULKAN_SDK)
    string(REGEX REPLACE "/+$" "" YOLO_VULKAN_SDK "${YOLO_VULKAN_SDK}")
  endif()
  if(NOT YOLO_VULKAN_SDK)
    message(FATAL_ERROR "vulkan backend requested but the VULKAN_SDK environment variable is not set "
                        "(install the Vulkan SDK, or pass -DYOLO_VULKAN_SDK=<SDK root>)")
  endif()
  if(NOT EXISTS "${YOLO_VULKAN_SDK}/Include/vulkan/vulkan.h")
    message(FATAL_ERROR "VULKAN_SDK='${YOLO_VULKAN_SDK}' does not look like a Vulkan SDK "
                        "(no Include/vulkan/vulkan.h); pass -DYOLO_VULKAN_SDK=<SDK root> to override")
  endif()
  message(STATUS "yolo.cpp: Vulkan SDK at ${YOLO_VULKAN_SDK}")
  if(WIN32)
    set(YOLO_GLSLC "${YOLO_VULKAN_SDK}/Bin/glslc.exe")
    set(YOLO_VK_LIB "${YOLO_VULKAN_SDK}/Lib/vulkan-1.lib")
  else()
    set(YOLO_GLSLC "${YOLO_VULKAN_SDK}/bin/glslc")
    set(YOLO_VK_LIB "${YOLO_VULKAN_SDK}/lib/libvulkan.so")
  endif()
  if(NOT EXISTS "${YOLO_GLSLC}")
    message(FATAL_ERROR "vulkan backend requested but glslc was not found at ${YOLO_GLSLC}")
  endif()

  set(YOLO_SPV_DIR "${CMAKE_BINARY_DIR}/spv")
  set(YOLO_VK_GEN_DIR "${CMAKE_BINARY_DIR}/gen")
  file(MAKE_DIRECTORY "${YOLO_SPV_DIR}")
  file(MAKE_DIRECTORY "${YOLO_VK_GEN_DIR}")

  # shaders built for both storage widths, plus the cooperative-matrix variant (fp16 only)
  set(YOLO_VK_PAIRED_SHADERS
      conv_gemm_simt conv_dw conv_dw_k3s1 elem1 elem2 maxpool upsample copy_blk transpose softmax matmul
      range_i8 pack_quantize_i8)
  set(YOLO_SPV_FILES "")
  foreach(shader ${YOLO_VK_PAIRED_SHADERS})
    foreach(fp16 0 1)
      if(fp16)
        set(sfx "f16")
      else()
        set(sfx "f32")
      endif()
      set(spv "${YOLO_SPV_DIR}/${shader}_${sfx}.spv")
      add_custom_command(
        OUTPUT "${spv}"
        COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=${fp16}" "-DUSE_FP16_SHARED=${fp16}"
                -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/${shader}.comp"
        DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/${shader}.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
        COMMENT "glslc ${shader} (USE_FP16=${fp16})"
        VERBATIM)
      list(APPEND YOLO_SPV_FILES "${spv}")
    endforeach()
  endforeach()
  add_custom_command(
    OUTPUT "${YOLO_SPV_DIR}/range_finalize_i8.spv"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O
            -o "${YOLO_SPV_DIR}/range_finalize_i8.spv"
            "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/range_finalize_i8.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/range_finalize_i8.comp"
    COMMENT "glslc range_finalize_i8"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_DIR}/range_finalize_i8.spv")
  # Integer convolution: accelerated packed-dot variant plus the portable integer fallback.
  foreach(spec IN ITEMS "conv_i8;1" "conv_i8_slow;0")
    list(GET spec 0 i8tag)
    list(GET spec 1 i8dot)
    foreach(fp16 0 1)
      if(fp16)
        set(sfx "f16")
      else()
        set(sfx "f32")
      endif()
      set(spv "${YOLO_SPV_DIR}/${i8tag}_${sfx}.spv")
      add_custom_command(
        OUTPUT "${spv}"
        COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=${fp16}" "-DUSE_I8_DOT=${i8dot}"
                -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_i8.comp"
        DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_i8.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
        COMMENT "glslc ${i8tag} (USE_FP16=${fp16}, USE_I8_DOT=${i8dot})"
        VERBATIM)
      list(APPEND YOLO_SPV_FILES "${spv}")
    endforeach()
  endforeach()
  # Attribution experiments (YOLO_VK_EXP=1/2): the same conv kernel with one staging
  # pass replaced by a constant. Results are wrong on purpose; only the timing matters.
  foreach(def IN ITEMS CONV_NOGATHER CONV_NOBSTAGE)
    if(def STREQUAL "CONV_NOGATHER")
      set(ab_blob "conv_gemm_simt_conv_nogather_f32")
    else()
      set(ab_blob "conv_gemm_simt_conv_nobstage_f32")
    endif()
    set(spv "${YOLO_SPV_DIR}/${ab_blob}.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-D${def}=1"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc attribution variant ${def}" VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  # The fused SPPF max-pool chain is scheduled by device class. Integrated GPUs use 128
  # lanes (two native Wave64 groups on the current AMD target) and discrete GPUs keep 256
  # lanes in flight; both are full-subgroup workgroup sizes on the devices tested here.
  foreach(threads IN ITEMS 64 128 256)
    foreach(fp16 0 1)
      if(fp16)
        set(sfx "f16")
      else()
        set(sfx "f32")
      endif()
      set(spv "${YOLO_SPV_DIR}/maxpool_chain_t${threads}_${sfx}.spv")
      add_custom_command(
        OUTPUT "${spv}"
        COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=${fp16}" "-DCHAIN_THREADS=${threads}"
                -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/maxpool_chain.comp"
        DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/maxpool_chain.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
        COMMENT "glslc maxpool_chain t${threads} (USE_FP16=${fp16})"
        VERBATIM)
      list(APPEND YOLO_SPV_FILES "${spv}")
    endforeach()
  endforeach()
  foreach(fp16 0 1)
    if(fp16)
      set(sfx "f16")
    else()
      set(sfx "f32")
    endif()
    set(spv "${YOLO_SPV_DIR}/matmul32_${sfx}.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=${fp16}" "-DMATMUL_TILE=32"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/matmul.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/matmul.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc matmul tile=32 (USE_FP16=${fp16})"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  set(YOLO_SPV_MATMUL32_HS "${YOLO_SPV_DIR}/matmul32_halfshared_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_MATMUL32_HS}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DMATMUL_TILE=32" "-DMATMUL_F16_SHARED=1"
            -o "${YOLO_SPV_MATMUL32_HS}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/matmul.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/matmul.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc matmul tile=32 half shared (USE_FP16=1)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_MATMUL32_HS}")
  set(YOLO_SPV_MATMUL32_TB "${YOLO_SPV_DIR}/matmul32_tb_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_MATMUL32_TB}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O
            -o "${YOLO_SPV_MATMUL32_TB}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/matmul32_tb.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/matmul32_tb.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc matmul tile=32 transposed B"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_MATMUL32_TB}")
  foreach(spec IN ITEMS "4;128;0" "4;128;1" "4;256;0" "4;256;1"
                         "16;128;0" "16;128;1" "16;256;0" "16;256;1")
    list(GET spec 0 chb)
    list(GET spec 1 threads)
    list(GET spec 2 vec_store)
    if(vec_store)
      set(vec_tag "_vec")
    else()
      set(vec_tag "")
    endif()
    set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_c${chb}_t${threads}${vec_tag}_f16acc_f16.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1"
              "-DCONV_PATCH_CHB=${chb}" "-DCONV_PATCH_THREADS=${threads}"
              "-DCONV_PATCH_VEC_STORE=${vec_store}"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv patch chb${chb} t${threads} vec${vec_store} (packed fp16 accumulate)"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  foreach(spec IN ITEMS "4;128;0" "4;128;1" "4;256;0" "4;256;1"
                         "16;128;0" "16;128;1" "16;256;0" "16;256;1")
    list(GET spec 0 chb)
    list(GET spec 1 threads)
    list(GET spec 2 vec_store)
    if(vec_store)
      set(vec_tag "_vec")
    else()
      set(vec_tag "")
    endif()
    set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_s2_c${chb}_t${threads}${vec_tag}_f16acc_f16.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1"
              "-DCONV_PATCH_STRIDE=2" "-DCONV_PATCH_CHB=${chb}" "-DCONV_PATCH_THREADS=${threads}"
              "-DCONV_PATCH_VEC_STORE=${vec_store}"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv patch s2 chb${chb} t${threads} vec${vec_store} (packed fp16 accumulate)"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  foreach(fp16 0 1)
    if(fp16)
      set(sfx "f16")
    else()
      set(sfx "f32")
    endif()
    set(spv "${YOLO_SPV_DIR}/upsample_vec4_${sfx}.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=${fp16}" "-DUPSAMPLE_VEC4=1"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/upsample.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/upsample.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc upsample vec4 (USE_FP16=${fp16})"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  foreach(fp16 0 1)
    if(fp16)
      set(sfx "f16")
    else()
      set(sfx "f32")
    endif()
    set(spv "${YOLO_SPV_DIR}/softmax_sg_${sfx}.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=${fp16}" "-DSOFTMAX_SUBGROUP=1"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/softmax.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/softmax.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc softmax subgroup (USE_FP16=${fp16})"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  foreach(fp16 0 1)
    if(fp16)
      set(sfx "f16")
    else()
      set(sfx "f32")
    endif()
    set(spv "${YOLO_SPV_DIR}/conv_dw_vec4_${sfx}.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=${fp16}" "-DDW_VEC4=1"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_dw.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_dw.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv_dw vec4 (USE_FP16=${fp16})"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  foreach(fp16 0 1)
    if(fp16)
      set(sfx "f16")
    else()
      set(sfx "f32")
    endif()
    set(spv "${YOLO_SPV_DIR}/maxpool_vec4_${sfx}.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=${fp16}" "-DMAXPOOL_VEC4=1"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/maxpool.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/maxpool.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc maxpool vec4 (USE_FP16=${fp16})"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  set(YOLO_SPV_SIMT_T64_1X1_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_t64_1x1_f16acc_f16.spv")
  add_custom_command(OUTPUT "${YOLO_SPV_SIMT_T64_1X1_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_TILE_N=32" "-DCONV_THREADS=64" "-DCONV_DIRECT_A=1"
            -o "${YOLO_SPV_SIMT_T64_1X1_F16ACC}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv 1x1 t64 f16acc" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T64_1X1_F16ACC}")
  set(YOLO_SPV_SIMT_T64_1X1_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_t64_1x1_f32.spv")
  add_custom_command(OUTPUT "${YOLO_SPV_SIMT_T64_1X1_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=64" "-DCONV_DIRECT_A=1"
            -o "${YOLO_SPV_SIMT_T64_1X1_F32}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv 1x1 t64 f32" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T64_1X1_F32}")
  set(YOLO_SPV_SIMT_T128_1X1_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_t128_1x1_f16acc_f16.spv")
  add_custom_command(OUTPUT "${YOLO_SPV_SIMT_T128_1X1_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_THREADS=128" "-DCONV_DIRECT_A=1"
            -o "${YOLO_SPV_SIMT_T128_1X1_F16ACC}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv 1x1 t128 f16acc" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T128_1X1_F16ACC}")
  set(YOLO_SPV_SIMT_T128_1X1_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_t128_1x1_f32.spv")
  add_custom_command(OUTPUT "${YOLO_SPV_SIMT_T128_1X1_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_THREADS=128" "-DCONV_DIRECT_A=1"
            -o "${YOLO_SPV_SIMT_T128_1X1_F32}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv 1x1 t128 f32" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T128_1X1_F32}")
  set(YOLO_SPV_SIMT_T256_1X1_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_t256_1x1_f16acc_f16.spv")
  add_custom_command(OUTPUT "${YOLO_SPV_SIMT_T256_1X1_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_DIRECT_A=1"
            -o "${YOLO_SPV_SIMT_T256_1X1_F16ACC}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv 1x1 t256 f16acc" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T256_1X1_F16ACC}")
  set(YOLO_SPV_SIMT_T256_1X1_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_t256_1x1_f32.spv")
  add_custom_command(OUTPUT "${YOLO_SPV_SIMT_T256_1X1_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_DIRECT_A=1"
            -o "${YOLO_SPV_SIMT_T256_1X1_F32}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv 1x1 t256 f32" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T256_1X1_F32}")
  foreach(threads IN ITEMS 128 256)
    set(vec_f16 "${YOLO_SPV_DIR}/conv_gemm_simt_vec_t${threads}_f16acc_f16.spv")
    add_custom_command(OUTPUT "${vec_f16}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_THREADS=${threads}" "-DCONV_VEC_STORE=1"
              -o "${vec_f16}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv vec store t${threads} f16acc" VERBATIM)
    list(APPEND YOLO_SPV_FILES "${vec_f16}")
    set(vec_f32 "${YOLO_SPV_DIR}/conv_gemm_simt_vec_t${threads}_f32.spv")
    add_custom_command(OUTPUT "${vec_f32}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_THREADS=${threads}" "-DCONV_VEC_STORE=1"
              -o "${vec_f32}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv vec store t${threads} f32" VERBATIM)
    list(APPEND YOLO_SPV_FILES "${vec_f32}")
  endforeach()
  foreach(spec IN ITEMS "64;32" "128;64" "256;64")
    list(GET spec 0 threads)
    list(GET spec 1 tile_n)
    set(vec_f16 "${YOLO_SPV_DIR}/conv_gemm_simt_vec_t${threads}_1x1_f16acc_f16.spv")
    add_custom_command(OUTPUT "${vec_f16}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1"
              "-DCONV_TILE_N=${tile_n}" "-DCONV_THREADS=${threads}" "-DCONV_DIRECT_A=1" "-DCONV_VEC_STORE=1"
              -o "${vec_f16}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv vec store 1x1 t${threads} f16acc" VERBATIM)
    list(APPEND YOLO_SPV_FILES "${vec_f16}")
    set(vec_f32 "${YOLO_SPV_DIR}/conv_gemm_simt_vec_t${threads}_1x1_f32.spv")
    add_custom_command(OUTPUT "${vec_f32}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0"
              "-DCONV_TILE_N=${tile_n}" "-DCONV_THREADS=${threads}" "-DCONV_DIRECT_A=1" "-DCONV_VEC_STORE=1"
              -o "${vec_f32}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv vec store 1x1 t${threads} f32" VERBATIM)
    list(APPEND YOLO_SPV_FILES "${vec_f32}")
  endforeach()
  foreach(elem_threads 128 512)
    foreach(fp16 0 1)
      if(fp16)
        set(sfx "f16")
      else()
        set(sfx "f32")
      endif()
      set(spv "${YOLO_SPV_DIR}/elem2_${elem_threads}_${sfx}.spv")
      add_custom_command(
        OUTPUT "${spv}"
        COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=${fp16}" "-DELEM2_THREADS=${elem_threads}"
                -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/elem2.comp"
        DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/elem2.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
        COMMENT "glslc elem2 threads=${elem_threads} (USE_FP16=${fp16})"
        VERBATIM)
      list(APPEND YOLO_SPV_FILES "${spv}")
    endforeach()
  endforeach()
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_c4_t128_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" "-DCONV_PATCH_CHB=4" "-DCONV_PATCH_THREADS=128" "-DCONV_PATCH_VEC_STORE=0"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch chb4 t128 vec0 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_c4_t128_vec_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" "-DCONV_PATCH_CHB=4" "-DCONV_PATCH_THREADS=128" "-DCONV_PATCH_VEC_STORE=1"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch chb4 t128 vec1 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_c4_t256_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" "-DCONV_PATCH_CHB=4" "-DCONV_PATCH_THREADS=256" "-DCONV_PATCH_VEC_STORE=0"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch chb4 t256 vec0 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_c4_t256_vec_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" "-DCONV_PATCH_CHB=4" "-DCONV_PATCH_THREADS=256" "-DCONV_PATCH_VEC_STORE=1"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch chb4 t256 vec1 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_c16_t128_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" "-DCONV_PATCH_CHB=16" "-DCONV_PATCH_THREADS=128" "-DCONV_PATCH_VEC_STORE=0"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch chb16 t128 vec0 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_c16_t128_vec_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" "-DCONV_PATCH_CHB=16" "-DCONV_PATCH_THREADS=128" "-DCONV_PATCH_VEC_STORE=1"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch chb16 t128 vec1 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_c16_t256_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" "-DCONV_PATCH_CHB=16" "-DCONV_PATCH_THREADS=256" "-DCONV_PATCH_VEC_STORE=0"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch chb16 t256 vec0 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_c16_t256_vec_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" "-DCONV_PATCH_CHB=16" "-DCONV_PATCH_THREADS=256" "-DCONV_PATCH_VEC_STORE=1"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch chb16 t256 vec1 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_s2_c4_t128_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" -DCONV_PATCH_STRIDE=2 "-DCONV_PATCH_CHB=4" "-DCONV_PATCH_THREADS=128" "-DCONV_PATCH_VEC_STORE=0"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch s2 chb4 t128 vec0 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_s2_c4_t128_vec_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" -DCONV_PATCH_STRIDE=2 "-DCONV_PATCH_CHB=4" "-DCONV_PATCH_THREADS=128" "-DCONV_PATCH_VEC_STORE=1"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch s2 chb4 t128 vec1 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_s2_c4_t256_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" -DCONV_PATCH_STRIDE=2 "-DCONV_PATCH_CHB=4" "-DCONV_PATCH_THREADS=256" "-DCONV_PATCH_VEC_STORE=0"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch s2 chb4 t256 vec0 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_s2_c4_t256_vec_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" -DCONV_PATCH_STRIDE=2 "-DCONV_PATCH_CHB=4" "-DCONV_PATCH_THREADS=256" "-DCONV_PATCH_VEC_STORE=1"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch s2 chb4 t256 vec1 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_s2_c16_t128_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" -DCONV_PATCH_STRIDE=2 "-DCONV_PATCH_CHB=16" "-DCONV_PATCH_THREADS=128" "-DCONV_PATCH_VEC_STORE=0"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch s2 chb16 t128 vec0 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_s2_c16_t128_vec_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" -DCONV_PATCH_STRIDE=2 "-DCONV_PATCH_CHB=16" "-DCONV_PATCH_THREADS=128" "-DCONV_PATCH_VEC_STORE=1"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch s2 chb16 t128 vec1 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_s2_c16_t256_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" -DCONV_PATCH_STRIDE=2 "-DCONV_PATCH_CHB=16" "-DCONV_PATCH_THREADS=256" "-DCONV_PATCH_VEC_STORE=0"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch s2 chb16 t256 vec0 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(spv "${YOLO_SPV_DIR}/conv_gemm_patch_s2_c16_t256_vec_f16.spv")
  add_custom_command(OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_F16_ACC=0" -DCONV_PATCH_STRIDE=2 "-DCONV_PATCH_CHB=16" "-DCONV_PATCH_THREADS=256" "-DCONV_PATCH_VEC_STORE=1"
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_patch.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl" COMMENT "glslc conv patch s2 chb16 t256 vec1 (fp16 storage fp32 acc)" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  # FP16 storage with fp32 accumulation (USE_F16_ACC=0): direct-A 1x1 and vec-store variants.
  foreach(spec IN ITEMS "64;32" "128;64" "256;64")
    list(GET spec 0 threads)
    list(GET spec 1 tile_n)
    set(spv "${YOLO_SPV_DIR}/conv_gemm_simt_t${threads}_1x1_f16.spv")
    add_custom_command(OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0"
              "-DCONV_TILE_N=${tile_n}" "-DCONV_THREADS=${threads}" "-DCONV_DIRECT_A=1"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv 1x1 t${threads} f16 storage fp32 acc" VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
    set(spv "${YOLO_SPV_DIR}/conv_gemm_simt_vec_t${threads}_1x1_f16.spv")
    add_custom_command(OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0"
              "-DCONV_TILE_N=${tile_n}" "-DCONV_THREADS=${threads}" "-DCONV_DIRECT_A=1" "-DCONV_VEC_STORE=1"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv vec store 1x1 t${threads} f16 storage fp32 acc" VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  foreach(threads IN ITEMS 128 256)
    set(spv "${YOLO_SPV_DIR}/conv_gemm_simt_vec_t${threads}_f16.spv")
    add_custom_command(OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0"
              "-DCONV_THREADS=${threads}" "-DCONV_VEC_STORE=1"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv vec store t${threads} f16 storage fp32 acc" VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  set(YOLO_SPV_SIMT_F32SHARED "${YOLO_SPV_DIR}/conv_gemm_simt_f32shared_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_F32SHARED}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=0"
            -o "${YOLO_SPV_SIMT_F32SHARED}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt (fp16 storage, fp32 shared A/B)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_F32SHARED}")

  set(YOLO_SPV_SIMT_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1"
            -o "${YOLO_SPV_SIMT_F16ACC}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt (fp16 storage and packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_F16ACC}")

  set(YOLO_SPV_SIMT_T128_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_t128_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_T128_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_THREADS=128"
            -o "${YOLO_SPV_SIMT_T128_F16ACC}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt 64x64 threads=128 (packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T128_F16ACC}")
  set(YOLO_SPV_SIMT_N32_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_n32_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_TILE_N=32" "-DCONV_THREADS=128"
            -o "${YOLO_SPV_SIMT_N32_F16ACC}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt narrow 64x32 (packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_F16ACC}")

  set(YOLO_SPV_SIMT_T128_BK32_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_t128_bk32_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_T128_BK32_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_THREADS=128" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_T128_BK32_F16ACC}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt 64x64 threads=128 BK=32 (packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T128_BK32_F16ACC}")
  set(YOLO_SPV_SIMT_T128_F16 "${YOLO_SPV_DIR}/conv_gemm_simt_t128_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_T128_F16}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0" "-DCONV_THREADS=128"
            -o "${YOLO_SPV_SIMT_T128_F16}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt 64x64 threads=128 (fp16 storage, fp32 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T128_F16}")

  set(YOLO_SPV_SIMT_T128_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_t128_f32.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_T128_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_THREADS=128"
            -o "${YOLO_SPV_SIMT_T128_F32}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt 64x64 threads=128 (fp32)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T128_F32}")
  set(YOLO_SPV_SIMT_N32_T64_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_n32_t64_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_T64_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_TILE_N=32" "-DCONV_THREADS=64"
            -o "${YOLO_SPV_SIMT_N32_T64_F16ACC}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt narrow 64x32 threads=64 (packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_T64_F16ACC}")
  set(YOLO_SPV_SIMT_N32_T64_F16 "${YOLO_SPV_DIR}/conv_gemm_simt_n32_t64_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_T64_F16}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=64"
            -o "${YOLO_SPV_SIMT_N32_T64_F16}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt narrow 64x32 threads=64 (fp16 storage, fp32 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_T64_F16}")

  set(YOLO_SPV_SIMT_N32_T64_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_n32_t64_f32.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_T64_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=64"
            -o "${YOLO_SPV_SIMT_N32_T64_F32}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt narrow 64x32 threads=64 (fp32)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_T64_F32}")
  set(YOLO_SPV_SIMT_N32_F16 "${YOLO_SPV_DIR}/conv_gemm_simt_n32_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_F16}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=128"
            -o "${YOLO_SPV_SIMT_N32_F16}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt narrow 64x32 (fp16 storage, fp32 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_F16}")

  set(YOLO_SPV_SIMT_N32_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_n32_f32.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=128"
            -o "${YOLO_SPV_SIMT_N32_F32}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt narrow 64x32 (fp32)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_F32}")

  set(YOLO_SPV_SIMT_N32_BK32_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_n32_bk32_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_BK32_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_TILE_N=32" "-DCONV_THREADS=128" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_N32_BK32_F16ACC}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt narrow 64x32 BK=32 (packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_BK32_F16ACC}")

  set(YOLO_SPV_SIMT_N32_BK32_F16 "${YOLO_SPV_DIR}/conv_gemm_simt_n32_bk32_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_BK32_F16}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=128" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_N32_BK32_F16}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt narrow 64x32 BK=32 (fp16 storage, fp32 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_BK32_F16}")

  set(YOLO_SPV_SIMT_N32_BK32_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_n32_bk32_f32.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_BK32_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=128" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_N32_BK32_F32}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt narrow 64x32 BK=32 (fp32)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_BK32_F32}")
  set(YOLO_SPV_SIMT_BK32_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_bk32_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_BK32_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_BK32_F16ACC}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt BK=32 (packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_BK32_F16ACC}")

  set(YOLO_SPV_SIMT_BK32_F16 "${YOLO_SPV_DIR}/conv_gemm_simt_bk32_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_BK32_F16}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_BK32_F16}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt BK=32 (fp16 storage, fp32 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_BK32_F16}")

  set(YOLO_SPV_SIMT_BK32_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_bk32_f32.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_BK32_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_BK32_F32}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_simt BK=32 (fp32)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_BK32_F32}")
  # Follow llama.cpp and keep spirv-opt away from the cooperative-matrix shaders.
  # Each tile is a complete block schedule from the llama.cpp-style OC x NPQ table.
  set(YOLO_SPV_CM "${YOLO_SPV_DIR}/conv_gemm_cm_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_CM}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3
            "-DCONV_CM_OC=64" "-DCONV_CM_PQ=128" "-DCONV_CM_WM=32" "-DCONV_CM_WN=32"
            -o "${YOLO_SPV_CM}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_cm.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_cm.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_gemm_cm 64x128 (KHR cooperative matrix, f16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_CM}")

  foreach(spec IN ITEMS "32x256;32;256;32;32" "128x128;128;128;32;64" "256x128;256;128;64;64")
    list(GET spec 0 tag)
    list(GET spec 1 oc)
    list(GET spec 2 pq)
    list(GET spec 3 wm)
    list(GET spec 4 wn)
    set(spv "${YOLO_SPV_DIR}/conv_gemm_cm_${tag}_f16.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3
              "-DCONV_CM_OC=${oc}" "-DCONV_CM_PQ=${pq}" "-DCONV_CM_WM=${wm}" "-DCONV_CM_WN=${wn}"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_cm.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_cm.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv_gemm_cm ${tag} (KHR cooperative matrix, f16 accumulate)"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()

  # SIMT OC x NPQ schedule table. The 64x64 family above remains the safe fallback.
  foreach(spec IN ITEMS "32x256;256;32" "64x128;128;64" "128x128;128;128" "256x128;128;256")
    list(GET spec 0 tag)
    list(GET spec 1 tm)
    list(GET spec 2 tn)
    set(spv "${YOLO_SPV_DIR}/conv_gemm_simt_${tag}_f16acc_f16.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O
              "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1"
              "-DCONV_TILE_M=${tm}" "-DCONV_TILE_N=${tn}" "-DCONV_THREADS=256"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv_gemm_simt ${tag} (packed fp16 accumulate)"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
    if(NOT tag STREQUAL "256x128")
      set(spv "${YOLO_SPV_DIR}/conv_gemm_simt_${tag}_f32.spv")
      add_custom_command(
        OUTPUT "${spv}"
        COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O
                "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0"
                "-DCONV_TILE_M=${tm}" "-DCONV_TILE_N=${tn}" "-DCONV_THREADS=256"
                -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp"
        DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_gemm_simt.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
        COMMENT "glslc conv_gemm_simt ${tag} (fp32)"
        VERBATIM)
      list(APPEND YOLO_SPV_FILES "${spv}")
    endif()
  endforeach()
  # Winograd F(4,3): input transform, batched plane GEMM (BN=64 and narrow BN=32), output
  # transform. All are fp16-storage kernels with fp32 arithmetic inside the transforms/GEMM.
  # F(2,3) reuses the same fp32 GEMM with P=16 and has its own input/output transforms.
  foreach(spec IN ITEMS "in;conv_wino_in.comp;" "gemm64;conv_wino_gemm.comp;-DWINO_BN=64"
                         "gemm32;conv_wino_gemm.comp;-DWINO_BN=32" "out;conv_wino_out.comp;")
    list(GET spec 0 tag)
    list(GET spec 1 src)
    list(GET spec 2 def)
    set(spv "${YOLO_SPV_DIR}/conv_wino_${tag}_f16.spv")
    set(cmd "${YOLO_GLSLC}" --target-env=vulkan1.3 -O)
    if(def)
      list(APPEND cmd "${def}")
    endif()
    list(APPEND cmd -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/${src}")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND ${cmd}
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/${src}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv_wino_${tag} (F(4,3), fp16 storage)"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  # Winograd F(2,3) transforms: 4x4 input tile -> 2x2 output tile, 16 pointwise planes.
  foreach(spec IN ITEMS "in23;conv_wino_in23.comp;" "out23;conv_wino_out23.comp;")
    list(GET spec 0 tag)
    list(GET spec 1 src)
    set(spv "${YOLO_SPV_DIR}/conv_wino_${tag}_f16.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/${src}"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/${src}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv_wino_${tag} (F(2,3), fp16 storage)"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  # fp16-V input transform for the cooperative-matrix Winograd GEMM.
  add_custom_command(
    OUTPUT "${YOLO_SPV_DIR}/conv_wino_in16_f16.spv"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DWINO_V16=1"
            -o "${YOLO_SPV_DIR}/conv_wino_in16_f16.spv"
            "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_wino_in.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_wino_in.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
    COMMENT "glslc conv_wino_in16 (fp16 transformed input)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_DIR}/conv_wino_in16_f16.spv")
  # Cooperative-matrix Winograd GEMM variants: Intel 8x8x16 and AMD/NVIDIA 16x16x16,
  # both with fp32 accumulation.
  foreach(spec IN ITEMS "8x8x16;-DCM_M=8;-DCM_N=8;-DCM_K=16" "16x16x16;-DCM_M=16;-DCM_N=16;-DCM_K=16")
    list(GET spec 0 tag)
    list(GET spec 1 d1)
    list(GET spec 2 d2)
    list(GET spec 3 d3)
    set(spv "${YOLO_SPV_DIR}/conv_wino_gemm_cm_${tag}_f16.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "${d1}" "${d2}" "${d3}"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_wino_gemm_cm.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_wino_gemm_cm.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv_wino_gemm_cm ${tag} (f32 accumulate)"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  # Narrow-M GEMM variants for small tile counts (20x20 feature maps give T=25; BM=64 would
  # leave 39 of 64 M rows idle). Selected automatically when T <= 32.
  foreach(spec IN ITEMS "m32_n64;-DWINO_BM=32;-DWINO_BN=64" "m32_n32;-DWINO_BM=32;-DWINO_BN=32")
    list(GET spec 0 tag)
    list(GET spec 1 d1)
    list(GET spec 2 d2)
    set(spv "${YOLO_SPV_DIR}/conv_wino_${tag}_f16.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "${d1}" "${d2}"
              -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_wino_gemm.comp"
      DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/conv_wino_gemm.comp" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_rne.glsl"
      COMMENT "glslc conv_wino_${tag} (F(4,3), narrow-M GEMM)"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  # Device capability probe: test whether the default OpFConvert is already RNE.
  set(spv "${YOLO_SPV_DIR}/fp16_probe_f16.spv")
  add_custom_command(
    OUTPUT "${spv}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O
            -o "${spv}" "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_probe.comp"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/fp16_probe.comp"
    COMMENT "glslc fp16 capability probe"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${spv}")
  set(YOLO_VK_HEADER "${YOLO_VK_GEN_DIR}/spv_shaders.h")
  add_custom_command(
    OUTPUT "${YOLO_VK_HEADER}"
    COMMAND ${CMAKE_COMMAND} "-DSPV_DIR=${YOLO_SPV_DIR}" "-DOUT=${YOLO_VK_HEADER}"
            -P "${CMAKE_SOURCE_DIR}/tools/gen_spv_header.cmake"
    DEPENDS ${YOLO_SPV_FILES} "${CMAKE_SOURCE_DIR}/tools/gen_spv_header.cmake"
    COMMENT "embedding SPIR-V blobs into spv_shaders.h"
    VERBATIM)

  list(APPEND YOLO_VK_SOURCES src/backends/vulkan/vulkan_backend.cpp src/backends/vulkan/vulkan_device.cpp src/backends/vulkan/vulkan_context.cpp src/backends/vulkan/vulkan_pipeline.cpp src/backends/vulkan/vulkan_plan.cpp src/backends/vulkan/vulkan_conv.cpp src/backends/vulkan/vulkan_wino.cpp src/backends/vulkan/vulkan_ops.cpp src/backends/vulkan/vulkan_exec.cpp src/backends/vulkan/vulkan_i8.cpp "${YOLO_VK_HEADER}")
endif()


set(_yolo_vk_files
  ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_backend.cpp ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_device.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_context.cpp ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_pipeline.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_plan.cpp ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_conv.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_wino.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_ops.cpp ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_exec.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_i8.cpp)
# The glslc rules and gen_spv_header custom command live in this subdirectory; attach them
# to an explicit target so yolo_core (defined in the parent directory) waits for the
# generated header before compiling any Vulkan source.
add_custom_target(yolo_vulkan_spv DEPENDS ${YOLO_VK_HEADER} ${YOLO_SPV_FILES})
add_dependencies(yolo_core yolo_vulkan_spv)
target_sources(yolo_core PRIVATE ${_yolo_vk_files})
if(YOLO_ARCH_X86)
  if(MSVC)
    set_source_files_properties(${_yolo_vk_files} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(${_yolo_vk_files} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()
target_include_directories(yolo_core PUBLIC "${YOLO_VULKAN_SDK}/Include" "${YOLO_VK_GEN_DIR}")
target_compile_definitions(yolo_core PUBLIC YOLO_VULKAN)
target_link_libraries(yolo_core PUBLIC "${YOLO_VK_LIB}")

# capability probe: enumerates every device and prints the extension/feature matrix the
# backend depends on (cooperative matrix shapes, fp16, subgroup rotate, memory priority)
add_executable(vkprobe ${CMAKE_SOURCE_DIR}/tools/vkprobe.cpp)
target_include_directories(vkprobe PRIVATE "${YOLO_VULKAN_SDK}/Include")
target_link_libraries(vkprobe PRIVATE "${YOLO_VK_LIB}")
