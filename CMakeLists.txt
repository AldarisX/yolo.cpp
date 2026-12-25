cmake_minimum_required(VERSION 3.20)
project(yolo_cpp C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
  add_compile_options(/EHsc /W3 /utf-8 /MP /bigobj)
  add_compile_options($<$<CONFIG:Release>:/O2>)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  add_compile_options(-O3 -Wall -Wextra -Wno-unused-parameter)
endif()

# -------------------------------------------------------------------- architecture
#
# The CPU backend ships one kernel set per architecture: x86 (SSE4.2 / AVX2 / AVX-512,
# runtime dispatched) and AArch64 (NEON + FEAT_FP16, minimum target Cortex-A55). The AArch64
# objects may contain FP16 arithmetic instructions; the default build never uses -march=native.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
  set(YOLO_ARCH_X86 ON)
  set(YOLO_ARCH_ARM64 OFF)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(YOLO_ARCH_X86 OFF)
  set(YOLO_ARCH_ARM64 ON)
else()
  message(FATAL_ERROR "yolo.cpp: unsupported CPU architecture '${CMAKE_SYSTEM_PROCESSOR}' "
                      "(supported: x86_64, aarch64)")
endif()
if(YOLO_ARCH_ARM64)
  # Minimum AArch64 target is Cortex-A55: Armv8.2-A with FEAT_FP16 vector arithmetic. The
  # instruction-set floor stays at armv8.2-a+fp16 (no dotprod/RDM requirement yet) while the
  # scheduler is tuned for A55. Toolchains that reject the flags (e.g. MSVC) still build; the
  # fp16-accumulate kernels fall back to the fp32-accumulate ones in that case.
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=armv8.2-a+fp16" YOLO_ARM_FP16_FLAG_OK)
  if(YOLO_ARM_FP16_FLAG_OK)
    add_compile_options(-march=armv8.2-a+fp16)
  endif()
  check_cxx_compiler_flag("-mtune=cortex-a55" YOLO_ARM_TUNE_A55_OK)
  if(YOLO_ARM_TUNE_A55_OK)
    add_compile_options(-mtune=cortex-a55)
  endif()
endif()

# ---------------------------------------------------------------------- backends
#
# One knob picks what goes into the binary, the way llama.cpp does it:
#
#   cmake -S . -B build                                  # cpu only
#   cmake -S . -B build -DYOLO_BACKENDS=vulkan           # cpu + vulkan
#   cmake -S . -B build -DYOLO_BACKENDS=hip              # cpu + hip
#   cmake -S . -B build -DYOLO_BACKENDS=vulkan,hip       # all three
#
# The CPU backend is always built: it is the reference `--compare` runs against and the
# fallback for every device that is not there at runtime. ";" also works as a separator but
# needs quoting in PowerShell, so "," and "+" are accepted as well.
set(YOLO_BACKENDS "cpu" CACHE STRING "Backends to compile: a subset of cpu;onednn;vulkan;hip;rknpu (cpu is always included)")
set_property(CACHE YOLO_BACKENDS PROPERTY STRINGS cpu onednn vulkan hip rknpu)

# The per-backend switches that used to be the only way in; they still work and are folded
# into YOLO_BACKENDS so old configure lines (and old CMakeCaches) keep behaving.
option(YOLO_VULKAN "Build the Vulkan backend (same as YOLO_BACKENDS+=vulkan)" OFF)
option(YOLO_HIP "Build the HIP (ROCm) backend (same as YOLO_BACKENDS+=hip)" OFF)
option(YOLO_ONEDNN "Build the oneDNN CPU backend (same as YOLO_BACKENDS+=onednn)" OFF)
option(YOLO_RKNPU "Build the RKNPU backend from AXRKNPU (same as YOLO_BACKENDS+=rknpu)" OFF)

set(_yolo_be "${YOLO_BACKENDS}")
string(REPLACE "," ";" _yolo_be "${_yolo_be}")
string(REPLACE "+" ";" _yolo_be "${_yolo_be}")
string(REPLACE " " ";" _yolo_be "${_yolo_be}")
if(YOLO_VULKAN)
  list(APPEND _yolo_be vulkan)
endif()
if(YOLO_HIP)
  list(APPEND _yolo_be hip)
endif()
if(YOLO_ONEDNN)
  list(APPEND _yolo_be onednn)
endif()
if(YOLO_RKNPU)
  list(APPEND _yolo_be rknpu)
endif()

set(YOLO_HAS_CPU ON)
set(YOLO_HAS_ONEDNN OFF)
set(YOLO_HAS_VULKAN OFF)
set(YOLO_HAS_HIP OFF)
set(YOLO_HAS_RKNPU OFF)
foreach(_be IN LISTS _yolo_be)
  string(TOLOWER "${_be}" _be)
  if(_be STREQUAL "" OR _be STREQUAL "cpu")
    # cpu is implicit
  elseif(_be STREQUAL "onednn" OR _be STREQUAL "dnnl")
    set(YOLO_HAS_ONEDNN ON)
  elseif(_be STREQUAL "vulkan" OR _be STREQUAL "vk")
    set(YOLO_HAS_VULKAN ON)
  elseif(_be STREQUAL "hip" OR _be STREQUAL "rocm" OR _be STREQUAL "gpu")
    set(YOLO_HAS_HIP ON)
  elseif(_be STREQUAL "rknpu" OR _be STREQUAL "rknn")
    set(YOLO_HAS_RKNPU ON)
  else()
    message(FATAL_ERROR "unknown backend '${_be}' in YOLO_BACKENDS "
                        "(known: cpu, onednn, vulkan, hip, rknpu)")
  endif()
endforeach()

set(YOLO_BACKEND_LIST "cpu")
if(YOLO_HAS_ONEDNN)
  list(APPEND YOLO_BACKEND_LIST "onednn")
endif()
if(YOLO_HAS_VULKAN)
  list(APPEND YOLO_BACKEND_LIST "vulkan")
endif()
if(YOLO_HAS_HIP)
  list(APPEND YOLO_BACKEND_LIST "hip")
endif()
if(YOLO_HAS_RKNPU)
  list(APPEND YOLO_BACKEND_LIST "rknpu")
endif()
string(REPLACE ";" ", " YOLO_BACKEND_LIST_STR "${YOLO_BACKEND_LIST}")
message(STATUS "yolo.cpp: building backends [${YOLO_BACKEND_LIST_STR}]")

set(YOLO_SOURCES
  src/core.cpp
  src/build_model.cpp
  src/backend_cpu.cpp
  src/cpu_dispatch.cpp
  src/image.cpp
  src/post.cpp
)
set(YOLO_ARM_KERNEL_SOURCES "")
if(YOLO_ARCH_X86)
  list(APPEND YOLO_SOURCES
    src/cpu_kernels_sse42.cpp
    src/cpu_kernels_avx2.cpp
    src/cpu_kernels_avx512.cpp
  )
elseif(YOLO_ARCH_ARM64)
  list(APPEND YOLO_ARM_KERNEL_SOURCES
    src/cpu_kernels_neon.cpp
    src/cpu_kernels_neon_fp16.cpp
  )
  list(APPEND YOLO_SOURCES ${YOLO_ARM_KERNEL_SOURCES})
endif()
if(YOLO_HAS_ONEDNN)
  list(APPEND YOLO_SOURCES src/backend_onednn.cpp)
endif()

# ---------------------------------------------------------------------- oneDNN
# YOLO_ONEDNN_SOURCE builds the supplied oneDNN tree as a subproject.
# YOLO_ONEDNN_ROOT is for an already-installed dnnl package. If neither is
# set, a sibling ../oneDNN checkout is used when present, otherwise the normal
# CMake package search decides.
set(YOLO_ONEDNN_SOURCE "" CACHE PATH "oneDNN source tree (defaults to ../oneDNN when present)")
set(YOLO_ONEDNN_ROOT "" CACHE PATH "oneDNN installation prefix")
if(YOLO_HAS_ONEDNN)
  if(NOT YOLO_ONEDNN_SOURCE)
    set(_yolo_onednn_default "${CMAKE_CURRENT_SOURCE_DIR}/../oneDNN")
    if(EXISTS "${_yolo_onednn_default}/CMakeLists.txt")
      set(YOLO_ONEDNN_SOURCE "${_yolo_onednn_default}")
    endif()
  endif()

  if(YOLO_ONEDNN_SOURCE)
    file(TO_CMAKE_PATH "${YOLO_ONEDNN_SOURCE}" YOLO_ONEDNN_SOURCE)
    if(NOT EXISTS "${YOLO_ONEDNN_SOURCE}/CMakeLists.txt")
      message(FATAL_ERROR "YOLO_ONEDNN_SOURCE=${YOLO_ONEDNN_SOURCE} has no CMakeLists.txt")
    endif()
    set(ONEDNN_LIBRARY_TYPE STATIC CACHE STRING "" FORCE)
    set(ONEDNN_BUILD_GRAPH OFF CACHE BOOL "" FORCE)
    set(ONEDNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(ONEDNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(ONEDNN_BUILD_DOC OFF CACHE BOOL "" FORCE)
    set(ONEDNN_CPU_RUNTIME OMP CACHE STRING "" FORCE)
    set(ONEDNN_X64_USE_ZEN OFF CACHE BOOL "" FORCE)
    message(STATUS "yolo.cpp: oneDNN source at ${YOLO_ONEDNN_SOURCE}")
    add_subdirectory("${YOLO_ONEDNN_SOURCE}" "${CMAKE_BINARY_DIR}/onednn" EXCLUDE_FROM_ALL)
    set(YOLO_ONEDNN_TARGET dnnl)
  else()
    if(YOLO_ONEDNN_ROOT)
      list(PREPEND CMAKE_PREFIX_PATH "${YOLO_ONEDNN_ROOT}")
    endif()
    find_package(dnnl CONFIG REQUIRED)
    set(YOLO_ONEDNN_TARGET DNNL::dnnl)
    message(STATUS "yolo.cpp: oneDNN package at ${dnnl_DIR}")
  endif()
endif()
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
      conv_gemm_simt conv_dw conv_dw_k3s1 elem1 elem2 maxpool upsample copy_blk transpose softmax matmul)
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
                -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/${shader}.comp"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/${shader}.comp"
        COMMENT "glslc ${shader} (USE_FP16=${fp16})"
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
              -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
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
                -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/maxpool_chain.comp"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/maxpool_chain.comp"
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
              -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/matmul.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/matmul.comp"
      COMMENT "glslc matmul tile=32 (USE_FP16=${fp16})"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  set(YOLO_SPV_MATMUL32_HS "${YOLO_SPV_DIR}/matmul32_halfshared_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_MATMUL32_HS}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DMATMUL_TILE=32" "-DMATMUL_F16_SHARED=1"
            -o "${YOLO_SPV_MATMUL32_HS}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/matmul.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/matmul.comp"
    COMMENT "glslc matmul tile=32 half shared (USE_FP16=1)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_MATMUL32_HS}")
  set(YOLO_SPV_MATMUL32_TB "${YOLO_SPV_DIR}/matmul32_tb_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_MATMUL32_TB}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O
            -o "${YOLO_SPV_MATMUL32_TB}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/matmul32_tb.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/matmul32_tb.comp"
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
              -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_patch.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_patch.comp"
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
              -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_patch.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_patch.comp"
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
              -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/upsample.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/upsample.comp"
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
              -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/softmax.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/softmax.comp"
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
              -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_dw.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_dw.comp"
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
              -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/maxpool.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/maxpool.comp"
      COMMENT "glslc maxpool vec4 (USE_FP16=${fp16})"
      VERBATIM)
    list(APPEND YOLO_SPV_FILES "${spv}")
  endforeach()
  set(YOLO_SPV_SIMT_T64_1X1_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_t64_1x1_f16acc_f16.spv")
  add_custom_command(OUTPUT "${YOLO_SPV_SIMT_T64_1X1_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_TILE_N=32" "-DCONV_THREADS=64" "-DCONV_DIRECT_A=1"
            -o "${YOLO_SPV_SIMT_T64_1X1_F16ACC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp" COMMENT "glslc conv 1x1 t64 f16acc" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T64_1X1_F16ACC}")
  set(YOLO_SPV_SIMT_T64_1X1_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_t64_1x1_f32.spv")
  add_custom_command(OUTPUT "${YOLO_SPV_SIMT_T64_1X1_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=64" "-DCONV_DIRECT_A=1"
            -o "${YOLO_SPV_SIMT_T64_1X1_F32}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp" COMMENT "glslc conv 1x1 t64 f32" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T64_1X1_F32}")
  set(YOLO_SPV_SIMT_T128_1X1_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_t128_1x1_f16acc_f16.spv")
  add_custom_command(OUTPUT "${YOLO_SPV_SIMT_T128_1X1_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_THREADS=128" "-DCONV_DIRECT_A=1"
            -o "${YOLO_SPV_SIMT_T128_1X1_F16ACC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp" COMMENT "glslc conv 1x1 t128 f16acc" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T128_1X1_F16ACC}")
  set(YOLO_SPV_SIMT_T128_1X1_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_t128_1x1_f32.spv")
  add_custom_command(OUTPUT "${YOLO_SPV_SIMT_T128_1X1_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_THREADS=128" "-DCONV_DIRECT_A=1"
            -o "${YOLO_SPV_SIMT_T128_1X1_F32}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp" COMMENT "glslc conv 1x1 t128 f32" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T128_1X1_F32}")
  set(YOLO_SPV_SIMT_T256_1X1_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_t256_1x1_f16acc_f16.spv")
  add_custom_command(OUTPUT "${YOLO_SPV_SIMT_T256_1X1_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_DIRECT_A=1"
            -o "${YOLO_SPV_SIMT_T256_1X1_F16ACC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp" COMMENT "glslc conv 1x1 t256 f16acc" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T256_1X1_F16ACC}")
  set(YOLO_SPV_SIMT_T256_1X1_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_t256_1x1_f32.spv")
  add_custom_command(OUTPUT "${YOLO_SPV_SIMT_T256_1X1_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_DIRECT_A=1"
            -o "${YOLO_SPV_SIMT_T256_1X1_F32}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp" COMMENT "glslc conv 1x1 t256 f32" VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T256_1X1_F32}")
  foreach(threads IN ITEMS 128 256)
    set(vec_f16 "${YOLO_SPV_DIR}/conv_gemm_simt_vec_t${threads}_f16acc_f16.spv")
    add_custom_command(OUTPUT "${vec_f16}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_THREADS=${threads}" "-DCONV_VEC_STORE=1"
              -o "${vec_f16}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp" COMMENT "glslc conv vec store t${threads} f16acc" VERBATIM)
    list(APPEND YOLO_SPV_FILES "${vec_f16}")
    set(vec_f32 "${YOLO_SPV_DIR}/conv_gemm_simt_vec_t${threads}_f32.spv")
    add_custom_command(OUTPUT "${vec_f32}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_THREADS=${threads}" "-DCONV_VEC_STORE=1"
              -o "${vec_f32}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp" COMMENT "glslc conv vec store t${threads} f32" VERBATIM)
    list(APPEND YOLO_SPV_FILES "${vec_f32}")
  endforeach()
  foreach(spec IN ITEMS "64;32" "128;64" "256;64")
    list(GET spec 0 threads)
    list(GET spec 1 tile_n)
    set(vec_f16 "${YOLO_SPV_DIR}/conv_gemm_simt_vec_t${threads}_1x1_f16acc_f16.spv")
    add_custom_command(OUTPUT "${vec_f16}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1"
              "-DCONV_TILE_N=${tile_n}" "-DCONV_THREADS=${threads}" "-DCONV_DIRECT_A=1" "-DCONV_VEC_STORE=1"
              -o "${vec_f16}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
      COMMENT "glslc conv vec store 1x1 t${threads} f16acc" VERBATIM)
    list(APPEND YOLO_SPV_FILES "${vec_f16}")
    set(vec_f32 "${YOLO_SPV_DIR}/conv_gemm_simt_vec_t${threads}_1x1_f32.spv")
    add_custom_command(OUTPUT "${vec_f32}"
      COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0"
              "-DCONV_TILE_N=${tile_n}" "-DCONV_THREADS=${threads}" "-DCONV_DIRECT_A=1" "-DCONV_VEC_STORE=1"
              -o "${vec_f32}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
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
                -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/elem2.comp"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/elem2.comp"
        COMMENT "glslc elem2 threads=${elem_threads} (USE_FP16=${fp16})"
        VERBATIM)
      list(APPEND YOLO_SPV_FILES "${spv}")
    endforeach()
  endforeach()
  set(YOLO_SPV_SIMT_F32SHARED "${YOLO_SPV_DIR}/conv_gemm_simt_f32shared_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_F32SHARED}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=0"
            -o "${YOLO_SPV_SIMT_F32SHARED}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt (fp16 storage, fp32 shared A/B)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_F32SHARED}")

  set(YOLO_SPV_SIMT_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1"
            -o "${YOLO_SPV_SIMT_F16ACC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt (fp16 storage and packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_F16ACC}")

  set(YOLO_SPV_SIMT_T128_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_t128_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_T128_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_THREADS=128"
            -o "${YOLO_SPV_SIMT_T128_F16ACC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt 64x64 threads=128 (packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T128_F16ACC}")
  set(YOLO_SPV_SIMT_N32_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_n32_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_TILE_N=32" "-DCONV_THREADS=128"
            -o "${YOLO_SPV_SIMT_N32_F16ACC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt narrow 64x32 (packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_F16ACC}")

  set(YOLO_SPV_SIMT_T128_BK32_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_t128_bk32_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_T128_BK32_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_THREADS=128" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_T128_BK32_F16ACC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt 64x64 threads=128 BK=32 (packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T128_BK32_F16ACC}")
  set(YOLO_SPV_SIMT_T128_F16 "${YOLO_SPV_DIR}/conv_gemm_simt_t128_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_T128_F16}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0" "-DCONV_THREADS=128"
            -o "${YOLO_SPV_SIMT_T128_F16}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt 64x64 threads=128 (fp16 storage, fp32 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T128_F16}")

  set(YOLO_SPV_SIMT_T128_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_t128_f32.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_T128_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_THREADS=128"
            -o "${YOLO_SPV_SIMT_T128_F32}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt 64x64 threads=128 (fp32)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_T128_F32}")
  set(YOLO_SPV_SIMT_N32_T64_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_n32_t64_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_T64_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_TILE_N=32" "-DCONV_THREADS=64"
            -o "${YOLO_SPV_SIMT_N32_T64_F16ACC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt narrow 64x32 threads=64 (packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_T64_F16ACC}")
  set(YOLO_SPV_SIMT_N32_T64_F16 "${YOLO_SPV_DIR}/conv_gemm_simt_n32_t64_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_T64_F16}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=64"
            -o "${YOLO_SPV_SIMT_N32_T64_F16}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt narrow 64x32 threads=64 (fp16 storage, fp32 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_T64_F16}")

  set(YOLO_SPV_SIMT_N32_T64_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_n32_t64_f32.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_T64_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=64"
            -o "${YOLO_SPV_SIMT_N32_T64_F32}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt narrow 64x32 threads=64 (fp32)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_T64_F32}")
  set(YOLO_SPV_SIMT_N32_F16 "${YOLO_SPV_DIR}/conv_gemm_simt_n32_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_F16}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=128"
            -o "${YOLO_SPV_SIMT_N32_F16}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt narrow 64x32 (fp16 storage, fp32 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_F16}")

  set(YOLO_SPV_SIMT_N32_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_n32_f32.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=128"
            -o "${YOLO_SPV_SIMT_N32_F32}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt narrow 64x32 (fp32)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_F32}")

  set(YOLO_SPV_SIMT_N32_BK32_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_n32_bk32_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_BK32_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_TILE_N=32" "-DCONV_THREADS=128" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_N32_BK32_F16ACC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt narrow 64x32 BK=32 (packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_BK32_F16ACC}")

  set(YOLO_SPV_SIMT_N32_BK32_F16 "${YOLO_SPV_DIR}/conv_gemm_simt_n32_bk32_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_BK32_F16}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=128" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_N32_BK32_F16}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt narrow 64x32 BK=32 (fp16 storage, fp32 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_BK32_F16}")

  set(YOLO_SPV_SIMT_N32_BK32_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_n32_bk32_f32.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_N32_BK32_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_TILE_N=32" "-DCONV_THREADS=128" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_N32_BK32_F32}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt narrow 64x32 BK=32 (fp32)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_N32_BK32_F32}")
  set(YOLO_SPV_SIMT_BK32_F16ACC "${YOLO_SPV_DIR}/conv_gemm_simt_bk32_f16acc_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_BK32_F16ACC}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=1" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_BK32_F16ACC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt BK=32 (packed fp16 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_BK32_F16ACC}")

  set(YOLO_SPV_SIMT_BK32_F16 "${YOLO_SPV_DIR}/conv_gemm_simt_bk32_f16.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_BK32_F16}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=1" "-DUSE_FP16_SHARED=1" "-DUSE_F16_ACC=0" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_BK32_F16}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    COMMENT "glslc conv_gemm_simt BK=32 (fp16 storage, fp32 accumulate)"
    VERBATIM)
  list(APPEND YOLO_SPV_FILES "${YOLO_SPV_SIMT_BK32_F16}")

  set(YOLO_SPV_SIMT_BK32_F32 "${YOLO_SPV_DIR}/conv_gemm_simt_bk32_f32.spv")
  add_custom_command(
    OUTPUT "${YOLO_SPV_SIMT_BK32_F32}"
    COMMAND "${YOLO_GLSLC}" --target-env=vulkan1.3 -O "-DUSE_FP16=0" "-DUSE_FP16_SHARED=0" "-DCONV_BK=32"
            -o "${YOLO_SPV_SIMT_BK32_F32}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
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
            -o "${YOLO_SPV_CM}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_cm.comp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_cm.comp"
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
              -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_cm.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_cm.comp"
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
              -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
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
                -o "${spv}" "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/conv_gemm_simt.comp"
        COMMENT "glslc conv_gemm_simt ${tag} (fp32)"
        VERBATIM)
      list(APPEND YOLO_SPV_FILES "${spv}")
    endif()
  endforeach()
  set(YOLO_VK_HEADER "${YOLO_VK_GEN_DIR}/spv_shaders.h")
  add_custom_command(
    OUTPUT "${YOLO_VK_HEADER}"
    COMMAND ${CMAKE_COMMAND} "-DSPV_DIR=${YOLO_SPV_DIR}" "-DOUT=${YOLO_VK_HEADER}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_spv_header.cmake"
    DEPENDS ${YOLO_SPV_FILES} "${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_spv_header.cmake"
    COMMENT "embedding SPIR-V blobs into spv_shaders.h"
    VERBATIM)

  list(APPEND YOLO_SOURCES src/backend_vulkan.cpp "${YOLO_VK_HEADER}")
endif()

# ------------------------------------------------------------------------- HIP
#
# CMake's HIP language is unavailable for the Visual Studio generator, so only the device
# translation unit goes through hipcc (as a plain object file) and the MSVC toolchain links
# the result. That keeps a single build tree, a single yolo.exe and a single yolocpp.dll,
# with every enabled backend selected at runtime through --backend.
set(YOLO_ROCM_ROOT "" CACHE PATH "ROCm root (defaults to the HIP_PATH, then ROCM_PATH environment variable)")
# Same knob name as llama.cpp: one build can carry several gfx targets so a single binary runs
# on more than one card. Empty means "whatever is installed in this machine".
set(AMDGPU_TARGETS "" CACHE STRING
    "gfx targets the HIP backend is compiled for, e.g. gfx1030;gfx1036 (empty = this machine's GPUs)")

# The ROCm hipcc launcher on Windows re-quotes its arguments and drops the quotes of every
# one that contains a space, so a space in the ROCm root (the default `C:\Program Files\AMD\ROCm`
# install) breaks the compile with "no such file or directory: 'Files'". Ask cmd for the 8.3
# short form instead - it is space-free and points at the same files.
function(yolo_short_path out_var path)
  set(_res "${path}")
  if(WIN32 AND "${path}" MATCHES " ")
    set(_bat "${CMAKE_BINARY_DIR}/CMakeFiles/yolo_shortpath.bat")
    file(WRITE "${_bat}" "@echo off\nfor %%I in (\"${path}\") do @echo %%~sI\n")
    execute_process(COMMAND cmd /c "${_bat}"
                    OUTPUT_VARIABLE _sp OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET RESULT_VARIABLE _rc)
    if(_rc EQUAL 0 AND _sp AND NOT _sp MATCHES " ")
      set(_res "${_sp}")
    endif()
  endif()
  set(${out_var} "${_res}" PARENT_SCOPE)
endfunction()

if(YOLO_HAS_HIP)
  set(_yolo_rocm_src "-DYOLO_ROCM_ROOT")
  if(NOT YOLO_ROCM_ROOT)
    # only the environment: no install path is baked in (llama.cpp does the same with ROCM_PATH)
    # NOTE: if("$ENV{...}") is false for any old string - CMake only accepts ON/1/TRUE/... as
    # truthy literals - so the length is what decides whether the variable was set at all.
    foreach(_env HIP_PATH ROCM_PATH)
      string(LENGTH "$ENV{${_env}}" _env_len)
      if(NOT YOLO_ROCM_ROOT AND _env_len GREATER 0)
        set(YOLO_ROCM_ROOT "$ENV{${_env}}")
        set(_yolo_rocm_src "${_env}")
      endif()
    endforeach()
  endif()
  if(NOT YOLO_ROCM_ROOT)
    message(FATAL_ERROR "hip backend requested but neither HIP_PATH nor ROCM_PATH is set "
                        "(export one of them, or pass -DYOLO_ROCM_ROOT=<ROCm root>)")
  endif()
  file(TO_CMAKE_PATH "${YOLO_ROCM_ROOT}" YOLO_ROCM_ROOT)
  string(REGEX REPLACE "/+$" "" YOLO_ROCM_ROOT "${YOLO_ROCM_ROOT}")
  if(NOT EXISTS "${YOLO_ROCM_ROOT}/include/hip/hip_runtime.h")
    message(FATAL_ERROR "${_yolo_rocm_src}='${YOLO_ROCM_ROOT}' does not look like a ROCm install "
                        "(no include/hip/hip_runtime.h); pass -DYOLO_ROCM_ROOT=<ROCm root> to override")
  endif()

  # everything that ends up on the hipcc command line has to be space-free
  yolo_short_path(_yolo_rocm "${YOLO_ROCM_ROOT}")
  yolo_short_path(_yolo_src "${CMAKE_CURRENT_SOURCE_DIR}")
  yolo_short_path(_yolo_bin "${CMAKE_CURRENT_BINARY_DIR}")
  if(_yolo_rocm MATCHES " " OR _yolo_src MATCHES " " OR _yolo_bin MATCHES " ")
    foreach(_bad "${_yolo_rocm}" "${_yolo_src}" "${_yolo_bin}")
      if(_bad MATCHES " ")
        set(_bad_path "${_bad}")
      endif()
    endforeach()
    message(FATAL_ERROR
      "the HIP backend needs a space-free path (the ROCm hipcc launcher cannot pass arguments "
      "that contain one), but '${_bad_path}' has a space and no 8.3 short name.\n"
      "Create a junction and configure against it:\n"
      "  cmd /c mklink /J D:\\rocm \"${YOLO_ROCM_ROOT}\"\n"
      "  cmake -S . -B build -DYOLO_BACKENDS=hip -DYOLO_ROCM_ROOT=D:/rocm")
  endif()

  # Arch selection follows llama.cpp: AMDGPU_TARGETS (GPU_TARGETS also accepted) is a list, and
  # every entry becomes one --offload-arch so the fat binary covers all of them.
  if(NOT AMDGPU_TARGETS AND GPU_TARGETS)
    set(AMDGPU_TARGETS "${GPU_TARGETS}")
  endif()
  string(REPLACE "," ";" AMDGPU_TARGETS "${AMDGPU_TARGETS}")
  if(NOT AMDGPU_TARGETS)
    # amdgpu-arch ships with the ROCm clang and is what CMake itself uses for HIP arch probing
    set(_amdgpu_arch "${_yolo_rocm}/lib/llvm/bin/amdgpu-arch${CMAKE_EXECUTABLE_SUFFIX}")
    if(EXISTS "${_amdgpu_arch}")
      execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env "PATH=${_yolo_rocm}/bin;$ENV{PATH}"
                "${_amdgpu_arch}"
        OUTPUT_VARIABLE _agents ERROR_QUIET RESULT_VARIABLE _rc)
      string(REGEX MATCHALL "gfx[0-9a-z]+" _agents "${_agents}")
      list(REMOVE_DUPLICATES _agents)
      set(AMDGPU_TARGETS "${_agents}")
    endif()
    if(NOT AMDGPU_TARGETS)
      message(FATAL_ERROR "hip backend requested but the GPU architecture could not be detected; "
                          "pass it explicitly, e.g. -DAMDGPU_TARGETS=gfx1030 "
                          "or -DAMDGPU_TARGETS='gfx1030;gfx1036' for several cards")
    endif()
    message(STATUS "yolo.cpp: AMDGPU_TARGETS auto-detected as ${AMDGPU_TARGETS}")
  endif()
  message(STATUS "yolo.cpp: HIP backend from ${YOLO_ROCM_ROOT} (${_yolo_rocm_src}), arch ${AMDGPU_TARGETS}")

  if(WIN32)
    set(YOLO_HIPCC "${_yolo_rocm}/bin/hipcc.bat")
  else()
    set(YOLO_HIPCC "${_yolo_rocm}/bin/hipcc")
  endif()
  if(NOT EXISTS "${YOLO_HIPCC}")
    message(FATAL_ERROR "hipcc not found at ${YOLO_HIPCC} (check -DYOLO_ROCM_ROOT)")
  endif()

  # SDKs installed outside the default tree keep the amdgcn device bitcode under
  # lib/llvm/amdgcn/bitcode, which the driver does not locate by itself.
  set(YOLO_HIP_PATH_FLAGS "")
  if(EXISTS "${_yolo_rocm}/lib/llvm/amdgcn/bitcode")
    list(APPEND YOLO_HIP_PATH_FLAGS
         "--rocm-path=${_yolo_rocm}"
         "--rocm-device-lib-path=${_yolo_rocm}/lib/llvm/amdgcn/bitcode")
  endif()

  set(YOLO_HIP_ARCH_FLAGS "")
  foreach(_arch IN LISTS AMDGPU_TARGETS)
    if(NOT _arch MATCHES "^gfx[0-9a-z]+$")
      message(FATAL_ERROR "AMDGPU_TARGETS entry '${_arch}' is not a single gfx target "
                          "(expected something like gfx1030, list several as 'gfx1030;gfx1036')")
    endif()
    list(APPEND YOLO_HIP_ARCH_FLAGS "--offload-arch=${_arch}")
  endforeach()

  # hipDNN keeps frontend/backend/data_sdk/... as sibling include roots
  set(YOLO_HIP_INCLUDES
      "-I${_yolo_src}/src"
      "-I${_yolo_rocm}/include"
      "-I${_yolo_rocm}/include/hipdnn"
      "-I${_yolo_rocm}/include/hipdnn/frontend"
      "-I${_yolo_rocm}/include/hipdnn/backend"
      "-I${_yolo_rocm}/include/hipdnn/data_sdk"
      "-I${_yolo_rocm}/include/hipdnn/flatbuffers_sdk"
      "-I${_yolo_rocm}/include/hipdnn/plugin_sdk")

  set(YOLO_HIP_OBJ "${_yolo_bin}/hip/$<CONFIG>/backend_hip.obj")
  set(YOLO_HIP_SIMD_FLAGS "")
  if(YOLO_ARCH_X86)
    set(YOLO_HIP_SIMD_FLAGS "-mavx2;-mfma")
  endif()
  # -fms-runtime-lib=dll: hipcc defaults to the static CRT, which the MSVC objects (/MD)
  # cannot be linked against (LNK2038 RuntimeLibrary mismatch).
  add_custom_command(
    OUTPUT "${YOLO_HIP_OBJ}"
    COMMAND "${YOLO_HIPCC}" -c -std=c++17 ${YOLO_HIP_ARCH_FLAGS} ${YOLO_HIP_PATH_FLAGS}
            ${YOLO_HIP_INCLUDES}
            -DYOLO_HIP ${YOLO_HIP_SIMD_FLAGS} -fms-runtime-lib=dll
            -Wno-unused-parameter -Wno-unused-variable -Wno-unused-value
            -Wno-deprecated-declarations -Wno-ignored-attributes
            -Xclang -mllvm -Xclang -inline-threshold=1000
            "$<$<CONFIG:Debug>:-O0;-g>" "$<$<NOT:$<CONFIG:Debug>>:-O3>"
            -o "${YOLO_HIP_OBJ}" "${_yolo_src}/src/backend_hip.hip"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/backend_hip.hip"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/graph.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/cpu_kernels.h"
    COMMENT "hipcc backend_hip.hip -> backend_hip.obj (${AMDGPU_TARGETS})"
    VERBATIM)
  list(APPEND YOLO_SOURCES "${YOLO_HIP_OBJ}")

  if(WIN32)
    set(YOLO_HIP_LIBS
        "${YOLO_ROCM_ROOT}/lib/amdhip64.lib"
        "${YOLO_ROCM_ROOT}/lib/hipblas.lib"
        "${YOLO_ROCM_ROOT}/lib/MIOpen.lib")
    # hipDNN is optional at runtime (opt-in via YOLO_HIP_CONV=hipdnn); link it when present
    if(EXISTS "${YOLO_ROCM_ROOT}/lib/hipdnn_backend.lib")
      list(APPEND YOLO_HIP_LIBS "${YOLO_ROCM_ROOT}/lib/hipdnn_backend.lib")
    endif()
    # hipcc links clang's compiler-rt builtins itself when it drives the link; a plain MSVC
    # link does not, so the half<->float helpers (__extendhfsf2, __truncsfhf2, ...) that the
    # device TU calls have to be resolved explicitly.
    file(GLOB _yolo_hip_builtins
         "${YOLO_ROCM_ROOT}/lib/llvm/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib")
    if(_yolo_hip_builtins)
      list(SORT _yolo_hip_builtins)
      list(GET _yolo_hip_builtins -1 _yolo_hip_builtins)
      list(APPEND YOLO_HIP_LIBS "${_yolo_hip_builtins}")
    else()
      message(WARNING "clang_rt.builtins-x86_64.lib not found under ${YOLO_ROCM_ROOT}/lib/llvm; "
                      "the link may fail on __extendhfsf2/__truncsfhf2")
    endif()
  else()
    set(YOLO_HIP_LIBS "-L${YOLO_ROCM_ROOT}/lib" -lamdhip64 -lhipblas -lMIOpen -lhipdnn_backend)
  endif()
endif()

# ---------------------------------------------------------------------- RKNPU
# AXRKNPU is an independent FP16 operator library (../AXRKNPU by default) that talks to
# /dev/dri directly and does not link the vendor runtime. The backend always computes in
# FP16 because the RK356x NPU has no FP32 path.
set(YOLO_RKNPU_DIR "" CACHE PATH "AXRKNPU source tree (defaults to ../AXRKNPU when present)")
if(YOLO_HAS_RKNPU)
  if(NOT YOLO_RKNPU_DIR)
    set(_yolo_rknpu_default "${CMAKE_CURRENT_SOURCE_DIR}/../AXRKNPU")
    if(EXISTS "${_yolo_rknpu_default}/CMakeLists.txt")
      set(YOLO_RKNPU_DIR "${_yolo_rknpu_default}")
    endif()
  endif()
  if(NOT YOLO_RKNPU_DIR OR NOT EXISTS "${YOLO_RKNPU_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "rknpu backend requested but AXRKNPU was not found; "
                        "pass -DYOLO_RKNPU_DIR=<AXRKNPU source tree>")
  endif()
  file(TO_CMAKE_PATH "${YOLO_RKNPU_DIR}" YOLO_RKNPU_DIR)
  message(STATUS "yolo.cpp: AXRKNPU source at ${YOLO_RKNPU_DIR}")
  set(RKNPU_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(RKNPU_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  add_subdirectory("${YOLO_RKNPU_DIR}" "${CMAKE_BINARY_DIR}/axrknpu" EXCLUDE_FROM_ALL)
  set_target_properties(rknpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
  set(YOLO_RKNPU_TARGET rknpu)
endif()

# --------------------------------------------------------- distributable output
#
# Like llama.cpp: after the link step the runtime DLLs our binaries actually import are copied
# next to them, so the output directory can be zipped and shipped. The Vulkan loader
# (vulkan-1.dll) is deliberately not copied - it belongs to the display driver.
option(YOLO_COPY_DEPS "Copy the runtime DLLs next to the built binaries" ON)

function(yolo_hip_runtime_dlls out_var rocm_bin)
  # seeds: the libraries we link against (amdhip64 carries a version suffix)
  file(GLOB _seeds "${rocm_bin}/amdhip64*.dll")
  foreach(_n hipblas MIOpen hipdnn_backend)
    if(EXISTS "${rocm_bin}/${_n}.dll")
      list(APPEND _seeds "${rocm_bin}/${_n}.dll")
    endif()
  endforeach()
  if(NOT _seeds)
    set(${out_var} "" PARENT_SCOPE)
    return()
  endif()

  # dumpbin sits next to link.exe; without it we can only stage the direct imports
  get_filename_component(_link_dir "${CMAKE_LINKER}" DIRECTORY)
  set(_dumpbin "${_link_dir}/dumpbin.exe")
  if(NOT EXISTS "${_dumpbin}")
    message(WARNING "dumpbin not found next to ${CMAKE_LINKER}; staging only the direct HIP imports")
    set(${out_var} "${_seeds}" PARENT_SCOPE)
    return()
  endif()

  # anything that also exists in the ROCm bin directory is ours to ship; whatever is left is a
  # system DLL the target machine already has
  file(GLOB _roc_dlls "${rocm_bin}/*.dll")
  foreach(_p IN LISTS _roc_dlls)
    get_filename_component(_n "${_p}" NAME)
    string(TOLOWER "${_n}" _n)
    set(_map_${_n} "${_p}")
  endforeach()

  set(_seen "")
  set(_queue ${_seeds})
  set(_result "")
  while(_queue)
    list(POP_FRONT _queue _f)
    list(FIND _seen "${_f}" _idx)
    if(_idx GREATER -1)
      continue()
    endif()
    list(APPEND _seen "${_f}")
    execute_process(COMMAND "${_dumpbin}" /nologo /dependents "${_f}"
                    OUTPUT_VARIABLE _txt ERROR_QUIET)
    string(REGEX MATCHALL "[A-Za-z0-9_.+-]+\\.dll" _deps "${_txt}")
    foreach(_d IN LISTS _deps)
      string(TOLOWER "${_d}" _d)
      if(DEFINED _map_${_d})
        list(APPEND _queue "${_map_${_d}}")
        list(APPEND _result "${_map_${_d}}")
      endif()
    endforeach()
  endwhile()
  list(REMOVE_DUPLICATES _result)
  set(${out_var} "${_result}" PARENT_SCOPE)
endfunction()

set(YOLO_RUNTIME_DLLS "")
if(YOLO_COPY_DEPS AND WIN32 AND YOLO_HAS_HIP)
  yolo_hip_runtime_dlls(YOLO_RUNTIME_DLLS "${_yolo_rocm}/bin")
  list(LENGTH YOLO_RUNTIME_DLLS _yolo_ndlls)
  message(STATUS "yolo.cpp: ${_yolo_ndlls} ROCm runtime DLLs will be staged next to the binaries")
endif()

# MIOpen's kernel database is ~770 MB for a single gfx target, so it stays opt-in; rocBLAS
# *needs* its Tensile data directory (it looks for <dir of rocblas.dll>/rocblas/library) and
# that one is copied whenever the DLLs are.
option(YOLO_COPY_MIOPEN_DB "Also stage ROCm's MIOpen kernel database (~0.8 GB)" OFF)

function(yolo_stage_runtime_dlls target)
  if(NOT YOLO_COPY_DEPS OR NOT WIN32 OR NOT YOLO_RUNTIME_DLLS)
    return()
  endif()
  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${YOLO_RUNTIME_DLLS} "$<TARGET_FILE_DIR:${target}>"
    COMMENT "staging ROCm runtime DLLs next to ${target}"
    VERBATIM)
  if(EXISTS "${_yolo_rocm}/bin/rocblas/library")
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND "${CMAKE_COMMAND}" -E copy_directory
              "${_yolo_rocm}/bin/rocblas/library" "$<TARGET_FILE_DIR:${target}>/rocblas/library"
      COMMENT "staging rocBLAS Tensile kernels next to ${target}"
      VERBATIM)
  endif()
  if(YOLO_COPY_MIOPEN_DB AND EXISTS "${YOLO_ROCM_ROOT}/share/miopen/db")
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND "${CMAKE_COMMAND}" -E copy_directory
              "${YOLO_ROCM_ROOT}/share/miopen/db" "$<TARGET_FILE_DIR:${target}>/miopen/db"
      COMMENT "staging the MIOpen kernel database next to ${target}"
      VERBATIM)
  endif()
endfunction()

# ISA-specific translation units: the dispatch picks one of these at runtime.
# backend_cpu.cpp is deliberately compiled for the x86 baseline so selecting a lower SIMD
# target never executes instructions emitted because the whole shared backend had AVX flags.
# On AArch64 no extra flags are needed for the baseline NEON kernels.
if(YOLO_ARCH_X86)
  if(MSVC)
    set_source_files_properties(src/backend_cpu.cpp PROPERTIES COMPILE_OPTIONS "/arch:SSE2")
    set_source_files_properties(src/cpu_kernels_sse42.cpp PROPERTIES COMPILE_OPTIONS "/arch:SSE4.2")
    set_source_files_properties(src/cpu_kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/cpu_kernels_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    if(YOLO_HAS_VULKAN)
      set_source_files_properties(src/backend_vulkan.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
  else()
    set_source_files_properties(src/cpu_kernels_sse42.cpp PROPERTIES COMPILE_OPTIONS "-msse4.2")
    set_source_files_properties(src/cpu_kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    set_source_files_properties(src/cpu_kernels_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mfma")
    if(YOLO_HAS_VULKAN)
      set_source_files_properties(src/backend_vulkan.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    endif()
  endif()
endif()
include(CTest)
if(BUILD_TESTING)
  if(YOLO_ARCH_X86)
    add_executable(test_cpu_kernels
      tests/test_cpu_kernels.cpp
      src/cpu_dispatch.cpp
      src/cpu_kernels_sse42.cpp
      src/cpu_kernels_avx2.cpp
      src/cpu_kernels_avx512.cpp)
  elseif(YOLO_ARCH_ARM64)
    add_executable(test_cpu_kernels
      tests/test_cpu_kernels_arm.cpp
      src/cpu_dispatch.cpp
      ${YOLO_ARM_KERNEL_SOURCES})
  endif()
  if(TARGET test_cpu_kernels)
    target_include_directories(test_cpu_kernels PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME test_cpu_kernels COMMAND test_cpu_kernels)
  endif()
endif()
add_library(yolo_core STATIC ${YOLO_SOURCES})
# yolo_core is linked into the shared yolo_capi library as well, so it has to be PIC-capable.
set_target_properties(yolo_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(yolo_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(YOLO_HAS_ONEDNN)
  find_package(OpenMP REQUIRED)
  target_compile_definitions(yolo_core PUBLIC YOLO_ONEDNN)
  target_link_libraries(yolo_core PRIVATE ${YOLO_ONEDNN_TARGET} OpenMP::OpenMP_CXX)
endif()

if(YOLO_HAS_VULKAN)
  target_include_directories(yolo_core PUBLIC "${YOLO_VULKAN_SDK}/Include" "${YOLO_VK_GEN_DIR}")
  target_compile_definitions(yolo_core PUBLIC YOLO_VULKAN)
  target_link_libraries(yolo_core PUBLIC "${YOLO_VK_LIB}")
endif()

if(YOLO_HAS_HIP)
  # PRIVATE: the ROCm headers are needed by backend_hip.hip only, nothing else includes them
  target_include_directories(yolo_core PRIVATE "${YOLO_ROCM_ROOT}/include")
  target_compile_definitions(yolo_core PUBLIC YOLO_HIP)
  target_link_libraries(yolo_core PRIVATE ${YOLO_HIP_LIBS})
endif()

if(YOLO_HAS_RKNPU)
  target_sources(yolo_core PRIVATE src/backend_rknpu.cpp)
  target_include_directories(yolo_core PRIVATE "${YOLO_RKNPU_DIR}/include")
  target_compile_definitions(yolo_core PUBLIC YOLO_RKNPU)
  target_link_libraries(yolo_core PRIVATE ${YOLO_RKNPU_TARGET})
endif()

add_executable(yolo src/main.cpp)
target_link_libraries(yolo PRIVATE yolo_core)
yolo_stage_runtime_dlls(yolo)

add_executable(ptdump tools/ptdump.cpp)
target_link_libraries(ptdump PRIVATE yolo_core)


if(YOLO_HAS_VULKAN)
  # capability probe: enumerates every device and prints the extension/feature matrix the
  # backend depends on (cooperative matrix shapes, fp16, subgroup rotate, memory priority)
  add_executable(vkprobe tools/vkprobe.cpp)
  target_include_directories(vkprobe PRIVATE "${YOLO_VULKAN_SDK}/Include")
  target_link_libraries(vkprobe PRIVATE "${YOLO_VK_LIB}")
endif()

# Shared library with a flat C ABI for the Python (ctypes) binding - no pybind11 needed.
add_library(yolo_capi SHARED src/capi.cpp)
target_link_libraries(yolo_capi PRIVATE yolo_core)
set_target_properties(yolo_capi PROPERTIES OUTPUT_NAME "yolocpp" WINDOWS_EXPORT_ALL_SYMBOLS OFF)
yolo_stage_runtime_dlls(yolo_capi)

# `cmake --install build --config Release --prefix dist` produces a flat, runnable folder
install(TARGETS yolo yolo_capi RUNTIME DESTINATION . LIBRARY DESTINATION .)
if(YOLO_COPY_DEPS AND WIN32 AND YOLO_RUNTIME_DLLS)
  install(FILES ${YOLO_RUNTIME_DLLS} DESTINATION .)
  if(EXISTS "${_yolo_rocm}/bin/rocblas/library")
    install(DIRECTORY "${_yolo_rocm}/bin/rocblas/library" DESTINATION ./rocblas)
  endif()
  if(YOLO_COPY_MIOPEN_DB AND EXISTS "${YOLO_ROCM_ROOT}/share/miopen/db")
    install(DIRECTORY "${YOLO_ROCM_ROOT}/share/miopen/db" DESTINATION ./miopen)
  endif()
endif()
