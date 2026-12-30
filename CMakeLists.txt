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

set(YOLO_CORE_SOURCES
  src/core/base.cpp
  src/format/zip.cpp
  src/format/pickle.cpp
  src/format/pt.cpp
  src/graph/op.cpp
  src/graph/optimize.cpp
  src/graph/tensor.cpp
  src/model/model_builder.cpp
  src/backends/registry.cpp
  src/engine/session.cpp
  src/frontend/image.cpp
  src/frontend/post.cpp
)
add_library(yolo_core STATIC ${YOLO_CORE_SOURCES})
set_target_properties(yolo_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(yolo_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
include(CTest)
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

# Each backend owns its sources, flags and target configuration in its own CMakeLists.
add_subdirectory(src/backends)

if(BUILD_TESTING)
  add_executable(test_layout tests/test_layout.cpp)
  target_link_libraries(test_layout PRIVATE yolo_core)
  add_test(NAME test_layout COMMAND test_layout)
  if(YOLO_ARCH_X86)
    add_executable(test_cpu_int8 tests/test_cpu_int8.cpp)
    target_link_libraries(test_cpu_int8 PRIVATE yolo_core)
    add_test(NAME test_cpu_int8 COMMAND test_cpu_int8)
  endif()
  if(YOLO_HAS_VULKAN)
    add_executable(test_vulkan_i8 tests/test_vulkan_i8.cpp)
    target_link_libraries(test_vulkan_i8 PRIVATE yolo_core)
    add_test(NAME test_vulkan_i8 COMMAND test_vulkan_i8)
    set_tests_properties(test_vulkan_i8 PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  if(YOLO_HAS_RKNPU)
    add_executable(test_rknpu_i8 tests/test_rknpu_i8.cpp)
    target_link_libraries(test_rknpu_i8 PRIVATE yolo_core)
    add_test(NAME test_rknpu_i8 COMMAND test_rknpu_i8)
    set_tests_properties(test_rknpu_i8 PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  if(YOLO_HAS_RKNPU)
    add_executable(test_rknpu_channels tests/test_rknpu_channels.cpp)
    target_link_libraries(test_rknpu_channels PRIVATE yolo_core)
    add_test(NAME test_rknpu_channels COMMAND test_rknpu_channels)
    set_tests_properties(test_rknpu_channels PROPERTIES SKIP_RETURN_CODE 77)
  endif()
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
  yolo_hip_runtime_dlls(YOLO_RUNTIME_DLLS "${YOLO_ROCM_ROOT}/bin")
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
  if(EXISTS "${YOLO_ROCM_ROOT}/bin/rocblas/library")
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND "${CMAKE_COMMAND}" -E copy_directory
              "${YOLO_ROCM_ROOT}/bin/rocblas/library" "$<TARGET_FILE_DIR:${target}>/rocblas/library"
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

add_executable(yolo src/api/main.cpp)
target_link_libraries(yolo PRIVATE yolo_core)
yolo_stage_runtime_dlls(yolo)

add_executable(ptdump tools/ptdump.cpp)
target_link_libraries(ptdump PRIVATE yolo_core)


# Shared library with a flat C ABI for the Python (ctypes) binding - no pybind11 needed.
add_library(yolo_capi SHARED src/api/capi.cpp)
target_link_libraries(yolo_capi PRIVATE yolo_core)
set_target_properties(yolo_capi PROPERTIES OUTPUT_NAME "yolocpp" WINDOWS_EXPORT_ALL_SYMBOLS OFF)
yolo_stage_runtime_dlls(yolo_capi)

# `cmake --install build --config Release --prefix dist` produces a flat, runnable folder
install(TARGETS yolo yolo_capi RUNTIME DESTINATION . LIBRARY DESTINATION .)
if(YOLO_COPY_DEPS AND WIN32 AND YOLO_RUNTIME_DLLS)
  install(FILES ${YOLO_RUNTIME_DLLS} DESTINATION .)
  if(EXISTS "${YOLO_ROCM_ROOT}/bin/rocblas/library")
    install(DIRECTORY "${YOLO_ROCM_ROOT}/bin/rocblas/library" DESTINATION ./rocblas)
  endif()
  if(YOLO_COPY_MIOPEN_DB AND EXISTS "${YOLO_ROCM_ROOT}/share/miopen/db")
    install(DIRECTORY "${YOLO_ROCM_ROOT}/share/miopen/db" DESTINATION ./miopen)
  endif()
endif()
