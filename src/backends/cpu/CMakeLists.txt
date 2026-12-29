# CPU backend: sources, per-ISA compile flags and the standalone kernel unit test.
# x86 uses the split backend (runtime-dispatched SSE4.2/AVX2/AVX-512 kernels); AArch64
# uses the templated fp32/fp16 backend with compile-time NEON + FEAT_FP16 kernels.
target_sources(yolo_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpu_dispatch.cpp)

if(YOLO_ARCH_X86)
  target_sources(yolo_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu_backend.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu_conv.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu_int8.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu_int8_avx2.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu_int8_avx512.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu_ops.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/sse42.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/avx2.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/avx512.cpp)

  # ISA-specific translation units: the dispatch picks one of these at runtime.
  # cpu_backend/cpu_conv/cpu_ops are compiled for the x86 baseline so selecting a lower SIMD
  # target never executes instructions emitted because the whole shared backend had AVX flags.
  if(MSVC)
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/cpu_backend.cpp
                                ${CMAKE_CURRENT_SOURCE_DIR}/cpu_conv.cpp
                                ${CMAKE_CURRENT_SOURCE_DIR}/cpu_int8.cpp
                                ${CMAKE_CURRENT_SOURCE_DIR}/cpu_ops.cpp
                                PROPERTIES COMPILE_OPTIONS "/arch:SSE2")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/kernels/sse42.cpp PROPERTIES COMPILE_OPTIONS "/arch:SSE4.2")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/kernels/avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/cpu_int8_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/kernels/avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/cpu_int8_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/kernels/sse42.cpp PROPERTIES COMPILE_OPTIONS "-msse4.2")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/kernels/avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/cpu_int8_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/kernels/avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mfma")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/cpu_int8_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vnni")
  endif()
  target_compile_definitions(yolo_core PRIVATE YOLO_HAS_CPU_INT8=1)

  if(BUILD_TESTING)
    add_executable(test_cpu_kernels
      ${CMAKE_SOURCE_DIR}/tests/test_cpu_kernels.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/cpu_dispatch.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/kernels/sse42.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/kernels/avx2.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/kernels/avx512.cpp)
    target_include_directories(test_cpu_kernels PRIVATE "${CMAKE_SOURCE_DIR}/include" "${CMAKE_SOURCE_DIR}/src")
    add_test(NAME test_cpu_kernels COMMAND test_cpu_kernels)
  endif()
elseif(YOLO_ARCH_ARM64)
  target_sources(yolo_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpu_backend_arm.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/neon.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels/neon_fp16.cpp)

  if(BUILD_TESTING)
    add_executable(test_cpu_kernels
      ${CMAKE_SOURCE_DIR}/tests/test_cpu_kernels_arm.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/cpu_dispatch.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/kernels/neon.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/kernels/neon_fp16.cpp)
    target_include_directories(test_cpu_kernels PRIVATE "${CMAKE_SOURCE_DIR}/include" "${CMAKE_SOURCE_DIR}/src")
    add_test(NAME test_cpu_kernels COMMAND test_cpu_kernels)
  endif()
endif()
