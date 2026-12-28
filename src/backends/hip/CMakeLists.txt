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
  yolo_short_path(_yolo_src "${CMAKE_SOURCE_DIR}")
  yolo_short_path(_yolo_bin "${CMAKE_BINARY_DIR}")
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
      "-I${_yolo_src}/include"
      "-I${_yolo_src}/src"
      "-I${_yolo_rocm}/include"
      "-I${_yolo_rocm}/include/hipdnn"
      "-I${_yolo_rocm}/include/hipdnn/frontend"
      "-I${_yolo_rocm}/include/hipdnn/backend"
      "-I${_yolo_rocm}/include/hipdnn/data_sdk"
      "-I${_yolo_rocm}/include/hipdnn/flatbuffers_sdk"
      "-I${_yolo_rocm}/include/hipdnn/plugin_sdk")

  set(YOLO_HIP_OBJ "${_yolo_bin}/hip/$<CONFIG>/backend_hip.obj")
  set(_yolo_hip_simd_flags "")
  if(YOLO_ARCH_X86)
    set(_yolo_hip_simd_flags -mavx2 -mfma)
  endif()
  # -fms-runtime-lib=dll: hipcc defaults to the static CRT, which the MSVC objects (/MD)
  # cannot be linked against (LNK2038 RuntimeLibrary mismatch).
  add_custom_command(
    OUTPUT "${YOLO_HIP_OBJ}"
    COMMAND "${YOLO_HIPCC}" -c -std=c++17 ${YOLO_HIP_ARCH_FLAGS} ${YOLO_HIP_PATH_FLAGS}
            ${YOLO_HIP_INCLUDES}
            -DYOLO_HIP ${_yolo_hip_simd_flags} -fms-runtime-lib=dll
            -Wno-unused-parameter -Wno-unused-variable -Wno-unused-value
            -Wno-deprecated-declarations -Wno-ignored-attributes
            -Xclang -mllvm -Xclang -inline-threshold=1000
            "$<$<CONFIG:Debug>:-O0;-g>" "$<$<NOT:$<CONFIG:Debug>>:-O3>"
            -o "${YOLO_HIP_OBJ}" "${_yolo_src}/src/backends/hip/hip_backend.hip"
    DEPENDS "${CMAKE_SOURCE_DIR}/src/backends/hip/hip_backend.hip"
            "${CMAKE_SOURCE_DIR}/src/backends/hip/kernels.hip.inc"
            "${CMAKE_SOURCE_DIR}/include/yolo/backend.h"
            "${CMAKE_SOURCE_DIR}/include/yolo/graph.h"
    COMMENT "hipcc backend_hip.hip -> backend_hip.obj (${AMDGPU_TARGETS})"
    VERBATIM)
  # The hipcc rule is defined in this subdirectory; give the object an explicit target so the
# parent yolo_core waits for it before linking.
add_custom_target(yolo_hip_obj DEPENDS "${YOLO_HIP_OBJ}")
add_dependencies(yolo_core yolo_hip_obj)
target_sources(yolo_core PRIVATE "${YOLO_HIP_OBJ}")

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
  set(YOLO_ROCM_ROOT "${YOLO_ROCM_ROOT}" PARENT_SCOPE)
  set(_yolo_rocm "${_yolo_rocm}" PARENT_SCOPE)
endif()


target_include_directories(yolo_core PRIVATE "${YOLO_ROCM_ROOT}/include")
target_compile_definitions(yolo_core PUBLIC YOLO_HIP)
target_link_libraries(yolo_core PRIVATE ${YOLO_HIP_LIBS})
