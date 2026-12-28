# ---------------------------------------------------------------------- oneDNN
# YOLO_ONEDNN_SOURCE builds the supplied oneDNN tree as a subproject.
# YOLO_ONEDNN_ROOT is for an already-installed dnnl package. If neither is
# set, a sibling ../oneDNN checkout is used when present, otherwise the normal
# CMake package search decides.
set(YOLO_ONEDNN_SOURCE "" CACHE PATH "oneDNN source tree (defaults to ../oneDNN when present)")
set(YOLO_ONEDNN_ROOT "" CACHE PATH "oneDNN installation prefix")
if(YOLO_HAS_ONEDNN)
  if(NOT YOLO_ONEDNN_SOURCE)
    set(_yolo_onednn_default "${CMAKE_SOURCE_DIR}/../oneDNN")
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

target_sources(yolo_core PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/onednn_backend.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/onednn_conv.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/onednn_ops.cpp)
find_package(OpenMP REQUIRED)
target_compile_definitions(yolo_core PUBLIC YOLO_ONEDNN)
target_link_libraries(yolo_core PRIVATE ${YOLO_ONEDNN_TARGET} OpenMP::OpenMP_CXX)
