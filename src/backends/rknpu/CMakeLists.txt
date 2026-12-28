# RKNPU backend: AXRKNPU source tree is configured by the root CMakeLists (YOLO_RKNPU_DIR).
target_sources(yolo_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/rknpu_backend.cpp)
target_include_directories(yolo_core PRIVATE "${YOLO_RKNPU_DIR}/include")
target_compile_definitions(yolo_core PUBLIC YOLO_RKNPU)
target_link_libraries(yolo_core PRIVATE ${YOLO_RKNPU_TARGET})
