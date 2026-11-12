cmake_minimum_required(VERSION 3.10)
project(facemask-detection-ios)

set(CMAKE_BUILD_TYPE release)

set(ncnn_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../ncnn/lib/cmake/ncnn")
find_package(ncnn REQUIRED)

# Synchronous build for browsers without WASM threads (Safari / iOS).
# Outputs yolo-ios.js, yolo-ios.wasm, and yolo-ios.data. Copy all three together.
set(YOLO_EM_FLAGS "-s FORCE_FILESYSTEM=1 -s INITIAL_MEMORY=256MB -s EXIT_RUNTIME=1 -Oz -sEXPORTED_FUNCTIONS=['_yolo_ncnn','_malloc','_free'] --preload-file ${CMAKE_CURRENT_SOURCE_DIR}/../assets@.")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${YOLO_EM_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${YOLO_EM_FLAGS}")

add_executable(yolo-ios ../yolo.cpp)
target_compile_definitions(yolo-ios PRIVATE YOLO_SYNC)
target_link_libraries(yolo-ios ncnn)
