cmake_minimum_required(VERSION 3.10)
project(facemask-detection)

set(CMAKE_BUILD_TYPE release)

set(ncnn_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ncnn/lib/cmake/ncnn")
find_package(ncnn REQUIRED)

# Link flags are also passed through the compiler driver. Keep them on
# CMAKE_CXX_FLAGS so Emscripten still receives them, and on the real linker
# variable (the previous name CMAKE_EXECUTBLE_LINKER_FLAGS was ignored).
set(YOLO_EM_FLAGS "-s FORCE_FILESYSTEM=1 -s INITIAL_MEMORY=256MB -s EXIT_RUNTIME=1 -sEXPORTED_FUNCTIONS=['_yolo_ncnn','_malloc','_free'] --preload-file ${CMAKE_CURRENT_SOURCE_DIR}/assets@.")
set(YOLO_THREAD_FLAGS "-fopenmp -s USE_PTHREADS=1 -s PTHREAD_POOL_SIZE=4")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${YOLO_THREAD_FLAGS} ${YOLO_EM_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${YOLO_THREAD_FLAGS} ${YOLO_EM_FLAGS}")

add_executable(yolo yolo.cpp)
target_link_libraries(yolo ncnn pthread)
