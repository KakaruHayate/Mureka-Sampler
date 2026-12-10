cmake_minimum_required(VERSION 3.16)
project(mm_bench CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED GGML_DIR)
    message(FATAL_ERROR "pass -DGGML_DIR=<path to a ggml checkout>")
endif()

set(GGML_VULKAN ON CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory("${GGML_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)

add_executable(mm_bench mm_bench.cpp)
target_link_libraries(mm_bench PRIVATE ggml)
