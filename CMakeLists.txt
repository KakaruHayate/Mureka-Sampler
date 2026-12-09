cmake_minimum_required(VERSION 3.16)
project(svs C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml" CACHE PATH "ggml source tree")

if(NOT EXISTS "${GGML_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "ggml source not found at ${GGML_DIR}")
endif()

set(GGML_VULKAN      ON  CACHE BOOL "" FORCE)
set(GGML_NATIVE      OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL  OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

add_subdirectory("${GGML_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)

add_executable(svs_cli
    src/svs/main.cpp
    src/svs/model.cpp
    src/svs/conditioning.cpp
    src/svs/conditioner.cpp
    src/svs/dit.cpp
    src/svs/vocos.cpp
    src/svs/fft.cpp
    third_party/kissfft/kiss_fft.c
)
target_link_libraries(svs_cli PRIVATE ggml)
target_include_directories(svs_cli PRIVATE src third_party)
