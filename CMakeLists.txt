# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

cmake_minimum_required(VERSION 3.16)
project(svs CXX)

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

# The rope kernel patch (patches/0001-*.patch) is a pure performance fix: without
# it the Vulkan rope shader uses 32 of 256 threads per workgroup. The build still
# works, it is just ~4.7x slower in that kernel, so warn instead of failing.
set(_rope_glsl "${GGML_DIR}/src/ggml-vulkan/vulkan-shaders/rope_head.glsl")
if(EXISTS "${_rope_glsl}")
    file(READ "${_rope_glsl}" _rope_src)
    if(NOT _rope_src MATCHES "local_size_x = 32")
        message(WARNING
            "ggml rope patch is NOT applied; the Vulkan rope kernel will be ~4.7x slower.\n"
            "Run: python tools/apply_ggml_patches.py")
    endif()
endif()

add_subdirectory("${GGML_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)

add_executable(svs_cli
    src/svs/main.cpp
    src/svs/model.cpp
    src/svs/conditioning.cpp
    src/svs/conditioner.cpp
    src/svs/dit.cpp
    src/svs/vocos.cpp
)
target_link_libraries(svs_cli PRIVATE ggml)
target_include_directories(svs_cli PRIVATE src third_party/pocketfft)
