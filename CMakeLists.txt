# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

cmake_minimum_required(VERSION 3.16)
project(svs CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Every static library here also has to be linkable into the shared C ABI library. On
# ELF that requires -fPIC: without it the link fails with "relocation R_X86_64_TPOFF32
# ... local-exec is incompatible with -shared" (pocketfft's thread_local thread count
# is the first thing to trip it). It is a no-op on Windows and the GPU dominates
# runtime, so it is set globally rather than per target.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml" CACHE PATH "ggml source tree")

if(NOT EXISTS "${GGML_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "ggml source not found at ${GGML_DIR}")
endif()

# Vulkan is the shipping backend but must be switchable off: the contract self-test
# needs no backend at all, so a GPU-less CI box can still build and verify the code.
set(GGML_VULKAN      ON  CACHE BOOL "Build the Vulkan backend")
set(GGML_NATIVE      OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL  OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

# The rope kernel patch (patches/0001-*.patch) is a pure performance fix: without
# it the Vulkan rope shader uses 32 of 256 threads per workgroup. The build still
# works, it is just ~4.7x slower in that kernel, so warn instead of failing.
set(_rope_glsl "${GGML_DIR}/src/ggml-vulkan/vulkan-shaders/rope_head.glsl")
if(GGML_VULKAN AND EXISTS "${_rope_glsl}")
    file(READ "${_rope_glsl}" _rope_src)
    if(NOT _rope_src MATCHES "local_size_x = 32")
        message(WARNING
            "ggml rope patch is NOT applied; the Vulkan rope kernel will be ~4.7x slower.\n"
            "Run: python tools/apply_ggml_patches.py")
    endif()
endif()

add_subdirectory("${GGML_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------------------
# svs_core: everything the CLI and the service share. Keeping this a plain static
# library is what lets the C ABI and the one-shot CLI be built from the same code.
# ---------------------------------------------------------------------------
add_library(svs_core STATIC
    src/svs/model.cpp
    src/svs/conditioning.cpp
    src/svs/conditioner.cpp
    src/svs/dit.cpp
    src/svs/vocos.cpp
    src/svs/pipeline.cpp
    src/svs/wavio.cpp
    src/svs/json.cpp
)
target_link_libraries(svs_core PUBLIC ggml)
target_include_directories(svs_core PUBLIC src include third_party/pocketfft)

# ---------------------------------------------------------------------------
# svs_cli: the one-shot command line tool (parity harness + batch use).
# ---------------------------------------------------------------------------
add_executable(svs_cli src/svs/main.cpp)
target_link_libraries(svs_cli PRIVATE svs_core)

# ---------------------------------------------------------------------------
# svs_capi: the stable C ABI (docs/API.md section 1). JSON in / JSON out, so the
# exported function set is the only thing that has to stay fixed.
# ---------------------------------------------------------------------------
add_library(svs_capi SHARED src/svs/capi.cpp)
target_link_libraries(svs_capi PRIVATE svs_core)
target_include_directories(svs_capi PUBLIC include)
set_target_properties(svs_capi PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS OFF
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

# ---------------------------------------------------------------------------
# svs_serve: resident HTTP/JSON service on top of the C ABI.
# ---------------------------------------------------------------------------
add_executable(svs_serve src/svs/serve_main.cpp src/svs/httpd.cpp)
target_link_libraries(svs_serve PRIVATE svs_capi svs_core)
if(WIN32)
    target_link_libraries(svs_serve PRIVATE ws2_32)
endif()

# ---------------------------------------------------------------------------
# Smoke test: a build-time-checked contract test that needs no model weights.
# ---------------------------------------------------------------------------
add_executable(svs_selftest tests/selftest.cpp)
target_link_libraries(svs_selftest PRIVATE svs_capi svs_core)
target_include_directories(svs_selftest PRIVATE src/svs src include third_party/pocketfft)

enable_testing()
add_test(NAME selftest COMMAND svs_selftest)
