# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

cmake_minimum_required(VERSION 3.16)
project(vkfft_bench CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Point at a VkFFT checkout:  -DVKFFT_DIR=<path>
if(NOT DEFINED VKFFT_DIR)
    message(FATAL_ERROR "pass -DVKFFT_DIR=<path to a VkFFT checkout>")
endif()

find_package(Vulkan REQUIRED)

# VkFFT's Vulkan backend compiles its GLSL at runtime through glslang, so the SDK's
# glslang needs to be on the include path and linked explicitly.
set(GLSLANG_ROOT "$ENV{VULKAN_SDK}")
set(GLSLANG_INC  "${GLSLANG_ROOT}/Include/glslang/Include")
set(GLSLANG_LIB  "${GLSLANG_ROOT}/Lib")

add_executable(vkfft_bench vkfft_bench.cpp)
target_include_directories(vkfft_bench PRIVATE "${VKFFT_DIR}/vkFFT" "${GLSLANG_INC}")
target_compile_definitions(vkfft_bench PRIVATE VKFFT_BACKEND=0 VK_USE_PLATFORM_WIN32_KHR)

target_link_libraries(vkfft_bench PRIVATE
    Vulkan::Vulkan
    "${GLSLANG_LIB}/glslang.lib"
    "${GLSLANG_LIB}/SPIRV.lib"
    "${GLSLANG_LIB}/glslang-default-resource-limits.lib"
    "${GLSLANG_LIB}/MachineIndependent.lib"
    "${GLSLANG_LIB}/GenericCodeGen.lib"
    "${GLSLANG_LIB}/OSDependent.lib"
    "${GLSLANG_LIB}/SPIRV-Tools.lib"
    "${GLSLANG_LIB}/SPIRV-Tools-opt.lib"
)
