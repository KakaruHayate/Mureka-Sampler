// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
// VkFFT capability check for OUR workload: batched inverse real FFT, n = 1920, batch =
// 2548 (the vocoder's iSTFT). Standalone: brings up its own Vulkan context so nothing
// from ggml is involved, which measures VkFFT itself rather than an integration.
//
// Reference point: our current GPU iSTFT is a dense inverse-DFT matmul
// (MUL_MAT m=1920 n=2548 k=1922, F16) measured at 2.08 ms.
//
// Built against VkFFT v1.2.31 (the classic initializeVkFFT/VkFFTAppend API); v1.3.3+
// replaced it with a plan-based API.
#include "vkFFT.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <vulkan/vulkan.h>

#define VK_CHECK(x)                                                                        \
    do {                                                                                   \
        VkResult _r = (x);                                                                 \
        if (_r != VK_SUCCESS) { std::fprintf(stderr, "%s -> %d\n", #x, int(_r)); return 1; } \
    } while (0)

int main(int argc, char ** argv) {
    const uint64_t N     = 1920;
    const uint64_t BATCH = 2548;
    const int      iters = (argc > 1) ? std::atoi(argv[1]) : 50;

    // ---- instance / device -------------------------------------------------
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

    uint32_t n_dev = 0;
    vkEnumeratePhysicalDevices(instance, &n_dev, nullptr);
    if (n_dev == 0) { std::fprintf(stderr, "no vulkan device\n"); return 1; }
    std::vector<VkPhysicalDevice> devs(n_dev);
    vkEnumeratePhysicalDevices(instance, &n_dev, devs.data());
    VkPhysicalDevice physical = devs[0];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physical, &props);
    std::printf("device: %s\n", props.deviceName);

    uint32_t n_qf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &n_qf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(n_qf);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &n_qf, qfs.data());
    uint32_t qfi = 0;
    for (uint32_t i = 0; i < n_qf; ++i)
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfi;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device;
    VK_CHECK(vkCreateDevice(physical, &dci, nullptr, &device));
    VkQueue queue;
    vkGetDeviceQueue(device, qfi, 0, &queue);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = qfi;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool;
    VK_CHECK(vkCreateCommandPool(device, &pci, nullptr, &pool));

    // ---- one in-place buffer, generous enough for c2r padding -------------
    VkDeviceSize buf_bytes = VkDeviceSize(BATCH) * (N + 2) * sizeof(float);

    VkBuffer buf;
    VkDeviceMemory mem;
    {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = buf_bytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(device, &bi, nullptr, &buf));
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(device, buf, &mr);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(physical, &mp);
        uint32_t type = 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((mr.memoryTypeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { type = i; break; }
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = type;
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &mem));
        vkBindBufferMemory(device, buf, mem, 0);
    }

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VK_CHECK(vkCreateFence(device, &fci, nullptr, &fence));

    // ---- VkFFT -------------------------------------------------------------
    VkFFTConfiguration cfg{};
    cfg.FFTdim = 1;
    cfg.size[0] = N;
    cfg.size[1] = 1;
    cfg.size[2] = 1;
    cfg.numberBatches = BATCH;
    cfg.performR2C = 1;
    cfg.device = &device;
    cfg.physicalDevice = &physical;
    cfg.queue = &queue;
    cfg.commandPool = &pool;
    cfg.buffer = &buf;
    cfg.bufferSize = &buf_bytes;
    cfg.fence = &fence;                 // required by the Vulkan backend

    VkFFTApplication vkapp{};
    VkFFTResult r = initializeVkFFT(&vkapp, cfg);
    if (r != VKFFT_SUCCESS) { std::fprintf(stderr, "initializeVkFFT: %d\n", int(r)); return 1; }

    VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbi.commandPool = pool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(device, &cbi, &cmd));

    auto run_once = [&]() {
        VkCommandBufferBeginInfo bbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkBeginCommandBuffer(cmd, &bbi);
        VkFFTLaunchParams lp{};
        lp.commandBuffer = &cmd;
        VkFFTAppend(&vkapp, 1, &lp);          // inverse = 1  (c2r)
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        vkResetFences(device, 1, &fence);
    };

    for (int i = 0; i < 5; ++i) run_once();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run_once();
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

    const double in_b  = double(BATCH) * (N / 2 + 1) * 2 * 4;   // complex spectrum
    const double out_b = double(BATCH) * N * 4;                 // real frames
    std::printf("\nc2r n=%llu batch=%llu f32\n", (unsigned long long) N, (unsigned long long) BATCH);
    std::printf("VkFFT                : %.3f ms   traffic %.1f MB -> %.0f GB/s\n",
                ms, (in_b + out_b) / 1e6, (in_b + out_b) / (ms * 1e-3) / 1e9);
    std::printf("ours (dense IDFT F16): 2.080 ms   traffic ~19.6 MB (W is 7.4 MB, reused)\n");
    std::printf("=> VkFFT is %.2fx %s\n", ms < 2.08 ? 2.08 / ms : ms / 2.08,
                ms < 2.08 ? "faster" : "slower");

    deleteVkFFT(&vkapp);
    vkDestroyFence(device, fence, nullptr);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyBuffer(device, buf, nullptr);
    vkFreeMemory(device, mem, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
