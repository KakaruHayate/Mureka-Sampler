# 构建与运行环境

本仓库有两种构建形态，刻意分开：

| 形态 | 用途 | 依赖 |
|---|---|---|
| `GGML_VULKAN=ON`（默认）| 实际推理，发布配置 | Vulkan SDK + GPU |
| `GGML_VULKAN=OFF` | CI 门禁、契约自检、无 GPU 机器 | 只要 C++17 编译器 |

自检（`svs_selftest`）和 C ABI 冒烟测试**不需要 GPU、不需要 Vulkan、不需要模型权重**，
所以第二条路径是完整的验证路径，不是降级方案。

产物一览：

| 目标 | 说明 |
|---|---|
| `svs_cli` | 一次性命令行工具（批处理、对拍） |
| `svs_capi` | 稳定 C ABI 动态库（`svs_capi.dll` / `libsvs_capi.so`）|
| `svs_serve` | 常驻 HTTP/JSON 推理服务 |
| `svs_selftest` | 契约自检，41 项断言 |
| `svs_core` | 静态库，上面三个共享，保证数值行为一致 |

接口契约见 [API.md](API.md)；性能数据见 [BENCHMARK.md](BENCHMARK.md)。

---

## 前提

- CMake ≥ 3.16，C++17 编译器（MSVC 2019+ / GCC 9+ / Clang 10+）
- git（`third_party/ggml` 是 submodule）
- **仅 Vulkan 构建需要**：[Vulkan SDK](https://vulkan.lunarg.com/)（1.3+；本项目在 1.4.363 上验证）
- Python 3 仅在跑 `tools/` 下的导出/参考脚本时需要，见文末

## Windows（MSVC）

```powershell
git submodule update --init --recursive
python tools/apply_ggml_patches.py        # 打 ggml 本地补丁，幂等

cmake -S . -B build/svs                  # 默认 VS 生成器
cmake --build build/svs --config Release -j 8
```

用 Ninja 增量编译更快，但**必须先进 MSVC 开发者环境**，否则 `cl` 不在 PATH。
最简单的方式是用开始菜单里的 “x64 Native Tools Command Prompt for VS”，或者在
PowerShell 里先调用安装目录下的 `vcvars64.bat`：

```powershell
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" && cmake -S . -B build/svs -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build/svs -j 8"
```

其中 `$vs` 指向你的 Visual Studio 安装目录（或用 `vswhere -latest -property installationPath` 查）。

> 这是 CI 上踩过的坑：在普通 shell 里写 `-G Ninja -DCMAKE_CXX_COMPILER=cl` 会在
> configure 阶段直接失败。要么用默认生成器，要么先 `vcvars64.bat`。

## Linux

无 Vulkan（CI 用这条）：

```bash
git submodule update --init --recursive
python3 tools/apply_ggml_patches.py
cmake -S . -B build/svs -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=OFF
cmake --build build/svs -j 8
```

有 Vulkan：装好 SDK（保证 `VULKAN_SDK` 已导出、`glslc` 在 PATH），把 `-DGGML_VULKAN=OFF`
去掉即可。

Windows 上想复现同一条链路，仓库带了脚本：

```powershell
wsl -d Ubuntu -- bash ./tools/verify_linux_wsl.sh
```

它会完整跑一遍 CI 的 `build-linux` job（configure → build → selftest → ABI 冒烟 →
`--help` → ctest）。开发历史主要发生在 MSVC 上，而 MSVC 接受一些 libstdc++ 不接受的东西
（微软专有文件 API、传递包含的标准头），先跑这个能省一轮 CI。

## CMake 选项

| 选项 | 默认 | 说明 |
|---|---|---|
| `GGML_VULKAN` | `ON` | 关掉即只编 CPU 后端，用于无 GPU 环境 |
| `GGML_DIR` | `third_party/ggml` | ggml 源码树位置 |
| `CMAKE_BUILD_TYPE` | — | 单配置生成器下设 `Release` |

其余 ggml 选项（`GGML_NATIVE`、`GGML_BUILD_TESTS` 等）在 `CMakeLists.txt` 里被强制成
适合本项目的值。

## ggml 本地补丁

`patches/` 下是针对 pristine submodule 的改动，用脚本应用（幂等，`--check` 只报告状态）：

```powershell
python tools/apply_ggml_patches.py           # 应用
python tools/apply_ggml_patches.py --check   # 只看状态
```

目前有两个：

| 补丁 | 改动 | 收益 |
|---|---|---|
| `0001-rope-workgroup-occupancy.patch` | Vulkan rope shader workgroup `(1,256)` → `(32,8)`，x/y 角色互换 | rope 605 → 128 µs/次（4.7×），约 21 ms/步 |
| `0002-matmul-tile-probe.patch` | 给 matmul 选择加上 `GGML_VK_FORCE_MATMUL_SIZE=l\|m\|s` 与 `GGML_VK_FORCE_SPLIT_K=n` 两个环境变量 | 无（**不设环境变量时行为完全不变**）。用于验证选择启发式是否最优，`bench/mm_sweep.py` 依赖它 |

补丁按文件名顺序**依次**应用，后面的补丁是相对前面的结果写的。所以不要单独
`git apply --check` 某一个补丁，用脚本（它会处理顺序与幂等）。

**没打补丁也能构建**（CMake 在 configure 阶段给 WARNING）。CI 会断言两者都落地，
所以 submodule 升级导致补丁失效会立刻失败，而不是安静变慢。

## 验证

```powershell
# 1) 契约自检：不需要权重/GPU，41 项断言（含帧数回归、JSON、WAV、C ABI）
build/svs/svs_selftest.exe

# 2) C ABI 冒烟：真的 dlopen 一次，校验 6 个导出符号与 manifest
python tests/abi_smoke.py --lib build/svs/svs_capi.dll

# 3) ctest
cd build/svs; ctest -C Release --output-on-failure
```

有模型权重时，还可以跑端到端服务检查（会真的合成一次音频）：

```powershell
build/svs/svs_serve.exe --model models/svs-f16.gguf --phoneset <dir>/phone_set.json --root . --port 7701
python tests/serve_check.py --port 7701 --mode default
```

`--mode deterministic` 会额外断言两次相同请求**逐位一致**（见 [API.md](API.md) 的可复现性一节）。

## CI

`.github/workflows/ci.yml`，四个 job：

| job | 内容 |
|---|---|
| `build-linux` | Vulkan off 构建 + selftest + ABI 冒烟 + `--help` + ctest。**唯一的硬门禁**，也是唯一的 GCC/Clang 覆盖 |
| `build-windows` | Vulkan SDK + 补丁 + MSVC 构建 + selftest + ABI 冒烟 + `--help` |
| `license-headers` | 所有自研文件必须带 `SPDX-License-Identifier: MPL-2.0` |
| `patch-applies` | 干跑 `patches/*.patch`，防止 submodule 升级后补丁失效 |

**CI 不跑推理**：模型 1.4 GB 不在仓库里，runner 也没有 GPU，合成测试只会空转。
合成对拍是本地流程，见 [NOTES.md](NOTES.md)。

## Python 工具链（可选）

C++ 运行时不需要任何 Python 包。导出模型和跑参考实现需要：

```powershell
pip install -r requirements-tools.txt
```

| 脚本 | 依赖 |
|---|---|
| `tools/export_svs.py` | torch, numpy（读官方 checkpoint，导出 GGUF）|
| `tools/ref_svs.py` | torch, numpy, soundfile（纯 torch/numpy 重写的参考实现）|
| `tools/apply_ggml_patches.py` | 无（只要 git）|
| `tools/check_spdx.py`、`tools/check_paths.py` | 无 |

## 常见问题

**`cl` 找不到 / configure 报没有编译器**
用默认 VS 生成器，或先 `vcvars64.bat`。见上文 Windows 一节。

**configure 报找不到 Vulkan**
`VULKAN_SDK` 没导出，或 `glslc` 不在 PATH。也可以直接 `-DGGML_VULKAN=OFF` 先编译验证代码。

**CMake 警告 rope 补丁没打**
`python tools/apply_ggml_patches.py`。

**`cannot init backend vulkan`**
后端名是 **`Vulkan0`**（大写 V，带设备序号），不是 `vulkan`。不确定时看错误里列出的设备列表。

**8 GB 显存不够**
用 F16 GGUF（约 1.4 GB 权重，峰值约 4.5 GB）。再不够就降 `--steps`；DBCache（`--cache`）
省的是时间不是显存。

**两次运行结果不逐位相同**
预期行为。默认路径走 coopmat2 tensor-core 矩阵乘，归约顺序会漂移。需要逐位可复现就用
`--deterministic`（服务）或 `--no-coopmat2`（CLI），代价是 2.4–3.0× 变慢。

**Linux 链接 `libsvs_capi.so` 报 `R_X86_64_TPOFF32 ... local-exec`**
静态库需要 `-fPIC` 才能链进共享库。`CMakeLists.txt` 已经全局设了
`CMAKE_POSITION_INDEPENDENT_CODE ON`，如果你自己改构建脚本要注意这一点。
