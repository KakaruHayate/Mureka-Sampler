# Mureka-Sampler

Scaling the UTAU sampler through pre-trained generative models.

本分支是 Mureka-Sampler 的**一个推理服务实现**：用 ggml + Vulkan 跑 SoulX-Singer 的
SVS 推理，并对外提供稳定的 C ABI 与 HTTP 接口。范围刻意收窄：

- **DiT** — 22 层 DiffLlama flow-matching denoiser（CFG、midpoint Euler）
- **Vocos** — 30 块 ConvNeXtV2 声码器 + iSTFT
- **DBCache** — FnB0 块缓存 + 一阶 TaylorSeer 预测（训练无关的 DiT 加速）

不实现、也不依赖任何外部预处理模型（人声分离 / ASR / 音高提取 / SVC）。

> 定位说明：接口契约（[docs/API.md](docs/API.md)）是为「未来被另一个定位相同的框架顶替」
> 而设计的，所以它只描述外部行为，不含任何实现概念。改动契约前请先读那份文档的第 11、12 节。

> **第二阶段（采样器）**：把这个推理服务做成 UTAU/OpenUtau 采样器的设计、映射、
> 参考音频策略与实验结果见 [docs/phase2/DESIGN.md](docs/phase2/DESIGN.md)。
> 一句话：零样本 SVS 一次生成整句，输入是「参考音频 + 音素/时长/F0(pitch 曲线)」，
> 不是传统逐音符拉伸拼接；参考音频必须由**本乐句用到的所有音源采样**组成（规则限制），
> 并按 UTAU CVVC 音素器的规则用 VC/VV 衔接采样拼成连续段，因此接入走 UTAU 外部
> resampler 协议而不 fork OpenUtau。
> **参考音频方案已定稿（V6，2026-12-11）**：CVVC 规则版 + `oto.overlap` 线性接缝 +
> BS.1770 整体响度归一（prompt -20.7 LUFS / 成片 -16 LUFS），后续接入直接复用。
> 当前后端是 SoulX-Singer（即 **"Mureka"-Sampler 0.7B Preview**），终局后端是可替换的
> mureka-synth。

## 快速开始

```powershell
git submodule update --init --recursive
python tools/apply_ggml_patches.py
cmake -S . -B build/svs -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/svs -j 8
```

需要 Vulkan SDK 与 C++17 编译器；无 GPU 时可 `-DGGML_VULKAN=OFF`（自检仍可跑）。
完整说明、Linux、常见问题见 **[docs/BUILD.md](docs/BUILD.md)**。

权重不在仓库内（`models/` 已 gitignore）。从 SoulX-Singer 官方 checkpoint 导出为 GGUF：

```powershell
python tools/export_svs.py --checkpoint <model.pt> --out models/svs-f16.gguf --dtype f16
```

```powershell
# 一次性命令行
build/svs/svs_cli.exe --model models/svs-f16.gguf `
  --phoneset <dir>/phone_set.json `
  --prompt-meta <dir>/prompt_meta.json --target-meta <dir>/target_meta.json `
  --prompt-wav <dir>/prompt_24k.wav `
  --backend Vulkan0 --steps 32 --cfg 3 --cache --out out.wav
```

`svs_cli --help` 有完整参数表。后端名是 **`Vulkan0`**，不是 `vulkan`。

## 形态

| 目标 | 说明 |
|---|---|
| `svs_cli` | 一次性命令行工具（批处理、对拍）|
| `svs_capi` | 稳定 C ABI 动态库，JSON 进 / JSON 出 |
| `svs_serve` | 常驻 HTTP/JSON 推理服务 |
| `svs_selftest` | 契约自检，41 项，**不需要权重/GPU** |

四者共享同一个静态库 `svs_core`，所以数值行为一致。常驻服务只加载一次模型
（一次性进程每次要重付约 3.3 s）：

```powershell
build/svs/svs_serve.exe --model models/svs-f16.gguf --phoneset <dir>/phone_set.json --root . --port 7701
curl http://127.0.0.1:7701/v1/health
```

请求格式、错误码、可复现性语义见 **[docs/API.md](docs/API.md)**。

## 状态

| 里程碑 | 内容 | 状态 |
|---|---|---|
| **M0** | ggml v0.19.0 + Vulkan 构建与算子验证 | 完成（16617/16617 算子测试通过）|
| **M1** | 纯净 SVS runtime（DiT + Vocos）逐阶段对拍 | 完成 |
| — | DBCache FnB0 + TaylorSeer 一阶 | 完成 |
| **M2** | 精度：F16 权重（GGUF，发布格式）| 完成 |
| **M3** | Vulkan kernel 级优化 | 未开始 |
| — | 推理服务化：C ABI + HTTP + 常驻 | 完成 |
| **P2** | 采样器：接入设计 + 参考音频（V6 定稿）+ P0 协议原型 | 调研/设计完成；P0 外部 resampler 原型通过 52 项协议自检（[phase2/p0-protocol.md](docs/phase2/p0-protocol.md)）|

与 Python 参考实现的逐阶段对拍（当前值）：`reference_mel 1.00000000`、
`conditioning 0.99999957`、denoise mel 0.99999（32 步）。

### P0 原型：怎么跑起来

仓库里已经有一个**可用的外部 resampler/wavtool 原型**（不 fork OpenUtau）：

| 文件 | 作用 |
|---|---|
| `tools/mureka_sampler.py` | 双角色采样器：13 参 = resampler，4+11 包络 = wavtool |
| `tools/launcher/` + `tools/build_launcher.ps1` | 编译成 `mureka-resampler.exe`，把命令行原样转发给 Python |
| `tools/utau_protocol_sim.py` | 协议回归（`--selftest`，52 项断言，需常驻推理服务） |

最短路径：先起推理服务，再跑协议自检，最后把 exe 放进 OpenUtau 的 `Resamplers/`。
完整步骤（环境变量、歌手包要求、已知限制）见
[docs/phase2/p0-protocol.md](docs/phase2/p0-protocol.md) §9，链路全景见
[docs/phase2/FLOW.md](docs/phase2/FLOW.md)。

```powershell
build/svs/svs_serve.exe --model models/svs-f16.guq.gguf `
    --phoneset build/ref/phone_set.json --root . --port 7701   # 终端 1
python tools/utau_protocol_sim.py --selftest                   # 终端 2
```

> P0 是**原型**：它是 Python 实现（依赖本机 CPython），并且采用"所有 resampler 调用到齐后
> 才整句合成"的等锁策略，渲染线程数少于音素数时会等到超时降级。这些都在上面的文档里列为 P1 待办。

## 性能（摘要）

官方 example，32 步，cfg 3，两侧 fp16：稳态 **7.92× 实时** vs PyTorch **2.03×**，
显存 4483 MB vs 5911 MB，模型加载 2.2 s vs 26.1 s。DiT denoise 15.7 s → 7.4 s（DBCache，
59.4% 命中）。

分阶段耗时、DBCache 前沿、为什么 DiT 赢而 vocoder 输、VkFFT 评估等完整数据见
**[docs/BENCHMARK.md](docs/BENCHMARK.md)**。

## 已知限制

- **默认路径不逐位可复现**：ggml-vulkan 的 coopmat2 在 Turing 上归约顺序不稳定。
  需要逐位一致用 `--no-coopmat2`（CLI）或 `--deterministic`（服务），代价 2.4–3.0×
  变慢。详见 [docs/NOTES.md](docs/NOTES.md)。
- **推理只在 RTX 2070 + Windows + Vulkan 上验证过**。Linux 侧 CI 覆盖了编译、自检、
  C ABI 与 ctest，但**没有**在 Linux 上跑过真实推理。
- `--cache-downsample` 必须保持 1，`--cache-max-accum` 不能关：这是稳定性要求，
  不只是调优（`downsample=4` 会让 cached/full 决策在运行间翻转）。
- ggml 的 Vulkan matmul 效率约 10.4 TFLOPS，cuBLAS 约 28；上游也没修。这不是调图能解决的。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/BUILD.md](docs/BUILD.md) | 构建、依赖、CMake 选项、CI、常见问题 |
| [docs/API.md](docs/API.md) | `svs/v1` 契约：C ABI、HTTP、JSON、可复现性、顶替检查清单 |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | 与 PyTorch 的端到端对比、分阶段耗时、算子级归因 |
| [docs/NOTES.md](docs/NOTES.md) | 工程日志：实现坑、图优化、验证方法、两个真 bug |
| [docs/phase2/](docs/phase2/) | 第二阶段：采样器设计、OpenUtau 接入、参考音频实验、音源分析 |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | 第三方组件与许可 |

## 测试

```powershell
build/svs/svs_selftest.exe                                  # 契约自检，无需权重/GPU
python tests/abi_smoke.py --lib build/svs/svs_capi.dll      # C ABI 冒烟
python tests/serve_check.py --port 7701                     # 端到端服务检查（需权重）
wsl -d Ubuntu -- bash ./tools/verify_linux_wsl.sh           # 本地复现 CI 的 Linux job
```

CI 见 [.github/workflows/ci.yml](.github/workflows/ci.yml)；它**不跑推理**（模型不在仓库、
runner 无 GPU），只在本地做合成对拍。

## License

**Mozilla Public License 2.0 (MPL-2.0)** — 见 [LICENSE](LICENSE)。

选 MPL 而不是 MIT 的原因：它是**文件级** copyleft。别人可以把本推理服务链接进任何产品
（包括闭源产品），但如果**修改了我们这里的文件**，这些修改需要以同样许可开放。

vendored 的第三方组件保留各自许可：ggml（MIT，git submodule）、pocketfft（BSD-3）。
`patches/` 下是我们自己的 diff，按 MPL-2.0 授权；被 patch 的 ggml 文件仍然是 MIT。
详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
