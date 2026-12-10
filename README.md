# Mureka-Sampler

Scaling the UTAU sampler through pre-trained generative models.

当前实现：SoulX-Singer SVS 推理，直接用 ggml + Vulkan。范围刻意收窄：

- **DiT** — 22 层 DiffLlama flow-matching denoiser（CFG、midpoint Euler）
- **Vocos** — 30 块 ConvNeXtV2 声码器 + host 侧 iSTFT
- **DBCache** — FnB0 块缓存 + 一阶 TaylorSeer 预测

不实现也不依赖任何外部预处理模型（人声分离 / ASR / 音高提取 / SVC）。

## Status

| 里程碑 | 内容 | 状态 |
|---|---|---|
| **M0** | ggml v0.19.0 + Vulkan 构建与全量算子验证 | **完成**（16617/16617 算子测试通过）|
| **M1** | 纯净 SVS runtime（DiT + Vocos）逐阶段对拍 | **完成** |
| — | DBCache FnB0 + TaylorSeer 一阶 | **完成** |
| **M2** | 精度与量化：F16 权重、Q8_0 混合权重 | **完成**（F16 激活计算未做）|
| **M3** | Vulkan kernel 级优化 | 未开始 |

### 精度 / 量化（M2）

三种权重格式都支持，用 `tools/export_svs.py --dtype` 导出。峰值显存为整条
流水线（diT 32 步 + Vocos）。denoise 为同批次交错测量的 3 次中位数。

| 格式 | 文件 | 加载 | denoise(32) | 峰值显存 | vel_cond | waveform |
|---|---|---|---|---|---|---|
| `f32` | 2818 MB | 3817 ms | 32.8 s | 5337 MiB | 0.99999572 | 0.99992666 |
| **`f16`（默认）** | **1410 MB** | **2495 ms** | **29.5 s** | **3953 MiB** | **0.99999583** | **0.99992521** |
| `q8` | 801 MB | 1638 ms | 28.6 s | 3425 MiB | 0.99998958 | 0.99945252 |

F16 是默认：体积和显存都减半，速度提升约 10%，而对拍指标与 F32 完全一致
（差异在噪声内）。

Q8_0 只量化 matmul 权重（DiT 22 层 + Vocos pwconv/head），norm/bias/卷积核/
embedding 表保持 F16。它的显存比 F16 再省 528 MiB、加载再快 34%，但
waveform cosine 从 0.99993 降到 0.99945 —— 是**可测的**下降，适合小显存场景，
默认不启用。

```powershell
python tools/export_svs.py --checkpoint <model.pt> --out models/svs-f16.bin --dtype f16
python tools/export_svs.py --checkpoint <model.pt> --out models/svs-f16.gguf --dtype f16
```

导出器直接输出两组合并后的权重，所以**新导出的 `.bin` 可以直接用**：

| 合并 | 形状 | 收益 |
|---|---|---|
| `mlp.gate_up_proj.weight` | `{1024, 8192}` | FFN 从 2 matmul + `silu` + `mul` 变成 1 matmul + 1 个 `ggml_swiglu` |
| `self_attn.qkv_proj.weight` | `{1024, 3072}` | 每层 3 次 matmul → 1 次，层输入只读一遍 |

只有**旧的**（未合并的）`.bin` 需要补一步（可叠加两次）：

```powershell
python tools/repack_svsw.py --gate-up  models/old.bin models/old.gu.bin
python tools/repack_svsw.py --fuse-qkv models/old.gu.bin models/old.guq.bin
```

`tools/repack_svsw.py --list` 可以查看容器内容。默认 `--dtype f16`，这是发布格式，
也是后续导出 GGUF 用的唯一精度；`f32` 仅用于对拍排查。

### 对拍结果（Vulkan，对比 Python 参考）

| 阶段 | cosine | max_abs |
|---|---|---|
| reference_mel | 1.00000000 | 1.55e-4 |
| conditioning | 0.99999960 | 1.33e-2 |
| vel_cond | 0.99999586 | 2.4e-2 |
| vel_uncond | 0.99999279 | 4.4e-2 |
| vocos_spec | 0.99997193 | 4.5e0 |
| waveform | 0.99992666 | 1.53e-1 |

### 性能（RTX 2070，32 步，T=2869 / L=2548）

| 配置 | 耗时 |
|---|---|
| DiT denoise（基线，32 步，F16） | ~15 s |
| DiT denoise + DBCache（默认 accum=0.10） | **~7.6–7.8 s**（59.4% 命中，mel cosine 0.99942）|| Vocos | ~0.5 s |

attention 的 k/v 已改为 F16（后端有 f32-q / f16-kv 的 tensor core 路径），
FA 吞吐 4420 → 19370 GFLOPS，单步从 302 ms 降到 62 ms；用 `--no-f16-attn` 可退回 F32。

attention 经过两轮优化（CFG 两条 lane 从融合 2T 序列改为两次无 mask 的分段调用），
单步 GPU 时间从 1080 ms 降到 745 ms（-31%）。iSTFT 已搬到 GPU（一次 matmul，窗口与
Hermitian 对称折进常量矩阵），host 侧只剩 overlap-add：243 ms → 37 ms。

## 构建

需要 Vulkan SDK、MSVC 与 CMake。

```powershell
git submodule update --init --recursive
python tools/apply_ggml_patches.py     # 给 ggml 打本地性能补丁（见 patches/）
cmake -S . -B build/svs -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/svs --config Release -j 8
```

## 权重

`models/*.bin` 不在仓库内。从 SoulX-Singer 官方 checkpoint 导出（推荐 F16）：

```powershell
python tools/export_svs.py `
  --checkpoint <path-to>/model.pt `
  --out models/svs-f16.bin --dtype f16
```

## 用法

```powershell
build/svs/svs_cli.exe `
  --model models/svs-f16.bin `
  --phoneset <dir>/phone_set.json `
  --prompt-meta <dir>/prompt_meta.json --target-meta <dir>/target_meta.json `
  --prompt-wav <dir>/prompt_24k.wav `
  --backend Vulkan0 --stage full `
  --steps 32 --cfg 3 --out out.wav
```

后端名是 `Vulkan0`。

DBCache 默认关闭：

```
--cache                  启用 FnB0 缓存
--cache-fn 2             跳过 Mn 的 block 数（Fn）
--cache-threshold 0.15   velocity 相对 L1 变化阈值
--cache-max-cont 12      连续命中上限
--cache-downsample 1     命中度量按每 N 帧求值（1 = 全帧；不要用 4，见下）
--cache-max-accum 0.10   漂移累计超过该值强制全算（0 = 关）
--explicit-attn          用显式 attention（参考实现，占 2.1 GB）
--no-f16-attn            attention 的 k/v 用 F32（默认用 F16，约慢 2.5×）
--fused-attn             融合 2T 序列的 flash attention（A/B 对照，慢 25%）
--no-coopmat2            全局关闭 coopmat2（逐位可复现，2.4–3.0× 慢）
```

`--cache-max-accum` 和 `--cache-downsample 1` 是**稳定性要求**，不只是调优：
`downsample=4` 时残差只按 1/4 帧采样却做硬阈值判定，GPU 的逐次数值差异会翻转
cached/full 决策，同一配置可能给出 cosine 0.999 或 0.605。默认值经扫描选定
（32 步：59.4% 命中，mel cosine 0.99942 vs 无缓存）；[NOTES.md](NOTES.md) 的
`## DBCache 参数扫描` 一节有完整的前沿表。

## 参考实现与对拍

**基准用例规定：`prompt_frames == target_frames`。** 用
`tools/make_equal_length_case.py` 把 target 截断到与 prompt 相同帧数
（保持内容不同）。现有等长用例在 `build/eq`（321 / 321 帧）。

`tools/ref_svs.py` 只用 torch/numpy 复现上游推理路径，逐阶段导出张量用于对拍。
它刻意不依赖 transformers / diffusers。

```powershell
python tools/ref_svs.py --stage all --steps 32 --cfg 3 --vel-steps 32 ...
build/svs/svs_cli.exe ... --ref-dir build/eq --steps 32 --cfg 3
```

**对拍方法很重要**：32 步的 mel 无法跨语言对上，因为该 ODE 在 32 步里会把单步
误差放大约 1.6e4 倍（实测按 1.35×/步 几何增长）。有意义的锚点是单步 velocity、
前 2–4 步的 latent、以及 conditioning/mel 前端；长跑稳定性用同实现不同配置
A/B 评估。

另外 `--stage velocity` 的 `t = 0.5 / steps`，必须与生成参考时的 `--vel-steps`
一致。

## 已知问题

**`ggml-vulkan` 的 coopmat2 路径在 Turing（RTX 20xx）上非确定。** 同一条命令
重复运行结果不逐位一致；`GGML_VK_DISABLE_COOPMAT2=1` 可变成逐位一致（实测
`identical=True`），代价是 2.4–3.0× 变慢（25–31 s → 73 s）。

关闭后精度反而略好，说明 cm2 路径在 Turing 上不只是不确定，精度也略差：

| 模式 | 32 步耗时 | 确定性 | vel_cond | waveform |
|---|---|---|---|---|
| 默认（coopmat2 开） | 25–31 s | 否 | 0.99999572 | 0.99992666 |
| `--no-coopmat2` | 73 s | **逐位一致** | 0.99999965 | 0.99998179 |

已排除：split-K（本项目 `split_k=1`，reduce 不参与）、async 提交、命令缓冲
串行化、算子融合，以及「只有 FA 的 cm2 kernel」这一假设（把 Turing 上的
`FA_COOPMAT2` 强制降级到 `FA_SCALAR` 后仍然不一致，且慢 3×）。所以问题在
coopmat2 matmul 本身，属 upstream 范畴。

### ggml 本地补丁

`patches/` 下的补丁是针对 pristine submodule 的本地改动，用
`python tools/apply_ggml_patches.py` 应用（幂等，`--check` 只检查状态）。
目前只有一个，是纯性能修复：

| 补丁 | 改动 | 收益 |
|---|---|---|
| `0001-rope-workgroup-occupancy.patch` | Vulkan rope shader 的 workgroup 从 `(1,256)` 改成 `(32,8)`，x/y 角色互换（x=pair、y=row）| rope 605 → 128 µs/次（**4.7×**），约 21 ms/步 |

未打补丁时 CMake 会在 configure 阶段给出 WARNING（仍能构建，只是 rope 慢）。

## Benchmark

与 PyTorch(fp16) 官方实现的端到端对比（官方 example，32 步，cfg 3）：稳态 **7.34× 实时**
vs torch **2.03×**，显存 4264 MB vs 5911 MB，加载 2.0 s vs 26.1 s。完整数据、分阶段
耗时、复现命令见 [BENCHMARK.md](BENCHMARK.md)。

详见 [NOTES.md](NOTES.md)，其中记录了 20 条实现坑、图优化分析、以及 DBCache
与本次 coopmat2 排查的完整实测数据。

## License

**Mozilla Public License 2.0 (MPL-2.0)** — 见 [LICENSE](LICENSE)。

选 MPL 而不是 MIT 的原因：它是**文件级** copyleft。别人可以把本推理服务链接进任何产品
（包括闭源产品），但如果**修改了我们这里的文件**，这些修改需要以同样许可开放。

vendored 的第三方组件保留各自许可，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：
ggml（MIT，git submodule）、pocketfft（BSD-3）。`patches/` 下是我们自己的 diff，按
MPL-2.0 授权；被 patch 的 ggml 文件仍然是 MIT。
