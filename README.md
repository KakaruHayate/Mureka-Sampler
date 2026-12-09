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
| **M2** | 精度与量化（F16 / Q8 混合） | 未开始 |
| **M3** | Vulkan kernel 级优化 | 未开始 |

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
| DiT denoise（基线） | ~33 s |
| DiT denoise（DBCache, 阈值 0.06） | ~25 s（1.34×）|
| Vocos | ~2.3 s |

## 构建

需要 Vulkan SDK、MSVC 与 CMake。

```powershell
git submodule update --init --recursive
cmake -S . -B build/svs -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/svs --config Release -j 8
```

## 权重

`models/svs-f32.bin`（2.8 GB）不在仓库内。从 SoulX-Singer 官方 checkpoint 导出：

```powershell
python tools/export_svs.py `
  --checkpoint <path-to>/model.pt `
  --out models/svs-f32.bin --dtype f32
```

## 用法

```powershell
build/svs/svs_cli.exe `
  --model models/svs-f32.bin `
  --phoneset <dir>/phone_set.json `
  --prompt-meta <dir>/prompt_meta.json --target-meta <dir>/target_meta.json `
  --prompt-wav <dir>/prompt_24k.wav `
  --backend Vulkan0 --stage full `
  --steps 32 --cfg 3 --out out.wav
```

后端名是 `Vulkan0`。

DBCache 默认关闭：

```
--cache                 启用 FnB0 缓存
--cache-fn 2            跳过 Mn 的 block 数（Fn）
--cache-threshold 0.06  velocity 相对 L1 变化阈值
--cache-max-cont 3      连续命中上限
--explicit-attn         用显式 attention（更确定性，但占 2.1 GB）
```

## 参考实现与对拍

`tools/ref_svs.py` 只用 torch/numpy 复现上游推理路径，逐阶段导出张量用于对拍。
它刻意不依赖 transformers / diffusers。

```powershell
python tools/ref_svs.py --stage denoise --steps 2 --out-dir build/ref2 ...
build/svs/svs_cli.exe ... --stage denoise --ref-dir build/ref2 --steps 2
```

注意 `--stage velocity` 的 `t = 0.5 / steps`，必须与生成参考时的 `--vel-steps` 一致。

## 已知问题

**`ggml_flash_attn_ext` 在 Vulkan 上不确定。** 同一条命令跑两次（8 步）：

| attention | cosine | max |
|---|---|---|
| 显式 softmax | 0.99997318 | 0.082 |
| flash | 0.99882215 | 1.04 |

32 步整条流水线的波形 cosine 只有 0.748——这是当前最大的质量隐患。
`--explicit-attn` 可规避，但与缓存模式的两张图一起会超出 8 GB 显存。

详见 [NOTES.md](NOTES.md)，其中记录了 20 条实现坑、图优化分析、以及 DBCache
的完整设计与实测数据。

## License

MIT — 见 [LICENSE](LICENSE)。
