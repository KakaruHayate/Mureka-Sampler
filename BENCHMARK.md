# SoulX-Singer 推理 benchmark

同一份官方 example 上，PyTorch(fp16) 与 ggml/Vulkan 两个实现的端到端对比。

## 环境

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 2070 (Turing, sm75), 8192 MiB, driver 630.20 |
| CPU | 32 逻辑核 |
| PyTorch 侧 | torch 2.12.1+cu130 / transformers 4.41.2 / python 3.10（conda env `diffsinger`，另建 `--system-site-packages` venv 叠 `transformers==4.41.2`，未改动原环境）|
| ggml 侧 | ggml v0.19.0 (`30bf8685`, 带 `patches/0001` rope 补丁) / Vulkan backend / 模型 `svs-f16.guq.gguf`（F16 权重 + F32 mel 滤波器组）|

## 用例

直接使用仓库自带的官方 example（`example/infer.sh` 的配置）：

- prompt: `example/audio/zh_prompt.mp3` + `zh_prompt.json`（10.37 s，518 帧）
- target: `example/audio/music.json`（51.00 s，2548 帧）
- `control=score`，`n_steps=32`，`cfg=3`，`--auto_shift`
- 两侧都用 fp16 推理

**1x 基准 = 参考音频 + 生成音频 = 10.69 + 50.94 = 61.63 s**（`speedup = 61.63 / 耗时`）

## 方法

- 每侧跑多次取**中位数**；ggml 的两种形态**交替执行**（这台机器持续负载会降频，先跑完一个配置会让后跑的吃亏）
- 计时来自各自的 `steady_clock` + GPU 侧同步；显存峰值由 `nvidia-smi` 50 ms 采样（torch 另外记录 `max_memory_allocated`）
- 复现：`python bench/bench_ggml.py --reps 4`、`bench\venv-soulx\Scripts\python.exe bench\bench_torch.py --reps 5`

## 总览

| | PyTorch fp16 | ggml 无 cache | ggml + DBCache |
|---|---|---|---|
| 模型加载 | **26.10 s** | **2.04 s** | **2.04 s** |
| 后端初始化 | —（含在上行）| 0.90 s | 0.89 s |
| 单次推理（稳态）| 30.22 s | 16.79 s | **8.40 s** |
| 端到端（含加载）| 56.45 s | 20.07 s | **11.59 s** |
| **实时倍率（含加载）** | **1.09×** | **3.07×** | **5.32×** |
| **实时倍率（稳态）** | **2.03×** | **3.67×** | **7.34×** |
| RTF（含加载 / 稳态）| 0.916 / 0.492 | 0.326 / 0.272 | **0.188 / 0.136** |
| **显存峰值** | **5911 MB** | **4005 MB** | **4264 MB** |
| cache 命中率 | — | — | **59.4%**（13 full / 19 cached）|

稳态 = 服务常驻、模型只加载一次后的每请求耗时（用户实际部署形态）。

## 分阶段耗时（毫秒，中位数）

| 阶段 | PyTorch fp16 | ggml 无 cache | ggml + DBCache |
|---|---|---|---|
| 文本/音素预处理 | 128 | 2 | 2 |
| mel（prompt）| 2 | 30 | 30 |
| conditioning | 22 | 158 | 153 |
| **DiT denoise（32 步）** | **29979** | **16024** | **7586** |
| vocoder | 87 | 484 | 457 |
| 单次合计 | 30218 | 16798 | 8228 |

两条关键比值：

- **DiT denoise**：ggml 比 torch 快 **1.87×**（无 cache）/ **3.95×**（有 cache）
- **模型加载**：ggml(GGUF) 比 torch 快 **12.8×**（2.04 s vs 26.10 s）
- **vocoder**：torch 比 ggml 快 **5.6×**（87 ms vs 484 ms）← ggml 侧唯一的劣势项

## 输出

| 文件 | 时长 | 峰值 | RMS |
|---|---|---|---|
| `build/bench/out_ggml_cache_on.wav` | 50.940 s | 0.563 | 0.0788 |
| `build/bench/out_ggml_cache_off.wav` | 50.940 s | 0.993 | 0.1001 |
| `build/bench/torch_fp16.wav` | 50.940 s | 0.609 | 0.0868 |

三者时长一致、均非静音。

## 质量说明（重要）

- **ggml 与 torch 的波形无法逐点比对**：两侧初始噪声不同（torch 内部随机，ggml 用固定 noise 文件），内容本就无关，实测波形余弦 ≈ 0（−0.0003）。这一栏只能比**耗时/显存**，不能比波形。
- **cache on/off 用的是同一噪声**，因此这一对可以比：**mel 余弦 0.99948**（DiT 输出层面几乎一致），波形余弦 **0.901**。波形差异被 vocoder 放大是因为它是幅度+相位合成：mel 是归一化 log 域，`max_abs` 0.556 的局部离群经 `exp` 后是数倍的线性幅度差，且相位对输入极敏感。听感需要人工确认。
- 与参考实现的数值一致性另有专项验证（同一噪声、逐阶段对拍）：`reference_mel 1.00000000`、`conditioning 0.99999956`、`velocity 0.99999586`、`vocos_spec 0.99997370`、`waveform 0.99992430`。详见 NOTES.md。

## 听感差异归因（cache on/off）

听感上 cache on/off 差异明显，用「交换 mel」把 DiT 和声码器的责任切开
（`bench/swap_mel.py`、`bench/split_vocoder.py`、`bench/mel_err.py`）。

**结论：不是声码器的问题，差异全部来自 mel（DiT/cache）。**

| 对照 | wave_cos |
|---|---|
| cache on/off，我们自己的声码器 | 0.901 |
| cache on/off，**reference(torch) 声码器** | **0.882** |
| 同一 mel，我们 vs reference 声码器（滞后对齐后）| **0.991 / 0.972** |
| 同一 mel，两个声码器（未对齐，直接逐点）| 0.03（纯属长度/延迟错位，无意义）|

- 换成 reference 声码器后差异几乎不变（0.901 → 0.882）→ 声码器不是原因
- 两个声码器在**同一 mel** 上滞后对齐后 0.97–0.99 → 我们的声码器是忠实的
  （与早前逐阶段对拍的 `waveform 0.99992430` 一致）

**cache 误差的形态**（`mel_on` vs `mel_off`，同一噪声）：

| 指标 | 值 |
|---|---|
| mel 余弦 | 0.99948 |
| delta 均值 / 标准差 | +0.0131 / 0.0544（信号 std 1.047）→ **约 5% L2** |
| 每帧 max&#124;delta&#124; 的 p50 / p90 / p99 | **0.134 / 0.201 / 0.287** |
| &gt;0.5 的帧 | 2 / 2548（0.1%）|
| 首尾帧偏差量级 | 一致（不随时间累积）|
| 均匀偏移占总误差 | 23%（其余是结构性残差）|

即：**几乎每一帧都在偏（最差通道约 13–20% of std），不是少数 glitch，也不随时间漂移**。
这就是听感差异的来源——`mel cosine 0.9995` 在数值上很好，但在归一化 log-mel 域
5% 的宽带误差经声码器合成后是可听的。

**要更好的听感就下调 DBCache 保守度**（NOTES 的前沿表）：`--cache-max-accum 0.05`
→ 50% 命中、mel cosine 0.99990（误差再小 5 倍）；`0.10`（当前默认）→ 59.4% / 0.99948。
两层之间的量级差别与这里的听感判断应当在同一档上；若 0.05 仍有差异，下一步该查
TaylorSeer 的一阶外推（cached 步的残差复用是误差源，而不是阈值本身）。



## 结论

1. **ggml/Vulkan 全面胜出**：稳态 7.34× 实时 vs torch 2.03×（快 3.6×），显存少 28%，加载快 12.8×。
2. **DBCache 是最大增量**：DiT 16.02 → 7.59 s（2.11×），命中率 59.4%，代价是 mel 余弦 0.99948。
3. **vocoder 是 ggml 侧唯一短板**：484 ms vs torch 87 ms，差 5.6×。绝对量只占稳态的 5.5%，但若要再压时间，这块比 DiT 更值得看（DiT 已经 12–13 TFLOPS，vocoder 主要是 ConvTranspose/col2im 路径）。
4. PyTorch 的 denoise 慢主要不是算力问题：32 步 × cfg2 × 22 层 ≈ 2 万+次 eager kernel launch，单次 ~0.9 s 里相当部分是调度开销；ggml 一次 graph upload 提交整个 step。
