# SoulX-Singer 推理 benchmark

同一份官方 example 上，PyTorch(fp16) 与 ggml/Vulkan 两个实现的端到端对比。

> **数据的时间点**：主机级测量（加载、denoise、vocoder、显存、实时倍率）取自
> `7f2ec3a` 之前的版本，也就是「两个真 bug」修复之前。那两个 bug
> （iSTFT 用了 `center` 而非 `padding="same"`；mel2note 帧数多算一帧）不改变计算量
> 的量级——帧数只差 1/2548 = 0.04%——所以这里的耗时与显存结论仍然成立。
> 受影响的是**输出本身**：修复后 target 从 2548 帧变成 2547 帧，且 240 采样对齐与尾部
> 20 ms 修正了。凡是受影响的条目都在下面就地标注。
>
> 用例口径也不止一种：本文主机级表格用官方 `zh_prompt`（518 帧 prompt）；
> DBCache 那一节用 `tianchi_000.wav` 片段（321 帧 prompt），因为那条 house rule 要求
> `prompt_frames == target_frames`。两者不可直接互比。

## 环境

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 2070 (Turing, sm75), 8192 MiB, driver 630.20 |
| CPU | 32 逻辑核 |
| PyTorch 侧 | torch 2.12.1+cu130 / transformers 4.41.2 / python 3.10（独立 venv 叠加固定版本的 transformers，未改动原环境）|
| ggml 侧 | ggml v0.19.0 (`30bf8685`, 带 `patches/0001` rope 补丁) / Vulkan backend / 模型 `svs-f16.guq.gguf`（F16 权重 + F32 mel 滤波器组）|

## 用例

直接使用仓库自带的官方 example（`example/infer.sh` 的配置）：

- prompt: `example/audio/zh_prompt.mp3` + `zh_prompt.json`（10.37 s，518 帧）
- target: `example/audio/music.json`（51.00 s；当前实现生成 **2547 帧**，本文测量时为修复前的 2548 帧）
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
| 模型加载 | **26.10 s** | **2.17 s** | **2.17 s** |
| 后端初始化 | —（含在上行）| 0.87 s | 0.87 s |
| 单次推理（稳态）| 30.22 s | 16.86 s | **7.78 s** |
| 端到端（含加载）| 56.45 s | 19.41 s | **11.22 s** |
| **实时倍率（含加载）** | **1.09×** | **3.17×** | **5.49×** |
| **实时倍率（稳态）** | **2.03×** | **3.66×** | **7.92×** |
| RTF（含加载 / 稳态）| 0.916 / 0.492 | 0.315 / 0.273 | **0.182 / 0.126** |
| **显存峰值** | **5911 MB** | **4201 MB** | **4483 MB** |
| cache 命中率 | — | — | **59.4%**（13 full / 19 cached）|

> denoise 在各次运行间有 13.7–15.7 s 的波动（这台机器持续负载会降频），上表取中位数。

## 分阶段耗时（毫秒，中位数）

| 阶段 | PyTorch fp16 | ggml 无 cache | ggml + DBCache |
|---|---|---|---|
| 文本/音素预处理 | 128 | 2 | 2 |
| mel（prompt）| 2 | 29 | 29 |
| conditioning | 22 | 100 | 99 |
| **DiT denoise（32 步）** | **29979** | **15679** | **7403** |
| vocoder | 87 | 285 | 280 |
| 单次合计 | 30218 | 16095 | 7813 |

三条关键比值：

- **DiT denoise**：ggml 比 torch 快 **1.91×**（无 cache）/ **4.05×**（有 cache）
- **模型加载**：ggml(GGUF) 比 torch 快 **12.0×**（2.17 s vs 26.10 s）
- **vocoder**：torch 仍快 3.2×（87 ms vs 280 ms）；差距已从 5.6× 收窄到 3.2×，
  剩下的全部是 matmul 效率（隔离测量：ggml **10.4** TFLOPS vs cuBLAS **≈28**。
  早期引用的 7.3 / 14.7 分别被 `GGML_VK_PERF_LOGGER` 的提交开销和 profiler 口径低估了，见下文）

### conditioning 的 100 ms 是什么

conditioning = 3 个 embedding 查表 + preflow（4 个 ConvNeXtV2 块）+ expand_states +
f0 encoder。它**不是真的慢**：同一形状在进程内重复调用只要 **12 ms/次**（比 torch 的
22 ms 还快）。benchmark 里的 100 ms 主要是**首次 shader 编译**——CLI 每次都是冷进程，
而 Vulkan 的 pipeline 是按 (op, dtype, shape-config) 懒创建的。常驻服务下每个形状只付一次。

### vocoder 的 280 ms 拆解

| 段 | 耗时 |
|---|---|
| compute（网络）| ~215 ms |
| build（iSTFT 矩阵，一次性）| 21–26 ms |
| iSTFT overlap-add（host）| 38 ms |

网络里约 **123 ms** 是 30 层的 `pwconv1/pwconv2`（**1.28 TFLOP**，10.4 TFLOPS），
其余约 90 ms 是 depthwise conv 的移位乘加和逐元素算子。**DSP（iSTFT）只占 8%**，
稠密 DFT 矩阵乘修好 dtype 后只剩 2.08 ms，所以 VkFFT 这类替换没有意义——详见 NOTES。

> 注意这台机器的时钟 ramp 很强：只跑 2 步时同一个 vocoder 要 432 ms，跑满 32 步
> （GPU 已经升到高功耗状态）只要 280 ms。上表用的是满载值。

## ggml 上游版本对比（结论：没有收益）

我们 pin 在 `30bf8685`（v0.19.0），上游 master 已经领先 **1301 个 commit**。用
`bench/mm_bench`（独立 matmul 微基准，可分别链接任意 ggml 树，跑我们的真实 shape）
交替测量：

| shape | 上游 master | 我们 pin 的 |
|---|---|---|
| vocos pwconv1 k=1024 m=4096 n=2548\* | 10867 | 10920 |
| vocos pwconv2 k=4096 m=1024 n=2548\* | 9526 | 9723 |
| DiT down_proj k=1024 m=4096 n=2869 | 10537 | 10672 |
| DiT o_proj k=1024 m=1024 n=5417 | 8530 | 9636 |
| DiT gate_up k=1024 m=8192 n=5417 | 11734 | 11894 |
| square k=4096 m=4096 n=4096 | 14697 | 13291 |

\* 这些 shape 里的 `n=2548` 是修复前的帧数；现在是 2547，差 0.04%，不影响结论。

（GFLOPS，第二轮 40 次平均）

**差异全部落在 ±10% 噪声内，没有系统性优势。** 第一轮曾看到「上游快 8–15%」，
反转测试顺序后就消失了——那是暖机顺序造成的假象（后跑的一方 GPU 已经热起来）。
升级 1301 个 commit 换不到 matmul 性能，还要重打 rope 补丁、处理 API 变动，不值得。

两张表放在一起能看出真正的天花板：ggml 在这张卡上做 F16 matmul 就是 **10–14 TFLOPS**，
而 cuBLAS 约 **20 TFLOPS**（按 torch 87 ms 完成同样 1.28 TFLOP 推算）。这个差距是
ggml-vulkan 在 Turing 上的 tiling 特性，**上游没有解决**，不是升级能拿到的。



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

> **2026-12-23 注**：上面这组对拍数字（以及本页其它 score 模式的参考对照）是在当时
> score 模式**仍把 meta 里的 f0 喂进 f0_encoder** 时测的；官方 example 的 meta 自带 f0，
> 所以属于旧行为。score 模式已改为与上游一致（f0 通道置零，音高只走 `note_pitch`），
> 该配置的旧参考 dump 失效，详见 NOTES「score / melody 的 control 语义」。修复后
> conditioning 对拍为 `0.99999912`。同配置的 A/B（cache on/off 等）不受影响。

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

**cache 误差的形态**（`mel_on` vs `mel_off`，同一噪声，修正帧数前的旧数据）：

> 注意：下表是在 iSTFT / 帧数两个 bug 修好之前测的。修正后用 `bench/dbcache_sweep2.py`
> 重跑的结果见本节末尾「修正后的 DBCache 指标」。

| 指标 | 值 |
|---|---|
| mel 余弦 | 0.99948 |
| delta 均值 / 标准差 | +0.0131 / 0.0544（信号 std 1.047）→ **约 5% L2** |
| 每帧 max&#124;delta&#124; 的 p50 / p90 / p99 | **0.134 / 0.201 / 0.287** |
| &gt;0.5 的帧 | 2 / 2548（0.1%）|
| 首尾帧偏差量级 | 一致（不随时间累积）|
| 均匀偏移占总误差 | 23%（其余是结构性残差）|

### 修正后的 DBCache 指标

之前的判断「`wav_cos = 0.90` 说明 mel 余弦 0.9995 是能听出来的」**不成立**：波形余弦是
相位敏感指标。同一份 mel 上，两个独立的 torch 实现（官方 vs `ref_svs.py`）自己也只有
0.9968，所以 0.9 这个量级在 fp16 下属于相位噪声。

改用相位无关的 log-mel 余弦（`wav_mel`）重测（32 步，mc=12，无 cache 基线 15287 ms）：

| accum | 命中率 | mel_cos | **wav_mel（感知）** | wav_cos | denoise |
|---|---|---|---|---|---|
| 无 cache | — | 1.0 | 1.0 | 1.0 | 15287 ms |
| **0.05** | 50.0% | 0.9999049 | **0.999198** | 0.939 | 8408 ms |
| **0.10**（默认）| 59.4% | 0.9994159 | **0.998426** | 0.886 | 8009 ms |
| 0.15 | 59.4% | 0.9958077 | 0.995796 | 0.734 | 7254 ms |
| 0.20 | 65.6% | 0.9921151 | 0.993200 | 0.679 | 6475 ms |

`mel_cos` 是尺度无关的，所以 DBCache 带来的整体响度下降不计入——这与「响度偏小影响不大」
一致。按感知指标，默认 `accum=0.10` 是 **0.9984**，保守档 `0.05` 是 **0.9992**。

（另外，先前「听感差异挺大」的主观判断是在**带 bug 的输出**上做的：整体位移 240 采样、
尾部少 20 ms、末帧是外推的额外帧。修完之后值得重新听一遍再定 `accum`。）

即：**几乎每一帧都在偏（最差通道约 13–20% of std），不是少数 glitch，也不随时间漂移**。
这个形态本身仍然成立，但由它推出的「所以一定可听」**不成立**——见上一节的修正：
判据应当是相位无关的 log-mel 余弦（`accum=0.10` 时 0.9984），而不是波形余弦。

**想更保守就下调 `--cache-max-accum`**：`0.05` → 50% 命中、感知余弦 0.9992；
`0.10`（当前默认）→ 59.4% / 0.9984。若 0.05 仍不满意，下一步该查 TaylorSeer 的一阶
外推（cached 步的残差复用是误差源，而不是阈值本身）。



## 结论

1. **ggml/Vulkan 全面胜出**：稳态 7.92× 实时 vs torch 2.03×（快 3.9×），显存少 24%，加载快 12×。
2. **DBCache 是最大增量**：DiT 15.68 → 7.40 s（2.12×），命中率 59.4%，代价是 mel 余弦 0.99942、相位无关的感知余弦 0.9984（判据见「修正后的 DBCache 指标」）。
3. **vocoder 已从 5.6× 劣势收窄到 3.2×**：靠把 depthwise conv 从 `im2col + batched matvec`
   改成移位乘加（`src/svs/dwconv.h`），compute 598 → 278 ms。
4. **DiT 赢在结构，vocoder 输在算力**——两者不是同一件事，详见下节。

## 为什么 DiT 快 4× 而 vocoder 慢 3.2×

这不是「vocoder 的 matmul 有问题」。实测两边的算子级数据后结论很清楚。

**ggml 的 matmul 效率在两个网络里一样（10.4–12.5 TFLOPS）**：
DiT 的 qkv/o_proj/gate_up/down_proj 分别是 11289 / 11096 / 11393 / 12472 GFLOPS，
vocoder 的 pwconv1/pwconv2 是 10867 / 9526 GFLOPS。

**torch 的 matmul 其实比我们快 2.4×**（`torch.profiler`，32 步 DiT + 1 次 vocoder，共 29.08 s）：

| 内核 | ms | 占比 |
|---|---|---|
| cuDNN SoftMaxForward（**未融合**）| 6995.6 | **24.1%** |
| cutlass gemm 64×64 tn（attention QK^T）| 4248.4 | 14.6% |
| elementwise（LN/GELU/残差）| 3264.5 | 11.2% |
| float16_copy（**autocast 转换**）| 3031.8 | **10.4%** |
| turing_fp16 gemm 256×128（FFN 线性层）| 2855.1 | 9.8% |
| cutlass gemm 64×64 nn（attention PV）| 2508.9 | 8.6% |
| BUnaryFunctor | 2025.5 | 7.0% |

按 FLOP 折算：torch 的 FFN 线性层 **≈28 TFLOPS**、attention 两个 gemm **≈27 TFLOPS**
（ggml 是 11.4）。**但 torch 把 56% 的时间花在非 matmul 上**：独立 softmax kernel 7.0 s
（每次读写完整 `[2,16,5614,5614]` fp16 ≈ 2.0 GB，纯带宽打满——即「物化 T×T 再 softmax」，
不是 flash attention）+ autocast 的 fp16 拷贝 3.0 s + 逐元素 6.2 s。

ggml 用 `ggml_flash_attn_ext`，QK^T+softmax+PV 融在一个 kernel 里，T×T 从不落地；再叠加
融合 CFG 与整图提交，那 56% 基本不存在。**所以 DiT 我们赢在结构。**

vocoder 没有任何 attention、只有一次前向，torch 那边没有可以被削掉的结构浪费，
于是它 2.4 倍的 kernel 优势直接体现——**vocoder 输在纯算力**。

推论：缩小 vocoder 差距的唯一路径是把 ggml 的 matmul 效率从 10.4 提到 ~28 TFLOPS，
而上面实测证明上游也没有做。不是调图能解决的。

## VkFFT 实测（以及为什么仍然不接）

针对 iSTFT 这个场景直接测了 VkFFT（`bench/vkfft_bench`，自带 Vulkan 上下文，
c2r n=1920 / batch=2548 / f32）：

| | 耗时 | 有效带宽 |
|---|---|---|
| VkFFT v1.2.31 | **0.288–0.321 ms** | 122–136 GB/s（39.2 MB 流量）|
| 我们（稠密 IDFT matmul，F16）| 2.080 ms | — |
| | **VkFFT 快 6.5–7.2×** | |

VkFFT 确实快 7 倍，但绝对量是 **1.79 ms**，只占一次 7.9 s 请求的 **0.023%**——
噪声级别。而接入需要新增 VkFFT+glslang 依赖、和 ggml-vulkan 共享 VkBuffer（得上本地
补丁）、以及重跑全部对拍（FFT 求和顺序不同）。**投入产出为负。**

这个判断完全建立在「已把 iSTFT 权重修回 F16」之上：若仍是 F32（73.4 ms），VkFFT
能省 73.1 ms（0.93%）——仍然不是决定性的。基准保留在仓库里，vocoder 若变化可重跑复查。
