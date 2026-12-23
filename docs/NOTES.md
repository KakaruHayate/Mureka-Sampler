# SoulX-Singer SVS runtime — 实现笔记

> 这份文档是**工程日志**：记录每一步为什么这么做、踩了哪些坑、以及支撑结论的实测数据。
> 它不是使用说明（见 [BUILD.md](BUILD.md) / [API.md](API.md)），也不是性能报告
> （见 [BENCHMARK.md](BENCHMARK.md)）。
>
> **读之前注意**：文档按时间顺序累积，早期章节的数字是在两个 bug 修复之前测的
> （iSTFT 裁剪与帧数，见「两个真 bug」一节）。凡是受影响的结论都已就地标注，
> 但如果你只想看当前有效的数字，直接看 [BENCHMARK.md](BENCHMARK.md)。

## 目录（按主题，正文按时间顺序）

**基线**

- 环境与版本 · 对拍结果 · 性能 · 基线用例（项目规定）

**踩过的坑**

- 关键坑（按踩到的顺序）· 精度预算：F16 推理到底损失了什么 · 已知问题

**性能剖析**

- 性能剖析（4 步累计）· attention：为什么占 47.5% · RoPE：为什么慢
- vocoder 慢在哪：网络，不是 DSP（以及 dwconv 重写）· conditioning 的 115 ms 是编译
- 启动开销剖析（以及为什么 pipeline 缓存没用）· 计算图审计（当前还剩什么）
- **M3 评估：Vulkan kernel 级优化还剩多少**

**优化（已完成 / 已否决）**

- 参考 gsv.cpp 的优化 · FLASH_ATTN 用 F16 的 k/v（最大单项收益）
- 融合序列 2T → T+L · `RMS_NORM_MUL` 融合（根因是图拓扑邻接，已拿下）
- iSTFT 搬到 GPU · FFN 与 elementwise · mel 提取改用 pocketfft
- ggml 补丁：rope kernel 的 workgroup 占用率 · 两条新线索的探索结果 · 图优化缺口
- 试过：gsv.cpp 的「跳过第一步」（结论：这里没用）

**加速：DBCache**

- DBCache（FnB0 + TaylorSeer 一阶）· DBCache 参数扫描（修正版）
- 附：DBCache 的早期扫描（已被取代，仅保留稳定性发现）

**正确性与交付**

- **两个真 bug（iSTFT 裁剪 + 帧数）** ← 想了解验证方法先看这节
- 推理服务化：C ABI + HTTP 接口契约 · 精度与量化（M2）· GGUF 导出（通用格式）

---

## 环境与版本

| 项 | 值 |
|---|---|
| ggml | **v0.19.0** @ `30bf8685ed4eb0a47f2b06229543327749904150` |
| GPU | RTX 2070 8GB |
| Vulkan | SDK 1.4.363, instance 1.4.362 |
| 工具链 | MSVC 14.50 (BuildTools), CMake 4.4.3, Ninja（VS 自带） |
| 权重 | SoulX-Singer 官方 `model.pt`（2.82 GB, FP32），路径由你自己指定 |

Vulkan 能力：`fp16: 1 | bf16: 1 | int dot: 1 | matrix cores: NV_coopmat2v`
（早期判断修正：Turing 上的 Vulkan 确有 coopmat2 路径。）

后端名是 **`Vulkan0`**（不是 `vulkan`）。

---

## 对拍结果（Vulkan，与 Python 参考对比）

| 阶段 | cosine | max_abs |
|---|---|---|
| reference_mel | **1.00000000** | 1.55e-4 |
| conditioning (preflow+f0) | **0.99999960** | 1.33e-2 |
| vel_cond (`--steps 2`) | **0.99999586** | 2.4e-2 |
| vel_uncond (`--steps 2`) | **0.99999279** | 4.4e-2 |
| vocos_spec | **0.99997193** | 4.5e0 |
| waveform (iSTFT) | **0.99992666** | 1.53e-1 |

`--stage velocity` 的 `t` 由 `--steps` 决定（`t = 0.5/steps`）。参考文件
`vel_*_0.npy` 是按 `--vel-steps 2` 生成的，所以对拍时必须传 `--steps 2`，
否则 cosine 只有 0.83（这是 t 不匹配，不是回归）。

> **2026-12-23 注**：这张表是在 score 模式仍消费 meta 的 f0 时测的（官方 example 的
> meta 带 f0）。score 模式改为 f0 置零后该配置的旧参考 dump 失效；重生成后
> conditioning 为 0.99999912。见文末「score / melody 的 control 语义」。

---

## 性能

| 阶段 | 时间 |
|---|---|
| 模型加载 (2.8 GB) | 3.7–8.8 s |
| DiT 32 步 denoise | 24–35 s（运行间有波动） |
| Vocos 声码 | 2.3 s |
| DiT arena (flash attn) | 296 MiB |
| DiT arena (显式 attn) | 2126 MiB |

---

## 关键坑（按踩到的顺序）

### 1. `std::ftell` 在 >2 GB 文件上返回 -1
MSVC 的 `long` 是 32 位。必须用 `_fseeki64` / `_ftelli64`。

### 2. `ggml_init({64<<20, nullptr, true})` 大括号初始化会绑错字段
`true` 被绑到 `mem_buffer` 而不是 `no_alloc`，导致 `ggml_can_mul_mat` 断言。
必须显式用 `ggml_init_params`。

### 3. `ggml_conv_1d` 不支持 depthwise
`GGML_ASSERT(b->ne[1] == a->ne[1])`。要用 `ggml_conv_1d_dw`。

### 4. `ggml_conv_1d` 输出是 `{OL, OC, N}`
bias 要 reshape 成 `{1, C}`，不是 `{C, 1}`。

### 5. `ggml_sum_rows` / `ggml_mean` 归约 ne0
GRN 要沿 note 轴，必须先 transpose。

### 6. `ggml_gelu` 是 tanh 近似
参考用精确 erf，要用 `ggml_gelu_erf`。

### 7. `ggml_soft_max_ext` 的 mask 约束
`mask->ne[0] == a->ne[0]` 且 `mask->ne[1] >= a->ne[1]`。

### 8. 显式 attention 的轴序
```
kp = permute(k,0,2,1,3); qp = permute(q,0,2,1,3)
kq = mul_mat(kp,qp); softmax
vt = permute(v,1,2,0,3); kqv = mul_mat(vt,kq)
out = permute(kqv,0,2,1,3)
```

### 9. preflow 必须 prompt / target 分段跑
深度卷积沿 note 轴，拼接后跑会让卷积看到跨界上下文。

### 10. uncond 分支的 cond 不是 0
参考喂 `zeros_like(cond)`，但模型内部仍跑 `cond_mlp`，所以负分支用的是
`cond_mlp(0)` —— 一个非零常量（bias 经 SiLU 存活）。必须单独算
（`compute_uncond_vec`）。

### 11. npy 的 Fortran / C order 必须分别处理
`np.save` 对转置数组写 `fortran_order: True`。加载器必须读 header 判断，
不能无条件转置（本项目 `mel.npy` 恰好是 C-order）。

### 12. Vocos 的 LayerNorm 必须在 `{1024, T}` 上做
`ggml_conv_1d` 输出是 `{T, OC}`，要先 transpose 成 `{OC, T}` 再 `ggml_norm`。

### 13. `np.rint` / `np.round` 是银行家舍入
`mel2note` 必须显式 round-half-to-even，否则 9 + 27 个位置偏移 1 帧。

### 14. Python 内置 `sum()` 用补偿求和
朴素累加会差一帧（2547 vs 2548）。参考侧要用 Neumaier 补偿。

### 15. `ggml_flash_attn_ext` 要求 mask 是 F16
`GGML_ASSERT(mask->type == GGML_TYPE_F16)`。

### 16. `ggml_flash_attn_ext` 的输出已经是 `{hd, heads, N, 1}`
`result->ne = {v->ne[0], q->ne[2], q->ne[1], q->ne[3]}`。**不要再 permute**，
多一次 permute 会让 cosine 掉到 0.015。

### 17. `ggml_cpy` 的结果是目标张量的视图
`ggml_view_tensor(ctx, b)` —— 跨图交接不可靠。不要用它做图间数据传递。

### 18. 共享一个 gallocr 给多张图不安全
每次 `alloc_graph` 会重映射 buffer，让先前分配的图的张量地址失效。每张图
各自一个 gallocr。（flash attention 让单图 arena 只有 ~300 MiB，够用。）

### 19. **`ggml_scale(未初始化张量, 0.0f)` 不是零**
`0 * NaN/Inf = NaN/Inf`。用 `ggml_new_tensor` 建的张量是未初始化的 arena
内存，乘 0 会保留垃圾。必须从**已初始化的张量**派生零：

```cpp
// 错误
auto z = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHidden, 1), 0.0f);
// 正确
auto z = ggml_scale(ctx, ggml_reshape_2d(ctx, bias_tensor, kHidden, 1), 0.0f);
```

本项目踩了两处：负向 lane 的 zeros 前缀、`cond_mlp(0)` 的输入。

### 20. **arena 布局会影响数值结果**
给图**有条件地**增加输出张量、或在 `ctx_io` 里**有条件地**多分配一个 tensor，
都会改变 arena 布局，进而让结果产生可观差异（本项目曾因此让「0 命中的缓存
路径」与基线偏离到 cosine 0.87）。

规避方法：让不同模式构建出**完全相同**的图和 `ctx_io`（该加的
`ggml_set_output` / persistent tensor 就无条件加上），再在 host 侧决定是否
使用。代价是默认路径多一个 `{1024, 2T}` 输出（约 23 MB）。

---

## 精度与量化（M2）

### 实测（RTX 2070，32 步，T=2869 / L=2548）

denoise 为同批次交错测量 3 次的中位数（单次跨批次测量方差可达 ±20%，
只有交错测量可比）。

| 格式 | 文件 | 加载 | denoise(32) | 峰值显存 | vel_cond | vel_uncond | vocos_spec | waveform |
|---|---|---|---|---|---|---|---|---|
| `f32` | 2818 MB | 3817 ms | 32.8 s | 5337 MiB | 0.99999572 | 0.99999279 | 0.99997193 | 0.99992666 |
| **`f16`** | **1410 MB** | **2495 ms** | **29.5 s** | **3953 MiB** | 0.99999583 | 0.99999276 | 0.99997370 | 0.99992521 |
| `q8` | 801 MB | 1638 ms | 28.6 s | 3425 MiB | 0.99998958 | 0.99998158 | 0.99986810 | 0.99945252 |

**F16 是默认**：体积/显存减半、加载快 35%、denoise 快 10%，而对拍指标与 F32
完全一致（差异都在噪声内）。这条结论很干净——F16 是纯收益。

**Q8_0 是可选**：显存再省 528 MiB、加载再快 34%、速度再快 3%，但 waveform
cosine 从 0.99993 掉到 0.99945。这是**可测**的下降（不是噪声），适合小显存，
默认不启用。

### Q8_0 实现要点

- 块布局 `block_q8_0 = { fp16 d; int8 qs[32] }` = 34 字节 / 32 值，
  块沿 **ne0**（torch 最后一维）排列。
- 必须复刻 `quantize_row_q8_0_ref` 的舍入语义：
  ```
  d  = amax / 127;  id = 1/d (d==0 时取 0)
  qs = roundf(x * id)        # roundf = 半值远离零，不是 np.rint 的半值取偶
  ```
  用 `np.rint` 会在恰好 .5 的元素上与 ggml 不一致。实现里用
  `trunc(x + copysign(0.5, x))`。
- 注意 `id` 由 **float 的 d** 算出，而存盘的是 `fp16(d)` —— 两者不同，
  不要用 fp16 的 d 去反算 id。
- 只量化 matmul 权重（白名单见 `export_svs.py: Q8_PATTERNS`）：
  DiT 的 q/k/v/o + gate/up/down、各 mlp、`cond_emb`、Vocos 的
  `pwconv1/pwconv2`/`head.out`。norm / bias / 卷积核（ne0=7，无法按 32 分块）/
  走 `get_rows` 的 embedding 表 / istft window 一律保持 F16 或 F32。

### 顺带修掉的 bug

`build_modulation_bank` 原来按 `kHidden * sizeof(float)` 从逐层 norm 权重读
1024 个 float。权重变 F16 后张量只有一半字节，直接触发
`tensor read out of bounds` 断言。改成按实际类型读取并转换（`read_as_f32`），
同时让 modulation bank 跟随源权重类型（F16 模型下 184 MB → 92 MB）。

另外在 `load_model` 里加了一条 `e.nbytes != ggml_nbytes(t)` 的显式校验——
量化格式最容易错的就是行宽（`ggml_row_size`），提前报错比在
`ggml_backend_tensor_set` 里撞断言好定位。

### 还没做的

- **F16 激活计算**：目前激活仍是 F32（只有权重是低精度）。Vulkan 有 F16
  matmul 着色器，把中间激活也降到 F16 可以再省一半带宽，但数值风险更高，
  需要单独一轮验证。
- 混合精度策略目前是「按张量名白名单」，不是按敏感度分析。若要再压，应该
  逐层量化误差归因，看哪几层可以进一步降到 Q6/Q4。

---

## 基线用例（项目规定）

**基准用例要求 `prompt_frames == target_frames`。** 用
`tools/make_equal_length_case.py` 从现有数据构造：把 target 元数据截断到与
prompt 相同的帧数（保持 prompt / target 内容不同），并同步截断
duration / phoneme / note_pitch / note_type / f0，最后按
`frames = int(sum(duration) * sr / hop)` 精确对齐。

现有等长用例在 `build/eq`：prompt 321 帧、target 321 帧（T=642，L=321）。

```powershell
python tools/make_equal_length_case.py `
  --prompt build/ref2/prompt_meta.json `
  --target build/ref2/target_meta.json `
  --out    build/eq/target_meta.json
python tools/ref_svs.py --checkpoint <model.pt> `
  --phoneset build/eq/phone_set.json --prompt-meta build/eq/prompt_meta.json `
  --target-meta build/eq/target_meta.json --prompt-wav build/eq/prompt_24k.wav `
  --out-dir build/eq --stage all --steps 32 --cfg 3 --vel-steps 32
```

### 该用例上的对拍值与含义（F16 权重，Vulkan）

| 指标 | 值 |
|---|---|
| reference_mel | 1.00000000 |
| conditioning | 0.99999962 |
| vel_cond / vel_uncond | 0.99999804 / 0.99999845 |
| 单步 latent（cpp.xt0 vs ref xt_1） | 0.999999（max 1.2e-3）|
| 32 步 mel | 0.595 |

**32 步 mel 对不上不是 bug。** 逐 step 追踪：

```
step 0: 1.000000   max 1.2e-3
step 1: 0.999626   max 1.5e-1
step 2: 0.998755
step 5: 0.992007
step 8: 0.973676
step16: 0.854733
step25: 0.706749
```

误差按约 1.35×/步 几何增长。单步 velocity 的 max_abs（约 1.5e-2）在 32 步里
被放大 ~1.6e4 倍，任何与参考实现不逐位一致的代码都会这样。**所以跨语言对拍
只能用**：单步 velocity、前 2–4 步的 latent、以及 conditioning/mel 前端；
长跑的稳定性用「同实现不同配置 A/B」来评估，不要用与 Python 的 cosine。

（同理，`--steps 2` 的 post-sample 对比也没有意义：参考自身 step0→step1 的
cosine 只有 0.344，h=0.5 的 Euler 步本身就是发散的。）

---

## 性能剖析（Vulkan，F16 权重，T=2869，4 步累计）

`GGML_VK_PERF_LOGGER=1` 的输出，按耗时排序：

| 算子 | 调用 | 累计 µs | 占比 | 吞吐 |
|---|---|---|---|---|
| FLASH_ATTN_EXT | 22 | 513014 | **47.5%** | 5783 GFLOPS |
| MUL_MAT (4096x5738x1024) | 45 | 186552 | 17.3% | 11605 GFLOPS |
| MUL_MAT (1024x5738x4096) | 23 | 108891 | 10.1% | 10166 GFLOPS |
| MUL_MAT (1024x5738x1024) | 88 | 102215 | 9.5% | 10355 GFLOPS |
| ROPE | 44 | 28416 | 2.6% | — |
| MUL_MAT (128x5738x4096) | 1 | 9754 | 0.9% | 617 GFLOPS |
| RMS_NORM | 45 | 7949 | 0.7% | — |
| MUL_MAT (45056x1x1024) | 1 | 5208 | 0.5% | — |
| 合计 | | 1.080e6 | | |

**两个结论：**

1. matmul 已经跑在 10–11 TFLOPS，日志里类型全是 `f16`。也就是说 **Vulkan 后端
   已经在把 F32 激活自动转 F16 再进 matmul**
   （`ggml-vulkan.cpp:9163`：`coopmat2 && src1->type==GGML_TYPE_F32` 即判为
   `y_non_contig` 并转换）。因此「显式 F16 激活」对 matmul 没有额外收益，
   能影响的只有 rope / norm / 残差流，合计约 3%。
2. 真正的瓶颈是 **flash attention（47.5%）**，且它只有 5783 GFLOPS，
   不到 matmul 的一半——这是 M3 的首要目标。

---

## attention：为什么占 47.5%，以及怎么降下来

### 诊断

两条 CFG lane 被融进**一条 2T 长的序列**，而 attention 是 O(N²)：

| | FLOPs / 层（T=2869, hidden=1024） |
|---|---|
| attention（融合 2T） | `4·(2T)²·hidden` = 135 GFLOP |
| matmul | `2·(2T)·(4·1024² + 3·1024·4096)` = 193 GFLOP |

→ attention 占 41%，与实测 47.5% 吻合。

**这不是实现低效。** gsv.cpp 里 attention 只占 20% 是因为序列短得多——二次项
还没起来。按同样的 hidden 估算，N≈500 时 attention 占比会掉到 ~6%。

### 修法：attention 用 batch=2 而不是融合序列

两条 lane 本来就不互相 attend（mask 已经阻断了跨 lane），所以**融合对 attention
毫无必要**。所有线性算子（matmul / norm）是 O(N)，融合是免费的，保持不变；
只把 attention 拆成 `batch=2 × T`：

```
q/k/v  {1024, 2T}  ->  reshape {64,16,2T,1}  ->  RoPE（需要 2T 的 pos 向量，
                                                 两条 lane 的 pos 斜坡不同）
                   ->  reshape {64,16,T,2}   （lane-major，普通 reshape 就是正确切分）
                   ->  permute {64,T,16,2}
                   ->  flash_attn_ext(q,k,v, mask{T,T,1,2})
                   ->  {64,16,T,2}  已经是 (hd,heads) 相邻，直接展平成 {1024,T,2}
                   ->  o_proj -> reshape {1024,2T}
```

mask 也从 `{2T,2T}` 变成 `{T,T,1,2}`（每 lane 一个平面）：
- lane 0：全零，根本不需要 mask
- lane 1：前缀列置 -inf

mask 显存 65.8 MB → 32.9 MB。

**坑**：`ggml_flash_attn_ext` 的输出**已经是** `{hd, heads, n_q, batch}`。我一开始
多写了一次 `permute(0,2,1,3)`，导致 `(hd, heads)` 不再相邻、展平成 kHidden 时错位，
velocity 直接掉到 0.90/0.83。

### 实测

| | fused（旧） | batched（新） |
|---|---|---|
| FLASH_ATTN_EXT / 步 | 22 × 23319 µs = **513 ms** | 22 × 15732 µs = **346 ms**（-33%）|
| FA 吞吐 | 5783 GFLOPS | 4286 GFLOPS |
| 整个 step 的 GPU 时间 | 1080 ms | **831 ms**（-23%）|
| 32 步 wall（交错 A/B，3 次中位数）| 30.3 s | **28.9 s（-4.6%）** |

**wall 只降 4.6% 而不是 23%**：batch=2 时 FA 的单调用效率下降（4286 vs 5783
GFLOPS），吃掉了一部分收益。数学结果完全等价：
- velocity 0.99999584 / 0.99999266（旧 0.99999583 / 0.99999276）
- 等长用例 velocity 0.99999804 / 0.99999843（旧 0.99999804 / 0.99999845）
- vocos_spec 0.99997370 / waveform 0.99992521（与旧值逐位相同）

保留了 `--fused-attn` 作为 A/B 对照（它仍能复现旧数字），
`--explicit-attn` 作为显式 attention 参考实现。

### 还有多少空间

- 真正省不掉的：N=T=2869 由算法决定，attention 的 2·T² 项是硬成本。
- 可试的：**lane 0 的 FA 不需要 mask**——可以拆成两次调用（lane0 无 mask、
  lane1 带 mask），省掉 lane0 每层的 mask 读取。预期收益个位数百分比。
- lane 1 的序列里前缀部分是纯浪费（被 mask 掉），若能只跑它自己的 L 个 token
  可以再省 —— 但两条 lane 长度不同就无法 batch，需要两次调用。

---

### 进一步：去掉 mask，并且不再计算 lane 1 的前缀（当前默认）

lane 1（uncond）的序列其实是 `[zeros(前缀) | latent]`，而参考里的 uncond 分支
**根本没有前缀**——它的前缀 hidden state 算出来只是为了被 mask 掉。所以：

- lane 0：tokens `[0, T)`，全可见 → **不需要 mask**
- lane 1：tokens `[T+P, 2T)`（只取 target 区间）→ **不需要 mask**

两次 flash-attention 调用都传 `mask == nullptr`，profile 里显示为 `m(0,0,0,0)`。
mask 张量（无论是 `{2T,2T}` 还是 `{T,T,1,2}`）**完全不存在了**。

lane 1 的前缀区间在 attention 输出里填 0（从 lane 0 的输出 scale(·,0) 派生，
避免用未初始化内存），然后与 lane 0 的输出、lane 1 的 target 输出拼回
`{kHidden, 2T}`，只做一次 `o_proj`。

attention FLOPs 从 `2·T²` 降到 `T² + L²`（T=2869, L=2548 时 -10.6%），
再加上无 mask 的收益。

| | fused | batched + mask | **split + maskless（默认）** |
|---|---|---|---|
| FLASH_ATTN / 步 | 513 ms | 346 ms | **302 ms**（lane0 169 + lane1 133）|
| 整个 step 的 GPU 时间 | 1080 ms | 831 ms | **745 ms** |
| 32 步 wall（同批次交错，中位数）| 34.0 s | — | **25.5 s（-25%）** |

（`batched + mask` 那一列是在它自己那批里测得 -4.6% vs fused；跨批次绝对值不可比，
只有同批次交错数据有效。）

**累计**：step GPU 时间 1080 → 745 ms，**-31%**。

数值等价性（与 split 之前的 batched 版逐项对比）：
- velocity `0.99999585 / 0.99999282`（旧 `0.99999584 / 0.99999266`）
- 等长用例 `0.99999804 / 0.99999840`（旧 `0.99999804 / 0.99999843`）
- vocos_spec `0.99997370`、waveform `0.99992521` —— **逐位相同**

剩下的空间已经不多：attention 现在占 745 ms 里的约 40%，而那 302 ms 基本是
`T² + L²` 的硬成本。若要再降只能改算法（例如减少 Euler 步数、或对 uncond 分支
用更低精度），不再是 kernel 层面的问题。

---

## RoPE：为什么慢，以及能不能救

### 先澄清一个容易误会的点

`adaptive_rms_norm(h) → q_proj → rope` 里 norm 和 rope 之间隔着一个 matmul，
这**就是标准 attention 的样子**——RoPE 作用在投影后的 q/k 上，任何标准实现都
如此。ggml-vulkan 里那个 `{RMS_NORM, MUL, ROPE}` 融合是给 **QK-norm 架构**
（Qwen3 那种投影后对 q/k 再做一次 norm）用的；SoulX-Singer 没有 QK-norm，
这个融合本来就不适用。

### 真正的瓶颈：workgroup 形状

`rope_head.glsl`:

```glsl
layout(local_size_x = 1, local_size_y = 256, local_size_z = 1) in;
```

shader 用 **x = 一行，y = head_dim 的 pair 索引**（`i0 = 2*y`）。而
`n_dims = head_dim = 64` → 只有 32 个 pair。所以：

- y 维：1 个 workgroup 256 线程，只有 32 个有用 → **87.5% 空转**
- 每个 workgroup 只搬 1 行 = 256 B（读 + 写 512 B）

调度本身是对的（`ggml-vulkan.cpp:11982-11993` 有特判，`elements =
{32768, ne00, z}`，没有 launch 浪费），**浪费纯粹来自 workgroup 形状与
head_dim 不匹配**。改这个要 fork 上游 shader。

实测有效带宽：`44 × 91808` 个 workgroup × 512 B ≈ 2.07 GB/步 ÷ 24.5 ms ≈
**84 GB/s**（卡有 ~448 GB/s）。

### 能做的小改进：in-place

`ggml_rope_ext_inplace`：写回落在刚读过的同一批 cache line（一行 256 B，
完全在 cache 里），不用再流出一个独立 buffer。

| | 之前 | in-place |
|---|---|---|
| ROPE / 步 | 44 × 557–645 µs = 24.5–28 ms | **44 × ~470 µs = 20.7 ms（-15%）** |
| 占 step 比例 | 3.3% | **2.8%** |

数值不变（velocity `0.99999584 / 0.99999282`，改前 `0.99999585 / 0.99999282`）。
q / k 在 rope 之后不再使用，别名安全。

**但这条路的天花板很低**：就算 rope 完全免费也只有 2.8%。

### 更值得做的是缩小融合序列

lane 1 的前缀区间现在在 attention 里已经不算了，但**融合序列仍是 2T**，所以
那 P 个 token 的 q/k/v 投影、gate/up/down、norm、rope 全在空转。
把融合长度从 `2T` 改成 `T + L`：

| | 现在 | T+L |
|---|---|---|
| 序列长度（T=2869, L=2548）| 2T = 5738 | **5417（-5.6%）** |
| matmul（416 ms/步）| — | -23 ms |
| rope（20.7 ms/步）| — | -1.2 ms |
| 合计 | — | **约 -25 ms/步 ≈ -3.3%** |

顺带还能简化 `pred` 的切片（lane 1 整段就是 target）。这是结构性改动（改 `N`
的定义、cond 构造、rope_pos、head 切片），需要重跑全部对拍。

---

## 参考 gsv.cpp 的优化（进行中）

`_research/gsv.cpp`（`KakaruHayate/gsv.cpp`，GPT-SoVITS v5 的 ggml 实现，同 owner）
里有三个可借鉴项，按收益排序：

### 1. uncond 复用（已实现管线，**默认关闭，有 bug 待修**）

`gsv_dit.cpp:1452-1467`：pos 分支每步必算，neg 只在偶数步算，奇数步
复用（`ur=1`）或线性外推 `neg_k = 2*neg[k-1] - neg[k-2]`（`ur=2`）。
它自己的实测（`docs/benchmark.md:80-81`）：

| 档位 | mel relL1 | mel corr | DiT 耗时 |
|---|---|---|---|
| `uncond_reuse=1` | 4.2e-3 | 0.99999 | -30% |
| `uncond_reuse=2` | 2.6e-3 | 0.99999 | -28% |

**本仓库已实现**：新增 `GraphMode::Pos`（只含 lane 0 的 T 长度图）+
`--uncond-reuse N` + 采样循环里的奇偶调度。

**但是有 bug**：`SVS_CHECK_POS=1` 打开校验后，pos 图的 lane 0 与 full 图
lane 0 **不一致**：

```
[check-pos] step=1 max|lane0 diff|=2.200e+00
[check-pos] step=3 max|lane0 diff|=5.958e+00
```

已核对过没问题的项：融合序列的 lane-major 切分、rope 位置（lane 0 的
ramp 就是 `rope_pos_[0..T)`）、cond 构造、`attn_one(0, T)` 切片、
`end_layer`（曾错在 `(mode==Full) ? kLayers : fn_blocks`，Pos 只跑了 2 层，
已修）、层内算子都是逐 token 独立的。**剩下未定位。**

实测复用质量（4 步）：`ur=1` cosine 0.848 / relL1 1.02；`ur=2` 0.772 / 0.76。
远差于 gsv.cpp 的 4e-3 —— 但既然 pos 图本身就不对，这些数字不反映复用本身
的代价。

**当前状态**：`uncond_reuse` 默认 0（关闭），默认路径对拍不受影响。

### 1b. 后续：bug 已修，但复用本身不可用（结论）

**bug 已定位并修复。** 根因是 mel 序列原来在图内用三个 leaf（`ref` / `lat` /
`scale(ref,0)`）+ 两次 `ggml_concat` 拼装；加上第二张图后，full 图的 lane 0
前缀读回来是无关常量（`x[0]=0.2697`，正确值应是 `-0.9631`），pos 图反而是对的，
**即使在 compute 前重新上传 `ref` 也不改变**——leaf 不存活。这是本项目第三次
踩到 arena lifetime 类问题（前两次是 conditional `rm_out` 导致 cos 0.87）。

改法：**host 端拼好 `{kMelDim, NF}` 再作为单一输入上传**，顺带省掉每步
2 个 `concat` + 1 个 `scale`。修好后 `SVS_CHECK_POS` 探针全部严格归零：

```
[check-pos] step=1 x=0.000e+00 c=0.000e+00 embed=0.000e+00 layer0=0.000e+00
```

即 Pos 图 lane 0 与 full 图逐位一致。

**但复用质量仍不可接受。** 32 步 / cfg=3：

| 档位 | cosine | relL1 | 墙钟 |
|---|---|---|---|
| `ur=1` 沿用 | 0.975903 | 2.40e-1 | -2.3% |
| `ur=2` 线性外推 | 0.875712 | 5.43e-1 | -2.6% |

**外推比沿用更差** → neg 速度在相邻步之间变化太快，线性外推会过冲。
gsv.cpp 的 ur=2 更优说明它的 neg 更平滑（模型/cfg 不同）。

另一个未解矛盾：墙钟只快 2.3%，但 profile 显示 pos 步确实只做了一半 matmul
（`m=1024 n=2869 k=1024: 88 × 500.8 µs`，full 步同形状 `n=5738` 约 1000 µs/次），
22 层也都跑了。

**结论**：gsv.cpp 的「固定奇偶调度」不能直接搬过来。要救活需要门控（按 neg
相邻步变化量决定是否复用），属于新设计。`--uncond-reuse N` 保留（默认 0），
`SVS_CHECK_POS=1` 保留作回归探针。

### 2. DBCache 的 `max_accum` + `downsample`（已完成）

移植 gsv.cpp 的两道补充机制，并顺带修掉一个度量 bug。

**(a) 度量 bug（影响最大）**

原来 uncond 侧的分母误用了**正 lane 的上一帧 velocity**（`prev_vel` 只存 pos
历史），测的是「两个分支的差异」而不是「uncond 自身的漂移」。改用独立的
`prev_neg` 历史后，`thr=0.06` 的命中率从 **31.2% 提到 46.9%**。

**(b) `--cache-downsample N`（默认 4）**

对应 gsv 的 `dbcache_downsample`：度量只在每 N 帧上求值。相对 L1 是比值，
子采样不改变量级，所以阈值语义不变，host 侧工作量降到 1/N。
实测 `ds=4` 与 `ds=1` 判定等价：命中率同为 56.2%，互相 cosine 0.999749。

**(c) `--cache-max-accum X`（默认 0 = 关）**

对应 gsv 的 `max_accum`：每步漂移累加，超过 X 强制全算，全算步清零。
在 `max_cont=-1` 时它能显著救回质量：`thr=0.10` 下
`acc=0` 是 cosine 0.647042，`acc=0.4` 是 0.958099。
**但它比 `max_cont` 弱**：`thr=0.25 max_cont=3` 是 0.996054，
`max_cont=5` 就掉到 0.975539。所以生产配置以 `max_cont` 为主闸。

**(d) 默认阈值 0.06 → 0.15**

32 步实测（无缓存 baseline 23.08 s，mel cosine 相对它的值）：

| thr | cont | accum | 命中率 | 时间 | mel cosine | relL1 |
|---|---|---|---|---|---|---|
| — | — | — | 0 | 23.08 s | 1.0 | 0 |
| 0.06 | 3 | 0 | 46.9% | 17.68 s | 0.999551 | 4.16e-2 |
| **0.15** | **3** | **0** | **56.2%** | **12.8–15.6 s** | **0.999002** | **5.52e-2** |
| 0.25 | 3 | 0 | 59.4% | 14.91 s | 0.996054 | 1.06e-1 |
| 0.40 | 3 | 0 | 62.5% | 11.38 s | 0.995572 | 1.23e-1 |
| 0.25 | 5 | 0 | 65.6% | 10.73 s | 0.975539 | 2.22e-1 |
| 0.10 | -1 | 0.4 | 71.9% | 9.34 s | 0.958099 | 2.73e-1 |
| 0.10 | -1 | 0 | 78.1% | 7.94 s | 0.647042 | 8.09e-1 |

时间列有 ±20% 抖动（同一配置重复测到 12.8 / 15.6 s），命中率列可靠。

从命中率反推开销：`14·full + 18·cached = 15.6 s`、`32·full = 23.1 s`
→ `cached ≈ 0.31 s ≈ full 的 42%`。fn=2 只省了前 20 层，剩下的每步固定开销
（host 拼装/上传/同步）约 0.2 s，是后续可继续压的部分。

### 3. ggml-audio-patch 的融合算子（已调研，**否决**）

`patches/0001-ggml-audio-patch-port-on-llamacpp.patch`（327 KB，31 个文件，
1402 行 `ggml-cpu/ops.cpp`、819 行 `ggml.c`、726 行 `ggml-vulkan.cpp`）。提供
`ggml_layernorm_affine`、`ggml_add_act`（bias+激活）、`conv_direct_1d`、`gru`、
`qvac` 等，都带 Vulkan shader。gsv.cpp 对它的 DiT 实测 -12.6%。

**但对我们是零收益，因为目标算子后端已经融合了：**

| 我们图里的模式 | 补丁想替换成 | ggml-vulkan 现状 |
|---|---|---|
| `adaptive_rms` = `rms_norm → mul`（45 次/步）| `ggml_layernorm_affine` | 后端**有** `RMS_NORM_MUL` 管线（`ggml-vulkan.cpp`），但当时从未触发；把 scale 改成图叶子后已融合，见「`RMS_NORM_MUL` 融合：已拿下」|
| `add(bias) → silu`（mel_mlp 等）| `ggml_add_act` | elementwise 链已由后端融合 |

证据（perf log，单步）：

```
RMS_NORM(1024,5738,1,1): 45 x 200.938 us = 9042.24 us     <- 45 次而非 90 次
```

45 次而不是 90 次（rms_norm + mul 各算一次的话），且 log 里**没有任何 MUL 条目**
→ mul 确实被吃进 rms_norm 内核了。同样，log 里也没有 ADD/SILU 条目 → elementwise
链也已融合。

而且这个融合内核本身已经接近带宽上限：单次 201 µs 处理
`1024×5738×4 B` 的读 + 写 = 47 MB → **234 GB/s**（卡 448 GB/s，约 52%），
没有多少余量。整步 45 次合计 9.0 ms，占 745 ms 的 1.2%。

**另外补丁本身套不上**：它基于 llama.cpp 的 ggml 布局（`ggml/src/...`，且引用
`ggml-vulkan-types.h` / `ggml-vulkan-push-constants.h` 这类我们 0.19.0 里不存在
的拆分头文件）。`git apply --check` 在 `third_party/ggml` 下直接报一批
`No such file or directory`。为一个零收益的优化去移植 327 KB 补丁不划算。

> 仍要更正 M0 阶段的调研笔记：当时记「Supertonic 融合算子没有 Vulkan shader，
> 不值得回移」——这条判断是错的，gsv.cpp 确实给它们补了 Vulkan shader 并在 CI
> 里用 lavapipe 覆盖。否决它的真正理由是**我们的算子已被上游融合**，不是缺 shader。

**唯一还可能有价值、但不属于本项的部分**：补丁里的 `conv_direct_1d`。
我们的 Vocos 是 2.4 s（占整条流水线的 ~10%），gsv.cpp 报「per-conv direct conv
让 vocoder 整体 -51%」。若以后要优化 Vocos，这是值得单独评估的线索。

### 不适用的一条

gsv.cpp 的 RoPE **只作用于 head 0**（`// RoPE (只作用于 head 0 = q/k 的前 64 维)`），
所以它说的「RoPE fusion -12.6%」其实主要来自 adaLN 融合。SoulX-Singer 是全头
RoPE，那条经验不适用。

---

### 为什么 attention 的 q 不能用 F16（可行性探针的结论）

torch `use_fp16` 下 SDPA 的 q/k/v 全是 half，我们只有 k/v 是 F16、q 是 F32。曾经实测
「q/k/v 全 F16 → FA 快 3.8×，但输出 garbage（cosine 0.019）」。探针结论：

**1. 后端确实不支持 F16 q，而且是静默不报错**

- `flash_attn.comp` / `flash_attn_cm1.comp`：`layout (binding = 0) readonly buffer Q {float data_q[];}` —— q 硬编码 float
- `flash_attn_cm2.comp`（我们走这条，因为 `device->coopmat2 ? FA_COOPMAT2`）：q 通过
  `coopmat<Q_TYPE,...>` 加载，而 `Q_TYPE` 是**编译期宏**，生成器只发了一个变体：
  `string_to_spv("flash_attn_f32_f16", "flash_attn_cm2.comp", {..., {"Q_TYPE", "float"}, ...})`
- `vk_fa_pipeline_state` 里**没有 `q_type`** 字段，所以 q 的 dtype 不参与 pipeline 选择；
  而 shader 的 stride 来自 `q->nb`，F16 q 会让它按 F32 解释半数字节 → garbage

**2. 但这个补丁不值得做，因为没有真实收益**

代码其实已经为「带类型的 Q」预留了结构：

```glsl
coopmat<Q_TYPE, gl_ScopeWorkgroup, Br, HSK_pad, gl_MatrixUseAccumulator> Q;
coopmat<FLOAT_TYPE, gl_ScopeWorkgroup, Br, HSK_pad, gl_MatrixUseA> Qf16;
coopMatLoadTensorNV(Q, data_q, q_offset, ...);
Qf16 = coopmat<FLOAT_TYPE, ...>(Q);      // 显式转换，今天 Q_TYPE==float 时是冗余的
```

所以加 `f16` 变体大约是 30–50 行（生成器加实例化 + pipeline key 加 `q_type`）。**但是**：

- **MMA 的操作数本来就是 half**（`FLOAT_TYPE` = `float16_t`）。证据：FA 实测
  19.4 TFLOPS，超过 TF32 峰值（~14 TFLOPS），只可能是 F16 tensor core。也就是说
  QK^T / PV 已经跑在 F16 矩阵指令上，把 q 的**存储**改成 F16 只是省一次 float→half 转换
- **q 在 FA 里几乎不占带宽**：每个 q tile 只加载一次 `Br × HSK`，K/V 是按 tile 流式
  读 `N × HSK`。q 的占比约 `Br/N ≈ 1–2%`
- 之前那个「3.8×」是假象：F16 q 让 `q_stride` 减半，shader 读了一半字节、干的是同样的
  活（只是算出来是垃圾），这个数字从来没有测到「真实的 F16-q FA」

**结论**：FA 的开销由 K/V 流式读取和两次已优化的 F16 MMA 决定，q 的 dtype 不是优化点。
19.4 TFLOPS / ~28–30 TFLOPS 峰值 ≈ 65–70%，这是 flash attention 带 softmax 开销的正常水平。

---

## vocoder 慢在哪：网络，不是 DSP（以及 dwconv 重写）

拆 `SVS_VOCOS_PROF` 的四段（32 步流程、2548 帧）：

| 段 | 之前 | 之后 |
|---|---|---|
| build（iSTFT 矩阵，一次性）| 21–26 ms | 21–26 ms |
| **compute（网络）** | **598 ms** | **278 ms** |
| spec_get | 16 ms | 16 ms |
| iSTFT（overlap-add）| 38 ms | 37 ms |

**DSP 只占 8%**（iSTFT 38 + spec 16），网络占 88%。所以：

### 稠密 DFT matmul 是 F32 的，这才是真正的大头（已修）

按 graph 逐段拆（`tools/prof_section.py`，每个 `Vulkan Timings:` 一个提交）后才发现，
vocoder 图里最大的单项其实是 **iSTFT 的稠密 DFT 矩阵乘**：

```
MUL_MAT f32 m=1920 n=2548 k=1922   73365 us   256 GFLOPS   <- iSTFT
MUL_MAT f16 m=1024 n=2548 k=4096   3117 us/ea  6.9 TFLOPS   (pwconv2)
MUL_MAT f16 m=4096 n=2548 k=1024   2951 us/ea  7.2 TFLOPS   (pwconv1)
```

**这是我之前判断错的一处**：早先为了「F32 对齐」把 `istft_w` 从 F16 改成 F32，当时
用 `SVS_VOCOS_PROF` 的 `istft` 字段（38 ms）判断「没有代价」——但那个字段只计时 **host 端
overlap-add**，矩阵乘在 `compute` 里。实际代价是把这个 18.8 GFLOP 的 matmul 从
~7 TFLOPS 打到 **256 GFLOPS**，多花 71 ms。

改回 F16（`istft_w` 保持 F16）：

| | F32 | F16 |
|---|---|---|
| `MUL_MAT m=1920 n=2548 k=1922` | 73365 µs | **2080 µs（35×）** |
| vocos 图 op 总计（logger 下）| 407 ms | 332 ms |

**精度完全不变**：`waveform 0.99996023` / `vocos_spec 0.99997391`，与 F32 逐位同值。
所以那次「F32 对齐」没有换来任何精度，只花了 71 ms。

### VkFFT 到底什么水平（已实测）

不靠推算，直接测：`bench/vkfft_bench` 自带 Vulkan 上下文（不碰 ggml），跑我们真实的
负载 —— c2r（实数逆 FFT）n=1920、batch=2548、f32。构建要用 VkFFT **v1.2.31**（v1.3.3+
换成了 plan-based API，`VkFFTAppend` 已移除），Vulkan 后端在运行时通过 glslang 编译
shader，所以要链 SDK 里的 glslang + SPIRV-Tools。

| | 耗时 | 有效带宽 |
|---|---|---|
| **VkFFT v1.2.31** | **0.288 / 0.305 / 0.309 / 0.321 ms** | 122–136 GB/s（39.2 MB 流量）|
| 我们（稠密 IDFT matmul，F16）| 2.080 ms | — |
| 差值 | **VkFFT 快 6.5–7.2×** | |

**VkFFT 确实是好东西**，比我们的稠密矩阵快 7 倍，而且已经是内存带宽级别（39.2 MB 的
纯读写，136 GB/s 对这张卡算合理）。

### 但结论仍然是不值得接

关键不是倍数，是**绝对量**：

| | 耗时 | 占一次 7.9 s 请求 |
|---|---|---|
| 我们现在的 iSTFT DFT | 2.080 ms | 0.0263% |
| VkFFT | 0.288 ms | 0.0036% |
| **能省下的** | **1.79 ms** | **0.0227%** |

省 1.8 ms，属于测量噪声级别。而接入成本是：

1. **依赖**：VkFFT + glslang 运行时编译（我们的构建里现在没有 glslang 依赖）
2. **buffer 互操作**：要和 ggml-vulkan 共享 VkDevice/VkBuffer，ggml 没有公开的 buffer
   getter，得再加一个本地补丁（像 rope 那个一样）
3. **重验**：FFT 的求和顺序和稠密矩阵不同，所有对拍数字要重跑

反过来说，**这个结论完全是「修了 dtype」换来的**：如果 iSTFT 还是 F32（73.4 ms），
VkFFT 能省 73.1 ms，占请求的 0.93% —— 那也谈不上决定性，但至少不是噪声。

所以：保留 `bench/vkfft_bench` 作为可复查的依据。如果将来 vocoder 变了（更大的
n_fft、或者换成更重的 iSTFT 路径），重新跑这个基准就能立刻知道要不要接。

### 另一半：depthwise conv 走 im2col + batched matvec（已修）

除 DFT 之外，网络的 72% 花在 **depthwise conv**：
`IM2COL 179 ms + MUL_MAT_VEC 168 ms = 347 ms`，跑在 **2.9–7.2 GFLOPS**。

`ggml_conv_1d_dw` 在 ggml.c 里被降级成 `ggml_im2col` + `ggml_mul_mat`，而
ggml-vulkan **没有原生 depthwise kernel**（vulkan-shaders 里没有任何 conv shader；
CONV_2D / CONV_TRANSPOSE_* 也只是用 im2col 拼出来）。于是每个 depthwise conv 都变成
「把激活按 7 个 tap 物化一遍 + 每通道一次 batched mat-vec」。

### 改法（照 gsv.cpp 的 ConvNeXtV2）

gsv.cpp 对同样的结构用的是手工移位乘加（`gsv_dit.cpp:249-257`）：concat 做零填充，
然后 K 个移位视图 × K 个 tap 相乘求和。已移植到 `src/svs/dwconv.h::dwconv_direct`：

```cpp
z  = scale(cont(view(x, pad, C, nb1, 0)), 0.0f);          // 由真实数据派生零
xp = concat(concat(z, x, 0), z, 0);                       // {T + 2*pad, C}
for k in 0..K-1:
    xk = view_2d(xp, T, C, xp->nb[1], k * xp->nb[0]);     // 第 k 个移位窗口
    wk = reshape_2d(view_1d(wT, C, k*C*wT->nb[0]), 1, C); // 第 k 个 tap
    y  = (y ? add(y, mul(xk, wk)) : mul(xk, wk));
```

唯一需要的派生权重：dwconv kernel 的存储布局是 `{K, 1, C}`，同一通道的 C 个 tap
以 K 为 stride 交错，单个 tap 不是连续切片。所以加载时把所有 34 个
`*.dwconv.weight`（30 vocos + 4 preflow）转置成 `{C, K}`（tap-major），存在
`Model::dw` 里（`build_dw_bank`），和 `build_modulation_bank` 同一个模式。

### 累加用 in-place

`dwconv_direct` 里的 6 次累加用 `ggml_add_inplace`（部分和只被下一个 tap 消费），
省掉每次 tap 一整遍 {T, C} 的写+读。数值不变。

### 结果

| | 之前 | 之后 |
|---|---|---|
| IM2COL | 179 ms | **0（消失）** |
| MUL_MAT_VEC | 168 ms | **0（消失）** |
| vocos compute | 598 ms | **278 ms（2.15×）** |
| vocos 端到端 | 484 ms | **266–295 ms** |
| torch 对比 | 5.6× 慢 | **3.1× 慢** |

数值**不变**（移位乘加的求和顺序不同，反而略好）：
`conditioning 0.99999957`、`vocos_spec 0.99997391`、`waveform 0.99996023`
（之前 0.99992430，max_abs 0.192 → 0.107）、等长 velocity
`0.99999827 / 0.99999863`。

### 为什么 DiT 比 torch 快 4×，vocoder 却慢 3.2×？

这一点一开始很容易误判成「vocoder 的 matmul 效率有问题」。实测两边后结论相反：
**ggml 的 matmul 效率在 DiT 和 vocoder 里是同一水平，差异全部来自 torch 一侧的结构性浪费。**

**ggml 侧（app 内实测，稳态）**

| 网络 | shape | TFLOPS |
|---|---|---|
| DiT qkv | m=3072 n=5614 k=1024 | 11289 |
| DiT o_proj | m=1024 n=5614 k=1024 | 11096 |
| DiT gate_up | m=8192 n=5614 k=1024 | 11393 |
| DiT down_proj | m=1024 n=5614 k=4096 | 12472 |
| vocos pwconv1 | m=4096 n=2548 k=1024 | 10867 |
| vocos pwconv2 | m=1024 n=2548 k=4096 | 9526 |

**10.4–12.5 TFLOPS，两个网络一样。** 所以 vocoder 并不是「matmul 特别差」。

**torch 侧（`torch.profiler`，32 步 DiT + 1 次 vocoder，共 29.08 s）**

| 内核 | ms | 占比 | 调用 |
|---|---|---|---|
| cuDNN SoftMaxForward | 6995.6 | **24.1%** | 1408 |
| cutlass gemm 64×64 tn（attention QK^T）| 4248.4 | 14.6% | 1408 |
| elementwise（LN/GELU/残差）| 3264.5 | 11.2% | 4259 |
| float16_copy（autocast 转换）| 3031.8 | **10.4%** | 7240 |
| turing_fp16 gemm 256×128（FFN 线性层）| 2855.1 | 9.8% | 5632 |
| cutlass gemm 64×64 nn（attention PV）| 2508.9 | 8.6% | 1408 |
| BUnaryFunctor（sin/cos 等）| 2025.5 | 7.0% | 1412 |
| turing gemm 128×128 | 1602.6 | 5.5% | 4224 |

拆开算：

- **torch 的 matmul 其实很快**：FFN 线性层 132.6 TFLOP / 4.74 s ≈ **28 TFLOPS**；
  attention 的两个 gemm 181.8 TFLOP / 6.76 s ≈ **27 TFLOPS**。**是 ggml 的 2.4 倍**
  （cuBLAS tiling 好得多，这在 2070 上是事实）。
- **但 torch 把 56% 的时间花在了非 matmul 上**：独立的 softmax kernel 7.0 s + 逐元素
  6.2 s + autocast 的 fp16 拷贝 3.0 s。
- 那个 softmax 是 **没有融合的**：1408 次调用（32 步 × 22 层 × 2），每次都要读写完整的
  `[2, 16, 5614, 5614]` fp16 注意力矩阵 ≈ 2.0 GB → 5 ms/次 ≈ 400 GB/s，纯带宽打满。
  也就是说 torch 走的是「物化 T×T 再 softmax」，不是 flash attention。

而 ggml 用 `ggml_flash_attn_ext`：QK^T + softmax + PV 融在一个 kernel 里，T×T 矩阵
从不落地。

**所以完整解释是：**

| | ggml | torch | 谁赢 |
|---|---|---|---|
| DiT matmul 效率 | 11.4 TFLOPS | ~28 TFLOPS | torch（2.4×）|
| DiT 非 matmul 开销 | ~26%（fused FA，无 autocast）| **56%**（未融合 softmax + autocast 拷贝 + 逐元素）| **ggml** |
| **DiT 净结果** | **7.4 s** | **30.0 s** | **ggml 4.05×** |
| vocoder（无 attention、单次前向）| 10.4 TFLOPS | cuDNN conv 更快 | **torch 3.2×** |

**DiT 我们赢在结构**（融合 CFG + flash attention + 整图提交，削掉了 torch 那 56%），
**vocoder 输在纯算力**（torch 没有可以被削掉的结构浪费，于是它 2.4 倍的 kernel 优势
直接体现出来）。

推论：想缩小 vocoder 差距，唯一路径是提高 ggml 的 matmul 效率本身（10.4 → cuBLAS 的
~28），而这件事上游也没做（见下一节实测）。不是调图能解决的。

### 上游版本能不能救？（结论：不能，但这一节的测量方法本身值得记）

我们 pin 在 `30bf8685`（v0.19.0），上游 master 已领先 **1301 个 commit**。为了判断
「升级能不能拿到 matmul 性能」，写了 `bench/mm_bench`：一个独立 micro-benchmark，
可以分别链接任意 ggml 树，跑我们真实的 shape（`A {k,m} F16 × B {k,n} F32`）。

**第一轮结果（顺序：pinned → upstream）看起来 upstream 全面领先 8–15%。**
把顺序反过来、并且加大到 40 次重复之后，差异全部消失：

| shape | 上游 master | pinned |
|---|---|---|
| vocos pwconv1 k=1024 m=4096 n=2548 | 10867 | 10920 |
| vocos pwconv2 k=4096 m=1024 n=2548 | 9526 | 9723 |
| DiT down_proj k=1024 m=4096 n=2869 | 10537 | 10672 |
| DiT o_proj k=1024 m=1024 n=5417 | 8530 | 9636 |
| DiT gate_up k=1024 m=8192 n=5417 | 11734 | 11894 |
| square k=4096 m=4096 n=4096 | 14697 | 13291 |

（GFLOPS）**结论：升级 1301 个 commit 换不到 matmul 性能。** 不值得为此重打 rope
补丁、处理 API 变动。

这也顺带修正了本文档里另一处判断：之前从 perf logger 读到 vocos 的 pwconv 只有
**7.3 TFLOPS**，于是以为「图太大拖累了 matmul」。隔离测下来同一份 ggml 在同样
shape 上是 **10.4 TFLOPS**——和 app 内一致。7.3 是 **logger 自身的开销**（每次提交
插 timestamp query + 同步），说明 GGML_VK_PERF_LOGGER 的数字只能做**同条件下**的相对
比较，不能当绝对值用。

**天花板**：ggml 在 2070 上做 F16 matmul 就是 10–14 TFLOPS，cuBLAS 约 20 TFLOPS
（按 torch 87 ms 完成同样 1.28 TFLOP 推算）。这是 ggml-vulkan 在 Turing 上的 tiling
特性，上游没有解决。

**测量方法上的教训**（这台机器尤其明显）：先跑完 A 再跑 B 必然让 B 占便宜，
因为 GPU 时钟/功耗状态是渐进的。所有 A/B 必须**交替**，或者至少反过来再测一遍。
本次和之前 DBCache 稳定性那次都是同一个坑。



### 关于 ConvTranspose1d（gsv.cpp 的 hifigan）

查过 gsv.cpp 的 HiFiGAN：它用 **subpixel 卷积**（`gsv_vocoder_ggml.cpp:70-89`）实现
ConvTranspose1d —— 把 ConvTranspose 权重转成 Conv1d 的 `[M, Cin, Cout*stride]` 一次
算完，再 `reshape(L, cout, stride) + permute + cont` 交织成 `[L*s, cout]`。这个技巧本身
是对的，但**我们的 vocoder 没有 ConvTranspose1d**：结构是 `embed conv_1d` → 30 个
ConvNeXt block（dwconv）→ `head.out` matmul → GPU iSTFT。升采样由 iSTFT 完成，没有
转置卷积。所以那条经验只能留作参考（若将来换成 HiFiGAN 系声码器，照这个思路做）。

---

## conditioning 的 115 ms 是编译，不是计算

conditioning = 3 个 embedding 查表 + preflow（4 个 ConvNeXtV2 块）+ expand_states +
f0 encoder。benchmark 里它显示 158 ms（torch 22 ms），看起来很不合理。拆开看：

| 项 | 耗时 |
|---|---|
| GPU kernel 合计（warm）| **7.8 ms** |
| 建图（ggml_init + graph + gallocr）| 5.4 ms |
| 上传 / 下载 | < 4 ms |
| **进程内同形状重复调用 `run()`** | **12 ms/次**（六次：12.3 / 11.5 / 12.0 / 15.5 / 11.2 / 12.3）|

也就是说**稳态只要 12 ms，比 torch 的 22 ms 还快**。首次那 ~90 ms 是 **shader 编译**：
Vulkan pipeline 按 (op, dtype, shape-config) 懒创建，而 CLI 每次都是冷进程。证据是
perf logger 里首次的 `MUL: 128 µs/次`（warm 是 9 µs）和
`MUL_MAT m=1024 n=70 k=512: 4162 µs`（17.6 GFLOPS，warm 后 434 GFLOPS）。

含义：

- **常驻服务**下每个形状只付一次 ≈ 90 ms，之后每次 12 ms。
- 形状每请求都变（note 数 / 帧数不同）时会反复付。想彻底解决要么预热常见形状，
  要么减少算子种类（当前的 132 个节点里有 24 MUL + 23 ADD + 17 CONT 来自 GRN/残差，
  已被 dwconv 重写削掉一部分）。

---

## 试过：gsv.cpp 的「跳过第一步」（结论：这里没用）

gsv.cpp 有一个「邪修」（`gsv_dit.cpp:1447`）：前 N 次迭代**完全不调模型**，`v = 0`、
`x` 不动，但时间网格照常推进。它注释说省一步计算还能让频谱更干净。已实现为
`--skip-steps N`（默认 0），实测结论是**在我们这个模型上无效且有害**。

### 机制

流匹配里 `x = randn` 在 `t ≈ 0`，`t → 1` 生成 mel，每步 `x += v·h`。跳过第一步意味着
`x` 在前 `1/steps` 的区间里完全不动，但后面只剩 `steps-1` 次积分 —— 总位移少了
`1/steps`。而且 `t≈0` 处速度恰恰最大（把噪声推向数据的那部分），所以缺的不是平均意义
上的一步。

### 测量（32 步，cfg 3，同一 noise；伪真值 = 64 步无 skip）

| config | mel vs truth | wav_mel vs truth | denoise | 相对 |
|---|---|---|---|---|
| **32 步，skip 0** | **0.9749621** | **0.982227** | 13492 ms | 1.00× |
| 32 步，skip 1 | **0.7888716** | 0.889435 | 13116 ms | 1.03× |
| 33 步，skip 1（同算力）| 0.7945542 | 0.891739 | 13403 ms | 1.01× |
| 64 步，skip 1 | 0.8949031 | 0.937364 | 28137 ms | 0.48× |

- **离收敛解远得多**：mel 0.789 vs 0.975，感知谱 0.889 vs 0.982。即使给到相同算力
  （33 步 skip 1 vs 32 步 skip 0）也只有 0.795。
- **省不掉时间**：32→31 次评估理论上是 3%，实测 1.03×，完全落在运行间抖动里
  （第二轮的顺序甚至让它更慢）。
- 注意 64 步 skip 1 相对 64 步无 skip 也只有 0.895 —— 说明**第一步承载的位移远大于
  1/steps**，不是「均匀地少一步」。

### 为什么 gsv.cpp 说有效

没能在他们的模型上验证，只能说明**这个结论不转移到我们这里**。可能的原因：他们的
`velocity` 在 `t≈0` 处更接近 0（不同的 sigma/schedule 或数据归一化），而我们的
`t≈0` 速度很大。也可能他们说的「干净」是另一种现象（高频更软），那属于主观偏好而非
精度提升。

### 建议

不要开。同样想省时间的话 DBCache 好得多：`accum=0.10` 省 24%（13492 → 8009 ms），
感知谱 **0.9985**；而 skip 1 只省 3%，感知谱却掉到 0.889。

`--skip-steps` 作为实验开关保留（默认 0），wav 输出在 `build/skip/`。

---

## 推理服务化：C ABI + HTTP 接口契约

`dev` 分支的定位是 **Mureka-Sampler 的一个推理服务实现**，未来可能有定位相同的另一个框架
顶替它。所以接口契约的设计目标不是「描述我们怎么实现」，而是**任何实现都必须满足的最小
外部行为**。契约见 `docs/API.md`。

### 为什么 C ABI 只传字符串

结构体布局一旦发布就不能改，否则顶替实现必须复刻内存布局。所以 ABI 只有 6 个符号，全部
接收/返回 UTF-8 JSON：

```c
uint32_t svs_abi_version(void);
char *   svs_manifest(void);
void *   svs_open(const char * config_json, char ** err);
void     svs_close(void * handle);
char *   svs_synthesize(void * handle, const char * request_json);
void     svs_free_string(char * s);
```

参数增长（新的采样选项、新的输出）不需要升版；只有**函数集**变化才升 `SVS_ABI_VERSION`。
调用方（Python/Node/任何语言）只需 `dlopen` + 6 个函数指针。

### 契约里刻意不出现的东西

没有 tensor、graph、GGUF、采样循环内部状态。请求只有「文件 + 参数」，响应只有物理量
（帧数、采样数、毫秒）和几条不变式。特别是 `params.cache` 是**建议**：新框架可以忽略它
（自带更优加速），调用方不得依赖命中率或耗时。

写进契约的三条不变式（都是踩过坑换来的）：

1. `frames.target` 必须等于官方 `DataProcessor` 在同一输入下给出的 `mel2note` 长度。
2. `wav.samples` 必须恰好 `frames.target * 480`。
3. `realtime_factor` = `(prompt 时长 + 输出时长) / 墙钟`。

第 1、2 条**正是「两个真 bug」那两个**。把它们写进契约，等于把当时的 bug 变成永久回归项。

### 确定性的准确表述（实测，别写成「可复现」就完事）

默认路径走 coopmat2 tensor-core 矩阵乘，归约顺序不稳定。实测同一进程内、同一噪声、
同一参数的两次请求：

| 模式 | mel 逐位 | mel 余弦 | 波形余弦 |
|---|---|---|---|
| 默认 | 否 | **0.99999642** | 0.9716 |
| `--deterministic`（= `--no-coopmat2`）| **是** | 1.000000000 | 1.000000 |

跨进程更明显：4 步时默认模式两次运行 max|diff| = 2.33、波形余弦 0.9967，而
`--no-coopmat2` 逐位相同。

所以契约写的是：**`deterministic: true` + 相同噪声 + 相同参数 ⇒ 同一实现内逐位相同**；
默认模式只保证数值等价。这条必须写清楚，否则调用方会写出靠哈希比对的错误逻辑。

顺带一个判据教训：**比较模型输出要用 mel，不要用波形**。两步相同请求的 mel 余弦是
0.99999642，波形余弦只有 0.9716 —— 波形对相位极敏感，一个千分位的谱漂移就能把波形余弦
拉到 0.97。这和前面 DBCache 那一节是同一个坑。

### 常驻收益到底在哪

一次性进程每次重付约 3.3 s（backend init 1.0 s + 模型加载 2.2 s）。常驻后实测第二个请求：
conditioning 136 → 105 ms、vocoder 263 → 256 ms（shader 按形状编译后复用）。

**总耗时不能用来判断预热效果**：denoise 占绝大多数，而它受这台机器降频影响有 ±15% 抖动，
实测第二个请求的总耗时有时反而更长（0.91×）。要看就看 conditioning / vocoder 这两项。

### CI 的范围（刻意的）

`.github/workflows/ci.yml` 只做三件事：

1. Windows 上装 Vulkan SDK、应用 ggml 补丁、编译全部目标；
2. 跑 `svs_selftest`（**不需要权重、不需要 GPU**）：帧数回归、JSON、wav io、C ABI 契约；
3. 用 `ctypes` 真正 `dlopen` 一次 `svs_capi.dll`，验证 ABI 版本与 manifest；
   外加一个 job 校验所有自研文件都带 SPDX 头、另一个 job 干跑 `patches/*.patch`
   （防止 submodule 升级后 rope 补丁悄悄失效）。

**不在 CI 跑推理**：模型 1.4 GB 不在仓库里，runner 也没有 GPU，任何合成测试都是空转。
合成对拍继续留在本地流程（见下）。

`svs_selftest` 里最关键的一条是帧数回归：

```c
// 十个 0.1 s 的音符：朴素累加 0.9999999999999999 -> 49 帧；补偿求和 1.0 -> 50 帧。
check(s.frames == 49, "build_score follows plain summation (49), not compensation (50)");
```

退化到补偿求和会当场失败，而不是像当时那样安静地发版。

### 操作教训：提交作者身份（发生过两次，第二次需要改写历史）

**事实**：仓库只属于一个 GitHub 账号 `KakaruHayate`（id 97896816）。但历史上出现过两个
错误写法，都表现为「多了一个贡献者」：

| 写法 | 后果 | 出现时间 |
|---|---|---|
| `kakaru@users.noreply.github.com` | 这是**另一个** GitHub 账号（`kakaru`，id 21528270）的 noreply 地址，25 个提交被归给那个账号 | 2026-12-11/12 的 phase2 工作 |
| `kakaru@users.noreply.github.com` 手写版（无数字前缀） | GitHub 无法关联到任何正确账号 | 2026-12-10 给 main 打许可提交时 |

第一次（2026-12-10）只影响 1 个提交，用 `commit --amend --reset-author` + force-push
就修好了。**第二次影响 25 个已推送的提交**，只能改写历史：

```
git filter-branch -f --env-filter \
  'if [ "$GIT_AUTHOR_EMAIL" = kakaru@users.noreply.github.com ]; then
     export GIT_AUTHOR_NAME=KakaruHayate; export GIT_AUTHOR_EMAIL=kakaru.hk@hotmail.com; fi' \
  -- refs/heads/dev refs/heads/main
```

改写前后的核验（缺一不可）：

```bash
git rev-list --count <branch>              # 提交数不变（main 83 / dev 78）
git rev-parse "<branch>^{tree}"            # tip 的 tree 不变（ed45a92a…），即内容零差异
git diff --stat <old> <new>                # 空
git log <branch> --format='%ae|%ce' | grep kakaru@users   # 0 条
git log <branch> --format='%s' | sort      # 提交标题集合不变
```

改写后 `git log --date=iso` 确认**原始提交时间保留**，只有 name/email 变了。

### 正确的身份配置

- 全局：`user.name = KakaruHayate`、`user.email = kakaru.hk@hotmail.com`。
- GitHub 网页编辑器用的是 `97896816+KakaruHayate@users.noreply.github.com`，
  **带数字 id 前缀**，这是它能关联到正确账号的原因。仓库里 4 个这样的提交是正常的，不要动。
- `.mailmap` 把几种写法归一到规范身份，`git shortlog -sne --all` 因此只报一个人。

### 排查方法（别靠页面截图）

页面会缓存，`?author=` 过滤器也不直观。用数据：

```bash
git log --all --format='%an <%ae>' | sort | uniq -c        # 本地真实身份
gh api "repos/<o>/<r>/commits?sha=<b>&per_page=100&page=N"  # 每个提交解析到哪个 login
gh api "repos/<o>/<r>/graphs/contributors-data"             # 贡献者图背后的数据（只算默认分支）
gh api -X GET search/commits -f q='repo:<o>/<r> author-email:<可疑邮箱>'
```

两个坑都在这次踩过：

1. **`scripts`/接口返回的空数组会被 PowerShell 包成 1 个元素**，
   `@($null).Count` 是 1 不是 0 —— 会误判成"还有 1 条"。要看原始响应文本。
2. `commits?author=<login>` 与 `graphs/contributors-data` 的**统计范围不同**
   （后者只算默认分支），单看一个会得出相反结论。

### 防复发

`tools/check_identity.py` 扫描分支历史里每个提交的 author/committer 邮箱，只允许：

- `kakaru.hk@hotmail.com`（规范身份）
- `97896816+KakaruHayate@users.noreply.github.com`（网页编辑器，带 id）
- `noreply@github.com`（网页提交的 committer，不是作者身份）

并且**任何 `*@users.noreply.github.com` 都必须带数字 id**，否则直接失败。已接进 CI 的
`hygiene` job（`actions/checkout` 用 `fetch-depth: 0` 才能看完整历史）。
用改写前的备份分支做过反向验证：它能准确报出那 25 个提交。

## 两个真 bug（iSTFT 裁剪 + 帧数），以及它们为什么一直没被发现

### bug 1：iSTFT 用了 `center=True`，参考是 `padding="same"`

参考的实现（`soulxsinger/models/modules/vocoder.py:168-234`）**不是** `torch.istft`：

```python
pad         = (win_length - hop_length) // 2      # (1920-480)/2 = 720
output_size = (T - 1) * hop + win_length
y = fold(...)[:, 0, 0, pad:-pad]                  # 两端各裁 720  → 长度 T*hop
```

我们做的是 `torch.istft(center=True)` 的语义：两端各裁 `n_fft/2 = 960`，再额外丢掉一个
hop。后果有两个：

- **整体位移 240 采样（10 ms）**：960 − 720 = 240。实测互相关 best lag = **239**
- **尾部少 20 ms**：输出 `(T-1)*hop` 而不是 `T*hop`

修法：`pad = (n_fft - hop)/2`，OLA 缓冲区 `(frames-1)*hop + n_fft`，两端各裁 `pad`，
不再额外丢 hop。这样输出正好 `T*hop`，并且帧的落点和 mel 前端的 reflect padding
（同样是 `(nfft-hop)/2`）对齐。

### bug 2：帧数多算一个（补偿求和 vs 朴素累加）

参考算的是 `int(sum(note_duration) * sr / hop)`。**CPython 的 `sum()` 对浮点列表在
3.12 才改成补偿求和**，3.10 是朴素左到右累加。我们按 3.12 的语义写了补偿求和：

| | music.json | 帧数 |
|---|---|---|
| 朴素累加（3.10，参考环境）| 50.959999999999994 | `int(2547.9999999999995)` = **2547** |
| 补偿求和（3.12+）| 50.96 | `int(2548.0)` = **2548** |

差一整帧。实测受影响：`music.json`、`zh_target.json`、`ref2/target_meta.json`；
`zh_prompt.json`、`en_target.json`、等长用例恰好一致。

后果：长句会多生成一帧（最后一帧是外推出来的），输出长 20 ms，并且和参考的帧数对不上。

修法：改回朴素累加。这次用**官方 torch 实现直接验证**过：`DataProcessor.process()`
对 music.json 和 ref2/target_meta.json 都返回 **2547** 帧，端到端 `model.infer` 输出
**1222560** 采样 —— 与我们修完后完全一致（delta = 0）。

### 为什么两个 bug 一直没被发现

`tools/ref_svs.py` 是我们自己用 torch/numpy 重写的参考实现，**它有同样的两个 bug**：
`torch.istft(center=True)` 和 `sum()`。所以两边错得一模一样，互相对拍时余弦高达 0.99996
—— **两个共享 bug 的实现互相验证**，这正是自建参考实现最危险的地方。

修完 `ref_svs.py`（改成 same-padding 的 fold 实现 + 显式朴素累加），并用 **Python 3.10**
重新生成参考数据（`build/ref2_new/`），现在的对拍才是真的。

### 修完之后的期望值（重要）

| 指标 | 修前（两边共享 bug）| 修后（与官方一致）|
|---|---|---|
| target 帧数 | 2548 | **2547**（= 官方）|
| 输出采样 | 1222560（`(T-1)*hop`）| **1222560**（`T*hop`，T=2547）|
| reference_mel | 1.00000000 | 1.00000000 |
| conditioning | 0.99999957 | 0.99999957 |
| denoise mel（32 步）| 0.9990（带 cache）| **0.999987** |
| **waveform 余弦** | 0.99996 | **≈0.990** |
| **log-mel 余弦（相位无关）** | — | **0.998** |

波形余弦从 0.99996 掉到 0.99 **不是退步**，而是指标本身的问题：波形对相位极敏感。
同一份 mel 上三方对照（官方 torch / `ref_svs.py` / 我们）：

| 对照 | 波形余弦 | log-mel 余弦 |
|---|---|---|
| 官方 vs ref_svs（两个独立 torch 实现）| 0.996794 | 0.999460 |
| 官方 vs 我们 | 0.990537 | **0.997967** |
| ref_svs vs 我们 | 0.992539 | 0.996339 |

**两个独立 torch 实现自己也只有 0.9968**，所以 0.99 是这类指标在 fp16 下的噪声底，
不代表缺陷。要判质量请看相位无关的 log-mel（0.998）或 mel 余弦。

---

## 精度预算：F16 推理到底损失了什么

torch 参考实现推荐 F16 推理。为了回答"我们哪里精度吃亏"，把每处误差量化
（对同一个 torch F32 参考）：

### F16 权重 / F16 attention k-v 基本是免费的

| 配置 | vel_cond | vel_uncond |
|---|---|---|
| F16 权重 + F16 k/v | 0.99999586 | 0.99999282 |
| F16 权重 + F32 k/v | 0.99999587 | 0.99999281 |
| F32 权重 + F32 k/v | 0.99999587 | 0.99999280 |
| F32 权重 + F16 k/v | 0.99999589 | 0.99999286 |

四种组合差异 **< 3e-8**，vocoder 也是（F32 权重下 `vocos_spec` 甚至略差）。
**权重和 k/v 量化在余弦上完全免费**，所以"对齐 F16"不是精度妥协。

### 唯一真正吃亏的地方：mel 滤波器组被存成了 F16

`mel.mel_basis` 是 `{961, 128}` = 123k 元素，被导出器"2-D 且够大 → F16"的
启发式规则命中。但它**只在 host 侧用**（mel 投影在 CPU 上跑，从不上 GPU），
而且参考实现用的是 **F32 滤波器组** —— 存 F16 是纯误差、零收益。

修法：导出器加 `HOST_F32 = {"mel.mel_basis"}` 白名单（代价 246 KB）。

| 模型 | mel max_abs vs torch |
|---|---|
| F16（basis 也是 F16）| 1.597404e-04 |
| F16 + 真实 F32 basis | **1.347065e-04** |
| 全 F32 | 1.347065e-04 |

即完全回到全 F32 水平。已导出模型可以用
`tools/repack_svsw.py --replace "mel.mel_basis" models/svs-f32.guq.bin IN OUT`
修（`--upcast` 不行：它只是把已经舍入过的 F16 值转宽，误差还在）。

### 其余误差都不是 F16 造成的

| 来源 | 1−cos | 相对 L2 | 性质 |
|---|---|---|---|
| DiT velocity | 4.1e-6 | 0.29% | kernel 求和顺序 vs torch，不可约 |
| vocos spec | 2.6e-5 | 0.72% | conv/matmul 顺序 |
| waveform | 7.6e-5 | 1.2% | 稠密 DFT iSTFT vs torch 的 FFT |
| DBCache（32 步）| 5.8e-4 | 3.4% | **我们自己加的**，可调 |

所以真正偏离参考的第一大项是 DBCache（比所有 F16 相关误差大两个数量级），
其次是 vocoder 的数学路径。

### 反过来说：我们其实比 torch F16 更严

激活、norm、rope、采样器全程 F32，而 torch F16 推理会把残差流存成 half。
所以如果验收标准是"对齐 torch F16 的输出"，我们应当稳稳在里面；想逐位对齐
torch F16 则不可能（kernel 非确定性），任何实现都做不到。

次要发现：`conditioning` 的 max_abs 在 F16 权重下是 1.53e-2，F32 权重下
1.33e-2（好 13%），是唯一 F16 权重能测出 max_abs 差异的地方（余弦不变）。
conditioning 每请求只算一次，若想要更高保真可以只把这几个权重存 F32。

---

## DBCache 参数扫描（修正版：正确帧数 + 合适指标）

> 之前那一版扫描是用 `build/ref2` 做的，而那份参考比官方实现多一帧（见上面两个 bug）。
> 帧数和 iSTFT 修正后用 `build/ref2_new`（2547 帧）重跑，并把指标补全。
> 脚本：`bench/dbcache_sweep2.py`，一次 `--stage full` 同时拿 mel 和 wav。

### 指标说明（很重要）

| 指标 | 含义 | 对 DBCache 的评判力 |
|---|---|---|
| `mel_cos` | 生成 mel 与无 cache 的余弦 | **尺度无关**：整体响度变化不计入（这与「响度偏小影响不大」的判断一致）|
| `wav_mel` | 两个波形的 log-mel 谱余弦 | **相位无关**，最接近听感 |
| `wav_cos` | 波形余弦 | **相位敏感**，严重偏悲观，仅作参考 |

`wav_cos` 为什么不能当判据：同一份 mel 上，两个**独立的 torch 实现**（官方 vs
`ref_svs.py`）自己也只有 0.9968。所以 0.9 这个量级在 fp16 下属于相位噪声，不代表缺陷。

### 结果（32 步，mc=12，无 cache 基线 denoise 15287 ms）

| accum | 命中率 | mel_cos | **wav_mel（感知）** | wav_cos | denoise |
|---|---|---|---|---|---|
| — (无 cache) | — | 1.0 | 1.0 | 1.0 | 15287 ms |
| **0.05** | 50.0% | **0.9999049** | **0.999198** | 0.939 | 8408 ms |
| **0.10**（默认）| 59.4% | **0.9994159** | **0.998426** | 0.886 | 8009 ms |
| 0.15 | 59.4% | 0.9958077 | 0.995796 | 0.734 | 7254 ms |
| 0.20 | 65.6% | 0.9921151 | 0.993200 | 0.679 | 6475 ms |

单调、无异常，和修正前的最优区间一致（`accum=0.10` 仍是拐点，0.05 是保守选项）。

### 对之前结论的修正

之前写「mel 余弦 0.9995 在听感上是能听出来的」，依据是 `wav_cos = 0.90`。**那个推断不成立**：
0.90 是相位敏感指标在 fp16 下的正常量级。相位无关的 `wav_mel` 在 `accum=0.10` 时是
**0.9984**，`0.05` 时是 **0.9992**。

另外，之前那次「听感差异挺大」的主观判断是在**带 bug 的输出**上做的（整体位移 240 采样、
尾部少 20 ms、末帧是外推出来的额外帧）。这些都会引入真实的可听瑕疵。修完之后建议重新听
一遍再定 `accum` —— 很可能 0.10 就够了。

### 不变量（稳定性）

`cache_downsample` 必须保持 1，`cache_max_accum` 不能关：`downsample=4` 时残差按 1/4 帧采样
再做硬阈值比较，GPU 的逐次数值差异会翻转 cached/full 决策，同一配置会给出 mel cosine
0.9993 或 0.6048。`add`：`accum` 门让 pattern 由漂移上界决定而不是阈值翻转，这才让结果可复现。

---

## 附：DBCache 的早期扫描（已被上一节取代，仅保留稳定性发现）

> 这一节是**修正帧数之前**做的（当时用 `build/ref2`，比官方实现多一帧），数字和判据
> 都已被上一节取代。留下来只因为其中关于 **`cache_downsample` 判定抖动**的分析仍然有效。

32 步配置下扫 `threshold × max_continuous_cached × max_accum × downsample`，
质量以**无缓存 mel** 为参考（`--out-mel`，跳过 vocoder）。命中率是确定量，
时间抖动大所以不作为判据。工具：`tools/dbcache_sweep.py`（旧）。

### 阈值不是瓶颈，`max_continuous_cached` 才是

| thr | mc | hits | cosine |
|---|---|---|---|
| 0.15 | 3 | 56.2% | 0.999004 |
| 0.30 | 3 | 62.5% | 0.995564 |
| 0.60 | 3 | 62.5% | 0.995556 |
| 0.15 | 5 | 62.5% | 0.994870 |
| 0.15 | 8 | 65.6% | 0.966630 |
| 0.15 | 32 | 78.1% | **0.646578** |

`thr` 从 0.30 提到 0.60 命中率完全不动 —— 卡住的是 `mc`。但**单靠提高 `mc` 会崩**：
连续缓存超过 3 步后残差估计漂移累积，mc=32 时余弦掉到 0.65。这不是调参能救的，
必须让**累积漂移有界**，也就是 `cache_max_accum`（默认关闭）。

### 稳定性缺陷：`cache_downsample=4` 让判定处在刀锋上

同一个配置（mc=32, accum=0.10）四次运行：`0.999337 / 0.999328 / 0.999337 /`
**`0.604788`**。命中率完全相同（59.4%）却出现灾难性差异 —— 说明**缓存模式的
pattern 每次都不一样**：残差只按每 4 帧采样（ds=4）再做硬阈值比较，GPU 的逐次
数值差异（coopmat2）会翻转个别 cached/full 决策，进而改变整个 pattern。

**ds=1 修好了这个问题**（每个 cached step 都算全帧残差，主机侧约 +1 ms/step）：

| ds | hits | cosine（3 次）|
|---|---|---|
| 4 | 53.1 / 59.4 / 59.4% | 0.997905 / 0.999127 / 0.999330 |
| 2 | 59.4 / 59.4 / 59.4% | 0.999335 / 0.999335 / 0.999331 |
| **1** | **59.4 / 59.4 / 59.4%** | **0.999418 / 0.999419 / 0.999418** |

注意 `accum` 门（全量步时清零）本身也起稳定作用：它让 pattern 由漂移上界决定，
而不是由阈值比较的随机翻转决定。

### 稳定前沿与新的默认值

ds=1, mc=12, thr=0.15：

| accum | hits | cosine |
|---|---|---|
| **0.10** | **59.4%** | **0.999418** ← 采用 |
| 0.15 | 59.4% | 0.99575 |
| 0.20 | 65.6% | 0.99186 |
| 0.30 | 65.6% | 0.98159 |

旧默认（mc=3, accum off, ds=4）是 56.2% @ 0.999004，所以 **0.10 在两个维度上
都更好**。新的默认值：`cache_max_accum = 0.10`、`max_continuous_cached = 12`、
`cache_downsample = 1`。

| | 旧默认 | 新默认 |
|---|---|---|
| 命中率 | 56.2%（14 full / 18 cached）| **59.4%（13 full / 19 cached）** |
| mel 余弦 vs 无缓存 | 0.999004 | **0.999416** |
| 完整流程墙钟 | 12642 ms | **12213 ms（−429 ms）** |
| 三次重复 | 0.998996 / 0.999004 / 0.999004 | 0.999418 ± 1e-6 |

要更高质量可以退到 `--cache-max-accum 0.05`（50% 命中，余弦 0.99990，且同样稳定）；
要更快可以到 `accum=0.20`（65.6%，0.9919）——但 0.10 是拐点。

---

## mel 提取改用 pocketfft（批量 r2c + 分条多线程）

手写的 `fft.cpp` 是「128 点 radix-2 + 直接 15 点组合」，stage 2 每帧 28,800 次复乘，
而且最初连 sin/cos 都在内层算（见上一节）。换成
[pocketfft](https://github.com/mreineck/pocketfft)（`cpp` 分支 `32424d2`，
header-only，BSD-3，vendored 在 `third_party/pocketfft/`）：

- `pocketfft::r2c` 直接出半谱（我们只要 `n_fft/2+1 = 961` 个 bin），省掉复数 FFT 的一半工作
- **按帧批量**：把整个 stripe 的帧塞进一个 `[n_fft, block]` 缓冲，一次 `r2c` 调用，
  plan 只建一次
- **分条多线程**：帧之间独立，`min(hw, 8, frames/128+1)` 个线程各跑一个 stripe
  （和 game.cpp 一样；32 逻辑核的机器上 target 的 2548 帧用满 8 线程）

`fft.cpp` / `fft.h` 已删除（vocos 走 GPU iSTFT、mel 走 pocketfft，没有调用方了）。

| | 之前 | 之后 |
|---|---|---|
| mel 部分（prompt 321 帧）| 563 ms | **282 ms** |
| 完整流程墙钟（32 步 + cache）| 12882 ms | **12642 ms** |
| 其中未计入部分（后端 init + mel + scoring）| 2056 ms | **1833 ms** |

`reference_mel` 仍 **1.00000000**（max_abs 1.60e-4），conditioning `0.99999956`、
velocity `0.99999586 / 0.99999282`。

注意 game.cpp 的 mel 投影里 `sqrt` 是在 `m` 循环内重算的（128× 冗余），我们已经提到循环外。

---

## 启动开销剖析（以及为什么 pipeline 缓存没用）

用 1 步运行 + 分段计时把启动拆开（`--stage mel`，总 4218 ms）：

| 阶段 | 耗时 |
|---|---|
| Vulkan 后端初始化 | **1023 ms** |
| 模型加载（GGUF，1.41 GB）| **2118 ms** |
| mel 提取 + note scoring + conditioning | **1076 ms** |

### pipeline / shader 编译缓存：死路，与驱动无关

一开始怀疑「388 个 pipeline 每次启动都要驱动重新 JIT」，于是打了个
`VkPipelineCache` 补丁（`createComputePipeline(g_vk_pipeline_cache, ...)` +
磁盘序列化 + `GGML_VK_PIPELINE_CACHE` 环境变量）。

结果两条都证伪：

1. 加了计时点后 `ggml_vk_load_shaders` 实测只有 **5.4 ms**——**创建 388 个 pipeline
   根本不是瓶颈**（NVIDIA 驱动有内部缓存）
2. 就算能缓存也没用：`getPipelineCacheData` 在 NVIDIA 上只回写 **36 字节**
   （Vulkan cache header，无实际内容）——NVIDIA 不支持 pipeline cache 序列化

所以补丁**已整体回退**，没有收益的地方不该留代码。真正的启动开销是另外三块。

### 顺带修掉 mel 前端的两个热点（-588 ms）

追那 1076 ms 时发现 `fft.cpp` 和 `conditioning.cpp` 有两个同类问题：

**(a) FFT 的每个 MAC 都在算 sin/cos**

```cpp
for (int k = 0; k < n; ++k)          // n = 1920
    for (int q = 0; q < Q; ++q) {    // Q = 15
        const int idx = ((long long) q * k) % n;          // 每 MAC 一次 int64 取模
        const float c = std::cos(ang), s = std::sin(ang); // 每 MAC 两次超越函数
```

每帧 1920×15 = 28,800 对 `sin/cos`，加上 `radix2` 里每个 butterfly 也在算，合计
约 42k 次/帧；321 帧 = **1350 万次超越函数**。而且 `ar/ai/br/bi` 每次调用都重新分配。

修法（和之前修 iSTFT 同一套）：twiddle 表按 `(n, sign)` 缓存一次、内层用增量递推
`ti += k; if (ti >= n) ti -= n` 代替取模、scratch 用 `thread_local` 复用。
`radix2` 也改用同一张表的 `k * (n/len)` 索引。

**(b) mel 投影把 sqrt 算了 128 遍**

```cpp
for (int m = 0; m < n_mels; ++m)      // 128
    for (int b = 0; b < bins; ++b)    // 961
        const float mag = std::sqrt(re[b]*re[b] + im[b]*im[b] + 1e-9f);  // 同一个值重算 128 次
```

每帧 123k 次开方，321 帧 = **3950 万次**，其中 128× 是纯冗余。把 `mag[]` 提到
mel 循环外算一次，投影就退化成纯 MAC。

| | 之前 | 之后 |
|---|---|---|
| mel 阶段（含后端 init + 加载）| 4218 ms | **3630 ms** |
| 加载之后的部分 | 1076 ms | **~563 ms** |

`reference_mel` 仍 **1.00000000**（max_abs 1.48e-4，twiddle 改成 float 表后的舍入），
conditioning `0.99999956`、velocity `0.99999584 / 0.99999282` 全部不变。

### 还没动的两块

- **后端初始化 1023 ms**：不是 shader（5.4 ms）。可能是 Vulkan instance/物理设备
  枚举（Windows 上装了多个 ICD 时会慢），未定位。
- **模型加载 2118 ms**：1.41 GB 按张量逐个读 + 上传（521 次 `tensor_set`），
  读速约 670 MB/s。可以试批量 staging buffer 减少提交次数，但这是一次性成本。

---

## ggml 补丁：rope kernel 的 workgroup 占用率

`patches/0001-rope-workgroup-occupancy.patch`（对 pristine submodule，6 个文件）。

### 问题

`rope_head.glsl` 声明 `layout(local_size_x = 1, local_size_y = 256)`，而 shader
用 **x 表示「一行」、y 表示 head_dim 的 pair 索引**（`i0 = 2*y`）。我们
`n_dims = head_dim = 64`，只有 32 个 pair → **256 个 y 线程里 224 个空转**，
而且每个 workgroup 只搬一行（256 B）。实测每次 605 µs，有效带宽 ~84 GB/s
（卡有 448 GB/s），占 DiT 步时的 4.3%。

### 改动

**把 x/y 角色互换**：x = pair 索引、y = row，`local_size = (32, 8)`。

- 一个 warp（32 个连续 x）正好覆盖完整一行 = 64 float = 256 B 连续内存
  → 合并访存完美（这也是为什么不能简单地让 x 继续当 row：那样相邻线程会跨行，
  stride 256 B，访存会散掉）
- 8 个 warp 处理 8 个不同行，全部有活干
- dispatch 从 `elements = { nrows, ne00, z }` 改成 `{ ne00/2, nrows, z }`
  （用 `ne00/2` 而不是 `n_dims/2`：`ne00` 在这里总是可用——融合路径下 `dst` 可能
  已被替换成 set_rows 节点——而且当代数上界是安全的，shader 里有 `i0 >= p.n_dims`
  的保护）
- 6 个 rope pipeline 的 `wg_denoms` 从 `{1, 512, 1}` 改成 `{32, 8, 1}`

同时也改了 `rope_multi.comp` / `rope_vision.comp`（它们共用 `rope_head.glsl`）。

### 结果

| | 之前 | 之后 |
|---|---|---|
| ROPE 每次 | 605 µs | **128 µs（4.7×）** |
| ROPE / 步 | 26.7 ms | **~5.6 ms** |
| 占步时 | 4.3% | **~0.9%** |

数值**逐位不变**（rope 是 F32 进 F32 出，只是线程映射变了）：
velocity `0.99999582 / 0.99999282`、全流程 `vocos_spec 0.99997370` /
`waveform 0.99992430`、等长 `0.99999826 / 0.99999863`。

### 工程上怎么落地

submodule 保持 pristine，改动只存在于 `patches/`：

- `python tools/apply_ggml_patches.py` 应用（幂等，`--check` 只查状态，
  会用 `git apply --reverse --check` 判断是否已打过）
- `CMakeLists.txt` 在 configure 阶段读 `rope_head.glsl`，若发现没有
  `local_size_x = 32` 就发 WARNING（不 fail——这是纯性能修复，未打补丁仍能正确
  构建，只是 rope 慢 4.7×）
- 生成 patch 时**不能用 PowerShell 的 `>` 重定向**：它会写成 UTF-16LE，`git apply`
  报 “No valid patches in input”。用 `git diff --output=<file>` 才对。

---

## GGUF 导出（通用格式）

改成导出 GGUF，因为 ggml 自带完整的 gguf 读写 API（`third_party/ggml/include/gguf.h`，
已编进 `ggml-base.lib`，`gguf_init_from_file` / `gguf_write_to_file` 都在），
不用自己实现格式。

- **写入**：`tools/gguf_writer.py`，无外部依赖的 GGUF v3 最小实现（F16/F32/Q8_0）。
  `tools/export_svs.py` 按输出扩展名分派——`.gguf` 走 GGUF，否则仍写 SVSW。
  `tools/svsw_to_gguf.py` 可以把已有的 `.bin` 转成 `.gguf`。
- **读取**：`model.cpp` 按 magic 分派，GGUF 走 `gguf_init_from_file(no_alloc=true)`，
  然后**逐个张量 fseek+读+上传**，不再把整个 1.4 GB 文件读进内存（顺带降了峰值 RSS）。
  SVSW 路径保留，旧文件仍可读。

**端到端验证**：`svs-f16.guq.bin`（1.41 GB / 521 张量）→ `.gguf` → 运行期加载并运行，
velocity `0.99999582 / 0.99999282`、全流程 `vocos_spec 0.99997370` /
`waveform 0.99992430`，与 SVSW 完全一致。因为是由 **ggml 自己的 reader** 解析的，
格式合规性也一并验证了。

导出的 KV：`general.architecture=svs`、`general.file_type=1`（F16）、
`general.alignment=32`，以及 `svs.*` 前缀的 config。张量名与形状沿用 GGUF 的
ggml ne 顺序；`gate_up_proj` / `qkv_proj` 的合并在导出时就完成。

## 计算图审计（当前还剩什么）

2 步 profile（含一次性开销：cond_mlp ~21 ms、score 阶段 ~27 ms）：

| op | ms | 占比 | 说明 |
|---|---|---|---|
| MUL_MAT | 902 | 72.4% | down_proj 110（9523 GFLOPS）、o_proj 30、qkv/gate_up、head 8.3（684 GFLOPS）|
| FLASH_ATTN | 150 | 12.0% | F16 k/v 之后 |
| ROPE | 53 | 4.3% | 单行 workgroup 形状问题 |
| GLU | 41 | 3.3% | |
| MUL | 25 | 2.0% | adaptive_rms 的 scale |
| ADD | 22 | 1.8% | 44 次残差加 + 各层 bias |
| CPY | 14.6 | 1.2% | F16 k/v 的 cast，45 次/步 |
| RMS_NORM | 13.9 | 1.1% | |
| CONCAT | 11 | 0.9% | 22 次/步（attn 重组）|

**结论：图已经基本到顶**，没有可再去掉的冗余节点。每层仍是「2 次 norm + qkv 1
matmul + attn + o_proj + gate_up 1 matmul + GLU + down 1 matmul + 2 次残差加」，
matmul 数量已是最少（qkv、gate_up 各自合并）。

剩余的每一块都有明确的、暂不可行的理由：

- **ROPE 4.3%**：`rope_head.glsl` 是 `local_size_x=1, local_size_y=256`，用 x 表示
  「一行」、y 表示 pair 索引；`n_dims=64` 只有 32 个 pair → 256 线程里 224 个空转，
  且每个 workgroup 只搬 256 B。改这个要 fork 上游 shader。已用 inplace 把写回压在
  刚读过的 cache line 上（省了 15%）。
- **MUL 2.0% → 已解决**：`adaptive_rms` 的 `rms_norm * scale` 现在由 `RMS_NORM_MUL`
  融合一次算完（单次 0.335 → 0.133 ms）。真正的原因是 scale 的 view 子树把
  RMS_NORM 和 MUL 在拓扑序上隔开；把 scale 变成图输入叶子后邻接成立。端到端 -1.92%，
  数值逐位不变。
- **ADD 1.8%**：`MUL_MAT_ADD` 融合只支持 mat-vec（`ggml_nrows(mul) != 1` 直接返回
  false），我们是 batched matmul。
- **CPY 1.2%**：F16 k/v 的 cast 是必须的，而且它换来 240 ms（30 倍回报）。
- **MUL_MAT 效率**：down 9523 GFLOPS、o_proj 8237、head 684（m=128 太小）。这是
  kernel tile 层面的事，不是图的事。

---

## FLASH_ATTN 用 F16 的 k/v（本次最大单项收益）

之前 FA 一直是**全 F32**，而它是 DiT 里第二大的一块（302 ms/步，占 41%）。查
`ggml-vulkan` 的 FA 分发时发现：pipeline state 里带着 `k->type, v->type`，也就是说
**k/v 的 dtype 会选不同的 kernel**；pipeline map 叫 `pipeline_flash_attn_f32_f16`
（f32 的 q/dst + f16 的 k/v）。

所以把 k/v 转成 F16 就会切到 tensor core 路径：

```cpp
if (f16_attn) {                       // 默认开启
    k = ggml_cast(ctx, k, GGML_TYPE_F16);
    v = ggml_cast(ctx, v, GGML_TYPE_F16);
}   // q 必须保持 F32
```

**q 绝对不能转 F16**：试过 q/k/v 全转，FA 快 3.8× 但结果完全错（vel cosine 0.019）。
pipeline 名里的 `f32` 指的就是 q/dst，给它 F16 的 q 会静默算错。

| | F32 k/v | **F16 k/v** |
|---|---|---|
| FLASH_ATTN / 步 | 302 ms | **62 ms（4.9×）** |
| FA 吞吐 | 4420 GFLOPS | **19370 GFLOPS** |
| FA 占步时 | 41% | **10.7%** |
| 32 步 denoise（缓存）| 13348–14621 ms | **7941–9082 ms（-38%）** |

数值上**逐位一致**：`vel_cond 0.99999582 / vel_uncond 0.99999282`，全流程
`vocos_spec 0.99997370 / waveform 0.99992430`，等长用例 `0.99999826 / 0.99999863`，
缓存质量 `cosine 0.999007`。既然没有任何精度代价，就设为默认，用
`--no-f16-attn` 退回 F32。

原因推测：F32 k/v 走的是非 tensor core 的 FP32 路径（4420 GFLOPS ≈ 该卡 FP32 峰值
7.5 TFLOPS 的 59%），而 F16 走 tensor core（19370 GFLOPS）。之所以数值一致，很可能是
两条路径内部的累加等价（f32acc），只是数据通路不同。

---

## 融合序列 2T → T+L（"CONT/CONCAT" 那条的根治）

lane 1（uncond）原本带一个 P 长的零前缀，**唯一用途是被 mask 掉**——attention 早就
跳过它了。把它从融合序列里彻底删掉：

```
之前:  [ lane0: ref|latent (T) | lane1: zeros|latent (T) ]   = 2T = 5738
之后:  [ lane0: ref|latent (T) | lane1: latent (L)     ]   = T+L = 5417
```

带来的简化与收益：

- **所有线性算子少 5.6% 的 token**（matmul / norm / rope / glu / add）
- attention 重组从 **2 次 concat 变 1 次**，且 `scale(o0,0)` 造零前缀的 hack 消失
- head 取每 lane 的 target 变成**一段连续切片** `[P, P+2L)`：因为 lane 1 现在紧接
  lane 0 的末尾，`reshape_3d` 直接得到 `{128, L, 2}` 的 lane-major 布局
- 参考路径（`--explicit-attn` / `--fused-attn`）的 mask 退化成纯块对角

实测（2 步 profile）：

| | 之前 | 之后 |
|---|---|---|
| `CONCAT` | 90 calls / 14.5 ms | **46 calls / 7.8 ms** |
| `CONT` | 570 calls / 27 ms | **44 calls / 0.9 ms** |
| 总算子调用 | 1365 | **1103** |
| gate_up matmul | `n=5738` | `n=5417`（-3%） |
| 32 步 denoise（缓存） | 15450 ms | **13348 ms** |

32 步那 13.6% 里含机器抖动（同配置重复测能差 20%），但算子级数字和 `n` 的变化是
确定的。缓存质量不变：cosine 0.999000（改前 0.999002）；velocity 逐位一致
（0.99999582 / 0.99999282），等长用例还略好（0.99999826 / 0.99999863）。

**踩到的两个坑**：TaylorSeer 的 host 侧合并循环和 `span` 都是按旧的「每 lane T 个
token」写的，改完融合长度后 `h_rm_comb`/`rm_pred_buf` 越界断言。两处都要跟着
span 一起改成 `T+L`。

## `RMS_NORM_MUL` 融合：已拿下（根因是图的拓扑邻接，不是 view_src）

**结论先说**：AdaRMSNorm 的 `rms_norm(x) * scale` 现在由 ggml 的 `RMS_NORM_MUL`
管线一次算完，单次 0.335 ms → 0.133 ms（**2.5×**），端到端 denoise **-1.9%**，
数值逐位不变。**没有改 ggml**。

### 之前为什么判断"拿不到"

早先的排查找到两条线索：`ggml_can_fuse_subgraph` 里有限制（view 链只能指向常量张量），
以及即使换成 `ggml_cont(view)` 也依然不触发。当时的结论是"除非让 scale 变成模型常量，
否则拿不到"——**这个结论是错的**。

### 真正的根因：节点不邻接

`ggml_can_fuse_ext` 要求融合的节点在 `cgraph->nodes` 里**连续**：

```c
if (i > 0) {
    struct ggml_tensor * prev = cgraph->nodes[node_idxs[i - 1]];
    if (node->src[0] != prev && node->src[1] != prev) return false;
}
```

而 scale 是每层从 modulation bank 上切出来的 `view`（再 `reshape_1d`、有时还有 `add`）。
图的拓扑序来自后序 DFS：求 `mul(n, scale)` 时先走 `n` 的子树、再走 `scale` 的子树、
最后发 `mul`——所以 **scale 的子树必被排在 RMS_NORM 与 MUL 之间**，邻接永远不成立。
用 `SVS_DUMP_GRAPH=1` 一查就清楚：

```
RMS_NORM 之后紧跟的节点：RESHAPE/VIEW（45 次），MUL（0 次）
```

`ggml_cont` 之所以没用，正是因为它仍然是一个**节点**，照样插在中间。

### 解法：把 scale 变成图的叶子

scale 只依赖 timestep，所以可以每步单独算出来写进 io tensor。做法是一个**小图**
（`build_modulation`）每步算 `te → bank → head scale`，然后 45 个 `ggml_cpy` 直接
写进 45 个叶子（全在 GPU 上，无回读、无 host 上传）。denoise 图里 `mul` 的两个操作数
就变成「RMS_NORM 节点」和「叶子」，邻接成立，融合触发。

perf logger 的确认：

```
RMS_NORM_MUL RMS_NORM(1024,5415,1,1): 45 x 133 us     ← 45 = 44 层 + head
```

### 两个走错的方向（记下来免得重走）

1. **把 bank 的 GEMM 按 step 批量化**（n = steps）：`MUL_MAT_VEC` 路径被打到
   **14.6 s 一次**。bank 是 {1024 → 45056} 的投影，n 天生极小，必须保持 n=1。
2. **用 `GGML_VK_DISABLE_FUSION=1` 当 A/B 对照**：它同时关掉了**改动前就已经存在**的
   融合（`MUL_MAT+ADD` 等），于是新旧的"差分"被放大成 10.8% —— 那是"所有融合的总收益"，
   不是本改动的收益。正确的对照是**新旧二进制交错运行**，得到 1.92%。

### 量测方式（值得照抄）

- 同二进制 `DISABLE_FUSION` A/B：能看到 `RMS_NORM`/`MUL` 两类 dispatch 消失
  （45+45 → 0+0），但**不能**用来量化收益。
- 新旧二进制交错（old, new, new, old，取 min）：32 步 + cache，
  **7843 ms → 7692 ms（-1.92%）**。顺序交错是为了抵消这台机器的单调降频。
- 数值中性：`--no-coopmat2`（逐位可复现模式）下新旧二进制 mel **逐位相同**
  （`max|diff| = 0`）。默认模式跨进程本来就不逐位一致，不能用作比较。

## iSTFT 搬到 GPU（用现有算子，不 fork ggml）

上游有一个「给 ggml 加 `GGML_OP_ISTFT`」的 PR
([llama.cpp#19489](https://github.com/ggml-org/llama.cpp/pull/19489))，**从未合并**。
技术上的否决理由（ngxson，multimodal 核心维护者）是：

> the proposed op can be implemented with existing GGML ops. I don't see why we
> need to add a dedicated one.

以及「iSTFT 留在 CPU 是有实际理由的：好调试、正常用量已够快、未来模型逻辑可能有
差异导致专用算子维护成本高」。另外该 PR vendor 了 PocketFFT，被另一位维护者以
「External library header is not okay either way」拒绝。

**但「用现有算子实现」这条建议是对的，我们照它做了。**

### 做法：逆 DFT 就是一个矩阵乘

`y[i] = (1/n) Σ_b S[b]·e^{+2πi·i·b/n}`，把 Hermitian 对称和 Hann 窗都折进常量
矩阵，就变成一次批量 matmul：

```
y = W · [re; im]      W: {2*961, 1920}，X: {2*961, T}
```

其中 `Wa[i][b] = win[i]·s·cos(2πib/n)`、`Wb[i][b] = -win[i]·s·sin(2πib/n)`，
`s = 1/n` 用于 DC 和 Nyquist bin，其余 bin 用 `2/n`（那个 2 就是 Hermitian 镜像
对）。18.8 GFLOP，一次 matmul。前端 `exp/cos/sin` 也用 `ggml_exp/ggml_cos/ggml_sin`
放进图里跑。

host 侧只剩 overlap-add（实测 0.1 ms）和最后的窗平方归一化。

| 阶段 | kissfft（host）| **GPU matmul** |
|---|---|---|
| iSTFT 总计 | 243.5 ms | **37.0 ms（-85%）** |
| — 前端 | 94.0 ms | 进图，随 compute |
| — 变换 | 122.4 ms | 一次 matmul |
| — OLA | 0.1 ms | 0.1 ms |
| Vocos（2 步单次运行）| 795.0 ms | **654.8 ms（-18%）** |
| Vocos（32 步运行）| — | **460.4 ms** |
| vocos_spec | 0.99997370 | 0.99997370（不变）|
| waveform | 0.99992521 | **0.99992430** |

waveform 有 -9e-7 的微小变化，来自权重矩阵用 F16（值域 [-1,1]，相对误差 ~5e-4）。
改成 F32 只需一行，代价是 matmul 慢一些。

### 常量矩阵的构造也要注意

第一版直接对 1920×961 个元素调 double 精度 `cos/sin`，`build` 花了 **154.8 ms**
（一次性，但单次 CLI 运行会吃掉大半收益）。两个优化：

1. 角度只依赖 `(i*b) mod n` → 预计算 1920 个 cos/sin 对（154.8 → 71.1 ms）
2. 内层用增量递推算 `k = (i*b) mod n` 代替 int64 取模（71.1 → 60.4 ms）

### 顺带清理

kissfft 已不再使用，`third_party/kissfft/`、CMake 里的 C 语言与源文件条目、
`THIRD_PARTY_NOTICES.md` 中的相应条目都已移除。

---

## FFN 与 elementwise 优化（已完成）

DiT 的 FFN 是标准 **SwiGLU**：`down(silu(gate(x)) * up(x))`。原来写成
`ggml_mul(ggml_silu(gate), up)`，是 2 个 kernel + 1 份 `{4096, 2T}` 中间张量。

**(a) 合并 gate/up 权重 + `ggml_swiglu`**

ggml 0.19 有 `ggml_swiglu(a)`（单张量，按 ne0 对半切）和 `ggml_swiglu_split(a,b)`
（双张量），都映射到后端的 `GGML_OP_GLU` pipeline（`swiglu.comp` 算
`a/(1+exp(-a))*b`）。

先做的是 `ggml_swiglu_split`，省掉 SILU 内核：

| op | 改前 | `swiglu_split` 后 |
|---|---|---|
| SILU | 29.3 ms / 52 calls | 10.9 ms / 8 calls |
| MUL | 49.4 ms / 158 calls | 17.5 ms / 114 calls |
| GLU | — | 27.8 ms / 44 calls |

再合并权重（`tools/repack_svsw.py --gate-up`），把两次 `m=4096` 的 matmul 变成
一次 `m=8192`：

```
MUL_MAT f16 m=8192 n=5738 k=1024: 22 x 7096 us = 156 ms  (13560 GFLOPS)
   （原 m=4096: 44 x 3872 us = 170 ms, 12424 GFLOPS）
```

**注意容器布局**：线性权重存成 `{ne0 = in, ne1 = out}`，所以合并是 **ne1 翻倍、
数据按块直接串接**（不是按行交错）。`mul_mat` 输出 `{8192, n}` 后
`ggml_swiglu` 按 ne0 对半切，正好是 gate|up。

**(b) `adaptive_rms` 里多余的 `ggml_repeat`**

```cpp
ggml_mul(ctx, ggml_rms_norm(ctx, x), ggml_repeat(ctx, scale, n))   // repeat 多余
```

`ggml_mul` 内部就是 `GGML_ASSERT(ggml_can_repeat(b, a))`，**原生支持广播**。
那个 repeat 把 1024 向量物化成 `{1024, 2T}` 的 23.5 MB 张量，每层一次：

| | 改前 | 改后 |
|---|---|---|
| REPEAT | 22.7 ms / 115 calls | **1.9 ms / 25 calls** |

**(c) CONT 去掉冗余拷贝**

- `attn_one` 里 `ggml_permute` 之后不需要 `ggml_cont`：`flash_attn_ext` 对 q/k/v
  **没有连续性要求**（只有 mask 要求连续），后端按 stride 读。
- `attn_one` 返回处的 `ggml_cont_2d(ggml_cont(fa), ...)` 双重拷贝都不必要：
  `fa` 本身连续，展平 `(hd, heads)` 是纯 reshape view。
- `scale_at` 的 `ggml_cont` 不必要：`{kHidden, 1}` 的 bank 视图（nb[1] = kHidden*4）
  在 ne1==1 时本来就是连续的。

| | 改前 | 去掉前两项后 |
|---|---|---|
| CONT | 27.3 ms / 570 calls | **10.8 ms / 218 calls** |

第三项（`attn_one` 返回处那 2 个冗余 cont）是之后才改的：每次 `attn_one` 调用
少 2 个 cont，即每步 44 次调用少 88 个。这一项**没有单独再测**，只验证了数值
不变。

**(d) 试过但没成功：`RMS_NORM_MUL` 融合**

理论上 `rms_norm * scale` 能融成一个 kernel（`ggml-vulkan.cpp:17129`，值约
9.6 ms/步——剩下那 45 次 MUL 正好是 adaptive_rms 的 scale）。试了「scale 改成
1-D `{kHidden}`」和「提前创建全部 scale 节点（避免 view/cont 夹在 rms_norm 和
mul 之间）」两种办法都没触发。最合理的解释是这套融合是为 llama.cpp 的
**静态 RMSNorm 权重（图 leaf）**设计的，而我们的 scale 是每步由图内节点
（modulation bank GEMM）算出来的。

**ADD 没有可做的**：151 calls / 19.6 ms，来源是 44 次残差加 + 各层 bias 加。
`ggml-vulkan` 的 `MUL_MAT_ADD` 融合只支持 mat-vec（`ggml_nrows(mul) != 1` 直接
返回 false），我们是 batched matmul，用不上。

---

## 两条新线索的探索结果

### 线索 A 续：改用 kissfft（最终方案）

手写版降到 499 ms 后，把变换本体换成 [kissfft](https://github.com/mborgerding/kissfft)
（BSD-3-Clause，`third_party/kissfft/`，只用到 `kiss_fft.c/h` +
`_kiss_fft_guts.h` + `kiss_fft_log.h`）。

原因是 1920 = 2⁷·3·5：kissfft 是混合基，只需要一个 radix-3 和一个 radix-5 级，
而手写版是「128 点 radix-2 + 完整 15 点直接 DFT」，那个展开的 DFT 大约占
radix-2 部分的 4 倍工作量。plan 分配一次复用到全部 2548 帧。

kissfft 的逆变换用 `exp(+2πikn/N)`（与我们原来的 twiddle 同号）且**不做 1/N
缩放**，所以 1/n 放在 overlap-add 里乘。因为项目原本是 `project(svs CXX)`，
CMake 里加了 C 语言并把 `kiss_fft.c` 编进可执行文件。

| 阶段 | 原始 | 手写重写 | **kissfft** |
|---|---|---|---|
| iSTFT | 1898.2 ms | 499.1 ms | **242.4 ms（累计 -87%）** |
| Vocos（32 步）| 2339.7 ms | 1050.7 ms | **631.4 ms（-73%）** |
| waveform cosine | 0.99992521 | 0.99992521 | **0.99992521** |
| vocos_spec cosine | 0.99997370 | 0.99997370 | 0.99997370 |

剩下的 242 ms 里，前端 `961 × (exp + cos + sin) × 2548 帧 = 7.3M` 次超越函数
已经是大头（估算 100–150 ms），变换本体只剩 ~50–80 ms。要继续压得对前端做
向量化（MSVC 没有 `sincosf`），收益 ~50–90 ms，性价比不高。

缓存路径质量不受影响：cache(32 步) 对 no-cache baseline cosine 0.999002。

### 线索 A 起点：为什么最终没走 `conv_direct_1d`

先测量（`SVS_VOCOS_PROF=1`）：

```
[vocos-prof] build=3.5 compute=419.3 spec_get=15.7 istft=1898.2 ms
[svs] vocos: 2339.7 ms
```

**81% 的时间在 host 端 iSTFT，卷积（GPU）只有 419 ms。** 所以从
ggml-audio-patch 里引 `conv_direct_1d` 会瞄准错误的那 18%。

IFFT 本身已经是 1920 = 128×15 的 Cooley-Tukey，但 stage 2 在**最内层**用
`(q * (k*P+p)) % n` 算 twiddle 下标——约 73M 次复乘，每次一个取模 + 两次随机
表读；而且所有 scratch 缓冲都在每帧的 lambda 里重新分配。

重写成标准 twiddle 形式：

```
X[k*P+p] = Σ_q A[q][p] · W_n^{q p} · W_Q^{q k}
```

两张 twiddle 表预计算成扁平数组（`W_n^{qp}` 因为 `q*p < n` 无需取模，
`W_Q^{qk}` 按 k-major 存），scratch 提到帧循环外，stage 2 内层沿 p 连续化。

| | 之前 | 之后 |
|---|---|---|
| iSTFT | 1898.2 ms | **499.1 ms（-74%）** |
| Vocos 总计 | 2339.7 ms | **1050.7 ms（-55%）** |
| waveform cosine | 0.99992521 | **0.99992521（不变）** |
| vocos_spec cosine | 0.99997370 | 0.99997370（不变） |

409 ms 的卷积工作不值得为它移植 327 KB 补丁，这条线索到此为止。

### 线索 B：DBCache 每步固定开销 —— 前提错了，但挖出真开销

之前从「cached ≈ 0.31 s」推断每步有 ~0.2 s 固定开销。**加计时器后这个推断被
证伪**（`SVS_STEP_PROF=1`，32 步 / 14 full + 18 cached）：

```
[step-prof] taylor+rm=926.5 prep=184.8 compute=13415.4 download=24.7 ms (sum 14551)
```

反推：`32·F = 24732`（无缓存）→ `F = 773 ms`；
`14·773 + 18·C = 13415` → `C = 144 ms` = **全步的 18.6%**，
与「embed + fn=2 层 + head」的理论值完全吻合。**没有隐藏开销。**

但 `taylor+rm` 是真实的：**每个 full 步 66 ms**（占缓存运行 6.3%）。原因是
两条 CFG lane 被告知同一份 `rm_host`，却被写成两个独立缓冲、循环跑两遍：

```cpp
for (int l = 0; l < 2; ++l) {          // 两遍完全相同的工作
    s.h_rm_prev[l] = s.h_rm[l];        // 2 × 23.5 MB 拷贝
    for (size_t i = 0; i < span; ++i)
        s.h_rm_delta[l][i] = (rm_host[i] - s.h_rm_prev[l][i]) / float(gap);   // 除法
}
```

改成单一 `{kHidden, 2T}` 缓冲、一遍循环、`inv_gap` 乘法代替除法：

| | 之前 | 之后 |
|---|---|---|
| `taylor+rm` 总计 | 926.5 ms | **514.4 ms（-44%）** |
| 每 full 步 | 66 ms | **37 ms** |
| `prep`（含复用 xin 缓冲）| 184.8 ms | 167.6 ms |

质量不变：cache vs no-cache cosine 0.999006（改前 0.999002，差异来自
`1/gap*gap` 的浮点舍入），与改前的缓存构建互相 cosine 0.999993。

**剩下的杠杆**：cached 步只剩 144 ms，而 `fn=2` 是可调参数。降到 `fn=1`
能再省约 31 ms/命中步（18 次命中 → ~560 ms），代价是缓存质量。这属于参数
调优而非实现问题，留给后续按质量曲线决定。

---

## 图优化缺口（用户关注点）

### 缺口 ①：`cond_mlp` 每步重算
audio.cpp 的 `dit.cpp:479-481` 把它编进每步的图，但 32 步中完全不变：
```
每步浪费 ≈ 103 GFLOP  → 32 步 ≈ 3.3 TFLOP（占 DiT 总量 2.7%）
```
**本实现**：只在 `prepare()` 算一次，存进 persistent tensor `cond_proj`。

### 缺口 ②：44 个 AdaRMSNorm scale 投影
22 层 × 2 个 1024×1024 GEMM/步。**本实现**打包成单个
`{1024, 45056}` modulation bank，per-step 只需 1 次 GEMM。
这是 DiT 2 步从 25.2 s → 6.6 s 的主要来源。

### 不属于缺口（确实每步变化，必须重算）
- timestep embedding（依赖 t）
- 各层 AdaRMSNorm scale 的应用（依赖 t）
- Fn / Mn / Bn block（依赖 xt）

---

## M3 评估：Vulkan kernel 级优化还剩多少

用 `GGML_VK_PERF_LOGGER=1` 跑 8 步（**必须跑够步数**，单步时 GPU 还在低时钟，绝对值会高 7–8 倍），
按算子类聚合。32 步稳态下 denoise 约 **455 ms/步**（`T+L=5415`，F16，无 cache）：

| 算子类 | ms/步 | 占比 | 说明 |
|---|---|---|---|
| **MUL_MAT** | **343.2** | **73.2%** | 全部是线性层（qkv/o_proj/gate_up/down_proj）|
| **FLASH_ATTN_EXT** | **58.6** | **12.5%** | 已融合 |
| GLU | 16.4 | 3.5% | swiglu 的逐元素部分 |
| ADD | 14.1 | 3.0% | 残差 |
| MUL | 9.3 | 2.0% | |
| RMS_NORM | 6.1 | 1.3% | |
| ROPE | 6.0 | 1.3% | 打完 workgroup 补丁后已很小 |
| CPY | 5.3 | 1.1% | lane 布局拷贝 |
| CONCAT | 5.2 | 1.1% | 同上 |
| 其余 | ~1.5 | 0.3% | SILU/GELU/CONT/NORM… |

算子总时长 468.5 与 wall 454.9 基本吻合（logger 对小算子有约 3% 的固定开销）。

### 各类的实际效率（稳态，实测 GFLOPS）

| shape | 用途 | GFLOPS |
|---|---|---|
| m=3072 n=5415 k=1024 | qkv | 13 276 |
| m=1024 n=5415 k=1024 | o_proj | ~12 300 |
| m=8192 n=5415 k=1024 | gate_up | 13 401 |
| m=1024 n=5415 k=4096 | down_proj | 13 745 |
| FA（1.33 TFLOP / 58.6 ms）| attention | **≈22 700** |

Turing FP16-in/FP32-accumulate 峰值约 **29.9 TFLOPS**（RTX 2070），cuBLAS 实测约 28。

所以：

- **线性层只跑到峰值的 45%** → 理论余量 **2.1×**。这是 M3 唯一的实质标的。
- **attention 已经到 76%** → 余量很小，不值得再动。
- **非 matmul 共约 14%**，且都是带宽受限（GLU 实测约 177 GB/s，而 2070 峰值 ~448 GB/s）。
  融合/向量化最多拿走其中一半，即 **4–7%**。

### 实测一：只调 matmul 选择启发式 → 没有空间

给 ggml 加了两个探针开关（`patches/0002-matmul-tile-probe.patch`，不设环境变量时行为不变）：
`GGML_VK_FORCE_MATMUL_SIZE=l|m|s` 和 `GGML_VK_FORCE_SPLIT_K=n`。用它把我们的真实 shape 扫了一遍
（`bench/mm_sweep.py`，交错多轮取最小值）：

tile 档位（相对 `auto`）：

| shape | auto | `l` | `m` | `s` |
|---|---|---|---|---|
| DiT down_proj k=4096 m=1024 n=5415 | 3.3 ms | 3.3 +0% | 4.4 −25% | 5.1 −35% |
| DiT gate_up k=1024 m=8192 n=5415 | 6.7 | 6.7 +0% | 8.9 −25% | 9.9 −32% |
| DiT o_proj k=1024 m=1024 n=5415 | 1.0 | 1.0 +0% | 1.2 −17% | 1.4 −29% |
| DiT qkv k=1024 m=3072 n=5415 | 2.6 | 2.6 +4% | 3.3 −18% | 3.9 −31% |
| vocos pwconv1 k=1024 m=4096 n=2547 | 1.7 | 1.7 −6% | 2.1 −24% | 2.4 −33% |

`auto` 与 `l` **完全一致** —— 启发式本来就选到了最大档。`m`/`s` 全线更慢。

`split_k` 也试了：`auto` 已等于 1；强制 2/3 在几乎所有 shape 上慢 4–28%（唯一例外是
vocos pwconv2 的 `split_k=3`，快 12%，即 0.2 ms/次 × 30 块 ≈ 6 ms/次 vocoder 调用，
占带 cache 请求 0.07%，不值得为它加形状特判）。

端到端复核：强制 `s` 档 8 步 denoise **4646 ms** vs `auto` **3382 ms**（慢 37%），
与微基准一致，也证明探针确实是活的。

**结论：选择层面已经最优。那 55% 的差距全在 shader 内层（tiling 本体），属上游工作量。**

### 实测二：CPY/CONCAT（10.5 ms/步）不是浪费

用图转储（`SVS_DUMP_GRAPH=1`）把它们逐节点归因：

- **CPY 44 个/步 = 2/层**，是 `cast(k→F16)` 和 `cast(v→F16)`，不是 rope scatter。
  关掉 F16 attention 对照：

  | | CPY | FLASH_ATTN_EXT | denoise（8 步）|
  |---|---|---|---|
  | 默认（F16 k/v）| **5.3 ms/步** | **58.6 ms/步** | 3639 ms |
  | `--no-f16-attn` | 0.1 ms/步 | 317.5 ms/步 | 5534 ms |

  即：花 5.2 ms 的 cast，省下 259 ms 的 attention —— **50 倍划算**。不是可优化项。
- **CONCAT 23 个/步 = 1/层**，是 `ggml_concat(o0, o1)` 把两条 CFG lane 的 attention 输出
  拼回 `{1024, T+L}`。拆掉它就得让整个 FFN 也按 lane 分成两次 matmul，代价是每层权重
  多读一遍（约 +32 MB/层 ≈ +0.7 GB/步）再加一倍 kernel 启动，与省下的 0.5 GB 拷贝基本抵消。
  而 lane 拆分本身就是之前"融合 2T → T+L"那一轮的收益来源，不能倒回去。

### 实测三：融合逐元素算子（29.5 ms/步）需要新算子，且收益比预期小

每层结构是 `2 × (RMS_NORM + MUL + ADD)`，正是 `45 / 45 / 46` 个 `[1024,5415]` 算子。
先看它们是否真的慢：

| 算子 | ms/步 | 有效带宽 |
|---|---|---|
| GLU（swiglu）| 16.4 | **354 GB/s**（读 177 MB + 写 88 MB）｜峰值约 448 |
| MUL | 9.3 | ~284 GB/s |
| ADD | 14.1 | ~270 GB/s |
| RMS_NORM | 6.1 | ~157 GB/s |

GLU 已经接近带宽上限，没有可挤的。其余三个合计 29.5 ms/步（6.5%）。

**这一项后来做成了**，但不是靠加算子：v0.19.0 虽然没有 `ADD_RMS_NORM`，却有
`RMS_NORM_MUL` 的融合管线，只是我们的图永远触发不了它（scale 的 view 子树把
RMS_NORM 和 MUL 隔开了）。把 scale 改成图输入叶子后融合生效，单次 0.335 → 0.133 ms，
端到端 **-1.92%**，数值逐位不变。细节见「`RMS_NORM_MUL` 融合：已拿下」一节。
残余的 `ADD`（残差，3.0%）没有可融合的搭档，仍在带宽上限附近。

### 结论

三项都在实测后被否掉，理由是可验证的：选择已最优（一）、剩余项要么 50 倍划算要么结构性（二）、
融合需新算子且只有 2–3%（三）。**M3 剩下的实质收益只在 matmul shader 的 tiling 本体**，
那是上游贡献量级的工作，本项目不该做。

对照性价比：DBCache 用调参拿到 **2.1×**（已完成），而 matmul 要从 45% 打到 90% 才同样 2.1×。

启动开销（backend init 1.0 s + 加载 2.2 s）不属于 M3，但对一次性进程比任何 kernel 优化都
显著；常驻服务已经各付一次。

### 复现工具

```powershell
# 每步算子分布（必须跑够步数：单步时 GPU 在低时钟，同一算子会高 7–8 倍）
$env:GGML_VK_PERF_LOGGER='1'
build/svs/svs_cli.exe --model models/svs-f16.gguf ... --stage full --steps 8 --cfg 3 --out out.wav
python tools/prof_by_op.py build/prof8.log --steps 8

# matmul 档位 / split_k 扫描（探针补丁提供环境变量）
python bench/mm_sweep.py --reps 20 --rounds 2

# 图节点归因（找 CPY/CONCAT/ADD 的来源）
$env:SVS_DUMP_GRAPH='1'
build/svs/svs_cli.exe ... --stage velocity
```

---

## DBCache（FnB0 + TaylorSeer 一阶）

### 最终设计

每步**只跑一张图**：

| 图 | 内容 | 时机 |
|---|---|---|
| `g_full` | embed → 22 层 → head，额外输出 `rm = hm - hf` | 未命中步 |
| `g_cached` | embed → 前 `fn` 层 → `h += rm_pred` → head | 命中步 |

`fn_blocks = 2`（Fn）。Bn = 0，所以没有尾部固定块。

**命中判定是延迟一步的**，基于上一步的 velocity 变化率：
```
d = Σ|v_n - v_{n-1}| / Σ|v_{n-1}|    （两个 CFG lane 都要 < 阈值）
```
之所以延迟：早期的设计是每步先跑一张 `g_fn` 探针图再跑主图，但**同一设备上
连续计算两张图会互相干扰**（0 命中时仍偏离基线 4.9）。改成每步一张图后
该问题消失。

**锚点全在 host 侧**：只在命中步与设备交换 `rm_pred`（23.5 MB），避免任何
`ggml_cpy` 跨图传递。

TaylorSeer 一阶：`rm_pred(lane l) = rm_anchor[l] + k * rm_delta[l]`，
`k = step - anchor_step`，`rm_delta` 仅在 full 步更新（除以 full 步间隔）。

### 已验证的等价性

| 检查 | 结果 |
|---|---|
| 8 步，0 命中 vs 基线（flash） | cosine **0.99997085**，max 0.103 |
| 8 步，0 命中 vs 基线（显式 attention） | cosine 0.99938810，max 4.04 |
| 基线自身噪声底（flash，8 步） | cosine **0.99882215**，max 1.04 |
| 基线自身噪声底（显式，8 步） | cosine **0.99997318**，max 0.082 |

即：flash 下 0 命中的缓存路径**优于基线自身的运行间噪声**。

### 质量 / 速度权衡（32 步，T=2869 / L=2548）

波形 cosine 以**基线自身两次运行的 0.748355** 为噪声底参照。

| 阈值 | 命中率 | 耗时 | mel cosine | 波形 cosine |
|---|---|---|---|---|
| 基线 | — | 33.7–34.7 s | — | 0.7484（噪声底）|
| **0.06（默认）** | 31% | **25.2 s（1.35×）** | 0.9985 | **0.7299** |
| 0.05 | 18.8% | 29.9 s | 0.9997 | 0.7389 |
| 0.10 | 46.9% | 22.9 s | 0.9833 | — |
| 0.20 | 62.5% | 17.1 s（2.2×） | 0.9938 | 0.5740 |

`max_continuous_cached = 3` 是 0.20 及以上的瓶颈（0.35 命中率与 0.20 相同）。
放宽到 5 只多 6% 命中且质量略降，不值得。

**默认 0.06**：质量基本不劣于运行间噪声，1.35× 加速。

### 用法

```powershell
--cache                     启用（默认关闭）
--cache-fn 2                跳过的 block 数（Fn 之后的层）
--cache-warmup 4            前 N 步强制全量
--cache-threshold 0.06      velocity 变化率阈值
--cache-max-cont 3          连续命中上限
--explicit-attn             用显式 attention（慢、占 2.1 GB，但确定性好）
```

---

## 已知问题

### 1. coopmat2 在 Turing 上非确定（已定位，无廉价修复）

**现象**：同一条命令重复运行，结果不逐位一致。

**排查过程**（8 步 denoise，每组跑 3 次）：

| 环境变量 | run1 vs run2 | 逐位一致 |
|---|---|---|
| 无（默认） | 0.99997765 | 否 |
| `GGML_VK_DISABLE_COOPMAT2=1` | **1.00000000** | **是** |
| `GGML_VK_DISABLE_ASYNC=1` | 0.99997115 | 否 |
| `GGML_VK_SERIALIZE_SUBMISSIONS=1` | 0.99996799 | 否 |
| `GGML_VK_DISABLE_FUSION=1` | 0.99997026 | 否 |

→ 唯一变量是 `coopmat2`。与 async 提交、命令缓冲串行化、算子融合都无关。

**已排除的两个细分方向**：

1. *不是 split-K*。FA 的 `split_k` 只在 workgroup 数不足以填满 GPU 时才启用；
   本项目 `gqa_ratio=1` 且 `Tr=5738`，`total_wgs_no_split` 远大于
   `shader_core_count*2`，所以 `split_k=1`，reduce kernel 根本不参与。
2. *不只是 FA 的 cm2 kernel*。补丁把 Turing 上的 `FA_COOPMAT2` 强制降到
   `FA_SCALAR`（照抄上游对 `FA_COOPMAT1` 的既有 workaround），补丁确实生效
   （每步 88 次调用），但：
   - 仍然不逐位一致（0.99997288）
   - 代价是 **99 s vs 25–30 s**（FA_SCALAR 极慢）

   说明 **coopmat2 的 matmul 本身**在 Turing 上就不确定，FA cm2 只是把偏差
   放大了。该补丁已回退，submodule 保持纯净。

**取舍**（RTX 2070，32 步，T=2869 / L=2548）：

| 模式 | 耗时 | 确定性 | vel_cond | waveform |
|---|---|---|---|---|
| 默认（coopmat2 开） | 25–31 s | 否（~1e-4 相对） | 0.99999572 | 0.99992666 |
| `--no-coopmat2` | 73 s（2.4–3.0×慢） | **逐位一致** | 0.99999965 | 0.99998179 |

**默认保留 coopmat2**（速度优先），`--no-coopmat2` 作为可复现性/对照用的
逃生通道。注意关闭后精度反而略好，说明 cm2 路径在 Turing 上不只是不确定，
精度也略差。

如果将来要根治，需要拿到 `flash_attn_cm2.comp` / `mul_mm_cm2.comp` 在
Turing 上的具体行为（怀疑 `coopMatLoadTensorNV` 的 tile 尾部处理依赖未定义
顺序），属于 upstream 问题。

### 2. 图形尺寸依赖 T
图在 `prepare()` 里按 `total = prompt + target` 帧数构建，换长度需要重建
（会自动处理，但会有一次构建开销）。

### 3. `--explicit-attn` 与缓存模式不兼容（显存）
显式 attention 单图 arena 2.1 GB，缓存模式要两张图，8 GB 卡上会 OOM。

---

## score / melody 的 control 语义（2026-12-23 修正）

**上游语义**（上游仓库 `soulxsinger/models/soulxsinger.py:121-153`）：
两种 control 只喂**一条**音高通道，另一条置零。

| control | 音高输入 | 被置零的通道 |
|---|---|---|
| `score` | `note_pitch`（离散） | `f0` —— `gt_f0 = pt_f0 = None` → 第 150-151 行 fallback 成 zeros |
| `melody` | `f0`（连续） | `note_pitch` —— `gt_note_pitch = pt_note_pitch = None` → zeros |

另外 `--shift` 的语义（第 171-176 行）：`score` 模式对**拼接后的** `note_pitch` 整体
`+f0_shift`（prompt 和 target **一起**）；`melody` 模式只对 target 的 f0 平移
（`f0_shift * 5` bins），prompt 的 f0 不动。

**我们原来的问题**：`Conditioner::run` 只在 melody 时把 `note_pitch` 置零，
**score 模式却仍把 meta 里的 f0 编码进 `f0_encoder`**（还按 `--shift*5` 平移）。
所以「带 f0 的 meta + score」实际上是两个音高通道互相打架；`tools/ref_svs.py`
也一样（`len 486-496` 不分 control 都用 f0），两份实现共享了这个 bug，对拍看不出来。
另一会话在 `docs/phase2/svs-meta-format.md` §3 里已经把它记成差异，当时列为 P2 待定。
`score_to_meta.py` 默认 score 不写 f0，正是绕开它的 workaround。

**修复**（三处，对齐上游）：

- `src/svs/conditioner.cpp` `run()`：score 模式（`!melody`）`f0_bins` 全 0，只有 melody
  模式才把 `score.f0` 编码并做 `pitch_shift*5`。`score.f0` 的**长度**仍由 `build_score`
  用来截断帧数（上游 `data_processor.process()` 也如此，与 control 无关）。
- `src/svs/main.cpp` / `pipeline.cpp`：score 模式把 `shift` 同时传给 prompt 的
  `Conditioner::run`（之前 prompt 固定传 0）；melody 模式 prompt 仍传 0（它的 f0 不平移）。
- `tools/ref_svs.py`：score 模式 `pt_f0/gt_f0 = zeros_like(mel2note)`，melody 才用
  `prompt["f0"]/target["f0"]`。

**验证**（`--no-coopmat2`，4 步，同一噪声，ref2_new 321+2547 帧）：

| 对照 | 结果 |
|---|---|
| score + meta 里真实 f0  vs  score + f0 全零（等长） | mel **逐位相同**，`max|diff|=0`，n=326016 |
| score + 真实 f0  vs  melody + 真实 f0 | 明显不同（cos 0.8266，max|diff|=3.41） |
| 修后 C++ conditioning vs 修后 `ref_svs` | **cos 0.99999912**，max_abs 1.2e-2 |
| 修后 C++ conditioning vs **旧** dump | cos 0.62298；旧 C++ vs 旧 ref 仍 0.99999685 |

selftest 41/41，`tests/abi_smoke.py` PASS。

**影响**：带 f0 的 meta + `--control score` 的输出**变了**（本来就该变——之前不是
faithful 语义）。修前生成的 score 模式参考 dump（`build/ref2_new` 的
`conditioning.npy` / `vel_*.npy` / `waveform.npy`）已失效，要用新 `ref_svs.py`
重生成；melody 模式不变。`score_to_meta.py` 的警告文案也改了（score 模式忽略 f0）。
`--shift != 0` 的 score 模式结果同样会变（prompt 的 note_pitch 现在也平移）。
