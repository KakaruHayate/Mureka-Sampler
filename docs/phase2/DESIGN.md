# 第二阶段设计：把 Mureka-Sampler 做成一个 UTAU 采样器

- 状态：调研 + 原型 + 参考音频定稿。**V6 已冻结为参考音频最终方案**；下一步 P0 接入
- 日期：2026-12-11
- 范围：只讨论"采样器层"（前端数据映射 + 参考音频 + 后端调用 + OpenUtau 接入），
  不改动第一阶段已冻结的 `src/svs` 推理实现
- 关键词：零样本 SVS、UTAU/OpenUtau、CVVC 音源、参考音频（prompt）、F0 条件、
  整句渲染、后端可替换

> **语言能力边界（2026-12-12，已确认）**：基座（SoulX-Singer 0.7B）的音素集只有
> `zh_` / `yue_` / `en_`，**没有日文**。用 ARPAbet 近似日文的 SVS 实测回译可懂度 42%，
> 试听判为不可接受；SVC 换音色虽可懂（91.6%），但它重唱的是别人的演唱而不是用本乐句
> 采样，**不符合采样器规则，不计入能力**。结论：**本采样器只承诺 zh / yue / en**，
> 跨语言要等基座更新（音素集加 `ja_*` + 日文训练数据）。详见
> [`jp-song-pipeline.md`](jp-song-pipeline.md)。

> **参考音频决策（2026-12-11，已冻结）**：V6 = CVVC 规则版（延续音 `note_type=3` 合并、
> 句首 `- X` + 其余 VC/VV 衔接、`oto.overlap` 线性接缝、capped 移调）+ 单次整体 BS.1770
> 响度归一（prompt **-20.7 LUFS** = 官方示例实测值；成片 **-16 LUFS / -1.5 dBTP**）。
> V5 及以前只保留为历史对照；WL（worldline 拉伸等长）已试听否决。后续 P0/P1 都直接复用 V6。

> 本目录其它文档：
> - [`research-openutau.md`](research-openutau.md)：OpenUtau 渲染管线与接入点（源码级证据）
> - [`research-hifisampler.md`](research-hifisampler.md)：传统 UTAU 引擎协议 / hifisampler melos
> - [`research-landscape.md`](research-landscape.md)：mureka-synth、SoulX 论文、prompt 工程
> - [`voicebank-inventory.md`](voicebank-inventory.md)：中文 CVVC 音源清单 / oto 语义 / 音素映射
> - [`EXPERIMENTS.md`](EXPERIMENTS.md)：参考音频策略实验与听感包
> - [`svs-meta-format.md`](svs-meta-format.md)：SoulX metadata 语义（score→meta 转换器）
> - [`p0-protocol.md`](p0-protocol.md)：**P0 实现说明**（外部 resampler/wavtool 原型、协议、缓存、部署、限制）
> - [`phonemizer-audit.md`](phonemizer-audit.md)：**音素器审计**（中/英/粤/日，仅 UTAU；17 个音素器的 alias 形态、音源额外文件、G2P 依赖、每音段数、后端 token 缺口）
> - [`linguistic-info.md`](linguistic-info.md)：**语言学信息如何传给采样器**（时长/音素/F0/边界 的通道清单、缺口与恢复方案、备选通道评估）
> - [`linguistic-verification.md`](linguistic-verification.md)：**语言学验证结果**（zh/yue/en 的 token 链、G2P、往返、缺口量化 + 模型敏感性实验）
> - [`FLOW.md`](FLOW.md)：**全链路总流程图**（ASCII / Mermaid / [`flow.svg`](flow.svg)）

---

## 0. TL;DR

1. **Mureka-Sampler 不是"更好的拼接引擎"，而是"把拼接引擎换成条件生成"**。
   传统 UTAU 采样器对每个音符的采样做拉伸变调、交叠淡化再拼接；我们让一个
   零样本 SVS 模型看一段**参考音频（prompt）**和一份**目标条件**（音素 + 时长 +
   F0/pitch），一次生成整句。mel 不再是"采样拉伸出来的"，而是**模型生成的**。

2. **输入的"score"必须是 pitch 曲线，不是 MIDI 音符**（用户的判断在实验里被证实）：
   同一份 51s 谱面，`score`（离散 MIDI，按官方语义去掉 f0）音高跟随 **87.7%** 帧在
   ±50 音分内；`melody`（连续 F0 曲线，50 fps）**96.4–97.2%**。UTAU 的 pitchbend /
   vibrato / portamento 正好就是一条连续 F0 曲线 → **melody 模式才是采样器的正确输入面**。

3. **参考音频就是"用到的采样本身"（规则限制）**。本项目的硬约束类似 F1 的技术规则：
   送进模型的 prompt 只能由**本乐句用到的 UTAU 采样**组成，不能掺任何外部音频。
   这是好事——它把 prompt 的构造变成一个确定、可审计、与音源一一对应的过程，也直接
   决定了架构：我们必须留在 UTAU 外部采样器协议里（协议每次只递给我们一个"用到的
   采样"），而不是 fork OpenUtau 绕过它。实测规则版 prompt（40 个采样 / 27.5s，
   三音阶原调）在 51s 例曲上做到 **97.1% 帧在 ±50 音分内、MFCC 0.906**，与上一轮
   "目标前缀粗渲染"策略（97.2% / 0.887）持平甚至更贴音源。

4. **不 fork，走 UTAU 外部 resampler/wavtool 协议**。零样本 SVS 的粒度是整句，但
   协议是逐音素调用：用 melos 验证过的 **`temp.bat` 内容哈希识别乐句**，在乐句边界
   累积该乐句所有音素调用（采样路径 + oto 参数 + 时长 + pitchbend），再对常驻
   `svs_serve` 发**一次**整句请求，把结果切回逐音素 wav 交给 wavtool。代价是没有
   `RenderPhrase` 现成的表达式/hash、要自己解决 44.1k 与 20ms 量化、靠 stderr 报错；
   收益是零 fork 维护、且"只用用到的采样"由架构天然保证。

5. **为了编辑一致性，要 deterministic + 由采样集合决定的缓存键**。prompt 随乐句的
   采样集合变化，所以缓存键必须含"采样集合 + 参数 + pitchbend + tempo + 模型指纹"；
   交互模式必须开 `deterministic`，否则同一乐句两次渲染有微小差异（实测默认模式
   两次运行的 mel 余弦 0.9993 → 音色会"呼吸"）。

6. **后端可替换性已经具备**：采样器前端只依赖 `svs/v1`（JSON in/out、prompt+target
   两个 meta、control=score|melody）。将来换成未开源的 mureka-synth 时，替换的是
   推理服务，不是采样器前端；需要新增的只是 `PromptSpec` 能力协商（多参考、44.1k、
   更强的 F0 去泄漏），见 §7。

---

## 1. 目标与范围

### 1.1 第二阶段目标

> 把第一阶段跑通的 SoulX-Singer 推理服务，变成一个**在 OpenUtau 里可用的
> UTAU 采样器**：加载一个中文 CVVC 音源、在钢琴卷帘里写歌词和音高，播放时听到
> "这个音源在唱这首歌"。

拆成三件必须同时成立的事：

| # | 事情 | 本阶段结论 |
|---|---|---|
| A | 前端：把 UTAU/OpenUtau 的音符、歌词、pitch 曲线映射成模型要的条件 | 采用 melody 模式 + CVVC→SoulX 音素映射；见 §5 |
| B | 参考音频：用音源采样造出一段"这个人在唱"的参考 | **规则版：本乐句用到的所有采样**（U1/U2）；见 §6 |
| C | 接入：在 OpenUtau 里以整句为单位调用后端并缓存 | **不 fork**：外部 resampler/wavtool + 乐句批处理 + 常驻服务；见 §4 |

### 1.2 后端定位

- **本阶段实际后端**：SoulX-Singer（0.7B），第一阶段已有 ggml+Vulkan 实现，
  24 kHz 输出、50 fps mel、`svs/v1` 契约。
- **终局后端**：mureka-synth（尚未开源；公开 demo 页显示其输入面≈"参考 wav +
  (MIDI 或 F0) + 歌词"，1B DiT / CFM over VAE latent / 44.1 kHz / 20 步 cfg=2.5）。
  公开盲听协议里它明显优于 SoulX-Singer。
- 因此本项目在 0.7B 预发布版上写 **"Mureka"-Sampler 0.7B Preview**（带引号），
  但**采样器层的设计不绑定 SoulX**。

### 1.3 不在本阶段范围

- 训练/微调任何模型（含 prompt encoder、声码器）；
- mureka-synth 的逆向或复现；
- 英文/粤语音素器（`en_*` / `yue_*` token 存在，但本阶段只做中文）；
- 逐位可复现的 Vulkan kernel 优化（M3）；
- OpenUtau 上游 PR（先 fork，等形态稳定再提）。

---

## 2. 我们和传统 UTAU 采样器的本质区别

### 2.1 传统拼接引擎

UTAU 的"采样器"是 **resampler + wavtool** 两个外部进程：

- `resampler.exe`：对**一个音符**做时长拉伸 + 音高变换（WSOLA/世界线等），输入是
  该音符对应的一个采样和它的 oto 参数，输出是一个音符长度的波形；
- `wavtool.exe`：把相邻音符波形按 overlap/包络交叠淡化，拼成整句。

所以传统引擎的"音质天花板"= 录音里的发声 + 拼接处的相位/包络处理。它擅长保留
音源本人的音色细节，但**跨音符的连贯演唱态是拼出来的**：换气、连音、强弱、颤音
都要靠参数近似。

### 2.2 hifisampler melos 的"整句化"

melos 分支已经把逐音符调用折叠成整句：`melos.exe` 同时充当 resampler 和 wavtool，
用 `temp.bat` 的内容哈希识别"这是一个乐句"，把整句的 mel + F0 累积起来，**只调用
一次声码器**，再按音符回填波形（20 音：20 次声码器 → 1 次，1.46× 提速，交叠中点
RMS 从 0.73 升到 1.04）。但它仍然忠于传统范式：**mel 是采样时间拉伸出来的**，
只是把"在哪一帧"交给整句时间轴。

### 2.3 Mureka-Sampler

我们保留"整句"这个正确的粒度，但**换掉 mel 的来源**：

```
传统:   音符采样 --拉伸/变调--> mel --声码器--> 波形 --拼--> 整句
melos:  音符采样 --拉伸/变调--> 整句 mel --声码器(1 次)--> 整句波形
我们:  参考音频 + 目标条件(音素/时长/F0) --零样本 SVS--> 整句 mel --声码器--> 整句波形
```

结果：**跨音符的演唱态是生成出来的**（连音、换气、颤音、强弱），音色由参考音频
注入。代价是：有一个 0.7B 模型要跑、需要显式的 F0/时长/音素标注、默认不逐位可复现。

### 2.4 差异表

| 维度 | 传统拼接 | hifisampler melos | Mureka-Sampler |
|---|---|---|---|
| 调用粒度 | 单音符 | 整句（伪装成单音符协议） | 整句（原生 renderer） |
| mel 来源 | 采样拉伸 | 采样拉伸（整句时间轴） | **模型生成** |
| 音高控制 | resampler 音高曲线 | 同左 | **50 fps F0 条件**（melody）|
| 时长控制 | 每音符 length | 同左 | 目标开/闭区间 + 音素时长 |
| 音色来源 | 采样本身 | 采样本身 | **参考音频（prompt）** |
| 跨音符连贯性 | 靠 overlap/包络 | 靠整句声码器 | **模型生成** |
| 新增输入 | — | — | 参考音频、音素、F0、时长 |
| 逐位可复现 | 是 | 是（缓存） | 否（`deterministic` 下才）|
| 首帧延迟 | 每音符几十 ms | 整句几百 ms | **整句 1.5–10 s**（视长度）|
| 音质天花板 | 录音发声 | 录音发声 | 模型的生成能力 + 参考质量 |

### 2.5 由此得到的第一性约束

1. **必须整句渲染**。逐音符调用会丢失上下文、且每次调用都要重付模型加载/条件计算。
2. **必须有参考音频**。参考音频就是新的"音源"，它决定音色。
3. **必须显式给出音素、时长、F0**。这三者与参考音频的标注必须自洽。
4. **pitch 是连续曲线，不是 MIDI**。见 §6.4 的实验。
5. **默认不逐位可复现**。编辑一致性只能靠 deterministic + 缓存解决，不能靠"同样的
   输入一定出同样的波形"这个假设。

---

## 3. 架构

### 3.1 分层（不 fork）

```
┌────────────────────────────────────────────────────────────────────┐
│ OpenUtau（原版，不改一行）                                          │
│   UProject/UTrack/UPart ── Classic renderer ──┐                    │
│     每个音素一次：resampler.exe / wavtool.exe   │                    │
└────────────────────────────────────────────────┼────────────────────┘
        │ 13 参数：采样 wav 路径 + oto(offset/preutterance/cutoff/…)   │
        │ + 目标时长 + pitchbend 字符串 + tempo + flags                │
┌───────▼────────────────────────────────────────────────────────────┐
│ mureka-sampler（我们的采样器前端，单个 exe 双角色）                 │
│  1) temp.bat 内容哈希 → 识别"这是哪一次渲染 pass / 哪个乐句"        │
│  2) 累积本 pass 的每个音素调用（顺序/采样/时长/pitchbend）          │
│  3) 乐句到齐 → prompt =【本乐句用到的所有采样】 + 生成 target meta   │
│  4) POST /v1/synthesize → 24k 整句 wav                              │
│  5) 24k→44.1k，按音素切片写 res-*.wav（wavtool 模式负责包络交叠）    │
└───────┬────────────────────────────────────────────────────────────┘
        │ HTTP 127.0.0.1（常驻，模型只加载一次）
┌───────▼────────────────────────────────────────────────────────────┐
│ svs_serve（第一阶段，已冻结）                                       │
│   prompt_meta + prompt_wav + target_meta → DiT + Vocos → 24k wav    │
└────────────────────────────────────────────────────────────────────┘
```

### 3.2 数据流（一次播放）

1. OpenUtau 编辑后启动渲染 pass，Classic renderer **逐个音素**调用外部 resampler。
   每次调用给的是「该音素对应的采样 wav + oto 参数 + 目标时长 + pitchbend + tempo + flags」
   ——注意：**这就是"用到的采样"，协议本身保证我们拿不到别的音频**。
2. `mureka-sampler` 的 resampler 角色：
   - 用 `temp.bat` 的内容哈希判断"这是哪一次渲染 pass"（hifisampler melos 验证过的方法）；
   - 把本 pass 的调用按顺序累积起来（采样、oto、时长、pitchbend）；
   - 当本 pass 的音素到齐（或超过数量/超时阈值），做**一次**整句合成：
     a. **prompt = 本乐句用到的所有采样**（去重、按首次出现顺序；详见 §6）；
     b. **target meta** = 音素序列 + 各音素时长 + pitchbend 解码出的 50fps F0（§5.3）；
     c. 调常驻 `svs_serve`，拿 24k 整句 wav；
     d. 重采样到 44.1k，按每个音素的目标时长切片，写各自的 `res-*.wav`；
   - 每个音素调用返回它对应那一小段。
3. `wavtool` 角色按包络/overlap 把切片拼接；OpenUtau 注册 PCM，播放/导出/波形/多轨
   全部复用原版逻辑。
4. 同一 pass 的第二次及以后调用直接命中缓存（按 §4.7 的键），不再打模型。

### 3.3 后端可替换性

采样器前端只允许依赖 `svs/v1` 的**外部行为**：

- `GET /v1/health` 的 `capabilities`（cache / control / path_sandbox …）；
- `POST /v1/synthesize` 的 prompt/target/params/output；
- 三条不变式：`frames.target` 与官方 DataProcessor 一致、`wav.samples == frames*480`、
  `realtime_factor` 定义。

mureka-synth 替换时需要新增（而不是修改）的能力位：`sample_rate`（44.1k）、
`multi_reference`、`prompt_annotation_required`、`deterministic`。见
[`research-landscape.md`](research-landscape.md) §7 的 `PromptSpec` 草案。

---

## 4. 接入设计（不 fork）：外部 resampler 协议 + 乐句批处理

### 4.1 约束：prompt 必须是"本乐句用到的所有采样"

这里的硬约束类似 F1 的技术规则：**送进模型的参考音频只能由本乐句用到的 UTAU 采样
组成**，不能是任意挑选的"好听参考"，也不能掺外部音频。它有两个直接推论：

1. **prompt 是确定的函数**：给定乐句的采样集合与音高/时长，prompt 唯一确定；
   这使缓存、可审计性、音源版权边界都变干净（prompt 里的每一个声音都能追溯到音源文件）。
2. **架构必须留在 UTAU 采样器协议里**。fork OpenUtau 改成 `IRenderer` 后，我们可以
   自己"造"任意 prompt，规则就形同虚设；而外部 resampler 协议每次都只递给我们一个
   "用到的采样"，**规则由架构保证**。此外 fork 要跟 OpenUtau 重构（本项目调研时上游
   刚做过 Pipeline/SignalChain 重构），长期维护成本不划算。

> 上一轮的"目标前 5s 拼接粗渲染"策略（E 组）在指标上同样只用音源采样，但它只用了
> 乐句的**一部分**采样，不满足"所有用到的采样"；本页把它保留为对照，主路径改为 U 组。

### 4.2 协议事实（详见 [`research-hifisampler.md`](research-hifisampler.md) §2–§3）

- **resampler**：13 个位置参数——`in, out, pitch(如 C#4), velocity, flags, offset,
  length(durRequired), consonant, cutoff, volume, modulation, !tempo, pitchbase64`；
- **wavtool**：4 个位置参数 + 11 个包络 token——`output, input, stp(skipOver),
  ticks@tempo±corr, p1p2p3/v1..v4/overlap/p4/p5v5`；
- 粒度是**每个音素一次**；乐句边界不在协议里，melos 用 `temp.bat` 的内容哈希
  （expected_steps / batch_id = 文件字节 + mtime 的 FNV 哈希）识别；
- pitchbend 是 `int12 Base64 + #N RLE + 5 tick 网格`，Akima 插值成连续 F0；
- OpenUtau 侧**不需要改**：把 exe 放进 `Resamplers/`、`Wavtools/`，歌手包照常
  （`character.txt`/`character.yaml` + `oto.ini` 指向音源 wav）。

### 4.3 组件与部署

| 组件 | 角色 |
|---|---|
| `mureka-sampler.exe` | **双角色**：被当 resampler 调用时做乐句累积+整句合成+切片；被当 wavtool 调用时做包络/交叠（照 melos 的自识别方案） |
| `mureka-serve` 管理 | 常驻 `svs_serve` 的拉起/健康检查/空闲退出（`--managed` 式，避免用户手动起服务） |
| 歌手包 | 音源原样（oto.ini + wav）；另加 `mureka.yaml`（模型路径、phoneset、步数/cfg、默认声调、prompt 模式 V1/回退） |
| 缓存目录 | `Cache/mureka/`：整句 wav、逐音素切片、prompt、meta、audit、日志 |

### 4.4 prompt 构造（规则版）：按 CVVC 音素器的规则取段

关键：**不要用启发式的"每音节取一个 CV 采样"**。这个音源是 PRESAMP/DEC 式中文 CVVC，
它的连续段就藏在 VC/VV 采样里；按 OpenUtau 的
`OpenUtau.Plugin.Builtin/ChineseCVVCPhonemizer.cs` + 音源自带 `presamp.ini` 的规则取 alias：

- `presamp.ini` 的 `[VOWEL]` 给出 音节→韵母类（如 `xiang→ang`），`[CONSONANT]` 给出
  音节→声母类（如 `xiang→xy`）；
- 乐句第一个音（或休止后的第一个音）：CV 用 `- {syllable}`（只有这里才允许用"句首"采样，
  它带录音时的吸气）；
- 其余每个音：
  - **VC** = `{prevVowel} {consonantClass}`（如 `ang w`、`a xy`），取不到则退
    `{prevVowel} {currVowel}`（VV，如 `a ang`）；
  - **CV** = `{syllable}`（cv&vc 里的中间 CV），取不到才退 `- {syllable}`；
- **不要 R/尾吸采样**（`{vowel} R0` 是换气尾，正是上一版"每个字都有呼气"的来源）。

取段与拼接（`tools/build_cvvc_prompt.py`）：

1. 取段公式同 §5.1：`[offset, offset+|cutoff|]`；
2. **VC/VV 只取衔接段**：`[offset+preutterance, end]`。本音源的 VC 布局是
   `[前一个韵母][声母]`，preutterance 正好是分界；这样既用到真实衔接录音，又不会把
   "前一个韵母"重复唱一遍（否则会听到每个字前面回响一次上一个字）。
3. **CV 只取韵母体**：从 `offset+preutterance`（韵母起点）起，最多 `cv_body_ms`（默认
   380ms），60ms 淡出 —— 这一刀同时去掉录音尾部的换气/底噪；
4. 拼接：`VC + CV` 30–35ms 等功率交叠，再逐段响度归一、整体 0.5s 尾静音；
5. **不去重**：本乐句用到的每次采样都进 prompt（规则要求"所有用到的采样"；同一采样
   出现多次就出现多次）；
6. 音高：每个 unit 用 rubberband 移到对应音符音高（保 formant）；
7. 标注：每个 unit 一个 note（phoneme = 该 note 的 `zh_` token、duration = 实际音频时长、
   note_pitch = 实际音高、f0 = 50fps 常数）。**标注与音频自洽**是硬要求；
8. 输出一份 audit JSON（alias / wav / offset / preutterance），用于溯源"prompt 确实
   只由音源的哪些采样组成"。

三个听感修正（V3，按实际试听反馈）：

- **延续音合并**：`note_type == 3` 表示"同一音节延续"（官方 meta 里的 `为 为`、`群 群`），
  它不是一个新采样。遇到时把时长并入前一个 unit、不新增 unit，否则 prompt 会把
  拖长/转音的音节唱两遍。
- **不要 per-unit 淡入淡出**：unit 内部只做 VC→CV 的 8ms 接合；unit 之间只做 **10ms**
  短交叠，句首 5ms 淡入、句尾 60ms 淡出。之前 35–60ms 的 unit 间交叠会把擦音/送气声
  淡入成"每个字前的吸气"，60ms 的 unit 尾淡出又会在字间造成能量凹陷。
- **移调要 capped**：短句的目标音域比音源录音（B3/D#4/G#4）低 3–9 个半音，硬移下去
  即使 `formant=preserved` 也会让音色发闷、听感偏男。默认 `--pitch-mode capped`：
  `|半音| ≤ 3` 才移，否则保留录音原调（prompt 音域不必等于目标音域，音高由 target
  的 f0 条件决定）。`--pitch-mode target` 保留给音域接近的歌曲/对照实验。

**V4（已废弃）**：曾用 VC 的"前一个韵母前缀"与上一 unit 做 150ms 等功率元音↔元音交叠；
试听发现**两个音明显重叠**（同一元音的两份录音同时可闻）。原因是我们自己发明了交叠宽度
和等功率曲线，而不是渲染器的做法。

**V5：照 OpenUtau classic 渲染器做接缝（当前默认）**。10ms 固定接合偏硬、150ms 元音交叠
会"两个音重叠"，正确答案在 OpenUtau 的包络代码里：

- `UPhoneme.ValidateEnvelope`：包络 5 点 `p0=-preutter`、
  `p1=max(p0+5, p0+fadeIn)`、`p2=max(0,p1)`、`p4=DurationMs-tailIntrude+tailOverlap`、
  `p3=max(p2,p4-fadeOut)`；
- `GetFadeIn()`：相邻且重叠时 **= overlap**，否则 5ms；
- `GetFadeOut()`：下一个音重叠时 **= 下一个音的 overlap**（`Prev.tailOverlap = max(overlap,0)`），
  否则 35ms；
- `ResamplerItem.ApplyEnvelope`：包络关键点之间是**线性**插值（不是等功率）；
- 也就是说，**接缝宽度 = 下一个音自己的 `oto.overlap`**，前一个音的尾在同一宽度内线性淡出。

V5 直接采用这个规则（`--join-from-oto`，默认开）：接缝宽度取该音 CV 采样的 `oto.overlap`，
clamp 到 25–100ms（`--join-min-ms/--join-max-ms`），线性淡化；交叠两侧是
"前一个音的元音尾部 ↔ 下一个音的辅音起音"，所以不会重复元音。仍然**不做任何拉伸**，
prompt 长度由采样自然长度决定。实测 prompt：短句 15 unit / **5.5s**，51s 曲 64 unit /
**23.6s**（都比 target 短）。

实测（V6，capped 默认）：6.7s 乐句 → 15 个 unit（2 CV 起句 + 13 VC，已合并 3 个延续音）
/ **5.5s**；51s 乐句 → 64 个 unit（8 CV + 56 VC，已合并 13 个延续音）/ **23.6s**。
响度：prompt -20.7 LUFS / -6.6 dBTP；生成结果 -16 LUFS / -1.5 dBTP。
更长的乐句按 §4.6 分块。

**V6：响度与动态（当前默认）**。之前每个 unit 都被 RMS 归一到 -20 dBFS，动态被压平；
而且 prompt 整体只有约 -14 LUFS，而官方 example prompt 实测 **-20.7 LUFS**（偏热约 6 dB），
模型输出也会跟着变热（51 s 曲未归一输出曾到 **+9.5 dBTP**）。V6 改为：

1. **不做任何逐 unit/逐段的电平归一**，保留采样之间的相对动态；
2. prompt 完成后**一次性**按 ITU-R BS.1770 积分响度归一到 **-20.7 LUFS**，并加
   **-2 dBTP** 真峰值限制（`tools/loudness.py`）；
3. 生成结果在交付前用 `tools/normalize_loudness.py` 归一到 **-16 LUFS / -1.5 dBTP**。

测量与限幅的数学参照 [LoudnessProcess](https://github.com/KakaruHayate/LoudnessProcess)
（MIT）：BS.1770-4 K 加权、gated integrated loudness、4× 过采样真峰值、
12 ms/200 ms look-ahead limiter；不做压缩、不做 EQ、只有一个常数增益 + 真峰值限制。

### 4.4b WL 模式：worldline 粗渲染（**试听否决，仅保留工具**）

V3/V4 的 prompt 长度由采样决定，和 target 不等长。曾实现过"把目标谱面用 OpenUtau 的
Worldline 库（WORLD 分析 + 以目标 F0 重合成）逐音拉伸/移调、拼成与 target 严格等长
的参考"（`tools/build_worldline_prompt.py` + `tools/worldline.py`）：

- 优点：prompt 与 target 帧对帧对齐（334/334、2547/2547），音高跟随略好（94.6/97.0%）；
- 缺点：WORLD 重合成损失音色细节（MFCC 代理 0.617/0.687 vs V4 0.650/0.886），
  而且**试听反馈是"拉伸不好"**——拉伸本身让参考听起来不自然，等长带来的对齐收益
  不足以补偿；
- 结论：**不做拉伸**，WL 不再是候选主路径。工具与实验保留在仓库里，供未来需要
  "等长参考"的后端（例如 mureka-synth 若真要求 prompt 与 target 同长）再评估。

> 上一版（U1/U2）的教训写在这里：它每个字都取 `- X`（句首采样，带吸气）、只取 CV、
> 并且去重，所以（a）每个字都有吸气/呼气声；（b）完全没有连续段；（c）短句时 15 个
> 采样全落在 B3 区，听起来和音源其他音区"不像"。V1 用上面的规则修掉了这三点。

### 4.5 target meta 映射（协议输入 → svs/v1）

| svs/v1 字段 | 来自协议 | 规则 |
|---|---|---|
| `phoneme` | 采样 alias（`- xiang_B3` → `xiang` → `zh_xiang4`） | 每 note 一个带声调 token；VC/VV alias 归到它所服务的 note；OOV 最近音节兜底 |
| `duration` | `length`（durRequired，ms） | 秒；朴素左到右浮点求和（差 1 帧的坑） |
| `note_pitch` | 音符音高 | melody 模式被服务端置零；保留供 score 回退 |
| `note_type` | 休止/普通 | 1=`<SP>`，2=普通（3 语义待确认，第一版不用） |
| `f0` | **pitchbend base64 + RLE + tempo** | 解码成 5 tick 网格 → Akima 插值 → 50fps 采样；未发声帧写 0 |
| `control` | 配置 | **默认 `melody`**（实验：97% vs 88%） |
| `params` | 配置 | steps 32 / cfg 3 / cache true / deterministic（交互模式开） |

### 4.6 时间、采样率、量化、分块

- 服务端输出 = `frames*480` 样本（20ms 量化）；OpenUtau 传输域 44.1k；
- 切片点按"每音素目标时长"累积，但**必须对齐到输出样本**：先算累积样本下标，
  再做 24k→44.1k（整句一次重采样），最后按 `round(ms*44.1)` 处切；避免逐片重采样
  带来的接缝误差；
- **分块**：一个渲染 pass 可能包含整首歌（51s 例曲的 prompt 已 27.2s）。规则要求
  "用到的所有采样"，天然会随乐句变长而变长。策略：把 pass 切成 8–15s 的窗口（按音符
  边界切，带 0.3–0.5s 上下文），每窗口内按规则构造 prompt、独立合成、边界等功率交叠；
  每个窗口独立缓存；
- 20ms 量化误差最大 20ms → wavtool 拼接侧用 `ticks` 对齐，切片长度按目标样本数
  裁剪/补零。

### 4.7 缓存与确定性

- 缓存键 = `hash(singer_id, 逐个采样的路径+alias+oto, 逐音素 duration, pitchbend 串,
  tempo, flags, steps/cfg/seed, 模型指纹, 采样器版本)`；
- 由于 prompt 由采样集合决定，**键里天然覆盖了 prompt 内容**（不需要单独存 prompt 指纹）；
- 交互模式必须 `deterministic`（代价 2.4–3.0×），否则同一响应两次渲染 mel 余弦
  0.9993 → 编辑时音色"呼吸"；
- 磁盘缓存放 `Cache/mureka/`，文件名带 pass 哈希前缀，提供"只清 Mureka 缓存"入口。

### 4.8 风险

| # | 风险 | 缓解 |
|---|---|---|
| 1 | `temp.bat` 识别是"民间协议"，上游改动会破 | 抄 melos 的 6 级判定与 12 参折叠兼容；识别失败时退化为逐音素（质量降级但可用）|
| 2 | 42 个字符错位 / 参数缺失（melos 踩过） | 严格解析 + 单测回放 melos 的兼容样例 |
| 3 | 无 `RenderPhrase` 的表达式曲线 | 第一版只做音高/时长/包络；DYN/PITD 等放 P2 |
| 4 | 报错没有 UI 通道 | 全部写 `Cache/mureka/last-error.log` + 退出码；wavtool 输出静音而不是崩 |
| 5 | 长乐句 prompt 过长 | 分块（§4.6），窗口 8–15s |
| 6 | 44.1k 与 20ms 量化接缝 | 整句重采样 + 样本级切片 + wavtool ticks 对齐 |
| 7 | 多目录音源（本音源 5 个子目录/3 音阶） | 用 `character.yaml` 的 subbanks 打包；oto 多目录是 OpenUtau 支持的歌手包特性 |
| 8 | 服务崩溃 | 独立进程 + 健康检查 + 重启；渲染器侧超时反悔 |
| 9 | 许可证 | 音源与合成音频不进 git；样本器代码 MPL-2.0，OpenUtau 侧零改动 |

### 4.9 性能预算（实测，RTX 2070）

| 场景 | 时长 | 墙钟 | 说明 |
|---|---|---|---|
| 6.7s 例曲 | 335 帧 | **1.7–2.4s** | 含 prompt 编码 |
| 51s 例曲 | 2547 帧 | **8.5–11.3s** | denoise 8.2–8.6s，vocoder 0.25s |
| 模型加载 | — | 24s（一次性）| 常驻 |
| 缓存命中 | — | 文件读 ≈ 0 | 交互流畅的关键 |

对 UTAU 编辑的启示：8–15s 窗口首次 2–4s 可接受；编辑时靠缓存 + 可选低步数预渲染
（steps 8–12）先出粗声。

### 4.10 什么时候才考虑 fork

只有当上游愿意接受 PR、或必须要访问 `RenderPhrase` 的表达式曲线/多轨上下文时才考虑。
届时可以把本节的协议层换成 `IRenderer`，prompt 规则与采样器逻辑不变——两者的分界线
就是 §4.4/§4.5 这层"用到的采样 → prompt/meta"的映射。

## 5. 前端数据映射（UTAU/CVVC → 模型条件）

### 5.1 oto.ini 语义与取段（详见 [`voicebank-inventory.md`](voicebank-inventory.md) §4）

本音源（东方栀子 Era CVVCHN，Soft 三音阶 B3/D#4/G#4，DEC 式中文 CVVC）：

- 每个 wav 内**混装 3 个音高 take**，3 组 alias 用不同 `offset` 指向同一 wav；
- 取段公式（已 6750/6750 验证）：`sample_start = offset`，
  `sample_end = offset + |cutoff|`（本音源负 cutoff 不能按 UTAU 常规"文件内绝对位置"
  解释）；`vowel_onset = offset + preutterance`；
- alias 命名：`- X`（带呼吸开头音）/ `X -`（无呼吸开头、长音）/ 裸 `X`（中间音）/
  `X R`（音尾）/ `X R0`（吐气音尾）/ `_X`（扩整音尾）/ `前韵母 声母`（VC）/
  `前韵母 后韵母`（VV）；固定音高后缀 `_B3/_D#4/_G#4`；
- **CVVC 连续段的 alias 选择规则见 §4.4**（对应 OpenUtau `ChineseCVVCPhonemizer` +
  `presamp.ini`）；VC 采样的 preutterance 是"前一个韵母 / 声母"的分界，取
  `[offset+preutterance, end]` 即衔接段；
- 别名索引：6750 条 / 1462 wav / **405 个 CV 音节**；VC 667=23×29 完整，
  VV 299=23×13 完整；DEC 两音节连接词典 405×395。

### 5.2 中文 CVVC → SoulX phone token

- SoulX `zh_` token 共 **1201 个 = 402 个 base × 声调 1–5**，结构
  `zh_<pinyin><tone>`；ü 系写作 `nu:/lu:/nu:e/lu:e`；
- 音源 405 个音节中 **399 个可映射**，缺 7 个：`dei den ei kei nou tei zhei`
  （遇到时用最近音节兜底 + 告警）；
- **声调**：CVVC 音源是无调录音，歌词通常也只给拼音。第一版策略：歌词里带数字声调
  就用；没有则由采样器配置默认声调（建议先用 5=轻声或 1，需 A/B 听感确认）；
- 多音素 note（英文/复合韵母）第一版不处理；`<SP>` 休止统一 type=1。

### 5.3 pitch 曲线 → F0（50 fps）

UTAU/OpenUtau 的音高 = 音符音高 + pitchbend（5 tick 网格，cents）+ vibrato +
portamento。**不 fork 时这些信息都在 resampler 参数里**：第 13 个参数是
`pitchbase64`（int12 Base64 + `#N` RLE，见 [`research-hifisampler.md`](research-hifisampler.md) §7）。
采样器的职责是把这条曲线**逐 20ms 采样**成 `f0` 字符串：

1. 先按协议的 5 tick 网格解出 cents 曲线（base64 → int12 有符号 → RLE 展开 → 补 0）；
2. 叠加音符基音高、tempo 换算成时间轴，再用 Akima/线性插值重采样到 50 fps
   （注意帧中心对齐）；
3. 未发声帧（休止、`<SP>`）写 `0.0`；
4. 声调边界处保留滑音（这是 UTAU 的手工表情，不要量化掉）。

> fork 路线（P3 备选）里等价的信息在 `RenderPhrase.pitches[]`（5 tick 一格、cents，
> 已叠加 PB+vibrato+PITD），不需要自己解码。

> 为什么不能只发 MIDI：`score` 模式的 note_pitch 是**每音一个离散值**，模型只好自己
> 编造滑音/颤音，即使按官方语义去掉 f0，实测音高跟随也只有 87.7%；`melody` 模式用
> F0 条件，96%+ 帧在 ±50 音分内。代价是 F0 里没有"音符"语义，音素/时长仍由 meta 给。

### 5.4 velocity / consonant / preutterance / overlap → 时长与边界

- `velocity`（子音速度）→ 该音素**起音段时长**（等价于 melos 的
  `consonant 前段按 2^(1-v/100) 缩放`），不要做波形拉伸；
- `preutterance/overlap` → 相邻音素边界与交叠量；整句生成时只影响**时长分配**
  （模型会自己生成过渡）；
- `cutoff` → 参考取段终点 / 释放段长度；
- 长音不足 → 交给模型延长，不做 mirror-loop。

### 5.5 envelope / flags → 波形域后处理

- 包络（5 点）与 `P/volume/A` 之类 flags **不要进模型输入**，在 44.1k 波形域做增益；
- 模型条件类 flags（如 `g/Ht/Ho/Hr/Hb/Hv/HG` 的语义）第一版不支持，留接口；
- 行为开关（缓存刷新等）映射成渲染器参数，不进缓存键的必须显式列出。

### 5.6 多音高 bank 选择

- prefix.map 规则：`≤B3 → _B3`、`C4–G4 → _D#4`、`≥G#4 → _G#4`；
- **实测录音音高**比标称偏高：B3 +19.5c、D#4 +13.3c、G#4 +20.3c（90–94% 在 ±50c 内）
  → 变调量要按实测音高算，否则参考音频比它自己的标注高约 20 音分；
- 选 bank：按目标音高选最近的录音音高（不是按 prefix.map 硬阈值），变调量最小。

---

## 6. 参考音频（prompt）策略：实验与结论

参考音频是新的"音源"，也是本阶段第二条研究线。完整实验记录见
[`EXPERIMENTS.md`](EXPERIMENTS.md)，这里只放结论。

### 6.1 模型里 prompt 到底怎么用（源码事实）

- prompt **不是 speaker embedding**，而是拼接在时间轴前段的**干净 mel 前缀**；
  目标帧通过非因果自注意力直接 attend 它（无 cross-attention）；
- prompt 帧永不参与去噪；prompt 的声学环境（底噪/混响/电平）会跟音色一起被搬过来；
- prompt 必须带完整标注（phoneme/duration/note_pitch/note_type；melody 模式还要
  50Hz f0），**标注与音频不自洽 = 两个独立通道互相矛盾**；
- `score` 模式下 prompt 与 target 的 f0 都被置 0，音高只走 note_pitch；
- `--auto_shift` 的真实语义是"把 target 移到 prompt 音域"，会破坏按谱唱准 →
  采样器默认 `auto_shift=False`，改为按目标中位音高选择音阶 bank。

### 6.2 候选策略

| 代号 | 做法 | 长度 | 预期 |
|---|---|---|---|
| S1 | 单个韵母长音（a，B3） | 1.2s | 音色上界探针，最省 |
| S2 | 代表性音节库（36 个音节，B3/D#4） | 13–14s | 覆盖全韵母，稳定 |
| S3 | 按目标音节顺序、定音高拼接 | 6.4s | 内容相关但无旋律 |
| S4a | **目标前 N 秒的拼接粗渲染**（传统引擎思路） | 2–7s | 最贴训练分布（上一轮最优，非规则组）|
| S4b | 整段目标当 prompt（负对照） | 8.4s | 内容泄漏风险 |
| S5 | 多音阶音节库（B3/D#4/G#4 混排） | ~14s | 判别性实验：跨音域参考是否有益 |
| **V6** | **V5 + 取消逐 unit RMS + prompt 整体归一到 -20.7 LUFS / 输出 -16 LUFS** | 5.5 / 23.6s | **主路径**；动态保留、电平与官方示例一致 |
| V5 | CVVC + oto.overlap 线性接缝 + capped 移调，但逐 unit RMS、prompt -14 LUFS | 5.5 / 23.6s | 历史对照（动态被压平、偏热）|
| V4 | 150ms 元音↔元音等功率交叠 | 7.1 / 30.6s | 历史对照（两个音重叠，已废弃）|
| V3 | 同 V5 但接缝固定 10ms | 6.0 / 25.8s | 历史对照（接缝偏硬）|
| WL | 目标谱面 worldline 拉伸粗渲染、与 target 等长 | = target | **试听否决**（拉伸不自然）；工具保留 |
| V1/V2 | 同规则但未合并延续音、长交叠 + per-unit 淡入、目标音高 | 6.1 / 27.2s | 历史对照（"为为/群群"重复、字前吸气、短句偏男）|
| U1/U2 | 旧版：每音节一个 `- X` 句首 CV，去重 | 10.6 / 27.5s | 历史对照（每字带吸气、无连续段）|

### 6.3 实验结果（同一 target，melody/score 对照）

51s 例曲（`build/ref/target_meta.json`），音高跟随指标=输出 F0 与目标 F0 的
帧级对比（±50 音分内占比 / 中位绝对音分），音色指标=与音源 120 个 CV 取段的
MFCC 均值/方差余弦（越大越像）。

| 参考 | 长度 | 模式 | ±50c | 中位音分 | MFCC 余弦 | 墙钟(s) |
|---|---|---|---|---|---|---|
| S2 音节库(B3) | 14.0s | melody | 96.3% | 8.1 | 0.881 | 10.9 |
| S4a 自身前 2.2s | 3.1s | melody | 96.3% | 8.1 | 0.887 | 8.5 |
| **S4a 自身前 5s** | **7.2s** | **melody** | **97.2%** | **7.7** | **0.887** | **9.1** |
| S4a 自身前 5s | 7.2s | score（去 f0，官方语义）| 87.7% | 12.8 | 0.904 | 9.4 |
| S4a 自身前 5s | 7.2s | score（我们的运行时，带 f0）| 68.1% | 27.8 | 0.880 | 8.9 |

> **运行时契约偏差**：官方 Python 在 `control=score` 时把 f0 通道清零；
> 第一阶段 C++（`src/svs/conditioner.cpp:161-179`）在 score 模式仍喂 f0，
> 于是"score + 带 f0 的 meta"是两个音高通道互相打架（上表 68% 那行）。
> 规避：score 模式不写 f0（`score_to_meta.py` 默认、`build_prompt.py --omit-f0`）。
> 采样器用 melody，不受影响；是否修 C++ 列为 P2。

6.7s 短例曲（`zh_target.json`）上的策略横比（第一轮为 score 模式；第二轮 U 组为 melody）：

| 参考 | 长度 | 模式 | ±50c | 中位音分 | MFCC 余弦 |
|---|---|---|---|---|---|
| S1 单韵母 | 1.2s | score | 66.1% | 33.3 | 0.628 |
| S2 音节库 | 14.0s | score | 68.8% | 28.4 | 0.720 |
| S3 顺序定音高 | 6.4s | score | 65.1% | 29.6 | 0.532 |
| S4a 前 2.2s | 3.4s | melody | 94.5% | 7.5 | 0.749 |
| S4a 整段 8.4s | 8.4s | score | 68.4% | 31.4 | 0.576 |
| **U1 规则版·原音高** | 10.6s | melody | 92.9% | 7.9 | 0.673 |
| **U2 规则版·移调** | 10.6s | melody | 94.3% | 7.9 | 0.615 |

**第二轮（规则版 U 组，已过时）在 51s 例曲上：**

| 参考 | 长度 | ±50c | 中位音分 | MFCC 余弦 | 墙钟 |
|---|---|---|---|---|---|
| U1 所有用到的采样·原音高 | 27.5s | 97.1% | 7.8 | 0.906 | 11.1s |
| U2 所有用到的采样·移调 | 27.5s | 97.0% | 7.5 | 0.918 | 11.3s |
| E5 自身前 5s（非规则组） | 7.2s | 97.2% | 7.7 | 0.887 | 9.1s |

**第三轮（V1/V2：CVVC 规则版，已过时）**：长句 97.2% / MFCC 0.898，短句 94.4% / 0.713；
问题：未合并 `note_type=3` 延续音（"为为/群群" 唱两遍）、unit 间 35–60ms 交叠 + per-unit
淡入淡出导致"每个字前有吸气"、短句大移调偏男。

**第四轮（V3：延续音合并 + 10ms 短交叠 + capped 移调）：**

| 参考 | 长度 | ±50c | 中位音分 | MFCC 余弦 | 墙钟 |
|---|---|---|---|---|---|
| **V6 响度版 短例曲（默认）** | 5.5s | 93.1% | 8.9 | 0.676 | 2.1s |
| V5 经典接缝 短例曲（上一版） | 5.5s | 92.5% | 9.3 | 0.678 | 2.0s |
| V3 capped 短例曲（上一版） | 6.0s | 92.0% | 9.2 | 0.670 | 2.1s |
| V3 target 短例曲（对照：下移 3–9 半音） | 5.9s | 93.7% | 9.8 | 0.715 | 1.8s |
| E1 前缀 2.2s（短句对照） | 3.4s | 94.5% | 7.5 | 0.749 | 1.7s |
| **V6 响度版 51s 例曲（默认）** | 23.6s | 97.1% | 7.7 | 0.894 | 13.8s |
| V5 经典接缝 51s 例曲（上一版） | 23.6s | 96.7% | 8.1 | 0.894 | 14.1s |
| V3 capped 51s 例曲（上一版） | 25.8s | 96.6% | 8.1 | 0.888 | 11.4s |
| V3 target 51s 例曲（对照） | 25.8s | 96.8% | 8.2 | 0.890 | 11.3s |
| E5 前缀 5s（长句对照） | 7.2s | 97.2% | 7.7 | 0.887 | 9.1s |

**结论（以 V3 为准）**：

1. **延续音合并**后长句 unit 77→64、短句 18→15；prompt 更短，且不再把拖长音节唱两遍。
2. **capped 移调是短句的默认**：短句目标音域低于音源 3–9 半音，硬移调虽然 MFCC 更高
   （0.715 vs 0.670），但试听偏"男/闷"；capped 保留原调、由 target f0 控制音高。
   长句音域接近音源，capped 与 target 差别很小（0.888 vs 0.890）。
3. **"每个字前的吸气"来自 unit 间的长交叠 + per-unit 淡入**：擦音/送气声在 35–60ms
   淡入里听起来就是吸气。改成 unit 内 8ms、unit 间 10ms 后消失。
4. **模式比参考更关键**：melody 92–97% vs score 68–88%。
5. 参考音频仍要**响度归一**、**整体 0.5s 尾静音**；更长乐句按 §4.6 分窗。
6. **接缝照 OpenUtau classic 的包络做**：宽度 = 下一个音的 `oto.overlap`，线性淡化；
   交叠两侧是"元音尾 ↔ 辅音起音"，不会像 V4 那样两份元音同时可闻；不做拉伸。
7. **WL（§4.4b）等长方案被试听否决**：拉伸让参考不自然，音高/对齐的收益不足以补偿；
   工具保留但不再作为默认或 A/B 候选。

**对比 demo 页**（仿 mureka-synth demo：参考音频 + MIDI 可视化 + 结果 + prompt 溯源）：
`out/phase2/demo/index.html`（本地生成，不进 git）。

### 6.4 采样器里的 prompt 策略

| 模式 | prompt 来源 | 用途 | 备注 |
|---|---|---|---|
| **V6（默认）** | V5 构造 + 取消逐 unit RMS + prompt 整体 -20.7 LUFS；输出 -16 LUFS/-1.5 dBTP | 主路径 | 动态保留、电平与官方示例一致 |
| V5 | CVVC + oto.overlap 接缝，但逐 unit RMS / prompt -14 LUFS | 历史对照 | 动态被压平、偏热 |
| V4 | 150ms 元音↔元音等功率交叠 | 已废弃 | 两个音重叠 |
| V3 | 同 V5 但接缝固定 10ms | 历史对照 | 接缝偏硬 |
| V3-target | 同 V3，但全部移到目标音高 | 目标音域接近音源时 | 大移调会改变听感 |
| WL（否决） | worldline 拉伸到与 target 等长 | 不再使用 | 拉伸不自然、损音色 |
| U1/U2（历史） | 每音节一个 CV 采样，去重 | 只作对照 | 每字带吸气、无连续段 |
| E5（对照/回退） | 目标前 5s 的拼接粗渲染 | 规则放宽或 A/B | 上一轮最优，非规则组 |

因为 prompt 随乐句的采样集合变化，**缓存键里天然包含 prompt 内容**（§4.7），
不需要"每歌手固定 prompt"；编辑一致性靠 `deterministic` + 键级缓存保证。
长乐句按 §4.6 分块，每块的 prompt 只由该块用到的采样组成。

### 6.5 参考音频管线的交付物

三个工具：

1. `tools/build_cvvc_prompt.py`（**主路径**）—— 按 OpenUtau ChineseCVVCPhonemizer +
   `presamp.ini` 的规则选 alias，VC/VV 只取衔接段、CV 只取韵母体，不去重：
   ```
   presamp.ini ──音节→韵母类/声母类──┐
   oto.ini (5 个子库: - cv / cv&vc / v v / vc_ex) ─┤
        │ 每个音: [句首? - X : VC(prevVowel+cons) + CV 韵母体]
        ▼
   去静音/淡入淡出/响度归一 → rubberband 移调(保 formant) → 24k → 等功率交叠
        ▼
   prompt_24k.wav + prompt_meta.json + audit.json（alias/wav/offset 溯源）
   ```
2. `tools/build_prompt.py`（旧版/实验用）—— 单韵母、音节库、目标前缀粗渲染、
   `--used-samples` 等模式。
3. `tools/loudness.py` + `tools/normalize_loudness.py` —— BS.1770 积分响度测量、
   真峰值/限制器、批量响度归一（prompt 用 -20.7 LUFS，交付成片用 -16 LUFS）。
4. `tools/build_worldline_prompt.py`（WL，**试听否决的等长方案，保留备查**）—— 同上选采样，再用
   `tools/worldline.py`（OpenUtau `worldline.dll` 的 ctypes 封装）做 WORLD 拉伸/移调，
   按目标时间轴拼成与 target 严格等长的参考 + meta（帧对帧对齐）。

已验证：prompt 的 meta 帧数与 wav 严格自洽（`svs_cli` 的长度检查）；V1 短例曲
6.1s / 长例曲 27.2s。复现命令见 [`EXPERIMENTS.md`](EXPERIMENTS.md)。

---

## 7. 后端可替换性与 mureka-synth

采样器前端与 SoulX 的耦合只应该出现在三个地方，且都要抽象掉：

1. **条件集**：SoulX 要 `phoneme + duration + note_pitch + note_type + f0`；
   mureka-synth 公开能力是 "参考 wav + (MIDI 或 F0) + 歌词" → 需要一个
   `SamplerCondition` 中间表示，由后端 adapter 转成各自的 meta；
2. **参考音频**：SoulX 固定 1 个 prompt、melody 模式 f0 通道；mureka 暗示支持
   "unordered multi-slot / short, multi-register references" → `PromptSpec` 支持
   `multi_reference` 能力位（SoulX=false，mureka=未知先按 true 设计）；
3. **采样率/实时性**：SoulX 24k/50fps，mureka 44.1k → 输出重采样放在渲染器里，
   与后端无关；`realtime_factor` 只做展示。

建议在 `svs/v1` 之外新增一个**会话式**接口（`/v1/prepare` + `/v1/render`），
把 prompt 编码与逐句生成分开（照 melos `/phrase/prepare` + `/phrase/wavtool` 的思路），
这是 P2 的性能优化，不影响本阶段的外部采样器形态。

---

## 8. 风险与开放问题

| # | 风险/问题 | 影响 | 缓解 |
|---|---|---|---|
| 1 | `temp.bat` 乐句识别是民间协议 | 上游改动即破 | 抄 melos 的判定与 12 参折叠兼容；失败退化逐音素 |
| 2 | 交互一致性：默认不逐位可复现 | 编辑时音色呼吸 | deterministic + 采样集合缓存键（§4.7）|
| 3 | 24k vs OpenUtau 44.1k | 高频缺失、重采样误差 | 整句重采样 + 样本级切片；终局换 44.1k 后端 |
| 4 | 20ms 帧量化 | 接缝/导出对不齐 | 切片点按样本对齐 + wavtool ticks |
| 5 | 长乐句 prompt 变长 | 推理变慢 | 分块（8–15s 窗口）+ 缓存 |
| 6 | 声调默认值（5/1）未定 | 中文听感 | A/B 实验后定默认 |
| 7 | 7 个音节无 SoulX token | OOV | 最近音节兜底 + 日志警告 |
| 8 | `note_type=3` 语义未知 | 长音/连音渲染 | 第一版只用 1/2，官方 meta 对照回归 |
| 9 | VC/VV 采样在 prompt/target 里的标注 | prompt 与 target 语义对齐 | 已按 ChineseCVVCPhonemizer 规则实现（§4.4）；VC 只取衔接段、归到它所服务的 note |
| 9b | 长音/连音的 `note_type=3` | 长音渲染 | 待与官方 meta 对拍后再用；第一版只用 1/2 |
| 10 | 音源许可 | 不能再分发/商用 | 音源与合成音频都不进 git；标注来源与规约 |
| 11 | mureka-synth 未开源 | 契约可能不匹配 | 只依赖 `svs/v1` 外部行为 + `PromptSpec` 能力协商 |
| 12 | Vulkan 非确定性 kernel | 编辑一致性 | deterministic 模式（2.4–3.0× 慢）|
| 13 | 大移调导致音色偏离（短句低音区） | 听感偏男/闷 | 默认 capped（≤3 半音才移）；`formant=preserved` 已开，但不能消除大移调的听感变化 |

**待确认**（需要听感/更多实验）：

- 声调默认值；U1 vs U2 听感；长乐句分块窗口大小；
- VC/VV 采样在 prompt 里怎么标注最自洽；
- pitchbend 解码后的 F0 帧对齐基准（帧中心 vs 帧起点）；
- 英文/粤语支持（token 已存在）。

---

## 9. 路线图

| 阶段 | 内容 | 验收 |
|---|---|---|
| **P0（1–2 天）** | 冒烟：resampler/wavtool 双角色 + `temp.bat` 乐句识别 + 整句一次合成 + 切片 + 缓存 | **完成（Python 原型 + C launcher，52 项协议自检通过；见 [p0-protocol.md](p0-protocol.md)）** |
| **P1（3–5 天，主路径）** | `temp.bat` 乐句识别 + 累积/切片 + 规则版 prompt（U1/U2）+ 缓存 + 44.1k；多目录音源打包 | 单乐句连续播放；改音符只重渲相关窗口；能导出整曲 wav |
| **P2（3–5 天）** | pitchbend→F0 精确映射、VC/VV 标注、分块与接缝、deterministic、OOV/声调策略 | 编辑-播放循环无卡顿；与官方 meta 对拍 |
| **P3（可选）** | 会话式 prepare/render、低步数预渲染、多语言、上游 PR 评估 | — |

---

## 10. 本阶段交付物

| 类型 | 路径 |
|---|---|
| 设计（本文） | `docs/phase2/DESIGN.md` |
| 调研 | `docs/phase2/research-{openutau,hifisampler,landscape}.md`、`voicebank-inventory.md`、`svs-meta-format.md` |
| 实验报告 | `docs/phase2/EXPERIMENTS.md` |
| 工具 | `tools/build_cvvc_prompt.py`（**主路径**：CVVC 规则版 prompt + audit 溯源 + BS.1770 整体响度归一）、`tools/loudness.py` + `tools/normalize_loudness.py`（响度测量/限制/成片归一）、`tools/build_worldline_prompt.py` + `tools/worldline.py`（**WL**：worldline 粗渲染、与 target 等长的参考）、`tools/build_prompt.py`（旧版/实验：单韵母/音节库/前缀粗渲染/`--used-samples`）、`tools/score_to_meta.py` + `tools/test_score_to_meta.py`（score→meta）、`tools/vb_inventory.py`（音源清单） |
| 听感包 | `out/phase2/listen/`（18 段，16-bit 归一化；**不进 git**）|
| 对比 demo 页 | `out/phase2/demo/index.html`（仿 mureka-synth demo：参考音频 + prompt 溯源 + MIDI 钢琴卷帘/F0 + 结果对比；**不进 git**）|
| P0 原型 | `tools/mureka_sampler.py`、`tools/utau_protocol_sim.py`、`tools/launcher/`、[`docs/phase2/p0-protocol.md`](p0-protocol.md) |
| 复现脚本 | `_research/phase2-exp/`（实验、评测、确定性检查、demo 生成；不进 git） |

---

## 11. 参考资料

- OpenUtau：<https://github.com/stakira/OpenUtau>（研究副本 commit `ca5096d`）；
  CVVC 规则参考 `OpenUtau.Plugin.Builtin/ChineseCVVCPhonemizer.cs`（`presamp.ini` 的
  `[VOWEL]`/`[CONSONANT]` 解析与 alias 选择）；WL 模式使用其 **Worldline** 原生库
  （`runtimes/<rid>/native/worldline.dll`，MIT，未 vendored，脚本通过
  `WORLDLINE_DLL` 或 `_research/OpenUtau` 定位）
- hifisampler（melos 分支）：<https://github.com/openhachimi/hifisampler/tree/melos>
- SoulX-Singer：<https://github.com/Soul-AILab/SoulX-Singer>，arXiv 2602.07803
- mureka-synth 公开页：<https://mureka-synth.github.io/>
- 音源：东方栀子 Era CVVCHN -酡颜-（用户提供，本地 `data/voicebanks/`，不进 git；
  使用规约见 `voicebank-inventory.md` §8）
- 第一阶段实现与契约：[`docs/API.md`](../API.md)、[`docs/NOTES.md`](../NOTES.md)
- LoudnessProcess（响度/限幅数学参照，MIT）：<https://github.com/KakaruHayate/LoudnessProcess>
