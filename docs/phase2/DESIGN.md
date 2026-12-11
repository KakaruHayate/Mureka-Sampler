# 第二阶段设计：把 Mureka-Sampler 做成一个 UTAU 采样器

- 状态：调研 + 原型验证完成，设计定稿待评审
- 日期：2026-12-11
- 范围：只讨论"采样器层"（前端数据映射 + 参考音频 + 后端调用 + OpenUtau 接入），
  不改动第一阶段已冻结的 `src/svs` 推理实现
- 关键词：零样本 SVS、UTAU/OpenUtau、CVVC 音源、参考音频（prompt）、F0 条件、
  整句渲染、后端可替换

> 本目录其它文档：
> - [`research-openutau.md`](research-openutau.md)：OpenUtau 渲染管线与接入点（源码级证据）
> - [`research-hifisampler.md`](research-hifisampler.md)：传统 UTAU 引擎协议 / hifisampler melos
> - [`research-landscape.md`](research-landscape.md)：mureka-synth、SoulX 论文、prompt 工程
> - [`voicebank-inventory.md`](voicebank-inventory.md)：中文 CVVC 音源清单 / oto 语义 / 音素映射
> - [`EXPERIMENTS.md`](EXPERIMENTS.md)：参考音频策略实验与听感包
> - [`svs-meta-format.md`](svs-meta-format.md)：SoulX metadata 语义（score→meta 转换器）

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

3. **参考音频是新的"音源"**。它必须由音源采样合成出来（本项目用 CVVCHN 的 CV/长音
   采样拼接 + rubberband 变调 + 交叠），并且**音频与标注必须自洽**（音素、时长、
   音高、F0 逐帧一致）。实验结论：**"先用传统拼接把目标谱面的前 5 秒粗渲染一遍，
   再喂回给模型当参考"** 是质量最好的策略（51s 例曲：97.2% 帧在 ±50 音分内，
   MFCC 与音源相似度 0.887）；单韵母 / 全音节库 / 整段目标当参考都更差或代价更高。

4. **接入点是 OpenUtau 的 `IRenderer`，不是外部 resampler**。零样本 SVS 的粒度是
   整句，逐音符调用既丢上下文又每次重付模型加载。OpenUtau 新版的 `IRenderer.Render(RenderPhrase)`
   恰好给的是不可变乐句快照（notes/phones/tick+ms/pitches/曲线/hash），**必须 fork**
   （渲染器和歌手类型都不可插件化），但改动面是 4 个新文件 + 6 处小改；渲染器内部
   走常驻 `svs_serve`（方案 B），P2 再加 `svs_capi.dll` 的 P/Invoke 低延迟后端。

5. **为了编辑一致性，采样器要"固定参考 + 确定性 + 句级缓存"**。OpenUtau 每次编辑
   都会重渲整句；如果每次都用未固定的噪声重生成，音色会"呼吸"。默认交互模式用
   **每歌手固定 prompt** + `deterministic` 推理 + 以 `phrase.hash` 为键的磁盘缓存；
   "高质量导出"模式再切到"目标自渲染 prompt"。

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
| B | 参考音频：用音源采样造出一段"这个人在唱"的参考 | 推荐"目标前 5s 的拼接粗渲染"；见 §6 |
| C | 接入：在 OpenUtau 里以整句为单位调用后端并缓存 | fork + `IRenderer` + 常驻服务；见 §4 |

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

### 3.1 分层

```
┌───────────────────────────────────────────────────────────────┐
│ OpenUtau (fork)                                              │
│  UProject/UTrack/UPart ──PhraseSource──> RenderPhrase         │
│      │  (notes/phones/tick+ms/pitches/curves/hash)            │
│      ▼                                                        │
│  MurekaRenderer : IRenderer          ← 新增（采样器前端）      │
│      │  RenderPhrase → svs/v1 request                        │
│      │  44.1k 重采样 / 20ms 量化 / 磁盘缓存 / 取消             │
│      ▼                                                        │
└──────┼────────────────────────────────────────────────────────┘
       │ HTTP (127.0.0.1)  或 P/Invoke（后续）
┌──────▼────────────────────────────────────────────────────────┐
│ svs_serve / svs_capi（第一阶段，已冻结）                       │
│  prompt_meta + prompt_wav  ┐                                  │
│  target_meta               ┴─> DiT + DBCache + Vocos → 24k wav │
└───────────────────────────────────────────────────────────────┘
       ▲
       │ 由采样器前端生成（每歌手一次 / 每次高质量导出一次）
┌──────┴────────────────────────────────────────────────────────┐
│ Prompt 管线（新增）                                           │
│  CVVCHN 音源 + oto.ini → 取段/变调/交叠 → prompt_24k.wav      │
│  + 同源标注 → prompt_meta.json                                │
└───────────────────────────────────────────────────────────────┘
```

### 3.2 数据流（一次播放）

1. OpenUtau 在编辑 300ms 后启动渲染 pass，构建 `RenderPhrase`（不可变快照）；
2. `MurekaRenderer.Render(phrase)`：
   - 查磁盘缓存（键含 `phrase.hash` + steps/cfg/seed + prompt 指纹）→ 命中直接返回；
   - 把 `RenderPhrase` 映射成 `target_meta`（§4.3）：每 note 一个 tone-marked pinyin
     token + 秒级时长 + 50fps F0；
   - 按当前模式选 prompt：交互模式=歌手固定 prompt；高质量=用传统拼接现渲目标前 N 秒；
   - POST `svs_serve /v1/synthesize`；
   - 24k wav → 44.1k 重采样 → 按 `Layout.estimatedLengthMs` 裁剪/补零到 44.1k 整样本；
   - 写缓存，返回 `RenderResult`。
3. 引擎把结果注册为 PCM，播放/导出/波形/多轨全部复用既有逻辑（免费）。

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

## 4. OpenUtau 接入设计

### 4.1 为什么不是"外部 UTAU resampler"

方案 C（把整句模型伪装成 resampler/wavtool 外部进程）在 melos 上被证明可行，但：

- 协议粒度是**单音素/单音符**，乐句边界要靠 `temp.bat` 内容哈希去猜（melos 的做法），
  我们没必要继承这个怪癖；
- 每次调用是独立进程：模型加载 3.3s（或常驻服务的连接开销），逐音符往返不可接受；
- 丢 `RenderPhrase` 里现成的 pitch 曲线/表达曲线/hash。

方案 C 只保留为 **1–2 天的冒烟验证**（证明声音能出来），主路径是方案 B。

### 4.2 fork 与改动面（详见 [`research-openutau.md`](research-openutau.md) §11–12）

硬事实（OpenUtau `ca5096d`）：

- 渲染器是硬编码 switch（`Render/Renderers.cs:62-82`），歌手类型是编译进 core 的
  enum（`Ustx/USinger.cs:186`）→ **不可插件化，必须 fork**；
- 音素器是插件（`DocManager.cs:142-153` 只注册 `Phonemizer`/`BatchEdit`）→
  `MurekaPhonemizer` 可以晚点再做成独立 DLL；
- 渲染器 id 是全局单例，不能存 per-singer 状态 → 状态放 `USinger`；
- `IRenderer.Render(RenderPhrase)` 是唯一必须实现的渲染入口，最小实现参照
  `Render/SineRenderer.cs:11-105`，最接近我们形态的是
  `DiffSinger/DiffSingerRenderer.cs`（Layout/PhrasePadding/Render/磁盘缓存/24k→44.1k 都在里面）。

新增：`Ustx/USingerType.Mureka`、`Mureka/MurekaSinger.cs`、`Mureka/MurekaRenderer.cs`、
`Mureka/MurekaClient.cs`（HTTP）、`Mureka/MurekaPhonemizer.cs`（可后置）；
修改：`Renderers.cs` 3 处、`ClassicSingerLoader.cs`、`PackageRequirements.cs`、
UI 3 行；歌手包不需要 oto.ini（照抄 DiffSinger 的 dummy oto 方案）。

### 4.3 RenderPhrase → svs/v1 映射

| svs/v1 字段 | 来源 | 规则 |
|---|---|---|
| `target.meta.phoneme` | `phrase.phones[i].phoneme` | 每个 note 一个 **带声调的拼音 token**（`zh_zhi3`）；多音素 note 取韵母/音节；OOV 映射到最近音节并告警 |
| `target.meta.duration` | `phone.durationMs/1000` | 秒，字符串，与 phoneme 等长；**用朴素左到右浮点求和**（差 1 帧的坑） |
| `target.meta.note_pitch` | `phrase.notes[i].pitch` | melody 模式下被服务端置零；保留供 score 模式/自动移调 |
| `target.meta.note_type` | note 类型 | 1=`<SP>`/休止，2=普通（第一版只用 1/2；3 语义待确认） |
| `target.meta.f0` | `const pitch curve + vibrato` | **50 fps，每 20ms 一帧，与音频帧严格对齐**；UTAU 的 PB/颤音/滑音都折算到这里 |
| `target.meta.time` | — | 服务端不读（保留可读性） |
| `params.control` | 采样器配置 | **默认 `melody`**；无 F0 曲线时才退回 `score` |
| `params.steps/cfg/cache` | 采样器配置 | 默认 32 / 3 / true |
| `params.deterministic` | 交互模式 | 见 §4.5（当前实现是服务启动参数，需提升为请求参数） |
| `prompt.audio/meta` | Prompt 管线 | 见 §6 |
| `output.wav` | `Cache/mur-{hash}.wav` | 落盘即缓存（root 沙箱内） |

`head`/`tail` 用 `<SP>` note 表达：`head=40ms`、`tail=80ms`（DiffSinger 用 8+8 帧的
量级），让输出长度 ≈ `Layout.estimatedLengthMs`。

### 4.4 时间、长度、重采样

- 服务端输出长度 = `frames*480`（20ms 量化，`frames = int(Σdur*50)`）；
- OpenUtau 传输域是 44100（`SignalChain/SampleSlot.cs:45-46`）→ 渲染器内重采样
  （先重采样再裁剪，参照 `DiffSingerRenderer.cs:529-533`）；
- `Layout.estimatedLengthMs` 先按 20ms 向上取整，渲染后裁剪/补零到
  `round(estimatedLengthMs*44.1)` 个样本，保证槽位/导出/波形一致；
- 不要假设"请求 500ms 就得到 500ms"：量化误差最大 20ms。

### 4.5 缓存与确定性

- 引擎每个渲染 pass 都会对所有乐句调 `Render`，**没有 hash 跳过**
  （`UPart.cs:416-425`）→ 渲染器必须自己做磁盘缓存；
- 缓存键 = `phrase.hash`（XXH64，已含 singer/renderer/wavtool/timeAxis.Timestamp/
  phone.hash/曲线）+ steps + cfg + seed + **prompt 指纹**（prompt wav+meta 的哈希）；
- 交互模式必须 `deterministic:true`，否则同一乐句两次渲染有微小差异
  （实测默认模式两次运行的 mel 余弦 0.9993，波形余弦 0.9917 → 音色会"呼吸"）；
- 改 BPM 会让 `timeAxis.Timestamp` 变化 → 全工程缓存失效（可接受）；
- 缓存目录只增不减 → 文件名前缀 `mur-`，提供"只清 Mureka 缓存"入口。

### 4.6 线程、并发、取消

- 引擎对乐句**串行** `Render(...).Wait()`（`RenderEngine.cs:364-449`），与服务端
  单 GPU 串行天然匹配；
- 渲染器加全局 `lock`，避免预渲染 pass 与播放 pass 叠；
- 服务端 503 busy → 退避重试；
- `Render` 在后台线程；UI 线程只调 `SupportsExpression`/`GetSuggestedExpressions`/
  `ShouldMergePhrases`/`PhrasePadding`，必须 O(1)、不可阻塞。

### 4.7 性能预算（实测，RTX 2070）

| 场景 | 时长 | 墙钟 | 说明 |
|---|---|---|---|
| 6.7s 例曲 | 335 帧 | **1.7–2.6s** | 含 prompt 编码 |
| 51s 例曲 | 2547 帧 | **8.5–10.9s** | denoise 8.2–8.6s，vocoder 0.25s |
| 模型加载 | — | 24s（一次性）| 必须常驻 |
| 缓存命中 | — | 文件读 ≈ 0 | 交互流畅的关键 |

对 UTAU 编辑的启示：单乐句（通常 5–30s）首次渲染 2–8s 可接受；编辑时靠缓存 +
可选的"低步数预渲染"（steps 8–12）先出粗声，空闲后再补高质量。

---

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
portamento。采样器的职责是把这条曲线**逐 20ms 采样**成 `f0` 字符串：

1. 用与 `phrase.pitches[]` 相同的 cents 曲线（OpenUtau 已经合成好 PB+vibrato+PITD）；
2. 按 `ticks→ms→帧号` 重采样到 50 fps（线性/三次插值，注意帧中心对齐）；
3. 未发声帧（休止、`<SP>`）写 `0.0`；
4. 声调边界处保留滑音（这是 UTAU 的手工表情，不要量化掉）。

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
| S4a | **目标前 N 秒的拼接粗渲染**（传统引擎思路） | 2–7s | 最贴训练分布 |
| S4b | 整段目标当 prompt（负对照） | 8.4s | 内容泄漏风险 |
| S5 | 多音阶音节库（B3/D#4/G#4 混排） | ~14s | 判别性实验：跨音域参考是否有益 |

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

6.7s 短例曲（`zh_target.json`）上的策略横比（score 模式，音高指标受模式拖累，
主要看相对音色/稳定性）：

| 参考 | 长度 | ±50c | 中位音分 | MFCC 余弦 |
|---|---|---|---|---|
| S1 单韵母 | 1.2s | 66.1% | 33.3 | 0.628 |
| S2 音节库 | 14.0s | 68.8% | 28.4 | 0.720 |
| S3 顺序定音高 | 6.4s | 65.1% | 29.6 | 0.532 |
| S4a 前 2.2s | 3.4s | 72.2% | 26.0 | 0.736 |
| S4a 前 5s | 6.7s | 69.3% | 29.4 | 0.733 |
| S4a 整段 8.4s | 8.4s | 68.4% | 31.4 | 0.576 |

**结论**：

1. **S4a（目标前缀粗渲染）是质量最好的策略**：音高跟随、音色相似度、稳定性都最好；
   2–7s 都可行，5s 左右性价比最高；
2. **单韵母/整段目标都明显更差**：前者音色信息不足，后者内容泄漏 + 注意力开销；
3. **模式比参考更关键**：melody 96–97% vs score 68%；
4. 参考过短（<2s）或过长（>10s）都不划算；建议 3–7s + 尾部 0.5s 静音；
5. 参考音频要做**响度归一**（-20 dBFS RMS 左右）和**去静音**，否则模型把电平和
   底噪一起搬。

### 6.4 采样器里的两种 prompt 模式

| 模式 | prompt 来源 | 用途 | 代价 |
|---|---|---|---|
| **交互（默认）** | 每歌手**固定** prompt（多音阶音节库，≈10s） | 编辑时音色稳定、缓存友好 | 质量略低（MFCC 0.881 vs 0.887）|
| **高质量导出** | 用传统拼接现渲目标前 5s | 最终导出 | 每次重算 prompt（约 0.5s）|

固定 prompt 的意义：OpenUtau 每次编辑重渲整句，如果 prompt 随目标变化，音色会
跟着"漂"；固定 prompt + 句级缓存可以把"编辑一致性"做到可用。

### 6.5 参考音频管线的交付物

`tools/build_prompt.py`（本阶段新增）：

```
音源 oto.ini ──按音节/音高取最近 take──> 去静音/加淡入淡出/响度归一
  ──rubberband 变调（保 formant）+ 重采样 24k──> 等功率交叠拼接
  ──> prompt_24k.wav + prompt_meta.json（duration/phoneme/note_pitch/note_type/f0）
```

已验证：生成 1.2s–14s 的 prompt，meta 帧数与 wav 严格自洽（`svs_cli` 的长度检查）。
复现命令见 [`EXPERIMENTS.md`](EXPERIMENTS.md)。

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
这是 P2 的性能优化，不影响本阶段的 renderer 形态。

---

## 8. 风险与开放问题

| # | 风险/问题 | 影响 | 缓解 |
|---|---|---|---|
| 1 | 交互一致性：默认不逐位可复现 | 编辑时音色呼吸 | deterministic + 固定 prompt + 句级缓存（§4.5）|
| 2 | 24k vs OpenUtau 44.1k | 高频缺失、重采样误差 | 渲染器内高质量重采样；终局换 44.1k 后端 |
| 3 | 20ms 帧量化 | 槽位/导出对不齐 | Layout 向上取整 + 渲染后裁剪/补零 |
| 4 | 长乐句推理时间 | 播放/编辑卡顿 | 缓存 + 低步数预渲染；单乐句建议 <30s |
| 5 | 声调默认值（5/1）未定 | 中文听感 | A/B 实验后定默认 |
| 6 | 7 个音节无 SoulX token | OOV | 最近音节兜底 + UI 警告 |
| 7 | `note_type=3` 语义未知 | 长音/连音渲染 | 第一版只用 1/2，官方 meta 对照回归 |
| 8 | 音源许可 | 不能再分发/商用 | 音源与合成音频都不进 git；文档标注来源与规约 |
| 9 | 参考音频的"内容泄漏" | 高音质模式可能复刻拼接 artifact | 限制 prompt 为前 5s；负对照实验已记录 |
| 10 | mureka-synth 未开源 | 契约可能不匹配 | 只依赖 `svs/v1` 外部行为 + `PromptSpec` 能力协商 |
| 11 | Vulkan 非确定性 kernel | 与 §1 同源 | deterministic 模式（2.4–3.0× 慢）|
| 12 | OpenUtau 上游重构 | fork 维护成本 | 新代码独立命名空间，便于 rebase/PR |

**待确认**（需要听感/更多实验）：

- 声调默认值；参考音频里要不要加轻微颤音/力度变化；多音阶 prompt 是否真的更好；
- head/tail 用 `<SP>` 的时长分布（40/80ms 是拍脑袋起点）；
- F0 帧对齐基准（帧中心 vs 帧起点）；
- 英文/粤语支持（token 已存在）。

---

## 9. 路线图

| 阶段 | 内容 | 验收 |
|---|---|---|
| **P0（1–2 天）** | 冒烟：外部 resampler 壳 + 固定 prompt + 单 note 调 `svs_serve` | OpenUtau 里能听到 SVS 声音 |
| **P1（3–5 天，主路径）** | fork + `MurekaSinger/Renderer` + `Layout`/`Render`/磁盘缓存/44.1k + `MurekaPhonemizer` | 单乐句连续播放；改音符只重渲相关乐句；能导出整曲 wav |
| **P2（3–5 天）** | F0 曲线映射（PB/vibrato）、deterministic、head/tail 调参、OOV/声调策略、高质量 prompt 模式 | 编辑-播放循环无卡顿；与官方 meta 对拍 |
| **P3（可选）** | P/Invoke 后端、上游 PR、多语言、`LoadRenderedPitch` 回填 | — |

---

## 10. 本阶段交付物

| 类型 | 路径 |
|---|---|
| 设计（本文） | `docs/phase2/DESIGN.md` |
| 调研 | `docs/phase2/research-{openutau,hifisampler,landscape}.md`、`voicebank-inventory.md`、`svs-meta-format.md` |
| 实验报告 | `docs/phase2/EXPERIMENTS.md` |
| 工具 | `tools/build_prompt.py`（参考音频构造）、`tools/score_to_meta.py` + `tools/test_score_to_meta.py`（score→meta）、`tools/vb_inventory.py`（音源清单） |
| 听感包 | `out/phase2/listen/`（16-bit 归一化，含 manifest；**不进 git**） |
| 复现脚本 | `_research/phase2-exp/`（实验、评测、确定性检查；不进 git） |

---

## 11. 参考资料

- OpenUtau：<https://github.com/stakira/OpenUtau>（研究副本 commit `ca5096d`）
- hifisampler（melos 分支）：<https://github.com/openhachimi/hifisampler/tree/melos>
- SoulX-Singer：<https://github.com/Soul-AILab/SoulX-Singer>，arXiv 2602.07803
- mureka-synth 公开页：<https://mureka-synth.github.io/>
- 音源：东方栀子 Era CVVCHN -酡颜-（用户提供，本地 `data/voicebanks/`，不进 git；
  使用规约见 `voicebank-inventory.md` §8）
- 第一阶段实现与契约：[`docs/API.md`](../API.md)、[`docs/NOTES.md`](../NOTES.md)
