# 调研：OpenUtau 渲染管线与零样本 SVS 采样器接入点

> 目标：把第一阶段已经跑通的 SoulX-Singer 零样本 SVS（`svs_capi.dll` + `svs_serve.exe`，JSON 进 / wav 出）
> 变成 OpenUtau 里可用的"UTAU 采样器"。
>
> 结论先行：**OpenUtau 没有渲染器/歌手类型的插件扩展点，必须维护一个 OpenUtau fork（或上游 PR）；
> 但一旦接受这点，接入点非常干净——实现一个 `IRenderer` + 一个 `USinger` + 一个 `Phonemizer`，
> 其余（播放、预渲染、导出、缓存失效、撤销重做、UI）OpenUtau 全部现成。**
>
> 本调研对象：`stakira/OpenUtau`，clone commit `ca5096d060de7b9824fbe21268f3a96421c05da0`
> （2026-12-01，"Fix Missing OnnxRuntime Library in Linux Arm64 (#2658)"），只读副本在
> `_research/OpenUtau/`。本文所有 `路径:行号` 都相对 `_research/OpenUtau/`。
> 注意：这是一个**已经重构过**的 OpenUtau（有 `Pipeline/PhraseSource` 快照层、`SignalChain/MixPlanner`
> 内容寻址缓存、`Ustx` 命名空间），网上大量旧版（0.1.5xx 之前、`Rendering/` 目录、`RenderPhrase` 无
> `Layout`、`Preferences.Default.Renderers`）的资料**不能直接套用**，本文以源码为准。
>
> 姊妹文档：`docs/phase2/research-hifisampler.md` 已经详细拆过 UTAU 传统 resampler/wavtool 协议与
> melos 整句思路；本文第 10 节方案 C 只引用其结论，不重复。

---

## 目录

1. [TL;DR：要在哪里实现什么](#1-tldr要在哪里实现什么)
2. [数据流总览：一次播放到一次出声](#2-数据流总览一次播放到一次出声)
3. [文档模型：tick、note、phoneme、曲线](#3-文档模型ticknotephoneme曲线)
4. [音素化：Phonemizer / PhonemizerRunner / UPhoneme](#4-音素化phonemizer--phonemizerrunner--uphoneme)
5. [快照层：PhraseSource → RenderPhrase](#5-快照层phrasesource--renderphrase)
6. [IRenderer：逐成员语义与最小实现](#6-irenderer逐成员语义与最小实现)
7. [渲染器注册与选择链](#7-渲染器注册与选择链)
8. [渲染引擎：线程、串行、取消、缓存](#8-渲染引擎线程串行取消缓存)
9. [导出路径](#9-导出路径)
10. [扩展点盘点：什么能插件化，什么不能](#10-扩展点盘点什么能插件化什么不能)
11. [三个接入方案与对比](#11-三个接入方案与对比)
12. [最小接口清单（文件级改动列表）](#12-最小接口清单文件级改动列表)
13. [数据映射：RenderPhrase → svs/v1 请求](#13-数据映射renderphrase--svsv1-请求)
14. [风险清单与缓解](#14-风险清单与缓解)
15. [未验证 / 待确认](#15-未验证--待确认)
16. [证据索引](#16-证据索引)

---

## 1. TL;DR：要在哪里实现什么

### 1.1 一句话结论

把 Mureka-Sampler 接到 OpenUtau，需要 **一个 fork + 4 个新文件 + 6 处小改**：

| 角色 | 文件 | 说明 |
|---|---|---|
| 新歌手类型 | `OpenUtau.Core/Ustx/USinger.cs`（改） | `USingerType` 加 `Mureka = 0x8`，两张 name↔enum 表加 `"mureka"` |
| 新歌手实现 | `OpenUtau.Core/Mureka/MurekaSinger.cs`（新） | 读 singer 包（prompt audio/meta、模型、服务端配置），`TryGetOto` 永远返回 dummy（照抄 DiffSinger） |
| 新渲染器 | `OpenUtau.Core/Mureka/MurekaRenderer.cs`（新） | 实现 `IRenderer`，`RenderPhrase` → target meta → `svs_serve` → wav → 44.1k float[]，带 phrase 级磁盘缓存 |
| 新音素器 | `OpenUtau.Plugin.Builtin/MurekaPhonemizer.cs`（新；**也可以做成独立 DLL 插件，见 §10**） | 每音符输出 1 个 tone-marked pinyin 音节 token（`zh_zhi3`），休止符不输出 |
| 服务端客户端 | `OpenUtau.Core/Mureka/MurekaClient.cs`（新） | `HttpClient`/进程管理，照抄 `VoicevoxClient` + `GameGgmlBackend` |
| 注册 | `OpenUtau.Core/Render/Renderers.cs`（改，3 处）、`OpenUtau.Core/Classic/ClassicSingerLoader.cs`（改，1 处）、`OpenUtau.Core/PackageRequirements.cs`（改，1 处） | 渲染器 id / 默认渲染器 / 依赖包 |
| UI | `OpenUtau/ViewModels/SingerFlyoutViewModel.cs`、`SingerSetupViewModel.cs`、`ViewModels/SingersViewModel.cs`（各 1 行） | 歌手类型筛选 chip / 安装下拉 / 编辑菜单 |

**推荐方案 B（§11）：fork 核心 + 新 `IRenderer` 走常驻 `svs_serve` 的本地 HTTP。**
理由：SVS 的能力粒度是 **phrase 级、note 级 score**（不是音素级），和 `IRenderer.Render(RenderPhrase)`
的粒度完全吻合；进程隔离能挡住 GPU/Vulkan 崩溃；模型只加载一次；缓存、取消、导出全都复用 OpenUtau 现成机制。
`svs_capi.dll`（方案 A）作为同一个 C# 渲染器内部的**第二种后端**保留，接口不变。

### 1.2 三条硬事实（先接受，再设计）

1. **渲染器不能插件化。** 渲染器是硬编码 switch：`OpenUtau.Core/Render/Renderers.cs:62-82`；
   歌手类型是编译进 core 的 `[Flags] enum`：`OpenUtau.Core/Ustx/USinger.cs:186`。
   插件 DLL 只识别 `Phonemizer` 和 `BatchEdit` 两类：`OpenUtau.Core/DocManager.cs:142-153`；
   oudep 包的 loader 注册表只有 `ThemeLoader` 和 `JsPhonemizer`：`OpenUtau/ThemeLoader.cs:27-30`。
   → **要么 fork，要么走方案 C（外部 UTAU resampler，零改动但质量受限）。**
2. **渲染器是全局单例**（每个 renderer id 一个实例，跨轨道共享）：
   `Renderers.cs:84-93`。渲染器**不能持有 per-singer 状态**，必须每次从 `phrase.singer` 取
   （DiffSinger 就是这么做的：`DiffSinger/DiffSingerRenderer.cs:71,114`）。
3. **OpenUtau 传输域是 44.1 kHz**（`SignalChain/SampleSlot.cs:45-46` 用 44100 换算），
   而 SVS 输出 24 kHz（`docs/API.md:238-240`）→ 渲染器必须自己重采样（先例：
   `DiffSinger/DiffSingerRenderer.cs:529-533` 用 NWaves）。

---

## 2. 数据流总览：一次播放到一次出声

```
① UI 编辑（停在 UI 线程）
   UNote/UPitch/UVibrato/UPhoneme  →  UProject.Validate()
        │
        ├─ 若命令带 SkipTiming=false（改速度/拍号）：TimeAxis.BuildSegments()，Timestamp++  ← 缓存失效源头
        └─ UVoicePart.Validate()
             │
② 音素化（后台单线程 PhonemizerRunner）
   Phonemizer.SetSinger/SetUp/Process()  →  Phonemizer.Phoneme[]  →  落到 part.phonemes（UPhoneme）
             ↓ 通知 UI 线程
③ 快照 + 分组 + RenderPhrase 构建（UI 线程拍快照，后台 PhraseSourceBuilder 单线程构建）
   PhraseSource.FromPart()（UI 线程，浅拷贝不可变快照）
        → PhraseSourceBuilder.BuildPhrases()（后台）
        → RenderPhrase[]（含 notes/phones/pitches/curves/hash/Layout）
             ↓ 回填到 part.renderPhrases（UI 线程）
④ 渲染（后台渲染 pass：播放 / 预渲染 / 导出）
   RenderEngine.PrepareRequests()  →  每个 RenderPhrase 调 renderer.Layout() 得 offset/长度
   RenderEngine.RenderRequests()   →  foreach phrase: renderer.Render(phrase, …).Wait()
        →  MixPlanner.RegisterPcm(part, phrase.hash, offsetMs, estimatedLengthMs, pcm)
        →  SlotMixSource → Fader → MixFx → WaveMix → 声卡 / WaveFileWriter
```

对应源码：
`UProject.Validate` (`Ustx/UProject.cs:206-222`)、`UVoicePart.Validate` 触发 phrase 构建
(`Ustx/UPart.cs:349-381`)、`PhonemizerRunner` (`Api/PhonemizerRunner.cs:30-73`)、
`PhraseSource.FromPart` (`Pipeline/PhraseSource.cs:549-585`)、`PhraseSourceBuilder`
(`Pipeline/PhraseSourceBuilder.cs:65-120`)、`RenderEngine` (`Render/RenderEngine.cs:120-453`)。

**对我们最重要的一个观察**：`RenderPhrase` 已经是"一个乐句的完整、不可变、带内容 hash 的渲染输入"，
里面有音符、音素、tick/ms 双坐标、音高曲线（5 tick 一格，单位 cents）、力度/性别/气声等曲线。
这几乎就是 SVS 需要的 score。**不需要自己遍历 part、不需要自己算 tick→ms。**

---

## 3. 文档模型：tick、note、phoneme、曲线

### 3.1 tick / 时间单位

- 工程分辨率为常量 **480 tick = 1 个四分音符**：`Ustx/UProject.cs:42`（`public int resolution => 480`）；
  全项目没有任何地方改它，所以可以当常量用。
- tick ↔ ms 全部走 `TimeAxis`：`Util/TimeAxis.cs:211`（`TickPosToMsPos`）、`:222`（`MsPosToTickPos`）、
  `:237`（`MsBetweenTickPos`）、`:276`（`TemposBetweenTicks`）。
- `TimeAxis` 是**项目级共享可变对象**，在 `BuildSegments` 里给自己打时间戳：
  `Util/TimeAxis.cs:57`（`Timestamp = DateTime.Now.ToFileTimeUtc()`）。
  这个 Timestamp 会进 `RenderPhrase.hash`（见 §8.2），是"改速度 → 全工程缓存失效"的原因。

### 3.2 UNote（音符）

`Ustx/UNote.cs:11-53`：

| 字段 | 含义 |
|---|---|
| `position` / `duration` | tick，相对 part 起点；注意 part 自身还有 `UPart.position` |
| `tone` | MIDI 音高（C4=60） |
| `tuning` | 音分微调；`AdjustedTone = tone + tuning/100f`（`:34`） |
| `lyric` | 歌词，可含 `[r iy d]` 形式的 phonetic hint（正则 `:12`） |
| `pitch` (`UPitch`) | 音高控制点列表（PitchPoint，`Y` 单位 = 0.1 半音；见 `RenderPhrase.cs:309-320`） |
| `vibrato` (`UVibrato`) | 颤音：length/period/depth/in/out/shift/drift/volLink（`UNote.cs:287-300`） |
| `phonemeExpressions` / `phonemeOverrides` | 逐音素的表达式覆盖 / 参数覆盖 |
| `Extends` / `ExtendedDuration` | `+` 延长音（一个音节跨多个音符） |

**延音（`+`）的处理已经在快照层做完了**：`PhraseSource.PhraseNotes()` 把 `Extends` 链展开成
"音乐上的音符序列"（`Pipeline/PhraseSource.cs:592-608`），`RenderNote.extends` 保留索引
（`Render/RenderPhrase.cs:20-21`）。渲染器可以直接按 `phrase.notes[]` 生成 note 序列。

### 3.3 UPhoneme（音素）

`Ustx/UPhoneme.cs:9-49`：

| 字段 | 含义 |
|---|---|
| `position` | tick，**相对 part 起点**，可能为负（中文 CVVC 的前置辅音会伸到音符前） |
| `Duration` / `End` | 由 `ValidateDuration` 算出：`min(所属音符 ExtendedEnd - position, 下一个音素 position - position)`（`:69-97`） |
| `PositionMs` / `EndMs` / `DurationMs` | 由 `TimeAxis` 换算（`:81-82`） |
| `phoneme` / `phonemeMapped` | 音素名 / 经 prefix.map 映射后的别名 |
| `oto` (`UOto`) | 采样参数（offset/consonant/cutoff/preutter/overlap），**来自 `singer.TryGetOto`** |
| `Error` / `ErrorException` | 取不到 oto、时长为负、音素器报错 → 该音素被剔除出渲染 |
| `preutter` / `overlap` / `tailIntrude` / `tailOverlap` | 自动算出的拼接几何（`:122-173`） |
| `envelope` (`UEnvelope`) | 5 点包络（`:175-202`） |

**关键约束**：`ValidateOto` 要求 `track.Singer.TryGetOto(phoneme, out oto)` 成功，否则该音素
`Error = true` 并从 `part.phonemes` 里被过滤（`Pipeline/PhraseSource.cs:551-553` 的
`Where(phoneme => !phoneme.Error)`）。
DiffSinger 的解法是**永远返回 dummy oto**：
`DiffSinger/DiffSingerSinger.cs:162-168`（注释原文："We always return true here just not to let OTO get
in our way."），并在构造时用 phone set 建一批 `UOto.OfDummy`（`:147-156`）。**我们的 `MurekaSinger`
照抄这个模式即可，不需要 oto.ini。**

### 3.4 曲线（表达式）

- 工程级表达式描述表：`UProject.expressions`（`Ustx/UProject.cs:48`），轨道可加 `TrackExpressions`。
- 内置曲线缩写：`DYN`（音量 dB）、`PITD`（音高偏差 cents）、`CLR/CLRY`（音色）、`SHFC/TENC/BREC/
  GENC/VOIC/XSY`… 具体在 `Ustx/Format/Ustx.cs`（`Format.Ustx.*`）。
- 渲染器用 `SupportsExpression(descriptor)` 声明支持哪些曲线；UI 只让用户编辑被支持的
  （`Ustx/UTrack.cs:144-157`、`ViewModels/NotesViewModel.cs:1218-1227`）。
- `RenderPhrase` 把曲线按 5 tick 采样成 `float[]`（`Render/RenderPhrase.cs:477-523`），并特殊处理：
  `DYN` 转线性幅度（`:483-485`），`PITD` 加进 `pitches`（`:444-451`），其余进 `curves` 数组。

**对 SVS 的意义**：我们只需要声明 `DYN` + `PITD`（这两个 OpenUtau 会替我们处理：`PITD` 已并入
`phrase.pitches`，`DYN` 由 `Renderers.ApplyDynamics` 在渲染后统一乘上，`Render/Renderers.cs:102-122`）。
所以第一版 `SupportsExpression` 只需 `{DYN, PITD}`，其余一律不支持。

---

## 4. 音素化：Phonemizer / PhonemizerRunner / UPhoneme

### 4.1 接口

`Api/Phonemizer.cs:33-211`，抽象类 `Phonemizer`（不是 interface，带属性可序列化）：

```csharp
[Phonemizer("名字", "标签 IETF", author, language)]  // :12-28，标记后才会被扫描注册
public abstract class Phonemizer {
    public abstract void SetSinger(USinger singer);                     // :182
    public virtual void SetUp(Note[][] notes, UProject p, UTrack t);    // :193
    public abstract Result Process(Note[] notes, Note? prev, Note? next, // :207
                                   Note? prevNeighbour, Note? nextNeighbour, Note[] prevs);
    public virtual void CleanUp();                                     // :209
}
```

- 输入 `Note`：`lyric`、`phoneticHint`（`[..]` 里的内容）、`tone`、`position`（**绝对 tick**：
  `UNote.ToPhonemizerNote` 里 `part.position + note.position`，`Ustx/UNote.cs:156-163`）、`duration`、
  `phonemeAttributes`（VEL/ALT/CLR/SHFT 的逐音素覆盖，`:117-155`）。
- 输出 `Phoneme`：`phoneme`（音素名）、`position`（**相对所属音符的 tick 偏移**）、`index`、
  `expressions`（音素器建议的表达式值）、`error`（`Api/Phonemizer.cs:108-140`）。
- 结果落地时 OpenUtau 会 `position += note.position` 变成 part 相对坐标
  （`Api/PhonemizerRunner.cs:215-217`）。

**这就是我们唯一的"音素级控制点"**：`MurekaPhonemizer` 每个音符输出 **1 个音素**，
`phoneme = "zh_zhi3"` 这样的 tone-marked pinyin 音节 token（正好是 `phone_set.json` 里的符号），
`position = 0`。这样 `UPhoneme.Duration` 自然等于音符时长（`:74-79`），
后续 `RenderPhone.phoneme` 原样带进渲染器。

### 4.2 运行方式

- `PhonemizerRunner` 是**独立后台线程**，单线程顺序执行，并且对同一 part 的多次请求做合并
  （`Api/PhonemizerRunner.cs:30-73`、`:61-65`）。`SetSinger/SetUp/Process` 保证不并发
  （`Api/Phonemizer.cs:172-177` 的注释明确承诺这一点）。
- 音素器**不要在 Process 里阻塞太久**：它跑在后台线程，但所有 part 共用这一条线程，
  一个慢调用会拖住整个 UI 的音素化（不是 UI 卡死，是音素化排队）。
- 音素器可以在 `SetSinger` 里加载 singer 目录下的资源（`Api/Phonemizer.cs:165-181`）。

### 4.3 内置中文音素器与 oto.ini（现状参考）

- 中文：`OpenUtau.Plugin.Builtin/ChineseCVVCPhonemizer.cs:13`（`Phonemizer` 子类），
  一个音符常输出 2-3 个音素（辅音 + 元音 + 尾），音素 `position` 甚至为负
  （如 `:121` `position = -vcLen`），即前置辅音伸进前一个音符——这就是 `UPhoneme.ValidateOverlap`
  里 preutter/overlap 那套几何的用途。
- 中文还有一个共享基类做汉字→拼音：`OpenUtau.Core/BaseChinesePhonemizer.cs:8-51`（用 `csharp-pinyin`）。
  **我们的音素器可以直接复用这套 Romanize 逻辑，再加声调**（歌词汉字 → `zhi3` → `zh_zhi3`）。
- oto.ini：`Classic/VoicebankLoader.cs:304-317`（`LoadOtoSets` 枚举 `oto.ini`）、
  `:464-497`（`ParseOto`，格式 `<wav>=<alias>,<offset>,<consonant>,<cutoff>,<preutter>,<overlap>`，
  语义图见 `Classic/Voicebank.cs:68-90`）。**Mureka singer 完全不用 oto.ini**（§3.3）。

---

## 5. 快照层：PhraseSource → RenderPhrase

### 5.1 为什么要讲这一层

这是新版 OpenUtau 的核心设计，也是"渲染器能拿到什么"的定义处。旧资料里的
`RenderPhrase.project/track/part/notes` 之类已经不存在了；**新 `RenderPhrase` 是不可变快照，
只有它里面有的东西渲染器才拿得到。**

- `PhraseSource.FromPart(project, track, part, generation)`：**UI 线程**上把 part 的
  notes/phonemes/curves/表达式全部浅拷贝成不可变快照（`Pipeline/PhraseSource.cs:396-585`），
  并在同一线程完成**乐句分组**：
  - 相邻音素 `prev.End == next.position` → 同一乐句；有间隙 → 新乐句（`:559-579`）。
  - 例外的合并规则：`renderer.ShouldMergePhrases(...)` 为真且不超过 `MergePhrasesSec` 上限时合并
    （`:571-576`）。**回调在 UI 线程上，必须 O(1) 且不阻塞。**
- `PhraseSourceBuilder`：后台单线程，把快照 `BuildPhrases()` 成 `RenderPhrase[]`
  （`Pipeline/PhraseSourceBuilder.cs:65-120, 105-120`），结果回填 UI 线程
  （`UPart.ApplyPhraseSourceResult`，`Ustx/UPart.cs:383-400`）。
- `RenderPhrase.FromPart(...)`：给脚本/测试用的同步版本（`Render/RenderPhrase.cs:622-628`）。

**对渲染器的两条纪律**：
1. `RenderPhrase` 之后**不会再变**；要更多信息只能自己从 `phrase.singer` 拿。
2. `ShouldMergePhrases` / `PhrasePadding` 在 **UI 线程**被调用，别在里面做网络/磁盘 IO。

### 5.2 RenderPhrase / RenderNote / RenderPhone 字段表

`Render/RenderPhrase.cs`：

| 对象 | 关键字段（行号） | 用途 |
|---|---|---|
| `RenderNote` (`:12-47`) | `lyric, tone, tuning, adjustedTone`、`noteIndex`、`extends`、`position/duration/end`（tick，相对乐句）、`positionMs/durationMs/endMs`（绝对 ms） | 直接映射 SVS 的 note 序列 |
| `RenderPhone` (`:49-177`) | `position/duration/end/leading`（tick）、`positionMs/durationMs/endMs/leadingMs`、`phoneme`、`tone`、`noteIndex`、`tempo/tempos`、`preutterMs/overlapMs/durCorrectionMs`、`resampler`、`flags`、`suffix/suffix2`、`volume/velocity/modulation`、`envelope`、`toneShift`、`oto/oto2`、`hash` | 传统拼接参数；对神经渲染主要用 `phoneme/tone/noteIndex/positionMs` |
| `RenderPhrase` (`:179-222`) | `singer`、`timeAxis`、`position/duration/end/leading`、`*Ms`、`notes[]`、`phones[]`、`pitches[]`（cents，5 tick 一格）、`pitchesBeforeDeviation[]`、`dynamics/gender/breathiness/toneShift/tension/voicing/xsy`、`curves[]`、`preEffectHash`、`hash`、`wavtool`、`Layout` | SVS 输入的主要来源 |
| 音高网格 | `const int pitchInterval = 5`（`:269`）、起点 `pitchStart = position - partPosition - leading`（`:270`） | 即"以 leading 前伸点为 0，每 5 tick 一个样本，单位 1/100 半音" |
| `Layout` | `PhraseLayout(startMs, endMs, leadingMs, estimatedLengthMs)`（`:548-556`） | 由 `renderer.Layout(this)` 决定，供 MixPlanner 摆放 |
| hash | `Hash(bool postEffect)`（`:568-598`），`preEffectHash`/`hash`（`:545-546`） | 渲染缓存的 key，见 §8.2 |

### 5.3 音高曲线与 pitch bend/vibrato

`RenderPhrase` 构造时已经把三层音高叠好（`Render/RenderPhrase.cs:269-366`）：

1. 平铺音符音高 `AdjustedTone*100`；
2. 叠 `vibrato.Evaluate()`（`Pipeline/PhraseSource.cs:84-100` 的 `VibratoSource`，确定性数学）；
3. 叠 `UPitch` 控制点（PitchPoint，`sp` 用三次样条，其它用 `MusicMath.InterpolateShape`）；
4. 叠 `PITD` 曲线（`:444-451`）；
5. 再叠 MOD+（仅传统歌手，`:369-442`）。

⇒ **`phrase.pitches[]` 就是最终的"每 5 tick 一个 cents 值"的绝对音高曲线**，
按 ms 线性插值并转 Hz 即得 SVS 的 `f0`。不需要自己再处理 PB/vibrato。

---

## 6. IRenderer：逐成员语义与最小实现

### 6.1 接口全貌

`Render/IRenderer.cs:94-145`：

```csharp
public interface IRenderer {
    USingerType SingerType { get; }                              // :98  必须是 singer 的类型
    bool SupportsRenderPitch => false;                           // :99  是否从模型反推音高显示
    bool SupportsRealCurve => false;                             // :100 是否回填"真实曲线"
    bool SupportsPhonemeEnvelope => true;                        // :101 是否显示音素包络 UI
    bool SupportsExpression(UExpressionDescriptor descriptor);   // :102 支持哪些表达式
    RenderResult Layout(RenderPhrase phrase);                    // :103 只算几何，不能重活
    (double HeadMs, double TailMs) PhrasePadding(USinger singer, IEnumerable<UPhoneme> phonemes); // :109 默认 (0,0)
    bool ShouldMergePhrases(UProject project, UTrack track, UPhoneme prev, UPhoneme next);        // :115 默认按 padding 判断
    Task<RenderResult> Render(RenderPhrase phrase, Progress progress, int trackNo,
        CancellationTokenSource cancellation, bool isPreRender = false,
        RenderPhraseEvents? renderEvents = null);                // :133 真正的合成
    RenderPitchResult LoadRenderedPitch(RenderPhrase phrase);    // :134 SupportsRenderPitch=false 时不会被调用
    List<RenderRealCurveResult> LoadRenderedRealCurves(RenderPhrase phrase);  // :136 默认空
    void ScheduleRealCurveRefresh(UProject project, UVoicePart part, UCommand command) { } // :137 默认空
    UExpressionDescriptor[] GetSuggestedExpressions(USinger singer, URenderSettings renderSettings); // :138
    string ExpressionGraphSlot => ToString()!;                   // :144 表达式图槽位，默认自身
}
```

`RenderResult`（`IRenderer.cs:18-35`）：

```csharp
class RenderResult {
    float[] samples;            // 44.1kHz 单声道 float；音频第 0 个样本 = (positionMs - leadingMs)
    double leadingMs;           // 前置多少 ms（人声进入乐句前的"抢拍"）
    double positionMs;          // 乐句第一个音素的绝对 ms
    double estimatedLengthMs;   // 渲染前预估总长 = leading + duration + tail
}
```

**摆放语义（很重要，容易错）**：`RenderEngine.PrepareRequests` 用
`offsetMs = layout.positionMs - layout.leadingMs`、`estimatedLengthMs` 建槽
（`Render/RenderEngine.cs:319-325`），`MixPlanner.RegisterPcm` 用同样的偏移放 PCM
（`:384`）。所以 `samples` 必须**从 `positionMs - leadingMs` 开始**，
且长度约等于 `estimatedLengthMs`。

### 6.2 最小实现（照 `SineRenderer` 抄就好）

`Render/SineRenderer.cs:11-105` 是官方给的"最小渲染器"教学样本：没有 singer 数据、
纯合成正弦波，只实现 `SingerType / SupportsExpression / Layout / Render / LoadRenderedPitch /
GetSuggestedExpressions` 六个成员，`Render` 里 `Task.Run` + `progress.Complete` +
`Renderers.ApplyDynamics` 就完事。**我们的 `MurekaRenderer` 与它同构，只是把
`Synthesize()` 换成 HTTP 调用。**

### 6.3 参考实现：DiffSingerRenderer（最接近我们的形态）

`DiffSinger/DiffSingerRenderer.cs` 是"phrase 级神经模型"的标准写法，值得逐段对照：

| 位置 | 做法 | 我们照抄什么 |
|---|---|---|
| `:44-65` | `SingerType`、`SupportsRenderPitch=true`、`SupportsPhonemeEnvelope=false`、`supportedExp` 集合 | 表达式中只保留 `DYN/PITD`（+ 需要的） |
| `:70-82` | `Layout()`：`headMs = frameMs*headFrames`，`estimatedLengthMs = head + duration + tail` | 我们的 head/tail 用固定 ms 常量 |
| `:84-91` | `PhrasePadding()` 用同一套 head/tail | 保持与 Layout 一致，否则乐句合并判断会错 |
| `:97-100` | `ShouldMergePhrases` 受偏好开关控制 + `IRenderer.GapOverlapsPadding` | 建议同样默认关闭（模型看整句，合并会改变上下文） |
| `:102-153` | `Render`：`Task.Run` + `lock(lockObj)` + 取消检查 + **wav 磁盘缓存命中就读** + `ApplyDynamics` | **核心模板** |
| `:126-144` | 缓存文件名 `ds-{phrase.hash:x16}-depth{...}-steps{...}.wav`，`phrase.AddCacheFile(wavPath)`，命中反序列化 wav | 我们必须加（否则每次播放都打服务端，见 §8.3） |
| `:529-533` | 模型采样率 ≠ 44100 时用 `NWaves.Operations.Operation.Resample` | 24k → 44.1k |
| `:138-140` | 失败抛 `MessageCustomizableException` → 引擎统一弹错误 | 错误可读性 |

其它两个可参考的：
- **HTTP 型**：`Voicevox/VoicevoxRenderer.cs:57-140`（`wavPath` 缓存 `:71-74`、
  `VoicevoxClient.Inst.SendRequest` `:120-121`、`lock(lockObj)` `:40,59`），客户端见
  `Voicevox/VoicevoxClient.cs:19`（静态 `HttpClient` + `SocketsHttpHandler`）。
- **外部进程 + 服务器型**：`Enunu/EnunuRenderer.cs:84-124`（磁盘缓存 `:98`、工作目录文件
  `EnunuPaths` `:40-49`、`lock` 串行 `:52`、`ShouldMergePhrases` 按 tick 间隙 `:71-73`）。

### 6.4 引擎对渲染器的调用约定（必须遵守）

| 约定 | 证据 |
|---|---|
| `Render` 返回 `Task`，必须 `Task.Run` 到线程池（引擎会 `.Wait()`） | `RenderEngine.cs:379-380` |
| `cancellation.IsCancellationRequested` 要检查，且**在长操作内部**也要检查（引擎只在乐句边界检查） | `RenderEngine.cs:364-367`、`DiffSingerRenderer.cs:108-110` |
| `progress.Complete(n, info)`：`n` 是已完成音素数，`Progress` 由 `Sum(phones.Length)` 构造 | `RenderEngine.cs:357`、`Progress.cs`=`RenderEngine.cs:13-73` |
| 渲染器实例是全局共享的，per-singer 状态放 `USinger` 或渲染器内部字典（要加锁） | `Renderers.cs:84-93` |
| 同一次渲染 pass 内乐句**串行**渲染；但播放 pass 与预渲染 pass 可能短暂并发（前者取消后者） | `RenderEngine.cs:364-449`、`:120-127`（`Interlocked.Exchange` 取消旧 pass） |
| 失败抛异常即可，引擎有统一错误对话框（含 `DllNotFoundException`/`ResamplerFailedException` 特判） | `RenderEngine.cs:197-216` |
| 渲完要 `Renderers.ApplyDynamics(phrase, result)`（`DYN` 曲线） | `DiffSingerRenderer.cs:145-147` |

---

## 7. 渲染器注册与选择链

### 7.1 选择链（没有 renderers.yaml！）

旧版 OpenUtau 有 `RendersConfig`/`renderers.yaml`；**这一版没有**。选择链是：

```
ustx 里 track.renderer (string)
  → UTrack.AfterLoad / URenderSettings.Validate  (Ustx/UTrack.cs:258-289, :20-61)
      - 空 → Renderers.GetDefaultRenderer(singer.SingerType)              UTrack.cs:32-34
      - 否则 → Renderers.GetOrCreate(renderer)（按 renderer id 缓存单例）  UTrack.cs:35-37
      - 传统类型还要解析 resampler/wavtool                                UTrack.cs:38-60
  → track.RendererSettings.Renderer (IRenderer 实例, [YamlIgnore])
```

- 渲染器 id 常量表：`Render/Renderers.cs:11-18`（`CLASSIC/WORLDLINE-R*/ENUNU/VOGEN/DIFFSINGER/VOICEVOX`）。
- 每个歌手类型允许的渲染器数组：`Renderers.cs:20-42`；默认渲染器：`:48-54`。
  Classic 类型会读 `Preferences.Default.DefaultRenderer`（`Util/Preferences.cs:188`），
  其它类型一律用支持列表第 0 个。
- `Preferences` 里与渲染相关的还有：`NumRenderThreads`(`:187`)、`MergePhrasesSec`(`:192`)、
  `SkipRenderingMutedTracks`(`:212`)、`PlaySineWhenNoSinger`(`:244`)、
  `DefaultResamplers`/`DefaultWavtools`(`:256-257`)。
- 没有渲染器时的兜底：`SineRenderer`（当歌手缺失且偏好开启，`Render/SineRenderer.cs:29-35`）。
- UI 渲染器下拉：`ViewModels/TrackHeaderViewModel.cs:336`（`GetSupportedRenderers`）。

### 7.2 注册一个渲染器 id 需要改哪几处

`Render/Renderers.cs` 内 **3 处**：

1. `?:11-18` 加 `public const string MUREKA = "MUREKA";`
2. `GetSupportedRenderers` (`:27-42`) 加一个 `USingerType.Mureka` → `new[]{ MUREKA }` 的分支 +
   静态数组 `murekaRenderers`（`:25` 附近）。
3. `CreateRenderer` (`:62-82`) 加 `else if (renderer == MUREKA) return new Mureka.MurekaRenderer();`

### 7.3 新增歌手类型需要改哪几处

`OpenUtau.Core/Ustx/USinger.cs`：

1. `USingerType` 枚举 `:186`：`[Flags]` 但实际按等值比较使用，现有值 `Classic=0x1, Enunu=0x2,
   Vogen=0x4, DiffSinger=0x5, Voicevox=0x6`（后两个已经和前面的位重叠，是通过 `SingerType` 当作
   不透明标签在用）。**建议取 `Mureka = 0x8`**（不被占用）。
2. `SingerTypeUtils.SingerTypeNames` (`:189-194`) 加 `{USingerType.Mureka, "mureka"}`（显示名）；
   注意 `Vogen` 当前就不在表里，UI 会 fallback 到 `type.ToString()`（`SingerFlyoutViewModel.cs:213`）。
3. `SingerTypeUtils.SingerTypeFromName` (`:196-201`) 加 `{"mureka", USingerType.Mureka}`
   —— 这张表同时被 `character.yaml` 的 `singer_type` 校验使用（`Classic/VoicebankConfig.cs:13-15,45-47`）。

`OpenUtau.Core/Classic/ClassicSingerLoader.cs:8-19` 的 `AdjustSingerType` 加一个 case
→ `new Core.Mureka.MurekaSinger(v)`。**不需要动 `SingerManager`**：它已经把
`ClassicSingerLoader.FindAllSingers()` 全量收进来（`SingerManager.cs:28-60`）。

UI 三处（不改也能跑，但用户看不到/装不了）：
- `OpenUtau/ViewModels/SingerFlyoutViewModel.cs:113-114`（`TypeOrder` 筛选 chip 列表）；
- `OpenUtau/ViewModels/SingerSetupViewModel.cs:34`（`SingerTypes = { "utau","enunu","diffsinger" }` 安装下拉）；
- `OpenUtau/ViewModels/SingersViewModel.cs:101`（哪些歌手类型显示 "Edit character.yaml" 菜单）。

依赖包提示：`OpenUtau.Core/PackageRequirements.cs:19-25` 的 `For(URenderSettings)` switch，
让 OpenUtau 在我们缺 `svs_serve.exe` 时弹出装依赖（`MainWindow.axaml.cs:2244` 调用）。

---

## 8. 渲染引擎：线程、串行、取消、缓存

### 8.1 三个入口

`Render/RenderEngine.cs`：

| 入口 | 场景 | 是否等全部渲完 |
|---|---|---|
| `RenderMixdown(..., wait:false/true, planner)` `:120-225` | 播放（流式，边渲边播）/ 导出混音（wait=true） | 播放不等 |
| `RenderTracks(...)` `:228-261` | 分轨导出 | 同步 |
| `PreRenderProject(...)` `:264-290` | 编辑后空闲时的后台预渲染（`Thread.Sleep(200)` 后启动） | 不等 |

- 每次 `RenderMixdown/RenderTracks/PreRenderProject` 都先取消上一个 pass
  （`Interlocked.Exchange` + `Cancel()`，`:122-127, 230-234, 265-270`）。
- 播放由 `PlaybackManager` 驱动：导出走 `PlaybackManager.RenderMixdown`（`:554-578`）/
  `RenderToFiles`（`:581-612`），内部都是 `Task.Run` + `new RenderEngine(...)`。

### 8.2 渲染 pass 内部：**串行**

`RenderEngine.PrepareRequests()` `:292-328`：
- `part.WaitPhraseSource(10s)` 等 phrase 构建落定（`:303-305`）；
- 对每个乐句调一次 `renderer.Layout()` 拿 `offsetMs/estimatedLengthMs`（`:319-325`）；
- **注意：`Layout` 在渲染线程被调用，每个 pass 对每个乐句调一次，必须廉价、不可阻塞。**

`RenderEngine.RenderRequests()` `:330-453`：

```csharp
foreach (var tuple in tupleArray) {                     // :364  逐乐句
    if (cancellation.IsCancellationRequested) break;    // :365-367
    ...
    var task = phrase.renderer.Render(phrase, progress, request.trackNo, cancellation, true, renderEvents);
    task.Wait();                                        // :379-380  ← 串行：一个乐句渲完才下一个
    planner.RegisterPcm(request.part, phrase.hash, tuple.offsetMs, tuple.estimatedLengthMs, 1, task.Result.samples);
    ...
}
```

- **乐句之间串行**（`task.Wait()`），不是并行。所以"服务端串行合成"和引擎节奏天然匹配。
- 唯一并行的地方在渲染器内部：`ClassicRenderer.RenderInternal` 用
  `Parallel.ForEach(MaxDegreeOfParallelism = Preferences.Default.NumRenderThreads)` 逐音素并行
  （`Classic/ClassicRenderer.cs:70-79`）。神经渲染器（DiffSinger/Voicevox/Enunu）都用
  `lock(lockObj)` 反其道而行，全局串行（`DiffSingerRenderer.cs:42,104`、`VoicevoxRenderer.cs:40,59`、
  `EnunuRenderer.cs:52,86`）。
- 每渲完一个乐句都会 `PhraseRenderStateNotification` / `PartRenderedNotification` / `WaveformRefresh`
  （`:431-447`），UI 的波形是**渐进出现**的。

### 8.3 缓存：三层，别搞混

| 层 | 机制 | 位置 |
|---|---|---|
| ① 乐句内容 hash | `RenderPhrase.hash` = XXH64(singer.Id, renderer.ToString(), wavtool, **timeAxis.Timestamp**, 每个 `RenderPhone.hash`, 各曲线数组) | `Render/RenderPhrase.cs:545-546, 568-598`；`RenderPhone.Hash` `:145-176` |
| ② 渲染器自己的磁盘缓存 | 渲染器把 wav 写到 `PathManager.Inst.CachePath`，文件名含 hash，`File.Exists` 命中就直接读；`phrase.AddCacheFile(path)` 登记，乐句被删/改时 `DeleteCacheFiles()` 清理 | DiffSinger `:126-144`、Voicevox `:71-74`、Enunu `:98`、Classic `:112-123`；`RenderPhrase.cs:630-657`；`PathManager.cs:137-158` |
| ③ MixPlanner 内容寻址 PCM | `(part, phraseHash)` → PCM 放置，供播放/波形显示/DAW 提取；**不参与"是否重渲"的决策** | `SignalChain/MixPlanner.cs:306-317`（`TryGetPhrasePcm`）、`RegisterPcm`（`:159-172`）、`RenderView.cs:93-116` |

**关键结论（性能设计的前提）**：渲染 pass **不会因为 hash 没变就跳过渲染器**
——`GetRenderRequest()` 返回 `renderPhrases.ToArray()` 全量（`Ustx/UPart.cs:416-425`），
`RenderRequests` 对每个乐句都调 `renderer.Render`。**所以渲染器必须自己实现第 ② 层磁盘缓存**，
否则每次播放/每次预渲染都会重新打模型或打服务端。（DiffSinger 的缓存命中路径就是为此存在。）

缓存失效语义（由 hash 内容决定）：

- 改音符/歌词/歌词内音素/表达式 → 相关 `RenderPhone.hash` 变 → 相关乐句 hash 变；
- 改音高/颤音/PB → `pitches[]` 进 postEffect hash → 相关乐句 hash 变；
- 改 BPM/拍号 → `TimeAxis.BuildSegments()` 刷新 `Timestamp` → **全工程 hash 变**（`:57`）；
- 普通音符编辑命令都带 `SkipTiming = true`（`Commands/NoteCommands.cs:11`、`PartCommands.cs:9`、
  `TrackCommands.cs:11`…），所以时间轴不会每次编辑都重建（`UProject.Validate` `:206-211`），
  缓存不会被无谓清空。
- 若我们的渲染还有 hash 之外的参数（steps/cfg/seed），**必须像 DiffSinger 那样写进文件名**
  （`DiffSingerRenderer.cs:126`：`ds-{hash}-depth…-steps….wav`），否则调参数后读到旧缓存。

### 8.4 UI 线程 vs 后台线程：渲染器代码会在哪些线程跑

| 成员 | 调用线程 | 要求 |
|---|---|---|
| `SingerType` / `SupportsExpression` / `ExpressionGraphSlot` | UI 线程，非常频繁（`UTrack.GetSupportedExps` `:144-157`） | 纯查表 |
| `GetSuggestedExpressions` | UI 线程（`ViewModels/ExpressionsViewModel.cs:312-316`） | 不发 IO |
| `ShouldMergePhrases` / `PhrasePadding` | **UI 线程**（`PhraseSource.FromPart` `:571`） | O(1)，不加锁 |
| `Layout` | 渲染线程（`RenderEngine.PrepareRequests` `:322`） | 廉价，不阻塞 |
| `Render` | 渲染线程（`Task.Run` 内） | 可阻塞；**自身再 `Task.Run`**（引擎会 `Wait()`） |
| `LoadRenderedPitch` | UI 线程（音高显示，`Editing/NoteBatchEdits.cs:487-525`；`SupportsRenderPitch=false` 时直接跳过） | 可返回 null |
| `FreeMemory`（singer） | UI 线程（`SingerManager.ReleaseSingersNotInUse` `:127-145`） | 释放句柄/进程前确保没在 Render |

**`FreeMemory` 是我们需要特别注意的点**：OpenUtau 会在歌手不再被任何轨道使用时调用
`singer.FreeMemory()`（`Ustx/USinger.cs:324-331` 注释、`SingerManager.cs:127-145`）。
如果方案 A 把 `svs` handle 放在 singer 上，这里要 `svs_close`；如果是方案 B 的常驻服务，
这里什么都不用做（进程全局常驻），反而更省事。

---

## 9. 导出路径

导出**完全复用同一个 `IRenderer.Render`**，不需要任何额外实现：

- 混音导出：`PlaybackManager.RenderMixdown` `:554-578`
  → `RenderEngine.RenderMixdown(wait:true, applyMixFx:true, throwaway planner)` → `ExportAdapter`
  → `WaveFileWriter.CreateWaveFile16`（44.1k 16bit wav）。
- 分轨导出：`PlaybackManager.RenderToFiles` `:581-612` → `RenderEngine.RenderTracks`（逐轨同步渲染）。
- 导出范围：`ExportRangeMs` `:614-619`（按 tick 起点/终点换算 ms）。

⇒ 只要渲染器在播放/预渲染里能出声，导出就自动正确（包括 `DYN`、轨道音量、声像、MixFx）。
**但要注意采样率：导出是 44.1k（`WaveFileWriter` + `SampleSlot` 的 44100 假设），
所以渲染器必须返回 44.1k float[]，不能把 24k 直接丢进去。**

---

## 10. 扩展点盘点：什么能插件化，什么不能

| 扩展点 | 机制 | 能否第三方 | 证据 |
|---|---|---|---|
| 音素器（C# DLL） | `Data/Plugins/**/*.dll` 被 `Assembly.LoadFile` 扫描，`Phonemizer` 子类自动注册 | ✅ 可不改 core | `DocManager.cs:120-159`（`:142` 加载、`:144-145` 注册音素器） |
| 音素器（JS） | oudep 包 + `loader: JsPhonemizer` | ✅ | `Js/JsPhonemizerFactory.cs:12-40`、`ThemeLoader.cs:29` |
| 批量编辑插件 | `BatchEdit` 子类，同一扫描流程 | ✅ | `DocManager.cs:147-153`（`ExternalBatchEditTypes`） |
| 主题 | oudep `loader: ThemeLoader` | ✅ | `ThemeLoader.cs:28,58-77` |
| 传统 resampler（UTAU 协议） | `Data/Resamplers/**` 里的 exe/bat，按 UTAU 13 参数协议调用 | ✅ 完全不改 core | `Classic/ToolsManager.cs:71-101`、`Classic/ExeResampler.cs:97-119` |
| 传统 wavtool | `Data/Wavtools/**` | ✅ | `ToolsManager.cs:103-126` |
| **渲染器 `IRenderer`** | 硬编码 `switch`，没有反射/loader | ❌ **必须改 core** | `Renderers.cs:62-82` |
| **歌手类型 `USingerType`** | 编译进 core 的 enum + 两张字典 + loader switch | ❌ **必须改 core** | `USinger.cs:186-203`、`ClassicSingerLoader.cs:8-19` |
| 歌手包（数据） | `Singers/<id>/character.txt` + `character.yaml`（`singer_type`） | ✅ 数据级可装 | `Classic/VoicebankLoader.cs:79-117` |
| 依赖包（模型/二进制） | oudep 包解压到 `Data/Dependencies/<id>` | ✅ | `PackageManager.cs:64-120`、`Analysis/GameGgmlBackend.cs:80-118` |

> 顺带一个对方案 A 有用的先例：OpenUtau 已经用 `LibraryLoader` 从依赖包目录加载原生
> `win-x64/<lib>.dll` 并 `LoadLibrary` + `GetProcAddress`（`Util/LibraryLoader.cs:12-54`），
> 以及 `Process.Start` 起常驻 native CLI 并用 stdin/stdout 协议通信
> （`Analysis/GameGgmlBackend.cs:12-28,160-200`）。这两个正是方案 A / B 的参考骨架。

---

## 11. 三个接入方案与对比

### 方案 A：新 `IRenderer`（C#）+ P/Invoke `svs_capi.dll`

- 渲染器在 `Render` 里把 `RenderPhrase` 写成 target meta JSON，`svs_synthesize(handle, json)`
  同步调用，读 output wav，转 44.1k 返回。
- handle 生命周期挂在 `MurekaSinger` 上，`FreeMemory()` 里 `svs_close`。
- 优点：无 HTTP 开销、无端口、无额外进程；延迟最低；调试时栈完整。
- 缺点：
  - **GPU/Vulkan 崩溃会带走整个 DAW 进程**（我们的 ggml 后端是 native，风险真实存在）；
  - 一个 handle 单 GPU 上下文，`svs/v1` 契约明确"同一 handle 串行"（`docs/API.md:114-116,299`），
    多轨/多文档只能串行或开多 handle（显存翻倍）；
  - 原生 DLL 需按 OpenUtau 的发布形态分发（`win-x64`、`net10.0`/R2R、x64）；
  - 进程内异常/超时无法"杀掉重来"，只能重启 DAW。
- 许可证：MIT（见 §11.4）下完全可行；MPL-2.0 的 svs 源码以独立 DLL 形式链接/分发不传染。

### 方案 B：新 `IRenderer`（C#）+ 常驻 `svs_serve`（本地 HTTP）——**推荐**

- 渲染器把请求写成文件（或未来扩展 inline 字段），`POST /v1/synthesize`，读回 wav。
- 服务进程由 OpenUtau 管理：lazy start（首次渲染时 `Process.Start`），像
  `GameGgmlBackend.ResolveCliPath/IsInstalled` 那样从 `Data/Dependencies/mureka-svs/` 找
  `svs_serve.exe`，并 `GET /v1/health` 做能力协商（`docs/API.md:144-158`）。
- 优点：
  - **崩溃隔离**：服务挂了重启即可，DAW 不受影响；
  - 模型只加载一次（`docs/API.md:299-302`：每进程加载要重付 ~3.3s）；
  - 多轨/多文档共享一个 GPU 上下文，天然匹配 OpenUtau"乐句串行"的节奏（§8.2）；
  - 可用 curl / Python 单独回归渲染器输出，**CI 里可以用假服务（固定 wav）测整条 C# 映射链**，
    不需要 GPU——这对我们的测试体系极重要；
  - 服务可独立升级/复用到其他宿主（VST、DAW、Web）。
- 缺点：
  - 多一个进程要管（端口占用、残留进程、防火墙）；
  - 请求是**路径式**的（`docs/API.md:212-226`），需要处理 root 沙箱（见下）；
  - 比 A 多一次文件 IO + HTTP 往返（本地 TCP ~ms 级，可忽略，相比几秒推理）。

**root 沙箱怎么解**（这是 B 唯一的实际工程点）：
`svs_serve` 默认只允许 `root` 下的相对路径，绝对路径要 `allow_absolute`（`docs/API.md:287-295`）。
而 OpenUtau 的 `CachePath` 与 `SingersPath` 都在 `DataPath` 下
（`PathManager.cs:60,81,87,89`）——**把服务 `--root <DataPath>` 即可同时覆盖 prompt（在 Singers 下）
与 target meta/output（在 Cache 下）**。若用户把歌手装在 `AdditionalSingersPath`（可为任意盘符，
`PathManager.cs:82,100-109`），则在 singer 加载时把 prompt wav+meta 复制进
`Cache/mureka/prompt-<singerId>/` 一次即可（几百 KB），避免开 `allow_absolute`。
输出 wav 直接写 `Cache/mureka-{hash}.wav`——正好就是 §8.3 第 ② 层缓存，一举两得。

### 方案 C：伪装成 UTAU 外部 resampler（零改动 / 不 fork）

- 把 Mureka 包成一个 `Data/Resamplers/mureka-svs.exe`（实现 UTAU resampler 13 参数协议，
  协议细节见 `docs/phase2/research-hifisampler.md` §1.1 与 `Classic/ExeResampler.cs:97-119`），
  再做一个"歌手包"：`character.yaml` 默认 `singer_type: utau`、`oto.ini` 的每个 alias
  指向一个哑 wav，并用一个**音素器插件**（§10，可不改 core）让每个音符输出 1 个音素
  （音素名 = target alias = SVS 音节 token）。
- 渲染链：`ClassicRenderer` 逐音素调我们的 exe（`ClassicRenderer.cs:104-141`），我们忽略
  `inputTemp` 音频，用 `tone` + `durRequired` + `pitches`（base64，5 tick 一格的相对 cents）
  拼一个单 note score 调服务端，写出 wav；随后 `SharpWavtool`/外部 wavtool 按包络拼接。
- 优点：**零 OpenUtau 改动**，几天内能听到声音；UTAU 生态内也能直接用；分发最简单。
- 缺点（决定性的）：
  - **粒度是音素不是乐句**。SoulX-Singer 的 score 是"音节级 token + 每 note 时长"
    （`src/svs/conditioning.h:17-31`、`conditioning.cpp:183-215`），我们的音素器虽然能
    做到"1 音符 = 1 音素 = 1 音节 token"，但 resampler 一次只看到一个音素，
    **模型看不到相邻音符的上下文**——乐句连贯性、句间呼吸、跨音节的音高过渡全丢；
  - 每个音素一次进程 + 一次推理，缓存粒度是 note 级（`ResamplerItem.hash` `:144-181`），
    GPU 调用次数是方案 B 的 N 倍；
  - 传统拼接的 preutter/overlap/包络/交叉淡化都在模型输出之后叠加，等于给神经音频再套一层
    UTAU 拼接痕迹；
  - 无法用 OpenUtau 的 `LoadRenderedPitch`/表达式图等高级功能。
- 结论：**只作为 P0 冒烟验证/临时演示**，不作为产品路径。

### 11.4 对比表

| 维度 | A：fork + P/Invoke | **B：fork + 常驻 HTTP（推荐）** | C：外部 resampler |
|---|---|---|---|
| OpenUtau 改动 | 必须 fork，~6 处 + 4 新文件 | 必须 fork，同上（共用同一渲染器） | **0 改动** |
| 崩溃隔离 | ❌ 拖垮 DAW | ✅ 服务可重启 | ✅ 每次都新进程 |
| 模型加载次数 | 每 singer 1 次（或每 handle） | 全局 1 次 | **每次调用 1 次**（~3.3s/次，不可接受） |
| GPU 上下文 | 每 handle 一个 | 全局一个（串行） | 全局一个（串行） |
| 延迟/单乐句 | 最低 | +1 次本地往返 + 2 次文件 IO | 最高（进程启动） |
| 上下文完整性 | ✅ 乐句级 | ✅ 乐句级 | ❌ 单音素级 |
| 缓存层 | 我们自己写 wav 缓存 | 同左（输出文件就是缓存） | OpenUtau note 级 resampler 缓存 |
| CI 可测性 | 需要 GPU/模型 | ✅ 假服务即可测全链路 | 需要模型 |
| 分发 | fork 构建 + 原生 DLL | fork 构建 + oudep 包（服务+模型） | 只需放 exe + 歌手包 |
| 许可证 | MIT 下 OK（MPL 独立进程/DLL 不传染） | 同左 | 同左 |
| 与引擎串行节奏 | 匹配（要加锁） | 匹配（服务端串行） | 匹配（但调用次数爆炸） |
| 建议 | P2 的"低延迟后端"，同接口切换 | **P1 主路径** | P0 冒烟 |

### 11.5 推荐

**方案 B 为产品路径，A 作为同一 `MurekaRenderer` 内的可切换后端（`config.backend: "http" |
"capi"`），C 只用于不 fork 的临时试验。** 渲染器接口层面对三者无感——这正是接入点选对了的标志。

### 11.6 许可证（结论：可以 fork、可以闭源宿主、可以外挂进程）

- **OpenUtau 本体是 MIT**（`LICENSE.txt:1-21`，Copyright (c) 2014 StAkira）：允许修改、再分发、
  闭源分发，唯一义务是在副本/实质部分中保留版权与许可声明。⇒ fork、只发二进制、商业分发都可行。
- **本项目的 svs 运行时代码带 SPDX `MPL-2.0` 头**（`src/svs/conditioning.h:1`）：文件级 copyleft。
  - 以**独立进程**（`svs_serve.exe`）或**独立动态库**（`svs_capi.dll`）被 OpenUtau 调用：
    OpenUtau/fork 不会因此变成 MPL 派生作品（MIT 与 MPL 兼容），只需继续按 MPL 公开 svs 文件本身的修改。
  - 若把 svs 源码**复制进** OpenUtau 的 fork（方案 A 的另一种形态），这些文件仍需公开源码——
    所以更推荐保持"独立 DLL/进程"，不要复制源码进 C# 工程。
- **第三方 NuGet 依赖**以宽松许可为主（`OpenUtau.Core/OpenUtau.Core.csproj:18-82` 的 41 条
  PackageReference：NAudio、Microsoft.ML.OnnxRuntime、Avalonia 系、YamlDotNet、NWaves、FftFlat、
  SharpCompress、SDL3-CS、Jint 等）。我们的渲染器只新增 `System.Net.Http`（BCL）+ 自己的代码，
  不引入新依赖；音素器若做成独立 DLL，可能引入 `csharp-pinyin`（core 已在用，见
  `OpenUtau.Core.csproj` 的 `csharp-pinyin` 包）。
  *（每个包的许可文本未逐一到 NuGet 核实，标"未验证"；若要商业分发 fork，建议做一次依赖许可扫描。）*
- **歌手包**（prompt 音频、模型权重、`phone_set.json`）是我们自己的资产，与 OpenUtau 许可无关。

---

## 12. 最小接口清单（文件级改动列表）

### 12.1 新文件

#### ① `OpenUtau.Core/Mureka/MurekaSinger.cs`（~150 行，照抄 `DiffSingerSinger`）

```csharp
namespace OpenUtau.Core.Mureka;
class MurekaSinger : USinger {
    public override string Id => voicebank.Id;
    public override USingerType SingerType => USingerType.Mureka;
    public override IList<UOto> Otos => otos;                 // phone_set 里每个符号一个 UOto.OfDummy
    public override IList<USubbank> Subbanks => subbanks;     // 至少一个空 USubbank（UTrack.Validate 会枚举）
    public override string DefaultPhonemizer => voicebank.DefaultPhonemizer;
    public MurekaConfig Config { get; }                       // mureka.yaml 反序列化
    // 关键：永远返回 dummy，否则 UPhoneme.ValidateOto 会把音素标 Error
    public override bool TryGetOto(string phoneme, out UOto oto) { oto = UOto.OfDummy(phoneme); return true; }
    public override void FreeMemory() { /* 方案 A：关闭 handle；方案 B：空 */ }
}
```

要点（全部有先例）：`DiffSinger/DiffSingerSinger.cs:15-46`（属性转发）、`:147-168`（dummy oto）、
`:287-304`（`FreeMemory`）、`:65`（`SessionLock`）。
构造函数里读 `mureka.yaml`（模型路径、prompt wav/meta、服务端口、head/tail、`phone_set.json`），
并像 `VoicebankLoader.LoadInfo`（`Classic/VoicebankLoader.cs:79-117`）那样对缺文件记 `Errors`。

#### ② `OpenUtau.Core/Mureka/MurekaConfig.cs`（~40 行）

`singer 包`里的 `mureka.yaml`，YamlDotNet 反序列化（照 `DiffSinger/DiffSingerConfig.cs`）：

```yaml
# Singers/Mureka-ZH/mureka.yaml
model: svs-f16.gguf
phoneset: phone_set.json
prompt_audio: prompt_24k.wav
prompt_meta: prompt_meta.json
server: ../../Dependencies/mureka-svs/svs_serve.exe   # 或由 PackageRequirements 解析
port: 7701
backend: http            # http | capi
steps: 32
cfg: 3.0
seed: 2026
head_ms: 40              # 与 Layout/PhrasePadding 共用
tail_ms: 80
```

#### ③ `OpenUtau.Core/Mureka/MurekaRenderer.cs`（**核心，~250 行**）

骨架（关键点全部标注，直接可抄）：

```csharp
public class MurekaRenderer : IRenderer {
    static readonly HashSet<string> supportedExp = new() {
        Format.Ustx.DYN, Format.Ustx.PITD,             // DYN 由 ApplyDynamics 免费处理；PITD 已并入 pitches
    };
    static readonly object lockObj = new object();      // 全局串行（DiffSinger.cs:42 先例）

    public USingerType SingerType => USingerType.Mureka;             // :98
    public bool SupportsRenderPitch => false;                       // 不反推音高显示，先不做
    public bool SupportsPhonemeEnvelope => false;                   // 神经渲染，无 oto 包络 UI
    public bool SupportsExpression(UExpressionDescriptor d) => supportedExp.Contains(d.abbr);

    MurekaSinger S(RenderPhrase p) => (MurekaSinger)p.singer;       // 单例渲染器不可存状态

    public (double HeadMs, double TailMs) PhrasePadding(USinger singer, IEnumerable<UPhoneme> ps)
        => singer is MurekaSinger s ? (s.Config.HeadMs, s.Config.TailMs) : (0, 0);   // :109

    public bool ShouldMergePhrases(UProject p, UTrack t, UPhoneme prev, UPhoneme next)
        => Preferences.Default.MurekaMergeNearbyPhrases && IRenderer.GapOverlapsPadding(this, t, prev, next);

    public RenderResult Layout(RenderPhrase phrase) {               // :103 只算几何
        var s = S(phrase);
        double head = s.Config.HeadMs, tail = s.Config.TailMs;
        return new RenderResult {
            leadingMs = head,
            positionMs = phrase.positionMs,
            estimatedLengthMs = head + phrase.durationMs + tail,     // §13.5 要量化到 20ms 网格
        };
    }

    public Task<RenderResult> Render(RenderPhrase phrase, Progress progress, int trackNo,
            CancellationTokenSource cancellation, bool isPreRender = false,
            RenderPhraseEvents? renderEvents = null) => Task.Run(() => {   // :133 必须 Task.Run
        lock (lockObj) {                                                   // 全局串行
            if (cancellation.IsCancellationRequested) return new RenderResult();
            var s = S(phrase);
            var result = Layout(phrase);
            string wavPath = Path.Join(PathManager.Inst.CachePath,
                $"mur-{phrase.hash:x16}-s{s.Config.Steps}-c{s.Config.Cfg:f1}.wav");   // 参数进文件名！
            phrase.AddCacheFile(wavPath);                                 // 让乐句删除时能清理缓存
            if (File.Exists(wavPath)) { LoadWav(wavPath, result); progress.Complete(phrase.phones.Length, info); return result; }
            var metaPath = WriteTargetMeta(phrase, s, result);            // §13
            MurekaClient.Inst.Synthesize(s, metaPath, wavPath, cancellation.Token);   // HTTP / P/Invoke
            LoadWav(wavPath, result);                                     // NAudio 读 + 重采样到 44.1k
            result.samples = FitToLength(result.samples, result.estimatedLengthMs);   // 裁剪/补零，见 §13.5
            Renderers.ApplyDynamics(phrase, result);                      // DYN
            progress.Complete(phrase.phones.Length, $"Track {trackNo+1}: MUREKA ...");
            return result;
        }
    });

    public RenderPitchResult LoadRenderedPitch(RenderPhrase phrase) => null;   // :134 SupportsRenderPitch=false
    public UExpressionDescriptor[] GetSuggestedExpressions(USinger singer, URenderSettings rs) => new[] {
        /* 可选：把 steps/cfg 也暴露成曲线/flag，先不做 */ };
    public override string ToString() => Renderers.MUREKA;             // hash 里会写这个
}
```

#### ④ `OpenUtau.Core/Mureka/MurekaClient.cs`（~150 行）

- 方案 B：静态 `HttpClient`（照 `Voicevox/VoicevoxClient.cs:19`），
  `StartServerIfNeeded()`（照 `GameGgmlBackend.ResolveCliPath/IsInstalled/Process.Start`
  `Analysis/GameGgmlBackend.cs:80-118,160-200`），`GET /v1/health`，
  `POST /v1/synthesize`（`Accept: application/json`），`cancellation.Token` 传给 `HttpClient.SendAsync`；
  503 busy 时短暂退避重试（`docs/API.md:142`）。
- 方案 A：`[DllImport("svs_capi")]` + `svs_open/svs_synthesize/svs_free_string`，
  handle 由 singer 持有（`[DllImport]` 的加载路径照 `Util/LibraryLoader.cs:12-54` 的思路，
  或直接把 DLL 放 `Data/Dependencies/mureka-svs/` 并 `SetDllDirectory`）。
- 无论哪种，**错误统一抛 `MessageCustomizableException`**（引擎会弹可翻译错误，`RenderEngine.cs:203-213`）。

#### ⑤ `OpenUtau.Plugin.Builtin/MurekaPhonemizer.cs`（~150 行）

```csharp
[Phonemizer("Mureka ZH", "ZH MUREKA", "Mureka-Sampler", "ZH")]
public class MurekaPhonemizer : Phonemizer {
    public override void SetSinger(USinger singer) { /* 校验 singer 是 MurekaSinger，加载 phone_set */ }
    public override Result Process(Note[] notes, Note? prev, Note? next,
                                   Note? prevNeighbour, Note? nextNeighbour, Note[] prevs) {
        string lyric = notes[0].lyric.Trim();
        if (IsRest(lyric)) return new Result { phonemes = Array.Empty<Phoneme>() };   // 休止符不发音素
        string token = ToSvsToken(lyric);        // 汉字→pinyin+tone→"zh_zhi3"；已在 phone_set 校验
        return new Result { phonemes = new[] { new Phoneme { phoneme = token, position = 0 } } };
    }
}
```

- 每个音符 **1 个音素**，`position = 0` → `UPhoneme.Duration` 自动等于音符时长（§4.1）。
- 汉字→拼音可复用 `OpenUtau.Core/BaseChinesePhonemizer.cs:22-39` 的 `Romanize`
  （但它在 `OpenUtau.Core` 里，`OpenUtau.Plugin.Builtin` 可以引用 core；
  如果做成**独立 DLL 插件**，就自己引 `csharp-pinyin` NuGet，或用 `Util` 里的 pinyin）。
- 声调：pinyin 输出带数字（`zhi3`），与 `phone_set.json` 的 `zh_zhi3` 拼接规则要按官方
  `phone_set.json` 实际符号来定（`build/ref2/phone_set.json` 是 `<PAD> <SP> <AP> … en_AA0 …
  zh_zhi3 …` 的扁平数组，共 2820 个；`src/svs/conditioning.cpp:148-170` 解析为 symbol→id）。
- **如果不想 fork `OpenUtau.Plugin.Builtin`**：音素器可做成独立 DLL 丢进
  `Data/Plugins/`（§10 第一条），OpenUtau 启动时反射注册，完全不用改 core。**推荐这样拆**：
  音素器跟进阶无关的"数据映射"，独立版本迭代；渲染器才需要 fork。

### 12.2 现有文件改动（逐行级）

| 文件 | 改动 | 参考行 |
|---|---|---|
| `OpenUtau.Core/Ustx/USinger.cs` | enum 加 `Mureka = 0x8`；`SingerTypeNames`/`SingerTypeFromName` 各加一行 | `:186`、`:189-203` |
| `OpenUtau.Core/Render/Renderers.cs` | 常量 `MUREKA`；`GetSupportedRenderers` 分支；`CreateRenderer` 分支 | `:11-18`、`:20-42`、`:62-82` |
| `OpenUtau.Core/Classic/ClassicSingerLoader.cs` | `AdjustSingerType` 加 case | `:8-19` |
| `OpenUtau.Core/PackageRequirements.cs` | `For()` 加 `Renderers.MUREKA => [MurekaPackageId]` | `:11-25` |
| `OpenUtau/ViewModels/SingerFlyoutViewModel.cs` | `TypeOrder` 加 `USingerType.Mureka` | `:113-114` |
| `OpenUtau/ViewModels/SingerSetupViewModel.cs` | `SingerTypes` 加 `"mureka"` | `:34` |
| `OpenUtau/ViewModels/SingersViewModel.cs` | 需要的话加编辑菜单条件 | `:101` |
| （可选）`OpenUtau.Core/Util/Preferences.cs` | `MurekaMergeNearbyPhrases`、`MurekaSteps` 等偏好项 | `:187-212` 附近 |

**不需要改的**（省掉大量工作量，这点值得强调）：
播放/预渲染/导出/混音/撤销重做/工程存档/波形显示/表达式图/音高曲线显示/缓存清理/
多轨/静音/音量/声像/MixFx/DAW 集成（`DawIntegration/DawAudio.cs:65` 也用同一个
`GetRenderRequest` + MixPlanner）——全部自动工作。

### 12.3 歌手包（数据，`Data/Singers/Mureka-ZH/`）

```
character.txt        name=Mureka ZH
character.yaml       singer_type: mureka / image: avatar.png / default_phonemizer: OpenUtau.Plugin.Mureka.MurekaPhonemizer
mureka.yaml          §12.1②
phone_set.json       与 svs/v1 的 --phoneset 同一份（2820 符号）
prompt_24k.wav       zero-shot 参考音（24k 单声道）
prompt_meta.json     官方 prompt 元数据（JSON 数组，单 segment）
（无需 oto.ini、无需 wav 采样）
```

加载不需要额外代码：`ClassicSingerLoader` 会扫到 `character.txt`，
`VoicebankLoader.LoadInfo` 读 `character.yaml` 的 `singer_type: mureka`
（`Classic/VoicebankLoader.cs:92-106`），`AdjustSingerType` 造出 `MurekaSinger`。

---

## 13. 数据映射：RenderPhrase → svs/v1 请求

### 13.1 svs/v1 需要什么（源码事实）

`docs/API.md:183-226`：请求是**文件路径 + 参数**。target meta 是**官方元数据格式**，
实现侧解析在 `src/svs/conditioning.cpp:114-146`，字段（`conditioning.h:17-31`）：

| 字段 | 格式 | 语义 |
|---|---|---|
| `phoneme` | 空格分隔字符串 | **每个 note 一个** token（`<SP>` 是休止；`en_*` 可用 `en_AH0` 或 `en_AH0-B` 形式，后者会拆成音素序列，`conditioning.cpp:258-265`） |
| `note_pitch` | 空格分隔 int | MIDI 音高，休止为 0 |
| `note_type` | 空格分隔 int | `1` = 休止；`2` = 普通音符；`3` = 数据里出现但语义未验证（疑为延音/滑音） |
| `duration` | 空格分隔 double | **秒**，每个 note；与 `phoneme` 等长，否则抛错（`conditioning.cpp:193-194`） |
| `f0` | 空格分隔 float | **Hz，每 mel 帧一个**（hop=480@24k=20ms）；可选，缺省则全 0（`conditioning.cpp:313-321`） |
| `time` | `[start_ms, end_ms]` | 被解析但 `build_score` **不使用**（`conditioning.cpp:129-141` 只存不用） |
| `index`/`language`/`text` | 有 | 解析器不读 |

关键实现细节（会直接影响输出长度，必须对齐）：

1. **总帧数 = `int(sum(durations) * 24000 / 480)`，用朴素左到右浮点累加**
   （`conditioning.cpp:229-237`，注释明确这是为复现 Python ≤3.11 的 `sum()`；用 Kahan/补偿求和会差 1 帧）。
2. `f0` 长度若少于总帧数 → 输出被截断到 `f0` 长度（`conditioning.cpp:316-321`）；
   若多于 → 截到总帧数。**所以 f0 必须按同一帧数生成。**
3. 输出 wav 采样数 = `frames * 480`，即 20ms 量化（`docs/API.md:255-261` 的不变式）。

### 13.2 映射表

| SVS 字段 | 从 `RenderPhrase` 怎么取 | 备注 |
|---|---|---|
| `phoneme[i]` | `phrase.phones[i].phoneme`（=`MurekaPhonemizer` 输出的音节 token）；按 `phone.noteIndex` 对齐到 `phrase.notes[]`；没有音素的音符（延音）→ 不产生 note 还是合并时长？ | 见 §13.3 |
| `note_pitch[i]` | `phrase.notes[i].tone`（或 `(int)Math.Round(note.adjustedTone)`） | 与 f0 二选一？不——`note_pitch` 是 note 级 coarse 条件，f0 是逐帧精细条件，**两者都给** |
| `note_type[i]` | 普通 `2`；`<SP>` → `1`；`+` 延音合并到主音符（推荐），或标 `3`（未验证） | 先只用 1/2 |
| `duration[i]` | `note.durationMs / 1000.0`；**head/tail 用额外的 `<SP>` note 补**（见 §13.4） | 双精度，OpenUtau 的 ms 来自 TimeAxis（双精度） |
| `f0[k]` | 由 `phrase.pitches[]`（5 tick 网格，cents）按 ms 线性插值 → `MusicMath.ToneToFreq(cents/100)`；帧中心 `t = (k+0.5)*20ms` | 起始时间基准 = `phrase.positionMs - leadingMs`（与 `samples[0]` 同一基准）；**f0 长度必须 = 帧数** |
| `time` | `[phrase.positionMs - leadingMs, +estimatedLengthMs]` | 服务端不用，但建议填对，便于排查 |
| `params.steps/cfg/seed` | `MurekaConfig` / 用户偏好 | `seed` 固定（默认 2026，`docs/API.md:222`）保证重渲听感稳定 |
| `params.control` | `"score"` | 我们给 note+f0，走 score 条件 |
| `output.wav` | `Cache/mur-{hash}.wav`（服务 root 内） | 同时就是缓存 |
| `prompt.*` | singer 包里的固定文件 | zero-shot 音色参考 |

### 13.3 音素/音符对齐（最需要动手验证的一处）

`MurekaPhonemizer` 每音符 1 音素是理想情况。但要注意：

- **休止符**：OpenUtau 里休止是"没有音符"（乐句按间隙切开），所以乐句内部的 `notes[]` 全是实音；
  乐句之间的间隙不进入任何乐句 → **不需要在 meta 里表达乐句内的休止**。
- **延音 `+`**：`phrase.notes[]` 已包含延音音符（`extends >= 0`，`RenderPhrase.cs:20-21`），
  但音素器对延音音符不会输出音素（`PhonemizerRunner` 每个 note group 调一次 Process，
  延音在 `notes[1..]` 里）。映射时建议：**把 `extends` 音符的时长并入主音符，不单独出 note**
  （这样 `phoneme` 数 < `notes` 数，`duration` 同步合并）。
- `<SP>`：官方 meta 里 `<SP>` 大量存在（乐句间/句首句尾），且 `build_score` 会把
  `<AP>` 归一成 `<SP>`、连续相同 `<SP>` 合并（`conditioning.cpp:195-215`）。建议：
  - 乐句头/尾各加一个 `<SP>`，时长 = headMs/tailMs（见 §13.4）；
  - 不在乐句内部造 `<SP>`（乐句内本就连续）。

### 13.4 head/tail：用 `<SP>` note 表达，把"padding"变成音频长度

`RenderResult.samples` 必须覆盖 `[positionMs - leadingMs, + estimatedLengthMs]`。
而 SVS 输出长度 = `sum(durations)`，所以：

```
durations = [headMs/1000]<SP type=1> + Σ note.durationMs/1000 + [tailMs/1000]<SP type=1>
⇒ 输出长度 ≈ leading + duration + tail = Layout.estimatedLengthMs   ✅ 自洽
```

head/tail 建议常量：`head = 40ms`（2 帧）、`tail = 80ms`（4 帧）起步，按听感调
（DiffSinger 用 8+8 帧，`DiffSinger/DiffSingerUtils.cs:15-16`；它的 head/tail 同时用于
`PhrasePadding` 让相邻乐句在音频重叠时合并，我们照同样的数值关系实现即可）。
另一个选择是直接把 head/tail 定成 0、让模型自己起音收尾——但 Zero-shot SVS 通常需要一点
前置/尾音空间，先按 DiffSinger 的模式做。

### 13.5 长度量化与裁剪（20ms 网格坑）

- 输出帧数 = `int(sum(dur)*50)`，长度 = `frames*480` samples（20ms 量化），
  所以真实长度与 `estimatedLengthMs` 最多差 <20ms。
- `SampleSlot` 的混音**受 `Data.Length` 限制**，但槽位窗口/就绪判断用 `estimatedLengthMs`
  （`SignalChain/SampleSlot.cs:24-31,58-89`）→ 长度多出来的音频仍会被混进去（可能顶到下一个乐句），
  短了则尾部静音。
- **推荐做法**：`Layout.estimatedLengthMs` 先按 20ms 向上取整；渲染后把 samples
  裁剪/补零到 `round(estimatedLengthMs * 44.1)` 精确长度。这样槽位、波形、导出三者一致。
- 采样率转换先做（24k→44.1k，NWaves，`DiffSingerRenderer.cs:529-533`），再裁剪，
  避免浮点漂移导致的 ±1 sample 抖动。

### 13.6 prompt / 服务端路径（方案 B 落地细节）

- `prompt_24k.wav` + `prompt_meta.json` 是 singer 包的一部分（zero-shot 的"音色"就是它）。
- `svs_serve --root <DataPath>`：`Cache` 与 `Singers` 都在其下（`PathManager.cs:60,81`），
  prompt 与输出都在沙箱内，无需 `allow_absolute`（`docs/API.md:287-295`）。
- 服务启动参数还需要 `--model <gguf> --phoneset <phone_set.json>`（`docs/API.md:44-47`），
  都指向 singer 包/依赖包。建议由 `MurekaClient` 启动时按 `MurekaConfig` 拼参数。
- `GET /v1/health` 返回 `capabilities`，可用来判断 `cache/deterministic/path_sandbox`
  是否可用（`docs/API.md:144-158`），据此决定是否传 `params.cache`。

---

## 14. 风险清单与缓解

| # | 风险 | 证据 | 缓解 |
|---|---|---|---|
| 1 | 必须 fork，长期维护成本 | `Renderers.cs:62-82`、`USinger.cs:186`、`DocManager.cs:142-153` | 改动控制在 ~6 处小 diff（§12.2），新代码全放 `OpenUtau.Core/Mureka/` 独立命名空间，便于随上游 rebase；可向上游提 PR（DiffSinger/Voicevox/Enunu 都是先例） |
| 2 | 渲染器全局单例，不能放 per-singer 状态 | `Renderers.cs:84-93` | 状态放 `MurekaSinger`；渲染器只读 `phrase.singer`（DiffSinger 同款） |
| 3 | 引擎每 pass 都调 `Render`，无 hash 跳过 | `UPart.cs:416-425`、`RenderEngine.cs:364-449` | 必须实现磁盘 wav 缓存（§8.3②），文件名含 `phrase.hash` + steps/cfg/seed |
| 4 | 播放启动延迟 = 单乐句推理时间；预渲染会被编辑打断重来 | `RenderEngine.cs:264-290`（200ms 后启动）、`:122-127`（取消旧 pass） | 缓存命中后是纯文件读 → 秒开；首次渲染 UI 有进度条；可调小 steps 做 fast-prepass（后续） |
| 5 | 取消粒度过粗（只在乐句边界检查） | `RenderEngine.cs:364-367,379-383` | 渲染器内部把 `cancellation.Token` 传给 HTTP（`HttpClient.SendAsync(token)`），服务端断开即停；单乐句很长时（>10s）才明显 |
| 6 | 24k → 44.1k 重采样 | `docs/API.md:238-240`、`SampleSlot.cs:45-46`、`DiffSingerRenderer.cs:529-533` | NWaves 重采样，先重采样再裁剪 |
| 7 | 20ms 帧量化导致长度不齐 | `docs/API.md:255-261`、`SampleSlot.cs:84` | Layout 向上取整到 20ms + 渲染后裁剪/补零（§13.5） |
| 8 | `svs/v1` 是路径式请求 + root 沙箱 | `docs/API.md:212-226,287-295` | `--root DataPath`；或 singer 加载时把 prompt 复制进 `Cache/mureka/` |
| 9 | 播放 pass 与预渲染 pass 可能短暂并发打服务端 | `RenderEngine.cs:122-127,265-270` | 渲染器加 `lock(lockObj)`（DiffSinger/Voicevox 先例）；服务端 503 busy 时退避重试 |
| 10 | tempo 编辑导致全工程缓存失效 | `RenderPhrase.cs:574`（写入 `timeAxis.Timestamp`）、`TimeAxis.cs:57`、`UProject.cs:206-211` | 可接受（改了速度本来都要重算 ms）；提示用户缓存目录可能增长 |
| 11 | 缓存目录膨胀（整曲 wav 常驻） | `PathManager.cs:137-158`（清缓存）、`RenderPhrase.cs:630-657`（乐句删改时删缓存） | 文件名加前缀 `mur-` 便于识别；必要时在 Preferences 提供"仅清 Mureka 缓存" |
| 12 | 首次加载缺服务/模型 → 用户看到底层异常 | `RenderEngine.cs:197-216` | `PackageRequirements` 弹依赖安装；`MurekaSinger.Errors` 里写人话；`MessageCustomizableException` |
| 13 | 模型崩溃/卡死拖垮 DAW（方案 A） | ggml/Vulkan 原生后端 | 主推方案 B（进程隔离）；A 只作为可选后端并加超时 + 健康检查 |
| 14 | 音素器与 phone_set 不一致（OOV token） | `conditioning.cpp:303-306` 会抛 `unknown phoneme` | 音素器在 `SetSinger` 里对照 `phone_set.json` 校验；渲染器在发送前再做一次校验并给出可读错误 |
| 15 | `<`/`>` 与空格在拼音 token 里的转义 | meta 是"空格分隔字符串"，token 内不能有空格 | token 只允许 `[A-Za-z0-9_<>-]`；`<SP>`/`<AP>` 就是我们主动写的特殊 token |
| 16 | 多语言/英文歌曲 | `phone_set.json` 含 `en_*` 与 `en_AH0-B` 复合形式（`conditioning.cpp:258-265`） | 第一版只做中文；英文音素器后续加（复用 `Format`/`G2p` 基础设施） |
| 17 | 许可证 | OpenUtau MIT（`LICENSE.txt:1`）；本项目 svs 源码 MPL-2.0（`src/svs/conditioning.h:1`） | fork 分发 OK；把 MPL 文件并进 fork 需保留文件级源码可得性；独立进程/DLL 调用不传染闭源宿主 |
| 18 | .NET 目标框架 | Core `net10.0`（`OpenUtau.Core/OpenUtau.Core.csproj:4`）、App `net10.0-windows`、`PublishReadyToRun=true` | 方案 A 的原生库必须 win-x64、C ABI 稳定；方案 B 无此约束 |

---

## 15. 未验证 / 待确认

明确标注，避免把推测当结论：

1. **`note_type = 3` 的语义**：官方 `target_meta.json` 里存在（如 `build/ref2/target_meta.json`），
   但 `src/svs/conditioning.cpp` 只把它当 embedding 输入，没有注释语义。
   我们第一版只用 1/2；若发现长音/滑音渲染异常，再试 3。
   *（建议用官方 `build/ref2/target_meta.json` 走一遍我们的 meta 生成器做 diff 回归。）*
2. **head/tail 用 `<SP>` note 表达是否与训练分布一致**：官方 meta 的 `<SP>` 确实存在，
   但具体时长分布是数据决定的；40/80ms 是拍脑袋起点，需听感 + 与官方 pipeline 对比后调。
3. **`f0` 的帧对齐基准**（帧中心 vs 帧起点、是否有额外 offset）：本文按"帧 k 覆盖
   `[k*20ms,(k+1)*20ms)`"处理，未与官方 `data_processor.py` 逐行核对；
   可用 `deterministic:true` + 固定 noise 做 A/B。
4. **并发 pass 的实际重叠概率**：代码上是"取消旧 pass、启动新 pass"，是否真会同时进
   `Render` 取决于执行时序；加了全局锁后无所谓，但没实测过。
5. **UI 改动是否能直接编译**：本文只按 `TypeOrder`/`SingerTypes` 的声明给出改点，
   没有真正编译 fork（受"不要编译 OpenUtau"约束）。
6. **`MurekaSinger` 是否需要 `Subbanks` 为空的 `USubbank` 列表**：
   `UTrack.Validate` 会枚举 `Singer.Subbanks`（`UTrack.cs:201`）且 `USinger.Subbanks`
   默认可能为 null（`USinger.cs:229`）——请以 DiffSinger 的构造方式为准
   （`DiffSingerSinger.cs:89-91` 从 voicebank 建列表），我们照抄即可。
7. **方案 C 能否只靠插件做到"1 音符 1 音节"**：需要"默认音素器插件 + 哑 oto 的 utau 歌手包"，
   协议上可行，但没实测 OpenUtau 对"oto 指向不存在 wav"的容错（可能报错）。
8. **`svs_serve` 的 `--root` 与 `--allow-absolute` 参数名**：本文按 `docs/API.md:44-47,160-181`
   与实现约定写，具体 CLI 拼写以 `svs_serve --help` 为准。

---

## 16. 证据索引

### 16.1 OpenUtau（`_research/OpenUtau/`，commit `ca5096d`）

**模型/时间**
- `OpenUtau.Core/Ustx/UProject.cs:42`（resolution=480）、`:48`（expressions）、`:58`（tempos）、
  `:76`（timeAxis）、`:206-222`（Validate / BuildSegments 触发条件）
- `OpenUtau.Core/Util/TimeAxis.cs:45`（Timestamp）、`:56-57`（BuildSegments 打时间戳）、
  `:206-276`（tick/ms 换算 API）
- `OpenUtau.Core/Ustx/UNote.cs:11-53`（note 字段）、`:34`（AdjustedTone）、
  `:117-164`（ToPhonemizerNote）、`:287-300`（UVibrato）
- `OpenUtau.Core/Ustx/UPhoneme.cs:9-49`（phoneme 字段）、`:69-97`（Duration）、
  `:99-120`（ValidateOto）、`:122-173`（preutter/overlap 几何）、`:175-202`（envelope）
- `OpenUtau.Core/Ustx/UPart.cs:349-381`（phrase 构建入口）、`:383-400`（结果回填）、
  `:406-408`（WaitPhraseSource）、`:416-425`（GetRenderRequest）

**音素化**
- `OpenUtau.Core/Api/Phonemizer.cs:12-28`（attribute）、`:33-211`（抽象类/Note/Phoneme/Result）、
  `:172-181`（线程承诺）
- `OpenUtau.Core/Api/PhonemizerRunner.cs:30-73`（后台单线程）、`:105-117`（回 UI 线程）、
  `:119-234`（Process 调度 / 坐标平移 `:215-217`）
- `OpenUtau.Core/Api/PhonemizerFactory.cs:37-86`（注册/查找）
- `OpenUtau.Core/DocManager.cs:120-173`（插件 DLL 扫描，只注册 Phonemizer/BatchEdit）
- `OpenUtau.Plugin.Builtin/ChineseCVVCPhonemizer.cs:13-180`（中文 CVVC 形态样例）
- `OpenUtau.Core/BaseChinesePhonemizer.cs:22-51`（汉字→拼音）
- `OpenUtau.Core/Classic/VoicebankLoader.cs:79-117`（character.yaml / singer_type）、
  `:304-317`、`:464-497`（oto.ini 解析）
- `OpenUtau.Core/Classic/VoicebankConfig.cs:13-15,38-77`（singer_type 候选值、default_phonemizer）

**快照/渲染输入**
- `OpenUtau.Core/Pipeline/PhraseSource.cs:549-585`（FromPart / 乐句分组）、`:592-608`（PhraseNotes）、
  `:610-617`（BuildPhrases）
- `OpenUtau.Core/Pipeline/PhraseSourceBuilder.cs:65-120`（后台构建/合并）
- `OpenUtau.Core/Render/RenderPhrase.cs:12-47`（RenderNote）、`:49-177`（RenderPhone/Hash）、
  `:179-222`（RenderPhrase 字段）、`:230-557`（构造：pitches/vibrato/PB/curves）、
  `:545-546,568-598`（hash）、`:622-628`（FromPart 测试入口）、`:630-657`（缓存文件管理）

**渲染器接口/实现**
- `OpenUtau.Core/Render/IRenderer.cs:18-35`（RenderResult）、`:94-145`（接口）
- `OpenUtau.Core/Render/SineRenderer.cs:11-105`（最小实现）
- `OpenUtau.Core/DiffSinger/DiffSingerRenderer.cs:19-82`（接口实现/Layout/PhrasePadding）、
  `:97-153`（Render + 缓存 + 锁）、`:159-535`（模型调用/重采样 `:529-533`）、`:689-742`（表达式）
- `OpenUtau.Core/DiffSinger/DiffSingerSinger.cs:15-46`（属性）、`:65`（SessionLock）、
  `:89-91`（Subbanks）、`:147-168`（dummy oto）、`:287-304`（FreeMemory）
- `OpenUtau.Core/Voicevox/VoicevoxRenderer.cs:22-140`（HTTP 渲染器模板）、
  `OpenUtau.Core/Voicevox/VoicevoxClient.cs:19`（HttpClient）
- `OpenUtau.Core/Enunu/EnunuRenderer.cs:40-124`（外部进程/服务器 + 磁盘缓存）
- `OpenUtau.Core/Classic/ClassicRenderer.cs:49-141`（传统两段式 + 音素并行）
- `OpenUtau.Core/Classic/ResamplerItem.cs:46-181`（resampler 参数/hash/缓存文件）
- `OpenUtau.Core/Classic/ExeResampler.cs:97-119`（13 参数调用协议）

**引擎/缓存/导出**
- `OpenUtau.Core/Render/RenderEngine.cs:13-73`（Progress）、`:120-225`（RenderMixdown）、
  `:228-261`（RenderTracks）、`:264-290`（PreRender）、`:292-328`（PrepareRequests/Layout）、
  `:330-453`（RenderRequests/串行/RegisterPcm/通知）
- `OpenUtau.Core/SignalChain/MixPlanner.cs:250-341`（内容寻址 PCM/就绪判定）
- `OpenUtau.Core/SignalChain/SampleSlot.cs:24-89`（44100 换算/槽位混音）
- `OpenUtau.Core/Render/RenderView.cs:93-116`（投影/渲染状态）
- `OpenUtau.Core/PlaybackManager.cs:554-619`（导出路径/RenderTracks/范围）
- `OpenUtau.Core/Api/` 略

**注册/选择/偏好**
- `OpenUtau.Core/Render/Renderers.cs:11-54`（id/支持列表/默认）、`:62-93`（Create/getOrCreate）、
  `:102-122`（ApplyDynamics）、`:124-136`（resampler/wavtool 联动）
- `OpenUtau.Core/Ustx/UTrack.cs:11-70`（URenderSettings/Validate）、`:144-157`（GetSupportedExps）、
  `:258-289`（AfterLoad）
- `OpenUtau.Core/Ustx/USinger.cs:186-203`（USingerType + 两张表）、`:205-332`（USinger 虚成员）
- `OpenUtau.Core/Classic/ClassicSingerLoader.cs:8-28`（singer 类型分派）
- `OpenUtau.Core/SingerManager.cs:28-60`（全量扫描）、`:127-145`（释放内存）
- `OpenUtau.Core/Util/Preferences.cs:187-257`（渲染相关偏好）
- `OpenUtau.Core/PackageRequirements.cs:19-25`（依赖包提示）
- `OpenUtau.Core/Util/PathManager.cs:52-109`（DataPath/Cache/Singers/Dependencies/Plugins）、
  `:137-158`（清缓存）
- `OpenUtau.Core/Classic/ToolsManager.cs:71-140`（resampler/wavtool 发现）
- `OpenUtau/ThemeLoader.cs:12-56`（oudep loader 注册表：只有 Theme + JsPhonemizer）
- `OpenUtau/ViewModels/TrackHeaderViewModel.cs:236-337`（换歌手/渲染器列表）
- `OpenUtau/ViewModels/SingerFlyoutViewModel.cs:113-114,213`、`SingerSetupViewModel.cs:34`、
  `SingersViewModel.cs:101`（歌手类型 UI 硬编码）

**线程/进程/原生加载**
- `OpenUtau.Core/Util/LibraryLoader.cs:12-54`（win-x64 原生 DLL 加载）
- `OpenUtau.Core/Analysis/GameGgmlBackend.cs:12-28,80-118,160-200`（依赖包里的常驻 CLI + 进程管理）
- `OpenUtau.Core/Editing/NoteBatchEdits.cs:487-525`（LoadRenderedPitch 受 SupportsRenderPitch 保护）

**许可/框架**
- `LICENSE.txt:1`（MIT）
- `OpenUtau.Core/OpenUtau.Core.csproj:4`（net10.0）、`OpenUtau/OpenUtau.csproj:2-16`
  （net10.0-windows / R2R）

### 16.2 本项目（相对 `J:\mureka-sampler`）

- `docs/API.md:95-119`（C ABI）、`:121-158`（HTTP / health / capabilities）、
  `:160-181`（config）、`:183-228`（请求字段）、`:230-264`（响应与三条不变式）、
  `:287-295`（root 沙箱）、`:297-302`（串行/常驻）、`:266-285`（可复现性）
- `src/svs/conditioning.h:17-31`（target meta 字段与单位）
- `src/svs/conditioning.cpp:114-146`（meta 解析）、`:148-170`（phone_set 解析）、
  `:183-215`（merge_phoneme / 长度必须一致）、`:229-237`（帧数=朴素浮点求和）、
  `:258-265`（en_* 复合 token 拆分）、`:300-322`（f0 与帧截断）
- `build/ref2/target_meta.json`（官方 meta 实例：`phoneme/note_pitch/note_type/duration/f0/time`）
- `build/ref2/phone_set.json`（2820 个符号的扁平数组，`zh_*` / `en_*` / `<SP>`）
- `docs/phase2/research-hifisampler.md` §1（UTAU resampler/wavtool 协议）、§3.2（hifisampler
  把整句模型塞进外部 resampler 的做法——方案 C 的直接参考）

### 16.3 复现方式

```powershell
# 只读研究副本
git clone --depth 1 https://github.com/stakira/OpenUtau.git J:\mureka-sampler\_research\OpenUtau
cd J:\mureka-sampler\_research\OpenUtau
git rev-parse HEAD      # ca5096d060de7b9824fbe21268f3a96421c05da0

# 关键结论定位（示例）
Select-String -Path OpenUtau.Core\Render\IRenderer.cs -Pattern "interface IRenderer"
Select-String -Path OpenUtau.Core\Render\Renderers.cs -Pattern "CreateRenderer"
Select-String -Path OpenUtau.Core\Render\RenderEngine.cs -Pattern "task.Wait|RegisterPcm"
Select-String -Path OpenUtau.Core\DocManager.cs -Pattern "IsSubclassOf"
```

---

## 附：推荐落地顺序（给 lead 的排期建议）

| 阶段 | 内容 | 验收 |
|---|---|---|
| P0 冒烟（1-2 天） | 方案 C：外部 resampler exe + 哑 oto 歌手包 + 音素器 DLL，单 note 调用 `svs_serve` | OpenUtau 里能听到 SVS 声音（质量不管） |
| P1 主路径（3-5 天） | fork；加 enum/renderer/singer；`Layout`+`Render`+磁盘缓存+44.1k；`MurekaPhonemizer` 进 `Plugin.Builtin` | 单乐句连续播放；改音符只重渲相关乐句；导出整曲 wav |
| P2 打磨（3-5 天） | 表达式（DYN/PITD）、head/tail 调参、f0 对齐回归（对官方 meta）、取消/超时/503、依赖包 + 安装提示、UI 三处 | 编辑-播放循环无卡顿；与官方 pipeline 输出做 A/B |
| P3 可选 | 方案 A（P/Invoke）后端；上游 PR；英文/多语言；`LoadRenderedPitch`（回填模型音高） | — |
