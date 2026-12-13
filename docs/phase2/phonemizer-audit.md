# OpenUtau UTAU 音素器审计（中 / 英 / 粤 / 日）

> 目的：分叉实验已经证明**采样器只能支持基座模型支持的语言**——参考音频里的音素必须是模型见过的。
> 目前已知：**SoulX-Singer = 中 / 英 / 粤**，未来 **mureka-synth = 中 / 日 / 英**。因此需要把
> OpenUtau 在这四种语言下的**全部 UTAU 音素器**过一遍，确认：哪些能用、各自要音源提供什么、
> 会产出什么样的 alias/音素序列，以及和两个后端 token 集的对应关系。
>
> 审计对象：OpenUtau 研究副本 commit `ca5096d`（2026-12-02）。
> 本文只覆盖 **UTAU 式（oto.ini 驱动）** 音素器。DiffSinger / Enunu / Vogen / Voicevox / JS
> 等原生音素器不在范围（见 §2.6）。
>
> 相关结论的旁证见 [`jp-song-pipeline.md`](jp-song-pipeline.md)：用 ARPAbet 近似日语唱出的
> 可懂度只有 42%，该支线已关闭——**在基座加入 `ja_*` + 日语训练数据之前，本采样器只应承诺
> zh / yue / en**。本文 §7/§8 的日语部分因此是"为 mureka-synth 预留"，不是当前可交付项。

---

## 0. TL;DR

1. 四种语言合计 **17 个 UTAU 音素器**（Release 可用 16 个，`Presamp Sample` 仅 DEBUG 编译）：
   中 5、粤 2、英 7、日 3。
2. **我们不需要移植任何 C# 代码**：音素器在 OpenUtau 侧运行，我们只按 13 参协议收调用。
   审计真正要回答的是三件事——alias 形态、音源侧额外文件、每个音吐出几段。
3. **音源侧额外文件是最大约束**：`presamp.ini`（ZH CVVC / ZH-YUE CVVC / JA presamp）、
   `zhcvvplus.yaml`、`arpasing.yaml`、`en-cPv.yaml`、`envccv.yaml`、`en-xsampa.yaml`、
   `en2ja.yaml` —— 没有这些文件，音素器要么退化要么直接不可用。
4. **G2P 依赖**：中/粤走 `csharp-pinyin`（纯托管，无模型）；日走假名直读 + 小字典
   （`g2p-ja-mono.zip` 仅 11 KB，无 ONNX）；**英语必须 ONNX**（`g2p-arpabet.zip` 2.5 MB /
   `g2p-arpabet-plus.zip` 4.3 MB，OOV 走 OnnxRuntime 推理）。这是唯一需要额外运行时依赖的语言。
5. **后端 token 集实测**（`build/ref/phone_set.json`，2820 条）：`en_*` **70**（ARPAbet+数字）、
   `zh_*` **1201**（拼音+声调 1–5）、`yue_*` **1529**（粤拼+声调 1–6）。**没有 `ja_*`**。
6. **对我们最关键的一条**：中文/粤语音素器在 Romanize 时**去掉了声调**（`ManTone.Style.NORMAL` /
   `CanTone.Style.NORMAL`），而模型 token 是**带调**的（`zh_a1`、`yue_aa1`）。声调必须另外取，
   这是 §8.2 的头号缺口。

---

## 1. 范围与方法

### 1.1 什么算"UTAU 音素器"

本审计收录满足以下全部条件的音素器：

- 由 `oto.ini` 驱动：输出的是 **alias**，由 OpenUtau 用 alias 查 oto、再交给 resampler/wavtool；
- 输入是歌词（汉字/假名/罗马字/ARPAbet），**不做声学合成**；
- 能被外部 resampler（`mureka-sampler`）消费：即每个音素都对应一条真实采样（wav + offset +
  preutterance + overlap + cutoff），我们能据此拼参考音频。

### 1.2 审计口径

因为 §3 的架构（不 fork、外部 resampler 协议），**移植量不是判据**。本文对每个音素器记录：

| 字段 | 为什么关心 |
|---|---|
| tag / 文件 / 行数 / 基类 | 定位与稳定性 |
| 音源侧额外文件 | 决定歌手包怎么打包、缺文件时怎么降级 |
| G2P 来源与体积 | 决定分发依赖（是否要 ONNX） |
| alias 形态与 fallback 链 | 决定我们反查采样段是否唯一、缺口在哪 |
| 每音音素数（1 / 2 / 2–4） | 决定参考音频的段数、prompt 长度、推理成本 |
| 时长分配 | 决定我们能否复用它的边界（P0 已按 OpenUtau classic 的包络对齐） |
| 与后端 token 的对应 | 决定这个组合是否可用 |

---

## 2. 全景表

### 2.1 中文（ZH）

| tag | 名称 | 文件（行数） | 基类 | 音源额外文件 | 每音音素 | 备注 |
|---|---|---|---|---|---|---|
| `ZH CVVC` | Chinese CVVC Phonemizer | `ChineseCVVCPhonemizer.cs` (264) | `Phonemizer` | **`presamp.ini`** | 1–3 | 本仓库已实现（V6 规则来源） |
| `ZH CVV` | Chinese CVV（十月式整音扩张） | `ChineseCVVPhonemizer.cs` (133) | `MonophonePhonemizer` | 可选 `zhcvv.yaml` | 2 | 音节拆 `duang`→`duang`+`_ang` |
| `ZH CVV+` | Chinese CVV Plus | `ChineseCVVPlusPhonemizer.cs` (~500) | `BaseChinesePhonemizer` | **`zhcvvplus.yaml`**（缺则自动生成） | 2–3 | 鼻韵/复韵母单用判定可配 |
| `ZH VCV` | Chinese VCV Phonemizer | `ChineseVCVPhonemizer.cs` (242) | `Phonemizer` | 无（内置尾韵表） | 1–2 | 尾韵 `{尾韵} R` 收尾 |
| `ZH CVVC` | Presamp Sample Phonemizer | `PresampSamplePhonemizer.cs` (164) | `Phonemizer` | `presamp.ini` | 1–2 | **`#if DEBUG`，Release 不存在** |

### 2.2 粤语（ZH-YUE）

| tag | 名称 | 文件（行数） | 基类 | 音源额外文件 | 每音音素 | 备注 |
|---|---|---|---|---|---|---|
| `ZH-YUE CVVC` | Cantonese CVVC Phonemizer | `CantoneseCVVCPhonemizer.cs` (**18**) | `ChineseCVVCPhonemizer` | **`presamp.ini`** | 1–3 | 只覆盖 Romanize → 粤拼；规则同中文 CVVC |
| `ZH-YUE SYO` | Cantonese Syo-Style Phonemizer | `CantoneseSyoPhonemizer.cs` (358) | `Phonemizer` | 内置表 | 1–2 | SYO 式：`{粤拼}` + `{元音} {韵尾}` |

### 2.3 英语（EN）

| tag | 名称 | 文件（行数） | 基类 | 音源额外文件 | G2P | 每音音素 |
|---|---|---|---|---|---|---|
| `EN ARPA` | English Arpasing | `ArpasingPhonemizer.cs` (62) | `LatinDiphonePhonemizer`→`PhonemeBasedPhonemizer` | `arpasing.yaml` | `g2p-arpabet` (2.5 MB) | 2（双音素） |
| `EN ARPA+` | Arpasing+ | `ArpasingPlusPhonemizer.cs` (1629) | `SyllableBasedPhonemizer` | `arpasing.yaml` | `g2p-arpabet-plus` (4.3 MB) | 2–4 |
| `EN C+V` | English C+V | `EnglishCpVPhonemizer.cs` (754) | `SyllableBasedPhonemizer` | `en-cPv.yaml`（588 KB 模板） | `g2p-arpabet-plus` | 2–4 |
| `EN VCCV` | English VCCV (V3) | `EnglishVCCVPhonemizer.cs` (1216) | `SyllableBasedPhonemizer` | `envccv.yaml` + 11 个 oto 子库 | `g2p-arpabet-plus` | 2–4 |
| `EN X-SAMPA` | English X-SAMPA | `EnXSampaPhonemizer.cs` (854) | `SyllableBasedPhonemizer` | `en-xsampa.yaml`（177 行模板） | `g2p-arpabet` | 2–4 |
| `EN to JA` | English to Japanese | `ENtoJAPhonemizer.cs` (1244) | `SyllableBasedPhonemizer` | `en2ja.yaml`（73 KB） | `g2p-arpabet-plus` | 1–4 |
| `S-VOICEVOX EN to JA` | Simple Voicevox ENtoJA | `SimpleVoicevoxENtoJAPhonemizer.cs` (364) | `SyllableBasedPhonemizer` | 歌手须为 `VoicevoxSinger` | 引擎 HTTP | —（**不可用**） |

### 2.4 日语（JA）

| tag | 名称 | 文件（行数） | 基类 | 音源额外文件 | 每音音素 | 备注 |
|---|---|---|---|---|---|---|
| `JA VCV & CVVC` | Japanese presamp | `JapanesePresampPhonemizer.cs` (~600) | `Phonemizer` | **`presamp.ini`** | 1–3 | 最通用；alias 优先级可配 |
| `JA CVVC` | Japanese CVVC（legacy） | `JapaneseCVVCPhonemizer.cs` (298) | `Phonemizer` | 内置表 | 1–2 | 硬编码元音/辅音/代换表 |
| `JA VCV` | Japanese VCV（legacy） | `JapaneseVCVPhonemizer.cs` (116) | `Phonemizer` | 内置表 | 1 | 最小实现 |

### 2.5 跨语言（唱别国语言的音源）

`EN to JA`、`KO to JA`(903)、`ES to JA`(707)、`FIL to JA`(已并入 EN2JA 基类) 都属于
"用日语 CV/VCV/CVVC 音源唱非日语歌词"。**本仓库结论：不做**（详见 §7.2）。

### 2.6 明确排除（非 UTAU）

| 家族 | 文件 | 为什么排除 |
|---|---|---|
| DiffSinger | `OpenUtau.Core/DiffSinger/Phonemizers/DiffSinger*Phonemizer.cs`（24 个，含 Chinese/English/Japanese/Jyutping…） | 需要 DiffSinger 模型 + `dsdict`，不走 oto.ini |
| Enunu | `OpenUtau.Core/Enunu/Enunu*Phonemizer.cs`（3 个） | 需要 ENUNU 模型 |
| Vogen | `OpenUtau.Core/Vogen/VogenMandarin/YuePhonemizer.cs` | 原生格式，自带音素集 |
| Voicevox | `OpenUtau.Core/Voicevox/Phonemizers/*.cs`（2 个） | 引擎合成，无采样 |
| JS 音素器 | `OpenUtau.Core/Js/JsPhonemizer.cs` | 脚本插件，运行时下载 |
| `S-VOICEVOX EN to JA` | 见 §6.7 | 虽在 Builtin，但 `SetSinger` 强制 `VoicevoxSinger`，alias 是 dummy oto，**无 wav** |

---

## 3. 共用基础设施（三种基类 + 三份外部资源）

### 3.1 三个 UTAU 基类

| 基类 | 文件 | alias 形态 | 谁在用 |
|---|---|---|---|
| `PhonemeBasedPhonemizer` | `OpenUtau.Plugin.Builtin/PhonemeBasedPhonemizer.cs` | 双音素 `"{prev} {cur}"`，`ConsonantLength` 默认 60 ms | `LatinDiphonePhonemizer`、`MonophonePhonemizer` |
| `SyllableBasedPhonemizer` | 同目录，**2529 行** | 每类别名 4 个候选格式（`- CV` / `-CV` / `CV` / `_CV` …），`MakeSyllables → ProcessSyllable/ProcessEnding → MakePhonemes` | EN ARPA+/C+V/VCCV/X-SAMPA/EN2JA、PT-BR、DE VCCV、IT SYL、KO*、PL、RU、ES、TH… |
| 直接继承 `Phonemizer` | — | 各自实现 | ZH CVVC/VCV/CVV+、ZH-YUE SYO、JA ×3、VI ×3 |

共同点（对我们重要）：

- **alias 只能靠"音源里存在"来判定**（`HasOto` → `USinger.TryGetMappedOto`），所以同一个音素器
  在不同音源上产出的 alias 集合不同 —— 我们反查采样时必须用"本音源 + 本 alias"的实测结果；
- 过渡段长度来自 oto 的 **preutterance / overlap**（`GetTransitionBasicLengthMsByOto`），
  `NoGap=true` 时尾部固定 50 tick —— 这与我们 P0 的 wavtool 包络实现同一套几何；
- `SyllableBasedPhonemizer` 的 `convel`（VCCV）依赖 `UProject/UTrack` 侧信道，属于渲染器内部信息，
  与采样拼装无关，可忽略。

### 3.2 presamp.ini（中/粤/日共用）

解析器 `OpenUtau.Core/Classic/Presamp.cs`（33 KB），支持的块：

```
[VOWEL]      vowelLower=vowelUpper=syl1,syl2,...
[CONSONANT]  consonant=syl1,syl2,...
[PRIORITY]   优先级列表
[REPLACE]    lyric=lyric
[ALIAS]      VCV=… VCVPAD=… VCPAD=… CROSS_CV=… BEGINING_CV=… ENDING1=… ENDING2=…
[ALIAS_PRIORITY] / [ALIAS_PRIORITY_DIFAPPEND] / [ALIAS_PRIORITY_DIFPITCH]
[CFLAGS]     默认 "p0"
```

默认 alias 优先级：`VCV > CVVC > CROSS_CV > CV > BEGINING_CV`；`AddEnding=1`。

### 3.3 G2P 资源

| 语言 | 来源 | 体积 | 运行时依赖 |
|---|---|---|---|
| 中 | NuGet `csharp-pinyin` 1.0.0，`Pinyin.Pinyin.Instance.HanziToPinyin`（`BaseChinesePhonemizer.cs`） | 中 | 无 |
| 粤 | 同一包，`Pinyin.Jyutping.Instance.HanziToPinyin(..., CanTone.Style.NORMAL, ...)`（`CantoneseCVVCPhonemizer.cs:15`） | 中 | 无 |
| 日 | 假名直读 + `g2p-ja-mono.zip` | **11 KB** | 无 ONNX |
| 英 | `OpenUtau.Core/G2p/Data/g2p-arpabet{,-plus}.zip`：`dict.txt` + `phones.txt` + **`g2p.onnx`**（`G2pPack.cs:31-50`） | 2.5 / 4.3 MB | **Microsoft.ML.OnnxRuntime** |

> 结论：只有英语需要额外运行时。工程上可以选择"只用 `dict.txt`（CMUdict 词表）+ OOV 要求用户手写
> 音素"，从而免掉 ONNX；但 OpenUtau 官方行为是带 ONNX 推理的。

---

## 4. 中文 ZH（5 个，Release 4 个）

### 4.1 `ZH CVVC` — Chinese CVVC（本仓库基准）

即我们在 V6 里对齐的那套规则（`docs/phase2/DESIGN.md` §4.4）：

- 读取歌手目录 `presamp.ini` 的 `[VOWEL]`（音节→元音类）与 `[CONSONANT]`（音节→辅音类），
  失败只打日志不抛异常（`ChineseCVVCPhonemizer.cs:197-234`）；
- alias 链：
  1. 歌词为 `-` 或 `R` → `{prevV} R`（`：36-41`）；
  2. `{prevV} {lyric}`（VCV 优先，`：45`），句末再叠 `{currVowel} R`（`：46-59`）；
  3. 否则 `{prevV} {consonant}` 作 VC（`position = -vcLen`）+ CV（`：170-182`）；
- `vcLen` 由 CV 的 oto 决定：`preutterance`（ms→tick），`overlap==0` 且过短时翻倍（爆破音，
  `：66-68`），`overlap<0` 用 `preutterance-overlap`（`：69-71`），再受 `prevDuration/1.5` 与
  `VEL`（`consonantStretchRatio`）约束（`：84-93`）；
- 每音 1–3 个音素（VC + CV [+ R 尾]），**这是我们 CVVC prompt 的直接输入**。

### 4.2 `ZH CVV` — 十月式整音扩张

- `MonophonePhonemizer`：alias 是**单音素**（`GetPhonemeOrFallback`：`{symbol}` →
  `vowelFallback` → 原名）；
- G2P 内置：辅音表 22 个、复韵母→尾韵表 15 个（`_vn,_ing,_ong,_an,_ou,_er,_ao,_eng,_ang,_en,_en2,_ai,_iong,_in,_ei`），
  `duang` → `duang` + `_ang`（`ChineseCVVPhonemizer.cs:64-123`）；
- 可选 `zhcvv.yaml`（插件目录或歌手目录）覆盖/补充词表；
- 每音 2 个音素（音节体 + `_尾韵`），**采样段比 CVVC 短**（没有 VC 衔接段）。
- 缺口：尾韵 alias 以 `_` 开头，音源没有这类采样时无法降级。

### 4.3 `ZH CVV+` — CVV Plus

- 由歌手目录 `zhcvvplus.yaml` 驱动（缺失时用默认值并**自动写出一份**，`：162-195`、`：268-273`）；
- 配置项：`VowelTailPrefix`（默认 `_`）、`UseSingleNasalVowel` / `UseSingleMultipleVowel`
  （长鼻韵/长复韵不拆）、`UseRetan`（首音加 `- `）、`SupportedTailBreath`、
  `ConsonantDict`(21) / `SingleVowelDict`(7) / `NasalVowelDict`(16) / `MultipleVowelDict`(14)、
  `FastTailVowelTimingTick`(100) / `SingleVowelsReferenceTimimgTick`(480)、
  `FastTailVowelDict` / `SlowTailVowelDict`（`：18-116`）；
- 每音 2–3 个音素；比 CVV 更"懂"音源（可按 oto 存在性选择单用/拆分）。

### 4.4 `ZH VCV` — Chinese VCV

- 纯 `Phonemizer` 实现，内置 24 条尾韵→音节表（`tailMap`，`ChineseVCVPhonemizer.cs:19-44`）；
- alias 链：`{尾韵} {音节}` → `* {音节}`（通配）→ `- {音节}` → `{音节}`（`：113-129`）；
- 句末自动加 `{尾韵} R`（`position = totalDuration - min(dur/6, 60)`，`：146-169`）；
- `phoneticHint` 优先（`[a]` 写音素可直接强制 alias，`：94-100`）；
- 每音 1–2 个音素；没有 VC 衔接段（元音相接靠 `{v} {cv}`），**prompt 连续段质量弱于 CVVC**。

### 4.5 `Presamp Sample`（仅在 Debug 构建）

它演示了 presamp 的 `[ALIAS] VCPAD/VCVPAD` 怎么用（`PresampSamplePhonemizer.cs:56-91`），
但整个文件包在 `#if DEBUG` 里（`：8`），Release 包里不存在。**不作为目标**。

---

## 5. 粤语 ZH-YUE（2 个）

### 5.1 `ZH-YUE CVVC` — 粤语 CVVC（**首选**）

**只有 18 行**：继承中文 CVVC，唯一改动是 Romanize 改用 `Pinyin.Jyutping`（`CanTone.Style.NORMAL`）：

```csharp
protected override string[] Romanize(IEnumerable<string> lyrics) =>
    Pinyin.Jyutping.Instance.HanziToPinyin(lyrics.ToList(), CanTone.Style.NORMAL,
                                           Pinyin.Error.Default).Select(r => r.pinyin).ToArray();
```

含义：

- 规则、`presamp.ini` 要求、每音音素数**与中文 CVVC 完全一致**；我们已实现的 CVVC prompt
  逻辑可以直接复用，只需把"音节解析"从拼音换成粤拼；
- **但 `CanTone.Style.NORMAL` 去掉了声调**（`aa1`→`aa`），而模型 token 是 `yue_aa1` 这种带调的
  （§8.2）——声调得另外取。

### 5.2 `ZH-YUE SYO` — Syo 式

- 辅音表 20 个（含双字母 `gw/kw/ng`），韵母→元音+韵尾表（`CantoneseSyoPhonemizer.cs:19-24`），
  代换表（`：29-31`）与韵尾代换表（`：36-38`，如 `ii ng=i ng`）；
- alias 链：`- {粤拼}`（句首，或**前一个音以 p/t/k 结尾**——入声音节要重新起头，`：125-131`）
  →`{粤拼}`→ 代换形；尾部 `{元音} {韵尾}`（`：160-182`）或开音节 `{元音} -`（`：187-229`，60 tick）；
- 每音 1–2 个音素；**需要 SYO 式音源**（`{粤拼}` + `{元音} {韵尾}` 两套 alias）。
- 适用性：只有拿到 SYO 粤语录音时才有意义；一般粤语 CVVC 音源应走 §5.1。

---

## 6. 英语 EN（7 个，可用 6 个）

### 6.1 `EN ARPA` — Arpasing（最小可用）

- `LatinDiphonePhonemizer`（35 行）→ `PhonemeBasedPhonemizer`：alias 就是**双音素**
  `"{prevSymbol} {symbol}"`，找不到时退 `vowelFallback`，再退 `"- {symbol}"`
  （`LatinDiphonePhonemizer.cs:14-31`）；
- 辅音段长度固定 `ConsonantLength = 60` ms（`PhonemeBasedPhonemizer.cs:23`）；
- 需要 `arpasing.yaml`（模板仅 44 个符号类型）+ `g2p-arpabet`（2.5 MB，含 ONNX）；
- 每音 2 个音素、段短、段数多（20 音素 → ~40 段）：**拼得连贯但 prompt 很长**。

### 6.2 `EN ARPA+` — Arpasing+（EN 第一优先）

- `SyllableBasedPhonemizer`，1629 行；硬编码元音（含 `ix/ux/ax`、r 化 `ar/al/an/ang/am`）与辅音
  （含 `dr/tr/dx/q`）、`diphthongTails`；
- alias 格式表 `aliasFormats`（`ArpasingPlusPhonemizer.cs:1154-1174`）+ 动态格式（`：1180-1260`）；
- **fallback 链最完整**：YAML fallbacks → 单 token 替换 → 级联 → `GetHardcodedFallback`（`:1285`）
  → 全局替换 → 按 CV/VC/CC/VV 分字典的上下文回退（`：1499-1609`）——**以 oto 存在性为唯一判据，
  逐级降级、不会给出不存在的 alias**，这与我们"按选中 alias 取采样"的流程天然对齐；
- `NoGap=true`，尾部 50 tick 锚点；转换长度取 `preutterance`（`overlap<0` 时 `preutterance-overlap`）；
- 唯一强耦合编辑器的部分是自动 alt 选择的 DP（`:230-263`、`:385-455`），与采样无关，忽略。

### 6.3 `EN C+V`

- 754 行；`AliasFormat`（`:477-602`）为每种 alias 类型给出 4 个候选格式，逐候选 `HasOto`；
- 音源只需 `C`、`- C`、`C -`、`_C`、`V` 五种形状（**没有 `V C`**），所以缺 VC 的 bank 会退化成
  `C + V + C` 三段裸片段；
- 转换长度按辅音类别乘系数（擦音 1.8、塞音/鼻音/塞擦 1.3、送气/半元音/边音 1.2、弹音 0.5，
  `：692-752`）——比 VCCV 简单、比 Arpasing 灵活；
- 需要 `en-cPv.yaml`（模板 588 KB，12200 条词表）+ `g2p-arpabet-plus`。

### 6.4 `EN VCCV` — 采样最连续，但最重

- 1216 行；CZsampa 26 元音 / 28 辅音 + ARPAbet→CZsampa 映射（`EnglishVCCVPhonemizer.cs:31-39`）；
- 测试音源按 reclist 分 **11 个 oto 子库**（`V / _CV / CV / VC / VCC / CCV / CC- / VV / CVC_CV / CV_CVC / high`）；
- 可抄的纯数据表：`vcExceptions`(44-75)、`vvExceptions`(77-90)、`ccFallback`(92-102)、
  `cccExceptions/vcccExceptions`(105-118)、`convel` 分类正则（`:275-283`）；
- **`convel`（VEL 系统）依赖 `UProject/UTrack`**，`SetUp` 拿不到音符时会静默失效；
- 从"参考音频质量"看它最好（`VC/VV/CCV/V C` 本身就是连读段，正好是我们 §4.4 要的连续段历史），
  但音源稀有、alias 上万。

### 6.5 `EN X-SAMPA`

- 854 行；ARPA→X-SAMPA 全表（`:36-42`）；**每次 `ProcessSyllable` 按 oto 存在性猜音源方言**
  （vocaSampa / simpleDelta / miniDelta / enPlusJa / trueXSampa / salem / darkL / Teto，`:230-268`）；
- 需要 `en-xsampa.yaml`（模板 177 行）；`g2p-arpabet`；
- 适合 Delta 系英文音源；alias 命名空间与 ARPAsing 资产不通用。

### 6.6 `EN to JA`（结论：不采用）

- 1244 行；ARPAbet → `en2ja.yaml`（73 KB，~1370 条 + wanakana 表）→ **假名 CV/VCV**，
  缺则退罗马字 VC；《`ValidateAlias` 补丁：`dx→r`、`ng c→n c`、`w c→uw c`、`y c→i c`》（`:853-922`）；
- 依赖英语 ONNX G2P + 日语音源；**不需要 presamp.ini**。

### 6.7 `S-VOICEVOX EN to JA`（不可用）

`SetSinger` 强制转 `VoicevoxSinger` 并读歌手目录 `dictionary.yaml`（`:16-22`），合成走
VOICEVOX 引擎 HTTP `/sing_frame_audio_query`；`HasOto` 命中的是 VoicevoxSinger 生成的
**dummy oto（无 wav 信息）**，对"按 alias 取采样"零价值。排除。

---

## 7. 日语 JA（3 个）+ 跨语言

### 7.1 `JA VCV & CVVC` — Japanese presamp（**首选**）

- 完全 `presamp.ini` 驱动（`Presamp.ReadPresampIni`，`JapanesePresampPhonemizer.cs:47-62`），
  支持 `[ALIAS] VCV / VCVPAD / VCPAD / CROSS_CV / BEGINING_CV / ENDING1 / ENDING2`、
  `[ALIAS_PRIORITY*]`、`[CFLAGS]`（含 `p0`）、`[PRIORITY]`；
- 带 `PresampWatcher`：`presamp.ini` 改动后自动重载（`：64-80`）；
- 喉切 `・` 即使没写进 ini 也尽量成立（`:19`）；另有一张代换表兜底（`:32-36`）；
- 每音 1–3 个音素；**通用性最好**（同一份 ini 同时覆盖 VCV 与 CVVC 音源）。

### 7.2 `JA CVVC`（legacy）

- 298 行，全硬编码：元音表（含 `・`）、37 类辅音表（含 `ky/gy/ny/hy/by/py/my/ry/ty/dy/ch/ts/dz/f/v/ng/l`）、
  代换表（`ty,ch,ts→t`、`j,dy→d`、`gy→g` …，`JapaneseCVVCPhonemizer.cs:69-71`）；
- alias 链：句首 `- {假名}` → `{假名}`；元音/非元音音符走 VV：`{v} {lyric}` → `* {lyric}` → `{lyric}`；
  其余 `* {lyric}` → `{lyric}`（`:175-202`）；
- **VC 插入**：若下一个音的辅音非空，则在当前音尾部插 `{v} {C}`，`vcLength = MsToTick(下一个音的
  preutterance)`（`overlap<0` 时 `preutterance-overlap`），再 `min(总时长/2, ·×VEL)`（`:204-285`）；
- 每音 1–2 个音素；不需要额外文件（无 presamp），但**音源必须符合它的 alias 命名**。

### 7.3 `JA VCV`（legacy）

116 行；`- {假名}` → `{前元音} {假名}` → `* {假名}` → `{假名}`（`JapaneseVCVPhonemizer.cs:56-71`）；
元音表含 `ん`/`ン`/`ng`。每音 1 个音素（无 VC）——**对我们等于放弃衔接段**，只在没有 CVVC 音源时用。

### 7.4 跨语言 "X to JA"（EN/KO/ES/FIL → 日语音源）

审计结论：**不做**。理由（详见 `ENtoJAPhonemizer` 审计）：

1. 它的全部价值在"用 oto 里碰巧存在的 alias 凑近似音"，1244 行里约 600 行是音源兼容补丁；
2. `th→s`、`l→r`、`dx→r` 这类替换会让**参考音频的音素与歌词音素不一致**，等于教模型
   "英语按日语口音唱"——这与"参考音频必须由本乐句采样组成、且音素与目标一致"的前提冲突；
3. 跨语言能力应当放在**多语模型**里（IPA/X-SAMPA 音素 + language id + 多语训练），
   而不是靠替换层。当前 SoulX 已支持 zh/en/yue，mureka-synth 规划 zh/ja/en，
   即"每种语言有自己的音源"就是设计意图。

---

## 8. 与后端语言矩阵

### 8.1 后端 × 语言 × 推荐音素器

| 后端 | 语言 | 推荐音素器 | 音源要求 | 状态 |
|---|---|---|---|---|
| **SoulX-Singer** | 中 | `ZH CVVC` | oto.ini + `presamp.ini` | **已实现**（V6 / P0） |
| | 英 | `EN ARPA`（跑通）→ `EN VCCV`（提质） | `arpasing.yaml` / `envccv.yaml` + ONNX G2P | 未开始 |
| | 粤 | `ZH-YUE CVVC` | 粤语 oto.ini + `presamp.ini`（粤拼） | 未开始（规则与中文 CVVC 同构） |
| **mureka-synth** | 中 | `ZH CVVC` | 同上 | 复用 |
| | 日 | `JA VCV & CVVC`（presamp） | 日语 oto.ini + `presamp.ini` | 未开始 |
| | 英 | `EN ARPA` / `EN VCCV` | 同上 | 复用 |
| 两者都不需要 | 粤（mureka）、日（SoulX） | — | 后端不支持 → **不做** | — |

### 8.2 token 映射缺口（实测）

SoulX `phone_set.json`（2820 条）：

| 前缀 | 条数 | 形态 | 音素器输出 | 缺口 |
|---|---|---|---|---|
| `zh_` | 1201 | `zh_<拼音><声调1-5>`，如 `zh_a1`、`zh_zuo4`、`zh_a5`(轻声) | ZH CVVC 输出**去调**拼音（`ManTone.Style.NORMAL`） | **声调需另取**（从注音/汉字带调拼音） |
| `yue_` | 1529 | `yue_<粤拼><声调1-6>`，如 `yue_aa1`、`yue_aat3` | ZH-YUE CVVC 输出**去调**粤拼（`CanTone.Style.NORMAL`） | **声调需另取** |
| `en_` | 70 | `en_<ARPAbet><0/1/2>`，如 `en_AA0`、`en_AE1` | Arpasing 输出 `aa`/`ae`（**无重音位**） | 需选 0/1/2：默认 `0`，或从 G2P 字典的重音位取 |
| `ja_` | **0** | — | 日语音素器输出假名/罗马字 | **等 mureka-synth 的 token 集** |

其它已确认事实（实测，不是推测）：

- **`zh_` 与 `yue_` 全部带声调数字**，没有"无声调/裸声母"token（`zh_` 里
  `tone1=313, tone2=242, tone3=295, tone4=329, tone5=22`；`yue_` 里 `1–6` 齐全）。
  即模型输入是**音节（含调）级 token**，不需要逐音素——`tools/score_to_meta.py` 已按此输出；
- **`en_` 是"元音带重音位 + 辅音不带"**：15 个元音 × `{0,1,2}` = 45，加 25 个辅音 = 70。
  所以 Arpasing 的 `aa` 必须补一个重音位（默认 `0`，或从 G2P 字典取）；
- `vb_inventory.py` 已有 `zh_<base><tone>` 的正则与覆盖统计，§8.2 的声调补充应在这里统一做。

### 8.3 每音音素段数 → prompt 长度

| 音素器 | 每音段数 | 相对 prompt 长度 | 备注 |
|---|---|---|---|
| `ZH CVVC` / `ZH-YUE CVVC` | 1–3 | 实测 51 s 曲 64 unit / 23.6 s | 已冻结（V6） |
| `ZH VCV` | 1–2 | 更短 | 缺 VC |
| `ZH CVV` / `CVV+` | 2–3 | 更短（尾韵是 `_X` 采样） | 音源稀有 |
| `JA presamp`/`JA CVVC` | 1–3 | 与 CVVC 同量级 | — |
| `EN ARPA` | 2（双音素） | **最长**（约 2× 音素数） | 段短、数量多 |
| `EN VCCV` | 2–4 | 长但段更连续 | prompt 质量最高 |
| `EN C+V` | 2–4 | 中 | 折中 |

---

## 9. 对采样器实现的直接影响（P1 待办）

1. **声调补充层（zh / yue）**：音素器用去调拼音/粤拼查 oto（必须如此），但模型 token 要带调。
   实现上要把"歌词 → 带调拼音/粤拼"作为独立一步（`csharp-pinyin` 的 `ManTone`/`CanTone`
   带调模式，或我们自己的注音表），与 alias 选择解耦。**这是中/粤接入的第一优先。**
2. **英语 ONNX 依赖**：需要决定 (a) 打包 OnnxRuntime 并内置 `g2p-arpabet*.zip`，
   或 (b) 仅用 `dict.txt` + OOV 强制用户手写音素。P0 阶段建议 (b)（零额外依赖），P1 再评估。
3. **`presamp.ini` 检查器**：歌手包缺 `presamp.ini` 时 ZH CVVC / ZH-YUE CVVC / JA presamp
   会**静默退化**（拼音直通 → 找不到 alias → OpenUtau 报"没找到 oto"）。应在我们的
   `mureka_sampler.json` 里加一条启动自检，明确报错而不是静默。
4. **每音多音素的归并**：P0 已知限制"多音素 note 归并粗糙（VC/VV/R 时长并入前 note）"在
   EN（2–4 段）和 JA CVVC（VC 插入）下会更明显 → 必须按 OpenUtau 的
   `Phoneme.position` 精确累加，而不是"合并到前一个音符"。
5. **alias → 采样的可逆性**：13 参协议**不传 alias 名**，我们靠
   `(in wav 内容, offset, length, consonant, cutoff)` 反查。EN 的 CAV/CCV 与 VCCV 的多子库
   （11 个 oto.ini）会让"同一段 wav 不同 offset"变多 —— 反查必须带上 oto 索引（P0 已按
   wav 内容哈希做，需扩展成 (wav, offset, 音高后缀) 三元组）。
6. **不建议做的**：跨语言 `X to JA`、`S-VOICEVOX EN to JA`、`Presamp Sample`（Debug only）。

---

## 10. 风险与未决问题

| # | 问题 | 影响 | 处理 |
|---|---|---|---|
| 1 | mureka-synth 的日语 token 集未知（`ja_*` 不存在） | 日语链路无法验证端到端 | 等后端；先做"假名 → IPA/罗马字"中间层 |
| 2 | 英语 G2P 需 ONNX（4.3 MB）+ 重音位映射 | 分发体积、映射正确性 | P0 用字典-only，P1 评估 ORT |
| 3 | EN VCCV / X-SAMPA 音源稀有 | 只有 ARPAsing 音源时质量受限 | 先把 ARPAsing 做通，VCCV 作为"提质路径" |
| 4 | 粤语 CVVC 音源（带 presamp.ini 的粤拼库）是否存在、质量如何 | SoulX 粤语能力无法发挥 | 需要一次音源调研（同 `voicebank-inventory.md` 的方法） |
| 5 | ZH-YUE CVVC 去调后，`presamp.ini` 的 `[VOWEL]` 必须写去调粤拼 | 音源 ini 写错就静默失败 | §9.3 的自检覆盖 |
| 6 | `SyllableBasedPhonemizer` 的 `convel` 依赖工程状态 | 若将来我们自己渲染（不走 OpenUtau），VEL 需自算 | 记录为已知差异 |

---

## 11. 复现命令

```powershell
# 列出所有内置音素器（tag + 显示名 + 语言）
Select-String -Path _research/OpenUtau/OpenUtau.Plugin.Builtin/*.cs -Pattern '\[Phonemizer\('

# 只看目标语言
Select-String -Path _research/OpenUtau/OpenUtau.Plugin.Builtin/*.cs -Pattern 'language:\s*"(ZH|ZH-YUE|EN|JA)"'

# 确认 Release 可用（排除 #if DEBUG）
Select-String -Path _research/OpenUtau/OpenUtau.Plugin.Builtin/PresampSamplePhonemizer.cs -Pattern '#if DEBUG'

# 后端 token 集分布
python -c "import json,collections;ps=json.load(open('build/ref/phone_set.json',encoding='utf-8'));print(collections.Counter(p.split('_')[0] for p in ps if not p.startswith('<')))"
```
