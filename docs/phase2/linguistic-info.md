# 语言学信息如何传给采样器（时长 / 音素 / 音高 / 边界）

> 传统 UTAU resampler 只处理**一个音**：拿到一段切好的 wav 和 13 个参数，做变调+拉伸就写回去。
> 它完全不需要知道"这是哪个音素、多长、在乐句里的第几个字"。
>
> 我们的采样器不一样：它把**整个乐句**一次性交给零样本 SVS 模型，输入是
> 「参考音频 + 音素序列 + 每音时长 + F0」。也就是说它必须拿到**语言学信息**——
> 而 UTAU 协议里没有这个通道。
>
> 本文回答：模型到底需要什么、现有协议实际携带了什么（逐字段）、真正缺的是什么、
> 缺口怎么补、以及有哪些"协议外通道"可选。结论用于 P1 实现。

---

## 0. TL;DR

1. **协议其实已经携带了时长和音高，唯独没有携带"音素身份"**。逐字段核对（§3）：
   - **时长**：resampler 拿到 `offset / length(durRequired) / consonant / cutoff`，
     wavtool 另外拿到 `dur@tempo±durCorrection`（tick）与 `stp`——两者合起来可以**精确重建**
     每个音素的毫秒区间；
   - **音高**：resampler 拿到 `pitch`（音名，如 `C4`）+ `pitchbend`（base64 RLE，5 tick 网格，
     含颤音/PITD 结果）；
   - **tempo**：全局 `%tempo%` + 每音素 `!{tempo}` + `dur@tempo` 里的 `adjustedTempo`；
   - **音素身份/歌词**：**协议里根本没有**，只能从 `in` wav 反查 oto。
     OpenUtau 把 oto 的 wav 复制成 `src-{xxh32(singer)}-{xxh32(oto.set)}-{xxh32(oto.wav)}.wav`
     （`OpenUtau.Core/Classic/VoicebankFiles.cs:19-27`）——这是**确定性的反查钥匙**。
2. **因此"给采样器加语言学信息"不是改协议，而是把反查做成确定性的**：
   src 名三元组 + `offset/consonant/cutoff` 打分 → oto 条目 → alias → 音素。
   P0 目前用"wav 内容哈希 + offset 打分"逼近，P1 应改成 **xxh32 精确匹配**（§4.1）。
3. **模型侧真正缺的是"音素→token"这一步的语义**：中文/粤语的 token 带声调，而音素器
   Romanize 时去调（见 [`phonemizer-audit.md`](phonemizer-audit.md) §8.2）。
   这部分**不能从协议拿**，必须由我们自己的 G2P 补。
4. **音符边界**协议不给，但**是 alias 序列的纯函数**：CV 类 alias 起一个新音，VC 类归属前一个音。
   `+` / `+~` 转音符在 OpenUtau 内部已被合并（`UPart.Validate`：`lyric.StartsWith("+")` 且紧邻
   → `Extends`），所以到协议层 `note_type` 恒为 2、时长已合并、转音的音高移动留在 pitchbend 里。
   决策 A 已采纳，唯一待验证点是"官方 meta 用 type 3，我们用合并 type 2"的听感差异（§4.3）。
5. **melos 的实证**：它也是"整句化"的外部 resampler，但它是音色重绘（不放音素），
   所以从不需要音素身份；它证明了 **temp.bat 是唯一真相源**、**stub+sidecar+异步回填**是
   解决"必须立刻返回 wav"的正确姿势（§6）。我们是第一个真正需要音素信息的整句采样器。

---

## 1. 模型需要什么（对 `svs/v1` meta 的逐字段拆解）

| meta 字段 | 语言学含义 | 采样器从哪来 |
|---|---|---|
| `phoneme` | 每音 token 序列（`zh_<拼音><调>` / `yue_<粤拼><调>` / `en_<ARPA><重音>`），休止用 `<SP>` | alias → 音节 + 我们自己的 G2P 补声调/重音 |
| `duration` | 每音时长（秒，字符串逐项相加） | wavtool `dur@tempo` + resampler `length` |
| `note_pitch` | 每音 MIDI 音高 | resampler `pitch`（音名） |
| `note_type` | 1=休止、2=正常、3=同音延续（`-`/`+~`） | 决策 A：OpenUtau 已合并 → 恒 2（`<SP>` 用 1）；转音走 f0（§4.3） |
| `f0` | 50 fps 基频（Hz） | `pitch` + `pitchbend`（5 tick 网格）解码 |
| `text`（可选） | 显示用歌词 | 可从 alias 反推，模型不用 |

**关键差异**：传统 resampler 一个 note 一次调用、只管一段音频；模型要的是**整句成谱**，
所以"每音素的时长"必须准到毫秒、"每音素的 token"必须和音频里的发音一致。

---

## 2. 为什么传统 resampler 不需要这些

| | 传统 resampler（resampler.exe） | 我们（零样本 SVS 采样器） |
|---|---|---|
| 输入 | 一个音素的 oto 切片 | 整句参考音频 + 音素序列 + 时长 + F0 |
| 输出 | 该音素的变调/拉伸结果 | 整句音频，再切片回每个音素 |
| 需要音素身份？ | **不需要**（只做信号处理） | **需要**（token 决定发音） |
| 需要时长？ | 只需自己那一段（`length` 足够） | 需要**全句**每段的边界 |
| 需要音高？ | `pitch` + `pitchbend` 够用 | 同样够用（这部分协议已经满足） |
| melos（整句化先例） | 不需要音素（音色重绘） | — |

所以"协议缺语言学信息"不是 OpenUtau 的缺陷，而是**我们的需求超出了经典协议的语义**。

---

## 3. 现有通道：逐字段清单（源码级）

OpenUtau 的 `ClassicRenderer` 走外部 resampler 时，真正跨越进程边界的信息只有三样：
**`temp.bat`（控制+时长+包络）、13 个位置参数、`src-*.wav` 文件名**。

### 3.1 `temp.bat`（`OpenUtau.Core/Classic/ExeWavtool.cs:103-144`）

全局段：

```bat
@set tempo={phrase.phones[0].tempo}      # 全局 tempo（BPM）
@set samples=44100
@set oto={cacheDir}                       # 只是目录
@set tool={wavtool exe}
@set output={tempPath}                    # 整句输出（相对 cachedir）
@set helper=temp_helper.bat
@set cachedir={cacheDir}
@set flag="{globalFlags}"
@set env=0 5 35 0 100 100 0               # 默认包络
@set stp=0
```

每个音素（`index` 从 0 递增，`total` = 本乐句音素数）：

```bat
@set resamp={resampler exe}
@set params={volume} {modulation} !{tempo} {base64 pitchbend}
@set flag="{flags}"                        # 用户/表达式 flags，如 g-6
@set env={p1 p2 p3 v1 v2 v3 v4 ovr p4 p5 v5}   # 11 token 包络
@set stp={skipOver}                        # ms
@set vel={velocity}
@set temp="%cachedir%\{relOutputFile}"     # 该音素的 res-*.wav
@echo ####----(index/total)                # ← 进度条里带 index/total
@call %helper% "{inputTemp}" {toneName} {dur} {preutter} {offset} {durRequired} {consonant} {cutoff} {index}
```

其中 `dur = {phone.duration}@{phone.adjustedTempo}{±durCorrection}`（tick 与 ms 修正混写），
`toneName` 如 `C4`。**注意 `total` 就在 `@echo` 行里**——这是官方给出的"本乐句共几个音素"，
不必靠数 `@call` 行（P0 现在是数组长度推断，可改成读 `(i/N)`）。

若该音素是 `direct`（休止/静音），不调 resampler，直接：

```bat
@"%tool%" "%output%" "%oto%\{inputTemp}" {offset} {phone.durationMs:F1} %env%
```

`temp_helper.bat`（固定 4 行，`：95-101`）才是参数装配处：

```bat
@if exist %temp% goto A
@"%resamp%" %1 %temp% %2 %vel% %flag% %5 %6 %7 %8 %params%
:A
@"%tool%" "%output%" %temp% %stp% %3 %env%
```

对照 `ExeResampler.DoResamplerReturnsFile`（`:103-104`）的独立调用形态，13 参 = 
`in, out, pitch, velocity, flags, offset, length, consonant, cutoff, volume, modulation, !tempo, pitchbend`。

### 3.2 13 个参数各自携带什么

| # | 参数 | 内容 | 我们能拿来做什么 |
|---|---|---|---|
| 1 | `in` | `src-{xxh32(singer)}-{xxh32(set)}-{xxh32(wav)}.wav` | **反查 oto（音素身份的唯一钥匙）** |
| 2 | `out` | `res-*.wav` 路径 | 切片回填 |
| 3 | `pitch` | 音名（`C4`），已含 SHFT/alt 的 tone | `note_pitch` |
| 4 | `velocity` | 100 = 原速 | 影响辅音拉伸（`consonantStretchRatio`） |
| 5 | `flags` | 表达式 flags（`g-6`、`Mt` 等） | 音色条件，模型暂无对应；**不可靠的走私通道**（§5.3） |
| 6 | `offset` | 相对 oto 的起点偏移（ms） | alias 反查 + 取段 |
| 7 | `length` | `durRequired`（ms，已含 skipOver、向上取整到 50 ms） | 时长上限；**不精确**（被取整） |
| 8 | `consonant` | oto 辅音区（ms，含 pulled） | 辅音段边界 |
| 9 | `cutoff` | oto 截断（负值表示相对 file end） | 元音段边界 |
| 10-11 | `volume` / `modulation` | % | 模型无对应（OpenUtau 后处理） |
| 12 | `tempo` | `!{tempo}` | tick↔ms |
| 13 | `pitchbend` | base64 int12 扁平音分数组 + `#N#` RLE，5 tick 网格（相对音高） | **F0 曲线** |

### 3.3 wavtool 的 4+11（时间线的权威来源）

wavtool 每次调用：`output, input(该音素已渲染 wav), stp(skipOver ms), dur, env[11]`。
`dur` 是 **tick@tempo±修正**，是唯一**未经 50 ms 取整**的时长；`stp` 是"输入音频里
属于音符之前的引导长度"。累加规则（melos 的实现，`hifi_dsp/src/phrase.rs:87-160`）：

```
cursor = 0
for step in steps:
    start = cursor - ovr        # ovr = env 的第 8 个 token（overlap，ms）
    end   = start + dur
    cursor = end
```

也就是说：**把 wavtool 调用按顺序排好、每条取 `stp`/`dur`/`env`，就能重建整句的样本级时间线**，
不需要任何乐谱信息。这正是我们要的地基。

### 3.4 `src-*.wav`：音素身份的唯一钥匙

```csharp
// OpenUtau.Core/Classic/VoicebankFiles.cs:19-27
public string GetSourceTempPath(string singerId, UOto oto, string ext) =>
    Path.Combine(cachePath,
      $"src-{XXH32(singerId):x8}-{XXH32(oto.Set):x8}-{XXH32(oto.File):x8}{ext}");
```

三元组 = **歌手 id / oto 子库名（`oto.Set`，多音阶或多音色库时不同）/ wav 相对路径**。
`XXH32` 是 `K4os.Hash.xxHash` 的标准 32 位（seed 0）。这意味着：

- 我们可以在自己的音源索引里**离线算同样的三元组**，把 `in` 文件名直接映射到
  (set, wav) 候选集，再在候选集里按 `offset/consonant/cutoff` 选唯一 alias；
- 这比 P0 现在的"大小 + 前 4 KB 内容哈希"既快又准（多个 alias 共用同一个 wav 时也能收敛）。

### 3.5 pitchbend 编码（F0 通道）

OpenUtau 写出的第 13 参是**扁平音分数组**（不是经典 UTAU 的 `(长度, 音高)` 对）：

```csharp
// OpenUtau.Core/Util/Base64.cs: Base64EncodeInt12(int[] data)
//   每个值 → 2 个 base64 字符（12 bit 有符号）
//   连续重复 → '#' + 重复个数 + '#'   （如 {0,0} → "AA#1#"）
// OpenUtau.Test/Core/Util/Base64Test.cs 固定了这组用例
```

数组来源（`ResamplerItem.cs:105-124`）：

```
pitches[i] = round( 项目音高曲线(cent) - phone.tone * 100 )
```

即**相对本音符音高的音分偏移**，含颤音/PITD/滑音结果，网格 = 5 tick；
数组长度覆盖 `pitchLeadingMs .. envelope[4].X`（含前导与尾巴）。
所以 F0 的完整重建是：`f0 = midi_to_hz(tone) * 2^(cents/1200)`，网格
`5 × 60000 / (480 × tempo)` ms/点（`Base64` 是纯编码器，没有语义；melos 与 P0 都把它
当均匀网格序列解，实测一致）。

---

## 4. 缺口与恢复方式

### 4.1 音素身份 / alias

- **现状（P0）**：用 `in` 的路径名 → 大小 → 前 4 KB 内容匹配，再按
  `|offset差| + 0.5·|consonant差| + cutoff 同号` 打分选 alias（`tools/mureka_sampler.py:951-1010`）。
- **P1 改进**：解析 `src-{a}-{b}-{c}`，用 `xxh32` 直接定位 `(set, wav)`，候选集通常 < 20 条，
  再用 `offset` 精确定位 → 唯一 alias。**打分只作为兜底**。
- 影响：alias → 音节（`zh_yin1`）→ token；这一步错了整句 token 就错。

### 4.2 声调 / 重音（协议完全没有）

- 音素器输出**去调**拼音/粤拼（`ManTone.Style.NORMAL` / `CanTone.Style.NORMAL`），
  模型 token 带调（`zh_ 1201` 条含调 1–5、`yue_ 1529` 条含调 1–6）。
- 恢复方式：**我们自己的 G2P**（歌词汉字 → 带调拼音/粤拼）+ 音源词典；alias 只用来对齐
  "是哪几个音"，不用来定调。P0 现在是按 `[tone, 5, 1, 2, 3, 4]` 顺序猜第一个存在的
  token（`mureka_sampler.py:1013-1019`），属于占位实现。
- 英语：`en_` 是"元音带 0/1/2 重音 + 辅音不带"，Arpasing 不输出重音位 → 需从
  G2P 词典（CMUdict 式）取，缺省填 0。

### 4.3 音符边界 / `note_type`（含 `+` 与 `+~` 的真实语义）

**OpenUtau 侧：任何以 `+` 开头的歌词都是"延续音"，只要与前一个音紧邻就被合并**
（`OpenUtau.Core/Ustx/UPart.cs:157-165`）：

```csharp
if (note.Prev != null && note.Prev.End == note.position && note.lyric.StartsWith("+")) {
    note.Extends = note.Prev.Extends ?? note.Prev;
    note.Extends.ExtendedDuration = note.End - note.Extends.position;
}
```

- `+` = 普通延长；`+~`（与 `+*`）= 同音节的"转音/复唱"标记——VOCALOID/SVP 的 `-`
  在导入时就被映射成 `+~`（`SVP.cs:193`、`Midivs`/`MidiWriter.cs:210`、`MusicXML.cs:174-176`）；
- 但判定只看 `StartsWith("+")`，所以**只要紧邻，`+` 与 `+~` 的合并结果完全一样**；
- 两者只在"不紧邻"（音符重叠或有空隙）时才分道：此时不合并，`+~` 作为独立音符进入音素器，
  被 `SyllableBasedPhonemizer.IsSyllableVowelExtensionNote`（`:1429`）认成"不占新音节"。
  这条通路只对英语系（ARPAsing / VCCV / C+V / X-SAMPA）有意义；对中文 CVVC 它会拼出
  `{prevV} +~` 这种不存在的 alias 直接报错。
  **结论：在 zh / yue / ja 上 `+` ≡ `+~`**（与我们的实测一致）。

**协议层看到什么**：合并后的父音符只有一个 phone，时长 = `ExtendedDuration`；
而 `ResamplerItem.pitches` 是按整段算的（`phrase.pitches` 覆盖所有 uNotes，
`PhraseSource.PhraseNotes` 会把延伸音符加回来），所以**第 13 参 pitchbend 天然包含转音的音高移动**。

**决策 A（已采纳）：OpenUtau 路径 `note_type` 恒为 2，转音只由 f0 表达。**

- 理由：合并发生在上游，协议层拿不到"这里原本是一个 `+~`"；而模型侧 `note_type` 只是
  `nn.Embedding(256, type_dim)` 的一个特征（`soulxsinger.py:31,179`），不改变
  `mel2note`/`<BOW>/<EOW>` 结构——所以"省掉 3"不会让谱面结构出错；
- **待验证**：V6 实验喂的是**官方 meta（保留 type 3）**（51 s 例曲里有 13 个），
  而 P0 路径会把转音并成"一个长 note(type 2)"，模型看到的音节边界数不同。
  这是目前**唯一尚未听测的差异**，P1 必须先做 A/B：用同一批 phones 造两份 meta
  ① 合并成 type 2 ② 按 pitchbend 的稳定音高段拆成 `2 + 3`，对比 ±50c / MFCC / 主观。

**若 A 的 A/B 结果不佳，两条低成本补救（都不需要改 OpenUtau）**：

1. **按 pitchbend 拆音**：在合并音符的音高曲线上找"稳定段"（例如连续 ≥ 80 ms 内变化
   < 30 cent），把后段拆成 `note_type=3`，token/text 复制前一个——这正是官方 meta 的形状；
2. 只在 `dur` 明显长于最短音符、且 f0 有 ≥ 1 半音级跳变时才拆，避免过度拆分。

**一处需要说明的内部不一致**（代码层面，不影响听感结论）：

| 位置 | 对 type 3 的处理 |
|---|---|
| `tools/score_to_meta.py` | 照官方约定：`-`/`~` → 3，token/text 取前一个音节，保留自己的时长与音高（`:688-710`） |
| `tools/build_cvvc_prompt.py` | 只影响**参考音频**：`ty == 3` 的时长并入前一个 unit、不新增 unit（`:291-294`），避免"为为/群群"重复 |
| `tools/mureka_sampler.py` | OpenUtau 路径：上游已合并 → 恒输出 2（`:1353-1377`） |

`build_cvvc_prompt.py` 里累加的 `target_dur` 目前**只写不读**（stretching 时代遗留，见 §3.5 注），
P1 清理时应删掉或改成"按需补静音"。

- 音符边界 = **alias 序列的纯函数**：CV 类 alias（`- X`、`X`、`_X`）起一个新音，
  VC 类（`V C`、`V V`）归属**前一个音**的尾巴。P0 的 `plan` 就是这个规则。
- 校验手段：`dur` 累加得到的音素区间，必须能拼成"音符时长 + 前导"——不一致就说明
  alias 归类错了（应作为自检项）。

### 4.4 tempo map

- 协议只给"当前音素的 tempo"和 `dur@adjustedTempo`，没有整张 tempo 表。
- 对模型足够：我们只需要把**每个音素**的 tick 换成 ms（用它自己的 tempo），
  不需要全局 BPM 曲线。变速段落也能正确（每音素自带 tempo）。

### 4.5 表情曲线（DYN/VOL/ATK/DEC/gender…）

- **不进协议**：OpenUtau 在拿到整句音频后自己施加（`Renderers.ApplyDynamics`，`ClassicRenderer.cs:97`）。
- 模型也没有这些条件 → 我们不需要，保持"只做音素/时长/F0"这条边界。

### 4.6 静音与呼吸

- 休止是 `direct` 调用（无 resampler），`in` 是空/静音 wav，`env` 里带包络。
- 呼吸（`-`/`R`）走 `{prevV} R` 这类 alias，仍是普通音素调用。
- 模型需要 `<SP>`：把连续 direct 段映射成 `<SP>` 音符。

---

## 5. 备选通道评估

| # | 通道 | 可行性 | 评价 |
|---|---|---|---|
| **A** | **`temp.bat` + 13 参 + `src-*` 反查（现行）** | ✔ 已跑通 | 零侵入、不 fork；唯一代价是"反查"要自己做对 |
| B | 自带 phonemizer 插件写 sidecar JSON | ✘ | 本版本的 JS 音素器沙箱只有 `readText`（`OpenUtau.Core/Js/JsPhonemizer.cs:85-101`），**不能写文件**；也不支持加载原生 DLL 音素器（只有 `.oudep` + JS） |
| C | 用 `flags`（第 5 参）走私 | ▲ | `EscapeFlags` 会剥掉 `& / \ | < > " ' ! : #`（`ExeWavtool.cs:152-174`），base64 必含 `/` → **不可用**；只适合短 ASCII 提示（如语言标记 `mk=en`） |
| D | 内建 C# resampler（直接拿 `RenderPhrase`：notes/lyrics/phonemes/pitches/curves 全都有） | ✘ | 需编译进 OpenUtau（= fork 或上游 PR）；`HifisamplerResampler`/`WorldlineResampler` 走的就是这条路 |
| E | classic UTAU plugin（`plugin.txt`） | ✘ | 只在编辑期跑、拿到的是 UST，不参与渲染（`OpenUtau.Core/Classic/Plugin.cs`） |
| F | 自建 HTTP 服务 + 状态目录（P0 现状） | ✔ | 这是"缓存/协调"通道，不是信息通道；但可以承载"我们算出并缓存的语言学结果" |
| G | 让用户在歌词里写 `[a b]`（phoneticHint） | ▲ | 可作逃生舱（改音素/改调），不该成为主路径 |
| H | 上游 PR：给 resampler 增加 sidecar（例如在 cacheDir 写 `phrase.json`） | 待议 | 最干净；但需要 OpenUtau 接受，且 we 不想 fork —— 可先作为"提案"提交，不阻塞 |

**结论：A 为主，F 做缓存，G 做逃生舱，H 只在必要时提。**

---

## 6. melos 给的三条经验（源码级）

1. **pass 判定要四重指纹**：`batch_id = fnv1a64(len, mtime_ns, bytes)`；
   `expected_steps` = `@call` 行数 + `$direct` 行数；`output` 路径匹配且输出文件不存在/比 bat 旧；
   `mtime ≤ 900s`；再加"继承 env（`tool`/`output`）与本进程一致"以排除 C# 直调
   （`hifi_client/src/bat_inspector.rs:362-374, 592, 843-903`）。
2. **stub + sidecar + 异步回填**：宿主必须**立刻**看到 wav，所以先写 64 样本静音 stub
   （`write_stub_wav`），真音频走 sidecar（`<out>.wav.melos`），整句合成后用
   **generation + stub 双闸门**回填（`execute_fenced_backfill`）。
   → 这正好解决 P0 的已知限制 #1（"所有 resampler 要等到齐，最后一个才合成"）。
3. **顺序即语义**：时间线全靠 wavtool 调用顺序 + `stp/dur/env` 复刻，不依赖任何乐谱通道。
   → 我们的"音素边界"也必须这样推，而且要把"alias 归类"作为唯一的语义来源。

它自己没有音素信息需求（纯声学重绘，`pipeline.rs:333-485` 只做 HN-SEP→Mel→F0→vocoder），
所以"音素身份"这件事**没有先例可抄**，只能按 §4.1 的办法自己补。

---

## 7. 实现建议（P1 分三步）

| 步 | 内容 | 验收 |
|---|---|---|
| **P1a 确定性反查** | 解析 `src-{a}-{b}-{c}` → 离线 xxh32 索引；`offset` 精确定位；读 `@echo (i/N)` 得 `total`；音符边界改用"alias 归类 + `dur` 累加自检" | 任意乐句里 alias 反查 100% 唯一；`Σ dur` 与 `stp+env` 时间线误差 < 1 ms |
| **P1b 语言学层** | 汉字→带调拼音/粤拼（独立于 alias）；英语 ARPA→加重音位；输出 meta 的 `phoneme` 由"token 表"生成而不是猜 | 短例曲/51 s 例曲的 token 序列与人工标注逐音一致（含声调） |
| **P1c 非阻塞** | 照 melos 的 stub + sidecar + 回填，替换 P0 的"等锁"方案 | 渲染线程数=1 时也不超时；OpenUtau 里拖动播放不卡 |
| **P1d `note_type` A/B** | 同一批 phones 造两份 meta：① 转音并成 type 2（决策 A）② 按 pitchbend 稳定段拆成 `2+3`；在 51 s 例曲的 13 处转音上对比 | ±50c / MFCC 不劣于 A，且主观上长转音不起音才选 ②；否则维持 A |

**不做**：flags 走私（字符集不安全）、phonemizer 插件写文件（沙箱只读）、内建 C# resampler（等于 fork）。

---

## 8. 未决问题

1. 日语（等 `ja_*`）：mora 边界是否要作为独立 token 传？现在只能按 `-` 拼多音素，需要模型侧确认语法。
2. 英语重音位：Arpasing 的 `aa` 是否总该配 `AA0`？还是应从词典取 `AA1`（重读）——影响可懂度，需 A/B。
3. 粤语声调：`yue_` 有 6 个调，音源 oto 去调录制时，模型是否仍能正确渲染入声（`-p/-t/-k`）？需要一次实测。
4. 是否值得向上游提 **sidecar 提案**（H）：若 OpenUtau 愿意在 `cacheDir` 落一份 `phrase.json`
   （notes/phones/lyrics），我们的反查就可以全部退役，长期更稳。
