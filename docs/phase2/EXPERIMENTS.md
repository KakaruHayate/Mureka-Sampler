# 第二阶段实验：参考音频（prompt）策略与模式对照

- 日期：2026-12-11
- 目的：回答"用 UTAU 音源怎么造参考音频最好"，以及"score vs melody 哪个才是采样器的输入"
- 后端：SoulX-Singer 0.7B（`models/svs-f16.guq.gguf`，ggml+Vulkan，RTX 2070）
- 服务：`svs_serve --port 7701`，`steps=32`、`cfg=3`、`cache=true`、`seed=2026`
- 测试谱面（均为官方 example，未改动）：
  - 短：`_research/sv-research/SoulX-Singer/example/audio/zh_target.json`（6.7s，20 notes）
  - 长：`build/ref/target_meta.json`（= example/audio/music.json，50.9s，86 notes）
- 音源：东方栀子 Era CVVCHN -酡颜-（三音阶 CVVC，B3/D#4/G#4；本地 `data/voicebanks/`，不进 git）

> 作为后续章节的 "实验 A/B/C/D/S"，代码与中间产物在 `_research/phase2-exp/`（不进 git）；
> 听感包在 `out/phase2/listen/`（16-bit 归一化，不进 git）。

---

## 1. 指标定义

| 指标 | 定义 | 解读 |
|---|---|---|
| `±50c` / 中位音分 | 输出 F0（FFT 自相关 YIN-lite，10ms hop）与目标 F0 在帧级比较 | 音高跟随；>90% 算好 |
| MFCC 余弦 | 输出与音源 120 个 CV 取段的 MFCC(1..20) 均值+方差余弦 | 音色相似度（越接近 1 越像音源）|
| `std` | 同上向量的标准化距离 | 越小越像 |
| peak / clip | float wav 的峰值与 >0.999 占比 | 仅作电平参考（模型输出未归一）|
| 墙钟 / denoise / vocoder | 服务端返回的 timings | 性能 |

`score` 模式的"目标 F0"= 每个 note 的 MIDI 音高（常数）；`melody` 模式 = meta 里
逐 20ms 的 f0。两者都用同一份目标谱面。

---

## 2. 参考音频策略（短例曲，score 模式横比）

统一 `score` 模式，隔离"参考"这一个变量：

| 代号 | 参考音频构造 | 长度 | ±50c | 中位音分 | MFCC 余弦 | denoise | 墙钟 |
|---|---|---|---|---|---|---|---|
| A | 单韵母 `a`，B3，1.2s | 1.18s | 66.1% | 33.3 | 0.628 | 1.25s | 3.0s |
| B | 36 个代表性音节，B3，14s | 14.03s | 68.8% | 28.4 | 0.720 | 2.20s | 5.2s |
| B2 | 同 B，D#4 + 0.5s 尾静音 | 13.17s | 68.0% | 28.0 | 0.710 | 2.68s | 3.1s |
| C | 目标音节顺序、统一 D#4 | 6.42s | 65.1% | 29.6 | 0.532 | 1.56s | 4.0s |
| D2 | 目标前 2.2s 的拼接粗渲染（fit duration）| 3.42s | **72.2%** | **26.0** | **0.736** | 1.39s | 1.7s |
| D5 | 目标前 5s 的拼接粗渲染 + 0.5s 尾静音 | 6.72s | 69.3% | 29.4 | 0.733 | 1.51s | 1.9s |
| D-all | 整段目标（8.4s）当参考 | 8.38s | 68.4% | 31.4 | 0.576 | 1.66s | 1.9s |

结论：

1. **"目标前缀粗渲染"（D2/D5）在两个指标上都最好**；整段目标（D-all）反而差——
   内容泄漏 + 长参考让注意力分散；
2. 单韵母（A）音色信息不足，MFCC 明显掉；
3. 纯音节库（B）稳定但不如目标前缀贴；
4. 参考长度 2–7s 都可用，短例曲上 2.2s 最好，长例曲上 5s 最好 → **取 3–5s**；
5. 尾静音对短例曲无明显收益（B vs B2），但符合"参考音频应以静音收尾"的通用经验，
   长例曲里保留。

---

## 3. 模式对照：score vs melody（本阶段最重要的结论）

同一份参考、同一份目标谱面：

| 参考 | 模式 | ±50c | ±100c | 中位音分 |
|---|---|---|---|---|
| D2（3.4s 前缀）| score（我们的运行时，带 f0）| 72.2% | 83.2% | 26.0 |
| D2（3.4s 前缀）| score（**去掉 f0**，官方语义）| 77.1% | 84.7% | 16.8 |
| D2（3.4s 前缀）| **melody** | **93.9%** | **97.5%** | **8.9** |
| D5（6.7s 前缀）| score（带 f0）| 69.3% | 82.6% | 29.4 |
| D5（6.7s 前缀）| **melody** | **94.5%** | **97.3%** | **7.5** |

51s 例曲：

| 参考 | 模式 | ±50c | ±100c | 中位音分 | MFCC 余弦 | 墙钟 |
|---|---|---|---|---|---|---|
| S4a 自身前 2.2s | melody | 96.3% | 98.7% | 8.1 | 0.887 | 8.5s |
| S4a 自身前 5s | melody | **97.2%** | **99.3%** | **7.7** | 0.887 | 9.1s |
| S2 音节库 14s | melody | 96.3% | 98.3% | 8.1 | 0.881 | 10.9s |
| S4a 自身前 5s | score（带 f0）| 68.1% | 84.4% | 27.8 | 0.880 | 8.9s |
| S4a 自身前 5s | score（**去掉 f0**）| 87.7% | 92.4% | 12.8 | 0.904 | 9.4s |

解读：

- **melody 模式（连续 F0 条件）把音高跟随提到 ~94–97%**，中位误差 8 音分；
- score（离散 note_pitch 条件）即使按官方语义去掉 f0，也只有 77–88%，中位误差
  13–17 音分——模型会自己发挥滑音/颤音，与目标对不上。对 UTAU"音高曲线是手工
  表情"的场景不可接受；
- 结论：**采样器的正确输入面是 pitch 曲线（F0），不是 MIDI 音符**。这与 UTAU 的
  pitchbend/vibrato 机制天然一致，也是用户一开始的判断。

> **运行时契约偏差（重要发现，已于 2026-12-23 修复）**：官方 Python
> （`soulxsinger.py` 的 `infer`）在 `control="score"` 时把 prompt/target 的 f0 全部
> 置零，音高只走 note_pitch；而第一阶段 C++ 运行时（`src/svs/conditioner.cpp`，以及
> parity 参考 `tools/ref_svs.py`）当时在 score 模式下**仍把 meta 里的 f0 喂进
> f0_encoder**。所以"带 f0 的 meta + score 模式"实际上是两个音高通道互相打架，
> 上表 68% 那一行就是它。
>
> **修复**：`Conditioner::run` 在 score 模式把 f0 bin 置 0（只用 note_pitch），
> melody 模式才用 f0；`ref_svs.py` 同步修正；顺带对齐了 `--shift` 在 score 模式平移
> prompt note_pitch 的行为（`soulxsinger.py:175-176`）。规避手段（score 不写 f0）
> 不再需要。**修复前用「带 f0 的 meta + score」得到的结果不再能视为 faithful score
> mode**；参考 dump 也必须用新 `ref_svs.py` 重生成（旧 dump 与新代码 cos 0.623）。
> 采样器默认仍用 melody，不受影响。

---

## 4. 51s 例曲的三个成片（听感包里的 song_1..4）

| 文件 | 参考 | 模式 | ±50c | MFCC | 说明 |
|---|---|---|---|---|---|
| `song_1_vowel_bank_melody.wav` | S2 音节库 14s | melody | 96.3% | 0.881 | 固定 prompt（交互模式原型）|
| `song_2_prefix2s_melody.wav` | 自身前 2.2s | melody | 96.3% | 0.887 | 高质量模式（短）|
| `song_3_prefix5s_melody.wav` | 自身前 5s | melody | 97.2% | 0.887 | **本阶段最佳** |
| `song_4_prefix5s_score.wav` | 自身前 5s | score（去 f0）| 87.7% | 0.904 | 对照：官方语义的 score 模式 |

短例曲的 `short_1..6` 覆盖单韵母/音节库/顺序定音高/前缀 2s、5s 与两种模式，
用于快速 A/B 听"参考策略"和"模式"的差别。

---

## 4.5 第二轮：规则版 prompt（"本乐句用到的所有采样"）

背景：决定不 fork OpenUtau，改走 UTAU 外部 resampler 协议；架构约束是
**prompt 必须由本乐句用到的所有采样组成**（类似 F1 的技术规则）。用
`tools/build_prompt.py --used-samples` 实现：

- 从目标 meta 取音素序列 → 每个音节取它的 CV 采样（`- X_音高后缀`）；
- **去重**（同一样本只出现一次）、按**首次出现顺序**排列；
- **U1**：保持录音原音高（本句首次出现音高落在 B3/D#4/G#4 的采样各自保留原调）；
- **U2**：每个采样用 rubberband 移到它首次出现的音符音高（保 formant）；
- 25ms 等功率交叠 + 0.5s 尾静音 + 响度归一。

实测规模：6.7s 乐句 → **15 个采样 / 10.6s**；51s 乐句 → **40 个采样 / 27.5s**。

**短例曲（6.7s，melody 模式）：**

| 参考 | 长度 | ±50c | 中位音分 | MFCC | 墙钟 |
|---|---|---|---|---|---|
| U1 规则版·原音高 | 10.6s | 92.9% | 7.9 | 0.673 | 2.4s |
| U2 规则版·移调 | 10.6s | 94.3% | 7.9 | 0.615 | 2.2s |
| E1 目标前 2.2s（上一轮最优，非规则组） | 3.4s | 94.5% | 7.5 | 0.749 | 1.7s |
| score 对照（去 f0） | 3.4s | 77.1% | 16.8 | 0.773 | 1.7s |

**51s 例曲（melody 模式）：**

| 参考 | 长度 | ±50c | 中位音分 | MFCC | 墙钟 |
|---|---|---|---|---|---|
| **U1 规则版·原音高** | 27.5s | **97.1%** | 7.8 | **0.906** | 11.1s |
| **U2 规则版·移调** | 27.5s | 97.0% | 7.5 | **0.918** | 11.3s |
| E5 自身前 5s（上一轮最优，非规则组） | 7.2s | 97.2% | 7.7 | 0.887 | 9.1s |
| score 对照（去 f0） | 7.2s | 87.7% | 12.8 | 0.904 | 9.4s |

结论：

1. **规则版可用**：51s 例曲音高跟随与上一轮最优持平，音色相似度更高
   （0.906/0.918 vs 0.887）——"用到的所有采样"本身就是很好的音色参考；
   U1 原调还天然覆盖了 B3/D#4/G#4 三个音域。
2. **短句上规则版略低**（92.9/94.3% vs 94.5%）：短句只有 15 个采样、多数落在 B3 区，
   单音域参考的信息量不如"按目标时值粗渲染"。仍属可用范围。
3. **U1 vs U2**：长句 U2 音色略高、音高相同；短句 U1 音色更高、U2 音高更准。
   第一版默认 **U1（原音高）**（完全忠实采样，符合规则精神），U2 作为配置项。
4. 代价：长句 prompt 27.5s 使墙钟从 9.1s 涨到 11.1s；实际接入时需要按设计文档 §4.6
   分块（8–15s 窗口），每块 prompt 只由该块采样组成。

**仿 mureka-synth 的对比 demo 页**：`out/phase2/demo/index.html`
（参考音频 + MIDI 钢琴卷帘/F0 曲线 + 方波曲谱预听 + 结果对比 + 指标，本地生成不进 git）。
生成脚本 `_research/phase2-exp/make_demo_page.py`。

---

## 4.6 第三轮：CVVC 规则版（V1/V2，已被 §4.7 的 V3 取代）

根据听感反馈修正三点：

1. **不去重**：用到的每次采样都要进 prompt（规则要求）；
2. **不要每个字都带吸气/呼气**：上一版每个音都取 `- X`（句首采样，带录音吸气），
   而且没处理采样尾部的换气；
3. **要用 CVVC 的连续段**：按 OpenUtau 的
   `ChineseCVVCPhonemizer.cs` + 音源 `presamp.ini` 的规则选 alias，用 VC/VV 采样做
   音与音之间的衔接，而不是自己启发式地每音节取一个 CV。

实现：`tools/build_cvvc_prompt.py`。

- `presamp.ini [VOWEL]`：音节→韵母类（`xiang→ang`）；`[CONSONANT]`：音节→声母类
  （`xiang→xy`）；
- 句首/休止后：CV = `- {syllable}`（只有这里允许句首吸气）；
- 其余：**VC** = `{prevVowel} {consonantClass}`（如 `ang w`、`a xy`），取不到退
  `{prevVowel} {currVowel}`（VV，如 `a ang`）；**CV** = `{syllable}`；
- **VC/VV 只取衔接段** `[offset+preutterance, end]`：本音源 VC 布局是
  `[前一个韵母][声母]`，preutterance 正好是分界。这样用到真实衔接录音，又不会把前一个
  韵母再回放一遍（否则每个字前会"回响"上一字）；
- **CV 只取韵母体**：从 `offset+preutterance` 起最多 380ms，60ms 淡出 → 去掉尾部换气；
- 不使用 `R/R0` 尾吸采样；30–35ms 等功率交叠；0.5s 尾静音；每段响度归一；
- 每个 unit 移到对应音符音高（rubberband，保 formant）。

结果（melody 模式，同一 target）：

| 用例 | 参考 | prompt 组成 | prompt 长度 | ±50c | 中位音分 | MFCC | 墙钟 |
|---|---|---|---|---|---|---|---|
| 6.7s | **V1** | 18 unit（2 CV + 16 VC） | 6.1s | **94.4%** | 10.3 | **0.713** | 2.0s |
| 6.7s | E1 前缀 2.2s（对照） | 8 采样 | 3.4s | 94.5% | 7.5 | 0.749 | 1.7s |
| 51s | **V1** | 77 unit（8 CV + 69 VC） | 27.2s | **97.2%** | 7.8 | **0.898** | 11.0s |
| 51s | E5 前缀 5s（对照） | 15 采样 | 7.2s | 97.2% | 7.7 | 0.887 | 9.1s |

对比上一版（同样是规则版，但每音节一个 CV、去重、不去呼吸）：

| 用例 | 旧版 U2 | V1 |
|---|---|---|
| 6.7s | 94.3% / MFCC 0.615 / prompt 10.6s | 94.4% / **0.713** / **6.1s** |
| 51s | 97.0% / 0.918 / prompt 27.5s | 97.2% / 0.898 / 27.2s |

结论：

1. **V1 的"连续段 + 无逐字呼吸"由构造保证**，不再靠调参；短例曲 MFCC 从 0.615 提到
   0.713，prompt 还更短；
2. 不去重没有让质量变差（长句 27.2s 反而略短），VC 只取衔接段是长度可控的关键；
3. 短例曲的"音色不一样"来自旧版把 15 个音节全取成了 B3 区句首 CV（带吸气）——
   **不是音源不同**；V1 的 prompt 全部来自同一音源，且页面里带 alias/wav 溯源可查；
4. 仍待确认的听感项：VC 衔接段的 preutterance 分界是否对所有声母都合适（爆破音/擦音
   可能不同）；必要时按声母类给不同 `vc_max_ms`。

**demo 页**：`out/phase2/demo/index.html` 已换成 V1（参考音频 + prompt 溯源 + MIDI
钢琴卷帘/F0 + 方波曲谱预听 + 四列结果对比）。

---

## 4.7 第四轮：V3（延续音合并 + capped 移调 + 10ms 短交叠）

第三轮试听反馈的三个问题与修正：

| 反馈 | 原因 | V3 修正 |
|---|---|---|
| "为 为 / 群 群"这种转音被唱两遍 | 没处理 `note_type=3`（同一音节延续），把它当成了新音 | 延续音合并进前一个 unit，不新增采样（短句 18→15 unit，51s 曲 77→64 unit）|
| 每个字之前还有吸气 | unit 间 35–60ms 长交叠 + per-unit 淡入淡出：擦音/送气声在淡入里听成吸气；60ms 尾淡出又在字间造成凹陷 | unit 内只做 8ms（VC→CV），**unit 间 10ms**；句首 5ms、句尾 60ms 各一次；去掉所有 per-unit 淡入淡出 |
| 短例区移调后"像男人" | 短句目标音域（D3–G#3）比音源录音（B3/D#4/G#4）低 3–9 半音，硬移调改变听感；`rubberband formant=preserved` 只能部分缓解 | 默认 **capped**：`|半音|≤3` 才移，否则保留录音原调；prompt 音域不必等于目标音域，音高由 target f0 控制 |

结果：

| 用例 | 参考 | prompt | ±50c | 中位音分 | MFCC | 墙钟 |
|---|---|---|---|---|---|---|
| 6.7s | **V3 capped（默认）** | 6.0s | 92.0% | 9.2 | 0.670 | 2.1s |
| 6.7s | V3 target（对照，下移 3–9 半音） | 5.9s | 93.7% | 9.8 | 0.715 | 1.8s |
| 6.7s | E1 前缀 2.2s | 3.4s | 94.5% | 7.5 | 0.749 | 1.7s |
| 51s | **V3 capped（默认）** | 25.8s | 96.6% | 8.1 | 0.888 | 11.4s |
| 51s | V3 target（对照） | 25.8s | 96.8% | 8.2 | 0.890 | 11.3s |
| 51s | E5 前缀 5s | 7.2s | 97.2% | 7.7 | 0.887 | 9.1s |

结论：

1. **延续音合并是正确性修正**，不是调参；不合并就是"把长音唱两遍"。
2. **10ms 短交叠**去掉了"字前吸气"（35–60ms 交叠会把擦音淡入成吸气）；spectrogram 上
   字间只剩正常的塞音闭锁，不再是能量凹陷。
3. **capped 移调**：短句 MFCC 虽然略低于 target（0.670 vs 0.715），但听感更接近音源
   （target 是下移 3–9 半音后的低音区）；长句两者几乎一样（0.888 vs 0.890），默认
   capped 兼顾两种情况。
4. 说明我们并没有"忘记保共振峰"：`rubberband` 已带 `formant=preserved`（对比
   `formant=shifted` 输出确实不同），但大移调仍会改变音区听感 —— 所以策略上限制移调量。

---

## 4.8 第五轮：WL（worldline 粗渲染，与 target 等长）——**试听否决**

按"参考音频和生成音频等长 + 用 worldline 做拼接/拉伸粗处理 + 转音不重唱"的要求实现
`tools/build_worldline_prompt.py`：

1. 按 §4.6 的 CVVC 规则为每个 note 选采样（句首 `- X`，其余 CV/VC）；
2. 每个 note 的采样用 OpenUtau 的 **Worldline**（WORLD 分析 + 指定 F0 重合成）拉伸/移调到
   该 note 的目标时值与音高（formant 保留在谱包络里）；
3. 按目标时间轴拼接：参考长度 = target 长度（`frames*480` 样本），空拍静音；
4. `note_type=3` 延续音不重唱：直接把前一个音拉到合并后的长度；
5. prompt meta 与 target meta 逐帧对齐（实测短句 334/334、长句 2547/2547 帧）。

结果（melody）：

| 用例 | 参考 | prompt 长度 | 与 target 等长 | ±50c | 中位音分 | MFCC | 墙钟 |
|---|---|---|---|---|---|---|---|
| 6.7s | **WL** | 6.68s | **是** | 94.6% | 7.4 | 0.617 | 2.0s |
| 6.7s | V3 capped | 6.0s | 否 | 92.0% | 9.2 | 0.670 | 2.1s |
| 51s | **WL** | 50.94s | **是** | 97.0% | 8.4 | 0.687 | 16.0s |
| 51s | V3 capped | 25.8s | 否 | 96.6% | 8.1 | 0.888 | 11.4s |

结论：

1. **等长与帧对齐做到了**：prompt 与 target 帧数完全一致，音高跟随也略好（94.6/97.0%）；
2. **代价**：WORLD 重合成丢细节（MFCC 代理 0.617/0.687 vs V3 0.670/0.888），且 prompt
   与 target 同长 → 51s 曲推理 11.4s→16.0s；
3. 因此默认仍是 V3；WL 作为 A/B 与"未来后端需要等长参考"的候选，demo 页两个都放；
4. 若后续要提升 WL 音质，可换 `WorldSynthesisContinuousNoise`（R1.1，需要 hnsep 噪声
   分离模型）或只在必要时（|拉伸比| 超出 0.8–1.25）才用 WORLD，其余保留原始采样。

**听感结论（用户）**：拉伸本身让参考听起来不自然——"不要拉伸了，感觉拉伸不好"。
所以 WL 不再作为候选主路径；保留工具与数据备查。等长的需求改为：**不拉伸，prompt 长度
由采样自然长度决定**（V4）。

---

## 4.9 第六轮：V4（150ms 元音交叠，不拉伸）——**已废弃（两个音重叠）**

反馈："prompt 每个音的衔接有些生硬，似乎可以前后加个交叠淡化？"

之前 V3 用 10ms 短接合（因为长交叠会把擦音/送气淡入成吸气）。V4 的做法是换交叠**材料**：

- 每个 unit 保留 VC 采样的**前一个韵母前缀** `[offset, offset+preutterance)`；
- 拼接时用它与上一个 unit 的尾部做 **150ms 等功率交叠**（`--join-max-ms 150`）：
  两边都是同一个元音的录音 → 不会出现擦音淡入的"吸气"，同时接缝是元音连续淡入淡出，
  不再突变；
- 没有 VC 的 unit（句首/休止后）用 20ms 短交叠；
- 仍然**不做任何拉伸**：unit 保持采样自然长度；prompt 可以比 target 短。

结果（melody，capped）：

| 用例 | 参考 | prompt 长度 | ±50c | 中位音分 | MFCC | 墙钟 |
|---|---|---|---|---|---|---|
| 6.7s | **V4（默认）** | 7.1s | 92.9% | 9.6 | 0.650 | 2.3s |
| 6.7s | V3（10ms 接合） | 6.0s | 92.0% | 9.2 | 0.670 | 2.1s |
| 51s | **V4（默认）** | 30.6s | 96.1% | 8.3 | 0.886 | 10.9s |
| 51s | V3（10ms 接合） | 25.8s | 96.6% | 8.1 | 0.888 | 11.4s |

结论：

1. 指标上 V4 与 V3 基本持平（长句 96.1% vs 96.6%、MFCC 0.886 vs 0.888），说明接缝换材料
   没有牺牲音高/音色代理；主观上接缝应更平滑（需人耳确认）；
2. prompt 变长（7.1/30.6s vs 6.0/25.8s）是因为 unit 保留了 VC 的 231ms 前缀、其中 150ms
   被交叠消耗，剩余部分让前一个元音更完整；
3. 仍是"不拉伸、只用本乐句采样"的规则版；如果听感仍硬，可把 `--join-max-ms` 提到
   200–230ms（=整个前缀）或把交叠曲线从等功率改成线性。

---

## 4.10 第七轮：V5（照 OpenUtau classic 渲染器的包络做接缝）——当前主路径

反馈："prompt 明显两个音重叠了，这不正常" + "不要闭门造车，看一下 openutau 的 utau 渲染器
怎么解决的"。

去看 OpenUtau 源码（`OpenUtau.Core/Ustx/UPhoneme.cs`、`Classic/ResamplerItem.cs`）：

- `UPhoneme.ValidateEnvelope`：5 点包络 `p0=-preutter`、`p1=max(p0+5, p0+fadeIn)`、
  `p2=max(0,p1)`、`p4=DurationMs-tailIntrude+tailOverlap`、`p3=max(p2,p4-fadeOut)`；
- `GetFadeIn()`：相邻重叠时 **= overlap**；`GetFadeOut()`：下一个音重叠时
  **= 下一个音的 overlap**（`Prev.tailOverlap = max(overlap,0)`）；
- `ResamplerItem.ApplyEnvelope`：包络点是**线性插值**。

所以正确做法是：**接缝宽度 = 下一个音自己的 `oto.overlap`，前一个音在同宽度内线性淡出**；
交叠两侧分别是"前一个音的元音尾部"和"下一个音的辅音起音"（不是两份元音）。V4 的
150ms 元音↔元音等功率交叠是自创的，正是"两个音重叠"的来源。

V5 实现：`--join-from-oto`（默认），宽度 clamp 25–100ms，线性 ramp，其余同 V3（延续音合并、
capped 移调、不拉伸）。

结果（melody）：

| 用例 | 参考 | prompt 长度 | ±50c | 中位音分 | MFCC | 墙钟 |
|---|---|---|---|---|---|---|
| 6.7s | **V5（默认）** | 5.5s | 92.5% | 9.3 | 0.678 | 2.0s |
| 6.7s | V3（10ms 固定接合） | 6.0s | 92.0% | 9.2 | 0.670 | 2.1s |
| 51s | **V5（默认）** | 23.6s | 96.7% | 8.1 | 0.894 | 14.1s |
| 51s | V3（10ms 固定接合） | 25.8s | 96.6% | 8.1 | 0.888 | 11.4s |

结论：

1. V5 与 V3 指标相当或略好（长句 MFCC 0.894 vs 0.888），prompt 更短（23.6s vs 25.8s）；
2. 主观上应该解决"两个音重叠"（交叠的是元音尾↔辅音起音，且宽度来自音源 oto，不是固定的
   150ms）；是否仍有"硬"或"吞字"需要人耳确认；
3. 若某个声母的 `oto.overlap` 过大/过小，可调 `--join-min-ms/--join-max-ms` 或按声母分组
   设置；这也为后面真正接 OpenUtau 的 wavtool 包络打了基础（同一套几何）。

---

## 4.11 第八轮：V6（动态与 BS.1770 响度归一，参照 LoudnessProcess）

反馈："V5 质量很好，但是动态明显不太对，参考 LoudnessProcess，最后输出的时候归一化一下。"

诊断出三件事：

1. 之前每个 unit 都被 **RMS 归一到 -20 dBFS**（`build_cvvc_prompt` 里的逐段 level 处理），
   同一句话里每个字的电平被拉平——这正是"动态不对"的来源；
2. prompt 整体只有约 **-14.6 / -13.9 LUFS**，而官方 example `prompt_24k.wav` 实测
   **-20.7 LUFS**（约偏热 6 dB）；prompt 偏热会让模型输出也跟着偏热；
3. 模型输出完全未归一：51 s 例曲曾到 **+9.5 dBTP / -7.4 LUFS**（会削波）。

修正（V6）：

- 去掉逐 unit RMS 归一，保留采样相对动态；
- prompt 完成后**一次性**按 ITU-R BS.1770 gated integrated loudness 归一到 **-20.7 LUFS**，
  加 **-2 dBTP** 真峰值限制（`tools/loudness.py`，数学参照
  [LoudnessProcess](https://github.com/KakaruHayate/LoudnessProcess)，MIT）；
- 生成结果用 `tools/normalize_loudness.py` 归一到 **-16 LUFS / -1.5 dBTP** 再交付。

结果（melody）：

| 用例 | 参考 | prompt 响度 | 输出响度（归一前） | 输出（归一后） | ±50c | 中位音分 | MFCC |
|---|---|---|---|---|---|---|---|
| 6.7s | **V6（默认）** | -20.7 LUFS | -22.3 LUFS | -16.0 LUFS / -1.5 dBTP | 93.1% | 8.9 | 0.676 |
| 6.7s | V5（上一版） | -14.6 LUFS | -16.0 LUFS | （未归一） | 92.5% | 9.3 | 0.678 |
| 51s | **V6（默认）** | -20.7 LUFS | -18.3 LUFS | -16.0 LUFS / -1.5 dBTP | 97.1% | 7.7 | 0.894 |
| 51s | V5（上一版） | -13.9 LUFS | -7.4 LUFS（+9.5 dBTP） | （未归一） | 96.7% | 8.1 | 0.894 |

交叉验证：同一 prompt 用 ffmpeg `loudnorm` 测 -21.0 LUFS，我们的 BS.1770 实现测 -20.7 LUFS
（0.3 dB 差，属实现/门限差异）；真峰值一致（-6.6 dBTP）。

说明/取舍：

1. prompt 的目标响度取 **-20.7 LUFS** 是为了匹配官方 example（模型训练分布），不是
   LoudnessProcess 的语料库默认 -24；两者都可通过 `--target-lufs` 改。
2. 交付成片取 **-16 LUFS**（音乐流媒体常见电平）+ -1.5 dBTP；若要与 LoudnessProcess
   的语料库口径一致，用 `--target-lufs -24`。
3. 仍然不做压缩/EQ，只有一个常数增益 + 真峰值限制；动态来自音源采样本身。

---

## 5. 可复现命令

---

## 5. 可复现命令

```powershell
# 0) 启动常驻服务（模型只加载一次，24s）
build\svs\svs_serve.exe --model models\svs-f16.guq.gguf `
  --phoneset build\ref\phone_set.json --root . --port 7701

# 1) 造参考音频（示例：目标前 5s 的拼接粗渲染 + 0.5s 尾静音）
python tools\build_prompt.py `
  --bank "data\voicebanks\东方栀子_Era_CVVCHN -酡颜-" --bank-sub "- cv" `
  --score build\ref\target_meta.json --fit-duration --unit-max-ms 900 `
  --max-sec 5 --tail-silence-ms 500 `
  --out-wav _research\phase2-exp\out\prompt_demo.wav `
  --out-meta _research\phase2-exp\out\prompt_demo.json

# 1b) 规则版（本乐句用到的所有采样；U1 原音高 / U2 移到首次出现音高）
python tools\build_prompt.py `
  --bank "data\voicebanks\东方栀子_Era_CVVCHN -酡颜-" --bank-sub "- cv" `
  --score build\ref\target_meta.json --used-samples --used-pitch target `
  --tail-silence-ms 500 `
  --out-wav _research\phase2-exp\out\prompt_used.wav `
  --out-meta _research\phase2-exp\out\prompt_used.json

# 1c) 第四轮 / 当前主路径：CVVC 规则版（按 OpenUtau ChineseCVVCPhonemizer + presamp.ini
#     选 alias，VC 只取衔接段、CV 只取韵母体、延续音合并、capped 移调）
python tools\build_cvvc_prompt.py `
  --bank "data\voicebanks\东方栀子_Era_CVVCHN -酡颜-" `
  --score build\ref\target_meta.json --pitch-mode capped `
  --out-wav _research\phase2-exp\out\prompt_cvvc.wav `
  --out-meta _research\phase2-exp\out\prompt_cvvc.json `
  --audit-json _research\phase2-exp\out\prompt_cvvc.audit.json

# 1d) 第五轮：WL（worldline 粗渲染、与 target 严格等长）。需要 OpenUtau 的
#     runtimes/win-x64/native/worldline.dll，或用 WORLDLINE_DLL 指定。
python tools\build_worldline_prompt.py `
  --bank "data\voicebanks\东方栀子_Era_CVVCHN -酡颜-" `
  --score build\ref\target_meta.json `
  --out-wav _research\phase2-exp\out\prompt_wl.wav `
  --out-meta _research\phase2-exp\out\prompt_wl.json `
  --audit-json _research\phase2-exp\out\prompt_wl.audit.json

# 2) 合成（melody 模式；target 用 example 谱面）
python -c "import sys; sys.path.insert(0,'_research/phase2-exp'); import synth; \
  synth.wait_ready(); synth.synth('_research/phase2-exp/out/prompt_demo.wav', \
  '_research/phase2-exp/out/prompt_demo.json', 'build/ref/target_meta.json', \
  '_research/phase2-exp/out/demo.wav', control='melody')"

# 3) 指标
python _research\phase2-exp\eval_audio.py _research\phase2-exp\out\demo.wav `
  --target-meta build/ref/target_meta.json --ref-mel _research\phase2-exp\out\prompt_demo.wav

# 4) 批量实验 / 确定性检查 / 听感包
python _research\phase2-exp\run_exp.py all
python _research\phase2-exp\test_determinism.py D2_melody melody
python _research\phase2-exp\make_listen_pack.py
```

> 注意：`svs/v1` 是路径式请求 + root 沙箱，请求里的路径必须是相对 `--root` 的路径。

---

## 6. 确定性与编辑一致性

同一参考、同一 target、同一 seed 连续请求 3 次（默认 Vulkan 路径）：

- 第 1 次 vs 第 3 次：逐位相同（max|diff|=0，mel 余弦 1.0）；
- 第 1 次 vs 第 2 次：波形余弦 0.9917、mel 余弦 0.9993、max|diff|=0.69。

即默认路径**多数时候可重复，但不能假设逐位一致**。对 OpenUtau"每次编辑重渲整句 +
复用逐音缓存"的用法，这会让音色轻微"呼吸"：

- 交互模式必须用 `deterministic:true`（代价 2.4–3.0× 慢，见 `docs/NOTES.md`）；
- 叠加"固定 prompt + 句级磁盘缓存（键含 phrase.hash）"，做到"没改就不重算、
  改了也只变相关乐句"。

---

## 7. 性能

| 场景 | 帧数 | denoise | vocoder | total | 相对实时 |
|---|---|---|---|---|---|
| 6.7s 短例曲 | 335 | 1.25–2.20s | 0.08–0.13s | 1.7–3.1s | 4–7× |
| 51s 例曲 | 2547 | 8.2–8.6s | 0.25s | 8.5–10.9s | 5.9–6.6× |
| 模型加载 | — | — | — | 24.2s | 一次性 |

推理随帧数近似线性；对 UTAU 单乐句（5–30s）意味着首次 2–6s、缓存命中 0s。

---

## 8. 端到端：音符 → score JSON → meta → 歌声

验证 `tools/score_to_meta.py` 在真实管线里的闭环（这是将来 `MurekaRenderer` 内部的
"映射"那一步；目前音符还没有 UTAU 的 PB/颤音，F0 是每音常数）：

```powershell
# 官方 meta → 可编辑的 score JSON（模拟用户在编辑器里的音符列表）
python tools\score_to_meta.py --meta _research\sv-research\SoulX-Singer\example\audio\zh_target.json `
  --reverse --out _research\phase2-exp\out\zh_score.json

# score JSON → 官方 target meta（melody 模式，自动按音符生成 50fps f0）
python tools\score_to_meta.py --score _research\phase2-exp\out\zh_score.json `
  --control melody --out _research\phase2-exp\out\zh_meta_rebuilt.json

# 用同一参考合成
# （见 §5 的 synth 调用，target 换成 zh_meta_rebuilt.json，control=melody）
```

结果：

| 项 | 值 |
|---|---|
| 音符数 / 帧数 | 20 notes → **334 帧**（原 meta 335 帧：`int(Σdur*50)` 截断丢 1 帧，工具已告警）|
| 音高跟随（对照重建 meta 的 f0）| **96.6% 在 ±50 音分**，中位 **5.7 音分** |
| 合成墙钟 | 1.94s（6.7s 音频）|

说明这条"音符→条件→生成"的映射链是通的；剩下要补的是把 UTAU 的 pitchbend/vibrato
折算进 F0（§5.3），以及 head/tail 与 20ms 量化的联调。

---

## 9. 已知不足

1. **无法主观听辨**（本阶段由 agent 完成），所有"听感"结论都只是指标代理；成片、
   prompt 与对比页在 `out/phase2/`，需要人耳确认（尤其中文咬字、V1 的 VC 衔接是否自然、
   MFCC 相似度是否对应真实听感）；
2. **VC 切割规则是近似**：用 `offset+preutterance` 作为"前一个韵母/衔接段"分界，
   对爆破音/擦音都成立；但没有复刻 OpenUtau 的 `vcLen`/overlap 混音时序（prompt 只是
   参考音频，时序近似可接受）；
3. MFCC 相似度是内容相关的粗代理，不是说话人验证（没有可用的 speaker embedding 模型）；
4. 参考音频是"拼接出来的演唱"，没有真实换气/颤音/动态；模型的演唱态主要来自
   训练分布而非参考；
5. 只测了中文 + 一个音源；英文/粤语、其他音源（单音高、CVV、VCV）未验证；
6. 未测 `cfg` / `steps` / `seed` 对听感的影响（目前固定 32/3/2026）；
7. 长乐句（>60s）需要按设计文档 §4.6 分窗，尚未实测分窗接缝。
