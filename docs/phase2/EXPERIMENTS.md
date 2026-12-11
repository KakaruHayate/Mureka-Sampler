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

> **运行时契约偏差（重要发现）**：官方 Python（`soulxsinger.py` 的 `infer`）在
> `control="score"` 时把 prompt/target 的 f0 全部置零，音高只走 note_pitch；
> 而第一阶段 C++ 运行时（`src/svs/conditioner.cpp:161-179`，以及项目的 parity
> 参考 `tools/ref_svs.py:474-496`）在 score 模式下**仍把 meta 里的 f0 喂进
> f0_encoder**。所以"带 f0 的 meta + score 模式"实际上是两个音高通道互相打架，
> 上表 68% 那一行就是它。规避方式：score 模式不要写 f0（`score_to_meta.py` 默认
> 如此；`build_prompt.py --omit-f0`）；采样器本身用 melody，不受影响。
> 是否修 C++ 让它与官方一致，列为 P2 待定（改数值行为会破现有 parity 基线）。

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
  --score build\ref\target_meta.json --used-samples --used-pitch natural `
  --tail-silence-ms 500 `
  --out-wav _research\phase2-exp\out\prompt_used.wav `
  --out-meta _research\phase2-exp\out\prompt_used.json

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

1. **无法主观听辨**（本阶段由 agent 完成），所有"听感"结论都只是指标代理；成片已
   放入 `out/phase2/listen/`，需要人耳确认（尤其中文咬字、参考 artifact 是否被复刻）；
2. MFCC 相似度是内容相关的粗代理，不是说话人验证（没有可用的 speaker embedding 模型）；
3. 参考音频是"拼接出来的演唱"，没有真实换气/颤音/动态；模型的演唱态主要来自
   训练分布而非参考；
4. 只测了中文 + 一个音源；英文/粤语、其他音源（单音高、无 CVVC）未验证；
5. 未测 `cfg` / `steps` / `seed` 对听感的影响（目前固定 32/3/2026）。
