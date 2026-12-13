# 第二阶段调研 · 资料全景：后端现状与"参考音频(prompt)"构造策略

> 任务：task-4。范围 = 第二条研究线（**如何用 UTAU 音源采样构造最佳参考音频 prompt**）+
> 支撑它的外部资料（Mureka-Synth 公开信息 / SoulX-Singer 的 prompt 机制 / 零样本 prompt 工程经验）。
>
> 结论都标了证据等级，**别把推论当论文结论用**：
>
> | 等级 | 含义 |
> |---|---|
> | **A** | 本仓库内源码逐行可验证（`_research/sv-research/SoulX-Singer/...`） |
> | **B** | 官方网页 / 官方 README / 论文原文的明确声明 |
> | **C** | 第三方开源项目的文档或实现细节（F5-TTS / CosyVoice / Seed-VC） |
> | **D** | 本报告基于 A/B 的**推论或待验证假设**（明确标注"未证实"） |
>
> 调研工具限制：本次会话 `web_search` 后端不可用（HTTP 401，搜索服务与对话服务是两个端点，子代理无权改配置）。
> 因此外部资料全部靠**已知 URL 直接抓取**（GitHub raw / arXiv / 项目页）。这意味着：
> **无法声称"检索穷尽"**，凡是"最早出处""是否有论文"这类判断，只代表"在本次可核实范围内"。

---

## 0. 关键结论（先看这里）

1. **Mureka-Synth 现在（2026-12-03 仓库最后推送）只有 demo 页，没有论文、没有代码、没有权重**：
   `catalog.json` 的 `project.resources` 里 `paper` / `code` / `models` 三个链接的 `url` 全部是 `null`。
   所以第二阶段把它当"目标后端"只能是**按接口猜**，不能按论文对齐。**（B）**
2. **"SoulX-Singer 是被击败的上一代 SOTA"这一说法，目前可核实的最早公开出处就是 Mureka-Synth 的 demo 页摘要**：
   同一批 92 首双语零样本歌曲、24 名听测者，Mureka 4.05 音色相似 / 4.21 音质 / 4.14 总分，
   SoulX-Singer 3.17 / 3.54 / 3.45；商用非零样本 ACE Studio 4.02 音质 / 3.97 总分。**（B）**
   更关键的是它的对比协议写明：**三套系统用同一条参考录音、同一份歌词、同一份曲谱**——
   即差距不是 prompt 喂法造成的，而是模型本身。这对我们是好消息也是坏消息：
   好消息是 **prompt 这一层的能力可以跨后端复用**，坏消息是**换后端不会因为我们 prompt 调得好就消失**。
3. **SoulX-Singer 的 prompt 不是一个"音色向量"，而是一段"干净的 mel 前缀"塞进同一个自注意力序列**（time 轴拼接）。
   prompt 帧永远不参与去噪（mask=0），每一步都作为 clean context 被 target 帧 attend。**（A）**
   → prompt 的**声学环境**（麦克风、房间、底噪、增益、混响）会跟音色一起被搬过来；
   → prompt 与 target 的**时间接缝**（音高/能量/发音状态是否连贯）是真实存在的工程量，不是玄学。
4. **SoulX-Singer 的 prompt 必须"带完整标注"**：`phoneme` / `duration` / `note_pitch` / `note_type`，
   melody 模式还要 `f0`（50 Hz 帧率）。标注与音频不一致 = 模型收到自相矛盾的信号。**（A）**
   → UTAU 音源能直接提供的只有 wav + oto.ini（切点/预声/overlap），**标注必须我们自己造**，
   这是第二条研究线的**主要成本项**，也是候选策略之间真正的分野。
5. **score 模式为什么把 f0 清零、以及 `--auto_shift` 的真实行为（这条最容易踩坑）**：
   score 模式下 target **和 prompt** 的 f0 通道都被置 0，音高只走 `note_pitch` 离散 embedding；
   而 `auto_shift=True` 会把 **prompt 与 target 的 note_pitch 一起**平移 `median(pt) - median(gt)` 个半音
   （melody 模式则只平移 target 的 f0）。
   → 对采样器来说，`auto_shift` 会**把目标曲谱移调**，默认开它 = 音高不正确。**（A，见 §3.5/§3.6）**
6. **官方最强的 prompt 基线是"同一段录音里紧邻的前一句"**（训练第二阶段的构造方式，见论文 §2.2.2），
   官方评测 GMO-SVS 也是"每首歌第一句当 prompt"。**（A+B）**
   → 我们无法"紧邻"，但可以**逼近**：先用传统重采样器把目标句的前一小节渲染成粗糙人声，再当 prompt。
   这是我认为最值得先做的一条（策略 S4a），风险是**内容泄漏/复制**。
7. **零样本 TTS/SVC 的共识可以直接搬 4 条**：prompt 要短（F5-TTS 硬截到 ~12 s、Seed-VC 1–30 s）、
   要留尾部静音（F5-TTS 建议 ~1 s）、必须干净无 BGM/混响（Seed-VC 训练数据要求）、
   必须有内容标注（F5-TTS 要 `ref_text`，CosyVoice zero-shot 要 `prompt_text`）。**（C）**
8. **Mureka 的公开能力里有一条对采样器特别关键：`f0-dual-reference` 双参考两遍法**——
   第一遍"唱法参考 + MIDI"合成，取首遍 F0，第二遍"音色参考 + 该 F0"重合成。
   → 说明它原生支持**把"唱法/表演"和"音色"拆成两个参考**。UTAU 音源恰好两者都缺，
   这给了我们一个"两段式 prompt"的合法设计空间（策略 S6）。**（B，机制细节未证实）**
9. **多音高 prompt 拼接（S5）是有后端分歧的**：Mureka 摘要写 "SingerDINO ... cross-register vocal identity via
   **unordered multi-slot** self-distillation"、"short, multi-register references"，
   听起来像"多槽、可乱序"的参考 → 多音阶拼接对它可能加分；
   而 SoulX 的 prompt 是**单段连续前缀**，训练时永远来自同一段连续录音，拼接会造成音高跳变 → 对它可能减分。
   **这是一个能区分后端的行为学实验，建议早做。**（B + D 推论）
10. **评估必须分两层**：能自动化的（F0/FFE、WavLM 音色相似度、ASR 错误率、边界 click、长音抖动）
    先跑，人耳只听候选 Top-2 策略。理由：每条 32 步渲染在 RTX 2070 上是 ~24–35 s/段
    （`docs/NOTES.md`），实验矩阵一开就是几百段，听测是瓶颈不是模型。

---

## 1. 外部资料：Mureka-Synth 到底公开了什么

### 1.1 出处与时间线

| 事实 | 值 | 来源 |
|---|---|---|
| 仓库 | `Mureka-Synth/Mureka-Synth.github.io`（demo 页，非推理代码） | <https://github.com/Mureka-Synth/Mureka-Synth.github.io> |
| 站点 | <https://mureka-synth.github.io/> | 同上 |
| 建仓 / 最后推送 | 2026-11-30 / 2026-12-03 | `curl https://api.github.com/repos/Mureka-Synth/Mureka-Synth.github.io` |
| 论文 | `resources.paper.url = null` → **未公开** | `data/catalog.json` |
| 代码 | `resources.code.url = null` → **未开源** | 同上 |
| 权重 | `resources.models.url = null`；页面 checkpoint 标注 `GenFirst 6K` | 同上 |
| 署名 | Mureka AI（Yijin Xing 等 32 人，†Max W. Y. Lam / 通讯） | 站点 authors 块 |

**"未证实"清单（关于 Mureka-Synth）**：
- 是否存在 arXiv 论文：**未证实**（未检索到；页面无链接；`web_search` 不可用无法排除）。
- 其 prompt 是否需要标注（phoneme/note/f0）：**未证实**。页面只画了 `TIMBRE = Reference audio`
  和 `MELODY = MIDI score (notes+timing, lyrics for singing)`，**没有展示参考音频的标注**。
  合理猜测是"原始 wav 即可"，但这是 D 级推论，不要写进对外材料。
- 参考音频长度上限/多槽数量/是否可多段：**未证实**（只有摘要里的 "short, multi-register references"）。

### 1.2 能力矩阵（来自站点分区 + `catalog.json` 的 task 列表，属 B 级）

摘要原文关键句（<https://mureka-synth.github.io/>）：1B 参数 DiT，conditional flow matching，
建在**连续 VAE latent** 上（不是 mel），两种可切换音高模式（离散 MIDI / 连续 F0），
唱歌+独奏乐器共享一个声学 latent 空间与 F0 接口，44.1 kHz。

| 组 | task | 说明（页面原文） | 样本数 |
|---|---|---|---|
| MIDI 模式 | `midi-same-language` | MIDI + 歌词 + 同语种歌声参考 | 26 |
| | `midi-cross-language` | 跨语种音色参考 | 32 |
| | `midi-trilingual` | 单曲内中英日混唱 | 6 |
| | `midi-speech-to-singing` | **以说话为音色参考**唱 MIDI | 8 |
| | `midi-voice-conversion` | 保留 MIDI 时值的 SVC | 9 |
| F0 模式 | `f0-dual-reference` | **双参考两遍法**：唱法参考→首遍 F0→音色参考 | 11 |
| | `f0-speech-to-singing` | 源 F0 移到语音参考音域 | 11 |
| | `f0-voice-conversion` / `f0-speech-conversion` / `f0-singing-to-speech` | SVC / 语音转换 / 歌声→语音 | 13 / 9 / 14 |
| 乐器 | `instrument-midi` / `instrument-conversion` / `singing-to-instrument` / `instrument-to-singing` | 乐器音色与跨域转换 | 10 / 10 / 9 / 4 |

对采样器的含义（D 级推论）：
- **能区分 backend 的"接口面"其实很小**：`参考wav` + (`MIDI` 或 `F0`) + `歌词`。
  SoulX 另外**强制**要求参考 wav 的标注；Mureka 看起来不要求。→ 我们的 prompt 层应设计成
  **"wav 必给，标注可选"**，由 backend 声明需要哪些字段（见 §7.1 的 `PromptSpec`）。
- 采样率不同（44.1k vs 24k）、声学表示不同（VAE latent vs mel）→ **prompt 二进制缓存不能跨后端复用**，
  只有"策略参数"和"评估集"能复用。

### 1.3 与 SoulX-Singer 的对比：数字、协议、该怎么解读

站点摘要（B 级）与 `catalog.json` 的 `protocol` 原文一起看：

| 系统 | 参考 | 步数 | CFG | 采样率 | 音色相似 | 音质 | 总分 |
|---|---|---|---|---|---|---|---|
| Mureka-Synth | 同一参考录音 | 20 Euler | 2.5 | 44.1 kHz | **4.05** | **4.21** | **4.14** |
| SoulX-Singer | 同一参考录音 | 32 | 3（`soulxsinger.yaml`） | 24 kHz | 3.17 | 3.54 | 3.45 |
| ACE Studio（商用，非零样本） | — | — | — | — | — | 4.02 | 3.97 |

协议原文（`protocol.en`）："All three systems use the same reference recording, lyrics and score.
Mureka-Synth uses 20 Euler steps at guidance scale 2.5 (44.1 kHz), SoulX-Singer uses 32 steps (24 kHz),
and YingMusic-Singer V1 uses 64 steps (48 kHz). ... All recordings play at their original pitch, speed and gain."

**解读要注意的三点**：
1. 听测是 92 首**整曲**、24 人；Mureka 的 5.51% 英文 WER、1.74% 中文音节错误率也一并给了 →
   不是"只挑音色好听"的小样本对比。
2. 摘要自己承认覆盖边界：**日语歌声、speech-to-singing、双参考两遍控制、蒸馏版只做了客观评测**
   （"evaluated objectively"），没有人耳面板。→ 我们若主攻**中文 CVVC 音源**，正好落在它人耳验证过的区间内。
3. **音色相似度 3.17 vs 4.05 是 prompt 层最痛的一维**。这是我们第二条研究线的靶心：
   同一个后端，prompt 换成 A 还是 B，SIM 能差多少（我方实验要能测出 ≥0.1 MOS 的差别才有意义）。

---

## 2. SoulX-Singer 的 prompt 机制（源码级，A 级）

本仓库参考实现在 `_research/sv-research/SoulX-Singer/`（论文 PDF 在 `assets/technical-report.pdf`，11 页；
arXiv v2 2026-03-16）。下面所有行号都是**该目录下**的相对路径。

### 2.1 一处纠正：prompt 不是"音色 embedding"

很多零样本 TTS 是 `prompt → speaker embedding → 注入`。SoulX-Singer **不是**。
它把 prompt 当成**同一序列中排在前面的一段干净 mel**，与 target 的去噪张量在 **time 轴拼接**，
target 帧通过非因果自注意力直接"看"prompt 帧。

`models/modules/flow_matching.py:254-309`（`reverse_diffusion`）关键三行：

```python
xt_input = torch.cat([prompt, xt], dim=1)      # prompt = 干净的 prompt mel（不参与去噪）
flow_pred = self.diff_estimator(xt_input, t, cond, xt_mask)
flow_pred = flow_pred[:, prompt_len:, :]       # 只取 target 段的速度场
```

`cond` 是**已经 embedding 过**的 note 级条件（`decoder.py:19-20` 先 `cat` 再 `cond_emb`），
在 `models/modules/llama.py:255-262` 里以**逐帧相加**的方式进入 DiT：

```python
x = self.mel_mlp(x)            # mel → hidden
x = x + cond_embedding         # 条件就是线性相加，不是 cross-attention
```

✅ **架构判断**：没有 cross-attention、没有 speaker encoder。音色信息 100% 来自
**prompt 的 mel 帧本身**（外加 prompt 帧自己的 note/f0 embedding）。这一点决定了后面所有策略的取舍。

### 2.2 数据流全图（score 模式，`soulxsinger.py:110-197`）

```
              ┌─────────────────────────── prompt 侧（不参与去噪，永远 clean） ───────────────────────────┐
 prompt.wav ─►│ log-mel 128×24k hop480 (x+4.92)/√8.14 ──────────────────────────────► pt_mel (T_p × 128)
              │                                                                                          │
 prompt 标注 ─┤ phoneme┐ note_type ┐ note_pitch ┐        ┌─ preflow(4×ConvNeXtV2) ─┐                    │
 (json)       │        └─► embed 加和 ─► note 级特征 ─► │  length regulator      │─► expand_states ─┐  │
              │                                   └─────┤  (mel2note 展开到帧率)  │                  │  │
              │                                         └────────────────────────┘                  │  │
              └───────────────────────────────────────────────────────────────────────────────────┐  │  │
                                                                                                  ▼  ▼  ▼
 target 标注 ─► 同一套 embedding + 同一 length regulator ─────────────────────────────► features (T_p+T_t × 1024)
 target f0   ─► f0_to_coarse（20 cent/bin, bin0 = 无声）─► f0 embedding ── 逐帧相加 ───────────┘
                                                                                  │
 t  ~ U(0,1)  ┌──────────────────────────────────────────────────────────────────┘
 (cos schedule)│
              ▼
        ┌──────────── DiT (DiffLlama 22 层, hidden 1024, 16 头, 非因果) ────────────┐
        │  输入 = [ prompt_mel ; noisy_target_mel ]  (T_p+T_t 帧)                    │
        │  条件 = [ prompt_cond ; target_cond ]       (同长，逐帧相加)               │
        └───────────────────────────────┬──────────────────────────────────────────┘
                                        ▼
                        取 target 段速度场 ─► Euler × n_steps(32) ─► mel ─► Vocos ─► 24 kHz wav
                                        │
                                        └─ cfg>0 时并行跑一条 "无 prompt + cond 全零" 的无条件分支
```

### 2.3 哪些量真的进了模型（逐项）

| 量 | prompt 段 | target 段 | 备注（源码） |
|---|---|---|---|
| `mel`（log-mel，已归一化） | ✅ **参与注意力，永远是 clean 前缀** | ✅ 去噪对象 | `soulxsinger.py:157`、`flow_matching.py:285` |
| `phoneme`（含 `<BOW>/<EOW>/<SP>/<SEP>`） | ✅ | ✅ | `data_processor.py:91-128` 每个 note 包 `<BOW>`…`<EOW>`；英文按 `-` 拆音素 |
| `note_pitch`（MIDI 音高 0–255） | ✅ score 模式；**melody 模式全 0** | 同左 | `soulxsinger.py:121-130, 152-153` |
| `note_type`（1=休止 2=歌词 3=滑音） | ✅ | ✅ | `soulxsinger.py:114-119`；`<SP>` 强制置 1 |
| `mel2note`（帧→note 索引） | ✅ 索引从 0 起 | ✅ **整体加 `len_prompt`** 偏移 | `soulxsinger.py:169` |
| `f0` → `f0_course`（361 bin） | ✅ melody 模式；**score 模式置 0** | 同左 | `soulxsinger.py:171-173` |
| `duration` | 只用于算 `mel2note` 与裁剪长度 | 同左 | `data_processor.py:62-135` |

`f0_to_coarse` 细节（`soulxsinger.py:63-108`）：`f0_min = 32.703 Hz (C1)`，**20 cent/bin**，
bin=1..360 覆盖 C1–B6，`f0<=0 → bin 0`（无声/SIL）。所以 `f0_shift` 用「半音 × 5」来加。

### 2.4 score 模式 vs melody 模式：f0 被清零的确切含义

`soulxsinger.py:121-153`：

```python
if control == "score":
    gt_note_pitch = meta['target']['note_pitch'];  pt_note_pitch = meta['prompt']['note_pitch']
    gt_f0 = None;                                  pt_f0 = None      # ← 两边都没有 f0
...
if gt_f0 is None or pt_f0 is None:
    gt_f0, pt_f0 = zeros_like(gt_mel2note), zeros_like(pt_mel2note)   # ← 全 0 = 全 SIL
```

→ **score 模式下 `f0_course` 对 prompt 和 target 全程都是 bin 0**。
这意味着：

1. target 的音高只能从 `note_pitch` 的**离散 embedding** 推出来（模型被要求"自己预测自然的 F0 微变化"，
   论文 §2.1.2 的 gating 设计：训练时随机丢 note_pitch 或 f0 之一，推理时开对应 gate）。
2. **prompt 的真实音高信息只剩两个来源**：prompt 的 mel 本身、prompt 的 `note_pitch` 标注。
   两者一旦矛盾（标注错、或标注与音频不同调），模型没有第三个通道来纠正。
3. 这解释了为什么官方 `example/infer.sh` 默认 `control=score` + `--auto_shift`：
   score 模式缺 f0 通道，模型很难自己跨音域"翻译"，于是作者用 auto_shift 把两边音域强行对齐（见下节）。

### 2.5 CFG 的真实实现（和你的直觉可能不一样）

`flow_matching.py:292-304`：

```python
if cfg > 0:
    uncond_flow_pred = self.diff_estimator(
        xt, t, torch.zeros_like(cond)[:, :xt.shape[1], :], x_mask)   # ← 只有 target，没有 prompt！
    flow_pred_cfg = flow_pred + cfg * (flow_pred - uncond_flow_pred)
    rescale_flow_pred = flow_pred_cfg * pos_std / flow_pred_cfg.std()
    flow_pred = 0.75 * rescale_flow_pred + 0.25 * flow_pred_cfg     # rescale_cfg 默认 0.75
```

三点必须记住：
- **无条件分支同时去掉了 prompt 和 cond**（序列长度都只有 target）。所以 CFG 放大的是
  「有 prompt + 有标注」相对「两者皆无」的差异 → **cfg 升高会同时加强"像 prompt"和"跟曲谱"两件事**，
  不是单纯的"音色强度旋钮"。
- 训练侧对应 `cfg_drop_prob = 0.2`（`soulxsinger.yaml`）：20% 概率把 prompt_len 与 cond 一起清零
  （`flow_matching.py:126-129, 170-176`）——这正是无条件分支的训练方式。
- `rescale_cfg=0.75` 的 std 重标定会压掉一部分 CFG 的过冲。**改 cfg 时不要把 rescale 一起动**，否则结论不可比。

### 2.6 `--auto_shift` 的真实行为（**采样器必看的坑**）

`soulxsinger.py:134-148`：

```python
if auto_shift and pitch_shift == 0:
    if control == "score":     # 用 note_pitch 的中位数差（半音）
        f0_shift = round(median(pt_note_pitch>0) - median(gt_note_pitch>0))
    else:                      # 用 f0 中位数的 log 比，换算成 100 cent 单位
        f0_shift = round(log2(median(pt_f0)/median(gt_f0)) * 1200 / 100)
```

然后：

```python
note_pitch[note_pitch > 0] += f0_shift          # ← note_pitch 是 [prompt ; target] 拼接后的！
note_pitch = clamp(note_pitch, 0, 255)
...
f0_course_pt = f0_to_coarse(pt_f0)                       # prompt 的 f0 不平移
f0_course_gt = f0_to_coarse(gt_f0, f0_shift=f0_shift*5)  # 只平移 target 的 f0
```

| 模式 | 谁被移调 | 后果 |
|---|---|---|
| **score** | `prompt` 与 `target` 的 `note_pitch` **一起**平移 | target 的实际音高偏离请求的曲谱 `f0_shift` 个半音；同时 prompt 的标注被平移而 prompt 的 **mel 没动** → 标注与音频不一致 |
| **melody** | 只有 `target` 的 `f0` | target 的旋律被整体移调（同样偏离请求） |

**结论（A 级事实 + D 级建议）**：
- 事实：`auto_shift` 的语义是"把 target 移到 prompt 的音域"，不是"把 prompt 移到 target 的音域"。
- 建议：**UTAU 采样器的目标是"按谱唱准"，所以默认应该 `auto_shift=False` + `pitch_shift=0`**，
  改为**通过选 prompt 的音阶来匹配目标音域**。东方栀子 CVVCHN 有三个音阶（B3 / D#4 / G#4，见 §5），
  正好可以做"按目标段中位音高选音阶"的调度。
- 待验证（未证实）：score 模式下"prompt 标注被平移但 mel 没动"是否会单独造成音色/音高劣化。
  这个问题可以用「同一 prompt、shift=0 vs shift=+2」一组消融直接回答。

### 2.7 训练里 prompt 是怎么造的（作者对"prompt 该多像 target"的官方回答）

论文 §2.2.2（`assets/technical-report.pdf` p.5）：

| 阶段 | 样本长度 | prompt 来源 | 作者给出的理由 |
|---|---|---|---|
| 一 | 2–16 s | **目标音频的"不相邻"片段** | 逼模型别依赖局部声学连续性，更多依赖语言与音高条件 |
| 二 | 30–90 s | **紧邻的前一段**（长样本由相邻段拼接） | 强化 prompt-following 与长程建模 |

对 UTAU 采样器的直接启示（D 级推论，我认为是最重要的一条）：
- **训练分布里，prompt 永远来自"同一次录音、同一个人的连续演唱"**（阶段二甚至紧邻）。
  而零样本推理时（SoulX-Singer-Eval 协议）prompt 来自"另一个人的另一段录音"——
  **这是训练/推理的分布偏移**。我们喂 UTAU 采样（同一人、同一录音、但被切碎）时，
  偏移方向是"录音条件一致、连续性缺失"。
- 所以构造策略的**第一性问题**不是"prompt 要多长多干净"，而是：
  **能不能把碎采样重新组织成一段"连续演唱"的样子**（同调、同音阶、音节间有 VC 过渡、句尾收尾自然）。
  这条直接指向策略 S2/S3/S4a，并解释了为什么"S1 单韵母长音"虽然最干净却可能不是最优。

### 2.8 官方评测协议里能抄的部分

- **GMO-SVS**（论文 §3.1）：802 样本，**每首歌第一句作为 acoustic prompt，其余由模型合成**。
  → 这是"同一首歌、同一人、紧邻"的理想 prompt，相当于我们的 S4a 的极限版本。
- **SoulX-Singer-Eval**：50 个未见说话人 × 2 段（25 中 25 英），prompt 是这些人自己的录音，
  但**目标歌词与旋律来自 GMO-SVS 的另外 30 首歌** → 严格"音色与内容解耦"。
  → 我们的实验集也应该这样设计：**prompt 来自音源、score 来自另一批曲子**，否则会测出偏乐观的 SIM。

### 2.9 两个代码层面的"暗坑"（A 级，建议直接写进实验脚本）

1. **`prompt_append_duration` / `prompt_append_length` 是死参数**：
   `utils/data_processor.py:19,32-33` 算了 `prompt_append_length`，但**全仓库没有任何地方使用它**
   （已 grep 确认）。→ 这一版**不会**在 prompt 尾部自动补静音。想要"尾部留静音"必须**自己补到 wav 里**，
   并同步补标注（这是策略实验的一个独立因子）。
2. **`reverse_diffusion_v2` 是未被调用的双端 prompt 实现**：
   `flow_matching.py:312-367` 把 prompt 同时拼在 target **两侧**（`[prompt, xt, prompt]`），
   而全仓库只有 `reverse_diffusion` 被调用（`decoder.py:23`、`soulxsinger_svc.py:322`）。
   → 说明作者试过"前后各给一段参考"（类似 Mureka 的 two-pass 思路）但**默认没用**。
   对我们有用：**如果要试"prompt 放在尾部/两端"，参考实现已经给了骨架**，不用从零写。
   （注意：我们第一阶段是 ggml+Vulkan 推理，加双端 prompt 要改图；先在小样本上验证收益再动 C++。）

---

## 3. 零样本 prompt 工程的通用经验（外部，C 级）

### 3.1 三个可直接对照的系统的官方口径

| 系统 | prompt 长度 | prompt 需要标注 | 干净度/内容要求 | 官方来源 |
|---|---|---|---|---|
| **F5-TTS** | 参考音频 **<12 s**，长音频被**硬截到 ~12 s**；单次生成总长 30 s **包含 prompt** | **必须** `ref_text`（留空则跑 ASR 转写，多占显存） | **尾部留 ~1 s 静音**，否则"有在词中间被截断的风险，导致生成效果次优" | <https://raw.githubusercontent.com/SWivid/F5-TTS/main/src/f5_tts/infer/README.md>；<https://arxiv.org/abs/2410.06885> |
| **CosyVoice**（1/2/3） | zero-shot 接口 = `(tts_text, prompt_text, prompt_wav)` | **必须** `prompt_text`（与 prompt 音频内容对齐的文本）；跨语种模式才省掉 | 未在 README 给时长建议 | <https://raw.githubusercontent.com/FunAudioLLM/CosyVoice/main/example.py>；<https://arxiv.org/abs/2412.10117> |
| **Seed-VC** | 参考语音 **1–30 s**（"clone a voice given a reference speech of 1~30 seconds"）；实时模式可设 `Max Prompt Length`，官方说明"调小可加速，但**可能降低与 prompt 的相似度**" | 不需要文本 | 训练数据要求"**尽可能干净，不要 BGM 或噪声**"；SVC 时 `auto-f0-adjust` **不要开** | <https://raw.githubusercontent.com/Plachtaa/seed-vc/main/README.md>；<https://arxiv.org/abs/2411.09943> |

三条独立的项目给出了三条一致的工程约束，可以直接搬：
1. **prompt 不是越长越好**：有硬上限（F5 12 s）、有边际递减（Seed-VC 明说缩短会掉相似度，但可接受）。
2. **prompt 必须"标注自洽"**：F5 要转写文本，CosyVoice 要 prompt 文本。
   → 与 SoulX 要 phoneme/note/f0 是同一件事的不同粒度。
3. **尾部静音是防截断的低成本保险**（F5-TTS 唯一以"否则会失败"语气写出来的建议）。

### 3.2 关于 prompt 泄漏（copy）的**唯一硬证据**在 SoulX 自己的论文里

论文 §3.3.3 / Table 3（p.8，B 级）：

> baseline Vevosing exhibits severe intelligibility degradation, with a WER as high as **0.717**,
> indicating **leakage of linguistic patterns from the prompt into the generated output**.
> In contrast, SoulX-Singer achieves a WER of 0.110 while maintaining SIM of 0.898.

→ **跨语种（中文 prompt → 英文目标）时，弱模型的输出会把 prompt 的语言内容带出来**。
SoulX 靠 Singing Content Encoder 压到 0.110，但没清零。
对我们的意思：**中文音源 + 中文目标**时泄漏风险低（同语种，"带出来"也是对的），
但**如果目标句很短、而 prompt 内容很长很抢眼**，仍可能出现"唱成 prompt 那句"。
所以评估必须包含**内容替换检测**：用 ASR 转写输出，比对目标歌词（CER/WER），
以及单独看"是否出现 prompt 里的字词"。这是策略 S4b（整段目标当 prompt）的否决性指标。

另一个同源证据：论文 §3.3.1 谈歌词改写评测时说，melody 类方法在"改了词但旋律没改"时
可懂度明显下降，因为**原始旋律与原始歌词是绑定的**。
→ 类推到 prompt：**prompt 的"旋律-歌词绑定"越强、越可能把内容一起搬走**。
S1（单韵母）绑定最弱，S4b（整句真实歌词）绑定最强。

### 3.3 一条"反向"的经验：不要用 f0 调整去救

Seed-VC 的 `--auto-f0-adjust`（把源音高自动调到参考音域）在**语音转换**场景默认开，
但文档明确写 "normally not used in singing voice conversion"。
→ 与 SoulX `auto_shift` 的坑是同一个道理：**唱歌场景里音高是内容，不是可以随便归一化的风格属性**。
采样器同理：宁可选对音阶的 prompt，也不要靠移调补救。

---

## 4. 已知失败模式清单（按"会不会害死采样器"排序）

| # | 失败模式 | 证据 | 等级 | 对 UTAU 采样器的影响 |
|---|---|---|---|---|
| F1 | **音高被移调**（auto_shift / pitch_shift 误用） | `soulxsinger.py:134-176` | A | 致命：唱错调。默认必须关 |
| F2 | **prompt 标注与音频不一致** | `soulxsinger.py:179-183`（两个通道独立相加）；`preprocess/README.md` 明确警告"转写错误会显著影响质量，强烈建议手工修正" | A/B | 高：UTAU 采样没有标注，我们自造标注的错误率就是质量上限 |
| F3 | **内容泄漏/复制** | 论文 Table 3（Vevosing WER 0.717）；§3.3.1 旋律-歌词绑定 | B | 高：会毁掉"S4b 整段目标当 prompt"这条捷径 |
| F4 | **prompt 的声学环境被搬过来**（噪声/混响/底噪/电平） | `flow_matching.py:285`（prompt mel 全程 clean 前缀）+ 训练只用同源录音（§2.2.2） | A | 高：URAU 音源若是"处理过的"（降噪/压缩/混响），会被一并复刻；**必须做干声检测** |
| F5 | **语言串味**（跨语种） | 论文 Table 3：SoulX 自身跨语种 WER 0.110/0.122，同语种 0.069/0.129 | B | 低（中文→中文）；但如果以后做日中混，要复核 |
| F6 | **音域外推**（prompt 与 target 音域差太大） | `f0_bin=361`（C1–B6，A）；`auto_shift` 的存在本身说明作者认为需要对齐（B） | A/B | 高：音源标称音域 G#3–D5，超出部分必须实测 |
| F7 | **长音/长句不稳定**（漂移、断音、气声突变） | 未在论文中量化；仅训练阶段二针对长样本（30–90 s） | D（未证实） | 高：采样器主要就是渲染长音，必须自建指标 |
| F8 | **时间接缝**（prompt 末尾 → target 首帧的能量/音高跳变） | F5-TTS "尾部留静音防截断"（C）；`reverse_diffusion_v2` 双端 prompt 的存在（A，未被采用） | C/A | 中高：会表现为句首 click 或"起音怪" |
| F9 | **prompt 过长导致成本/显存爆炸** | DiT 序列 = prompt 帧 + target 帧，非因果自注意力 O(N²)（A）；F5 硬截 12 s（C） | A/C | 中：RTX 2070 8 GB 上已在算力边缘（`docs/NOTES.md`：32 步 24–35 s） |
| F10 | **同一条 prompt 被反复用**（多样性塌缩） | 未证实（无文献）；但 Seed-VC 提到"低 prompt 长度降低相似度" | D | 中：UTAU 用户会固定用一个音源，听感疲劳不等于模型问题 |

---

## 5. UTAU 音源作为 prompt 材料的现实约束（本地实测）

项目现有音源：`data/voicebanks/东方栀子_Era_CVVCHN -酡颜-`（另一个 `data/voicebanks/tuoyan` 目前是空目录）。

从音源自带 `readme.txt`（GBK 编码）与文件系统实测得到（A 级，本地）：

| 项 | 值 |
|---|---|
| 类型 | **中文 CVVC**（DEC 式中文 CVVC 连呼录音表，记名系统与通用 CVVCHN 略有差异，附 `presamp.ini`） |
| 音阶 | **三音阶 B3 / D#4 / G#4**（Soft 风格），参考音域 **G#3–D5** |
| 目录 | `- cv` 405、`cv&vc` 405、`v R` 23、`v v` 299、`vc_ex` 330、`ORI`(原音)、`OTObackup` |
| wav 总数 | **2924** |
| 配置 | `oto.ini`(顶层 0 字节，各子目录另有)、`presamp.ini`、`prefix.map`（音名→音阶后缀 `_B3/_D#4/_G#4`）、`DEC_CVVCHN_for_UTAUIncision.ini` |
| 采样特征 | 中间音"普遍录制较短"，需善用**长音素**（`a -` 类条目同时作为长音素）；部分条目带开头呼吸 |

**这意味着什么（D 级推论，但很确定）**：
1. **材料是"碎片"，不是"乐句"**。单个 wav 是 `/a/`、`/k a/`、`/a k/` 这种片段，时长多为几十~几百 ms。
   而 SoulX/Mureka 的 prompt 都是"连续演唱的一段"。**我们必须自己做拼接 + 标注**，这是第二条研究线的核心工作量。
2. **三个音阶 = 天然的 register prompt 池**。可以做到"目标中位音高落在哪个音阶，就用哪个音阶的采样拼 prompt"，
   从而在 `auto_shift=False` 下也保证音域匹配。
3. **CVVC 的 `v v`(299) / `vc_ex`(330) / `v R`(23)** 是拼接成"连续感"的关键素材：
   `v R` 收尾、`v v` 过渡、`vc_ex` 可造出音尾衔接。只用 `- cv` 拼会得到"一个字一个字蹦"的 prompt。
4. **`oto.ini` 提供了时间信息**（offset / overlap / preutterance / consonant length），
   可以直接换算成我们的 `duration` 标注初值；`prefix.map` 给出音阶后缀。
   → **标注流水线有救**：不必从零做 forced alignment，oto 已经把切点标好了。

> 本地可参考的 UTAU 语义实现（读别人的解析代码比自己猜快）：
> `_research/hifisampler-main/util/parse_utau.py`（oto.ini 解析、重采样管线）、
> `_research/OpenUtau/`（`prefix.map` 与 phonemizer 的处理）。
> 具体字段含义建议在写标注生成器前先读这两个文件（我没有逐个核对字段，标为**未验证**）。

---

## 6. 候选策略清单（核心产出）

### 6.0 先给一个"预期排序"（假设，待实验证伪）

| 后端 | 首选 | 次选 | 慎用 |
|---|---|---|---|
| SoulX-Singer（单段前缀、训练时同源连续） | **S4a**（前一小节重采样渲染） / **S3**（按目标旋律拼） | S2（等音高 CV 拼接） | S5（多音阶拼接）、S4b（整段目标） |
| Mureka-Synth（多槽多 register、原生双参考） | **S5** / **S6**（双参考两遍） | S3 / S4a | S1（太短，槽位浪费） |

补充：S1 是**性价比最高的"探针"**，不是最终方案——用它把"音色克隆上界"和"接缝问题"分离出来。

---

### S1 · 单韵母长音（single sustained vowel）

**构造**：取音源 `- cv` 里最干净的长音素条目（如 `a -`、`i -`、`u -`），挑一个目标音域附近的音阶，
裁掉多余静音，尾部留 0.3–1.0 s 静音，标注为单个 note（duration=全长，note_pitch=该音阶音高，
note_type=2，phoneme=`a`），f0 用该音高平直填充（melody 模式）。

| 维度 | 评价 |
|---|---|
| 预期优点 | 标注错误率最低（只有一个音素）；音色最纯；成本极低（秒级构造）；是最好的"上界探针" |
| 预期缺点 | 无辅音 → 辅音发音风格完全靠模型先验；内容绑定弱但**音高绑定强**（单音高长音可能把输出音高拽向该音高）；Mureka 多槽场景下浪费槽位 |
| 成本 | 构造 ~1 min/条（人工）+ 0 推理（若直接复用） |
| 关键假设 | "音色信息主要靠元音承载" → 若假，S1 效果会明显差于 S2/S3 |
| 评估重点 | SIM（音色）、F0 是否被拽向 prompt 音高、长音抖动、边界 click |
| 否决条件 | 输出 F0 明显被 prompt 音高吸引（音高准确性差）→ 说明"单音高长音"会污染音高条件 |

---

### S2 · 全部 CV 音节等音高拼接（equal-pitch CV concatenation）

**构造**：把音源同一音阶下所有 CV（`cv&vc` 与 `- cv` 中的 CV 条目）按固定顺序拼成 5–10 s 的串，
**每个音节同一音高**（= 该音阶音高），音节之间插入音源自带的过渡/静音，句尾留静音。
标注：每个音节一条 note（`note_pitch` 全部相同，`phoneme` 用音源条目名映射到 phone_set），
f0 平直。

| 维度 | 评价 |
|---|---|
| 预期优点 | 覆盖全部声母 → 辅音风格学到；等音高 → 标注完全自洽；可自动化生成、可复现；长度可调 |
| 预期缺点 | "念音节表"听感，无连读/无乐句起伏，可能在输出里留下"逐字"痕迹；**同音高长串可能让模型认为这是"持续一个音"的风格** |
| 成本 | 一次性写生成器（~0.5–1 天）+ 标注自动生成；每条 prompt 秒级产出 |
| 关键假设 | 音色/发音风格主要来自"音素内容覆盖"，而不是"乐句起伏" |
| 评估重点 | CER/WER（辅音准确率）、SIM、句首接缝、听感是否"逐字" |
| 否决条件 | 输出节奏被打散（听起来像念字）→ 需要引入乐句化（转 S3） |

---

### S3 · 按目标旋律排列的音节拼接（score-aligned syllable prompt）

**构造**：**先看目标 score**（这是和 S2 的本质区别）：把目标句的旋律取前 N 个音（或整句简化版），
用音源的对应音节**按目标音高逐音拼**成一段"预演"，每个音一个音节，音高取目标音高
（若音源只有三个音阶，则按音高就近选音阶，再在拼接时做 ±2 半音内的**离线重采样**对齐；
注意重采样会改 formant，见风险）。

| 维度 | 评价 |
|---|---|
| 预期优点 | 与训练分布最像的**非泄漏**方案：prompt 是"连续、同调、有乐句起伏"的演唱；音高条件与 target 高度一致 → 音准最稳；Mureka/SoulX 都该受益 |
| 预期缺点 | 构造最贵（要 score→音节→选音阶→拼接→重采样→标注）；如果 prompt 旋律 = target 旋律，**内容/旋律泄漏风险最高**（模型可能直接续写） |
| 成本 | 生成器最复杂（依赖 UTAU 侧选音 + oto 切点）；每条 prompt 分钟级 |
| 关键假设 | "prompt 越像 target 的演唱形态，音准/音色越好" —— 与训练阶段二（紧邻前缀）一致 |
| 评估重点 | **泄漏检测（ASR 内容比对）** + FFE + 接缝；建议先用"目标前 1–2 个音"而不是整句 |
| 否决条件 | 输出与 prompt 内容重合度显著高（CER 反而变好但内容错）→ 退回 S4a |

---

### S4a · 用传统重采样器先渲染"目标句前一小节"当 prompt（resampler-in-the-loop，**推荐先做**）

**构造**：拿我们**自己的传统 UTAU 重采样器**（或现成的 hifisampler，见 `_research/hifisampler-main/`）
把目标 score 的**前 1–2 小节**（约 1–3 s）正常渲染成粗糙人声，然后：
尾部补 0.3–1.0 s 静音 → 用这个 wav 当 prompt；
标注直接用我们渲染时的 note 信息（音高/时长/音素我们本来就知道）→ **标注与音频天然一致**。
target = 剩余的 score。

| 维度 | 评价 |
|---|---|
| 预期优点 | **最贴训练分布**（阶段二：紧邻前一段）；标注零成本且 100% 自洽；音域/音阶自动匹配（因为就是按 target 选的音源）；对后端无所谓，Mureka 也能用 |
| 预期缺点 | 引入传统重采样器的 artifact（金属感、拼接痕、气息不连续）→ 可能被模型复刻；**内容与 target 完全同源 → 泄漏风险最高**；多一个依赖（但该依赖本来就是我们的产品） |
| 成本 | 一次接入（若已有 resampler 接口则 0.5 天）；每条 prompt 秒级；**不需要新写标注器** |
| 关键假设 | "prompt 只要连续自然就够，artifact 会被模型清洗掉" ← **这条最需要用实验证伪** |
| 评估重点 | SIM 提升 vs artifact 复刻（用 SNR/高频能量/SingMOS 辅助判断）；**内容泄漏 CER**；接缝 click |
| 否决条件 | 输出明显带重采样器 artifact（听感金属、音色脏）→ 说明模型会忠实复刻 prompt 的瑕疵 |

**注意**：目标前一小节当 prompt 时，**prompt 与 target 必须无缝**：prompt 末音 = target 首音之前那口气。
建议把 prompt 的最后一帧设为**静音**（补静音正好实现），这是 F5-TTS "尾部 1 s 静音"经验的采样器版本。

---

### S4b · 整段目标渲染结果当 prompt（self-prompt，**高风险**）

**构造**：传统重采样器把**整段**目标 score 渲染一遍，取前面若干秒（或整段，若后端不限长）当 prompt，
再让零样本模型重新渲染同一段。

| 维度 | 评价 |
|---|---|
| 预期优点 | 信息量最大；理论上音色/音准/节奏全对；如果模型表现像"精修/换音色"，效果会非常好 |
| 预期缺点 | **这是"prompt copy"的教科书场景**：模型可能只做轻微改写甚至原样复读；把长度优势变成泄漏劣势；与训练分布"prompt 是别人的/前文"不符 |
| 成本 | 低（复用 S4a 管线） |
| 关键假设 | 模型把 prompt 当"参考音色"而非"待续写内容" ← 与 SoulX 的训练方式（prefix 续写）**直接冲突**，我预期它会失败 |
| 评估重点 | 泄漏（CER + 与 prompt 的相似度）、多样性、听感"是否只是换了层皮" |
| 价值 | **作为负对照必须有**：如果 S4b 与 S4a 效果相同，说明模型没有在"续写"，我们的机制理解需要修正 |

---

### S5 · 多音高 / 多音阶 prompt 拼接（multi-register）

**构造**：从 B3 / D#4 / G#4 三个音阶各取一段（同一元音或同一组 CV），按"低→高"或"高→低"拼成一条
prompt，标注各自的真实音高，f0（melody 模式）填对应音高。

| 维度 | 评价 |
|---|---|
| 预期优点 | 如果后端是 Mureka（`SingerDINO` "unordered multi-slot"、"short, multi-register references"），
这**正是它被训练要吃的输入** → 可能显著提升跨音域 SIM；对"目标音域跨多个音阶"的曲子尤其实用 |
| 预期缺点 | 对 SoulX 这种"单段连续前缀"模型，音高跳变**不在训练分布里** → 可能反而变差；拼接处需要处理过渡（否则像两段录音硬接） |
| 成本 | 低（复用 S2 生成器 + 拼接）；关键是**顺序**和**过渡**两个变量 |
| 关键假设 | 后端支持"多槽参考"（Mureka 未证实 / SoulX 明确不支持） |
| 评估重点 | **按目标音域分档看 SIM**（低/中/高音区各自 SIM 提升多少）；拼接处 artifact；顺序敏感性（低→高 vs 高→低） |
| 附加价值 | 这条是**区分后端的判别性实验**：Mureka 若只在多音阶 prompt 上赢，说明它的优势部分来自参考处理 |

---

### S6 · 双参考两遍法（two-pass：唱法 prompt → F0 → 音色 prompt）

**构造**（对应 Mureka `f0-dual-reference`）：
1. 第一遍：用"唱法参考"（比如 S1/S2 生成的、偏 performance 的 prompt）+ MIDI 走 score 模式合成；
2. 提取第一遍输出的 F0；
3. 第二遍：用"音色参考"（另一个 prompt，偏音色，例如单韵母长音）+ 该 F0 走 melody 模式合成。

| 维度 | 评价 |
|---|---|
| 预期优点 | 把"唱法/表情"和"音色"解耦，是 Mureka 明确支持的能力；对 UTAU 特别合适，因为音源本身**没有**表演信息（只有干净的采样），可以用 S3/S4a 造唱法、用 S1 供音色 |
| 预期缺点 | **两倍推理成本**（32 步 ×2）；误差两级串联（第一遍的音准错误会被第二遍忠实复刻）；SoulX 没有原生双参考，只能用"SVC 模型 + SVS 模型"两模型串（`soulxsinger_svc.py` 可用），链路更长 |
| 成本 | 高（管线级改动）；但**不需要改 ggml 图**（两次调用而已） |
| 关键假设 | 目标后端提供 F0 模式 + 参考音频（Mureka 已证实有；SoulX melody 模式等价） |
| 评估重点 | 与单遍对照的 FFE/SIM/SingMOS；第一遍 F0 的保真度（这是上界）；总延迟 |
| 备注 | 这条也是"后端可替换"架构的**试金石**：如果两次调用能把两个后端串起来，说明接口抽象够干净 |

---

### S7 · 直接用人声语音/自然说话当 prompt（speech reference）

**构造**：用音源里的**连贯说话**（如果有）或把 CV 采样拼成一句自然语流（不带音高），当 prompt。

| 维度 | 评价 |
|---|---|
| 预期优点 | Mureka 明确支持 `midi-speech-to-singing`（8 个样本）→ 若后端是 Mureka 这是"低成本高保真"路线；说话素材通常比唱样本更连续、更自然 |
| 预期缺点 | SoulX 训练数据全是**唱**（42k 小时歌声），没有 speech→singing 的证据 → 对 SoulX 预期差；音高信息缺失可能让音准变差 |
| 成本 | 低（若音源有语音素材；否则仍是拼接） |
| 关键假设 | 后端的音色编码器对"说 vs 唱"不敏感（Mureka 声称共享 latent 空间，B 级） |
| 评估重点 | SIM、音准（FFE）、"说话腔"是否残留 |
| 备注 | 优先级低，除非确认走 Mureka 路线 |

---

### 6.1 策略对比总表（成本 / 风险 / 预期收益）

| 策略 | 构造复杂度 | 标注自洽性 | 与训练分布接近度 | 泄漏风险 | 后端依赖 | 预期 SIM | 预期音准 | 建议优先级 |
|---|---|---|---|---|---|---|---|---|
| S1 单韵母长音 | 极低 | 极高 | 低 | 极低 | 无 | 中高 | 中（可能被拽调） | **P0（探针）** |
| S2 等音高 CV 拼接 | 低 | 高 | 中 | 低 | 无 | 中 | 中 | **P0** |
| S3 按目标旋律拼 | 高 | 中（重采样引入误差） | 高 | 中高 | 无 | 高 | 高 | P1 |
| S4a 前一小节重采样 | 中 | 极高 | **最高** | 高 | 无 | 高 | 高 | **P0（首选）** |
| S4b 整段重采样 | 低 | 极高 | 中（内容是 target） | **最高** | 无 | 高？ | 高？ | P2（负对照） |
| S5 多音阶拼接 | 低 | 高 | 低（SoulX）/高（Mureka） | 低 | **Mureka 加分** | 中→高 | 中 | P1 |
| S6 双参考两遍 | 高 | 高 | 高 | 中 | 需 F0 模式 | 高 | 中（两级误差） | P2 |
| S7 语音 prompt | 低 | 高 | 中 | 中 | **Mureka 专属** | 中 | 低 | P3 |

---

## 7. 实验设计与评估指标建议

### 7.1 先把接口抽象出来（后端可替换的前提）

第二条研究线的产物不应该被 SoulX 的字段绑架。建议定义（**只写文档，不改代码**）：

```
PromptSpec {
  wav:        float32 mono, 任意采样率（后端负责重采样）
  language:   zh | en | ja | ...
  # 以下全部 optional，由后端声明 required_fields
  phonemes:   [str]        # 与 notes 等长
  durations:  [sec]        # 与 notes 等长
  note_pitch: [midi int]   # 0 = SP
  note_type:  [1|2|3]
  f0:         [Hz] @ 50 Hz # 可选
  meta:       { source: "utau_vb", register: "D#4", strategy: "S4a", tail_silence: 0.5, ... }
}
```

- 后端能力声明：`backend.capabilities = {needs_prompt_annotation: bool, supports_multi_reference: bool,
  supports_f0_mode: bool, sample_rate_out: 24000|44100, latent: "mel"|"vae"}`。
- **SoulX**：`needs_prompt_annotation=True`、`supports_multi_reference=False`、`f0_mode=True`、24 k、mel。
- **Mureka**：`needs_prompt_annotation` **未证实**（先当 True 设计，跑通后降级）、
  `supports_multi_reference` **未证实**（站点暗示 True）、44.1 k、VAE latent。
- 好处：**策略实验的结果（SIM/FFE 表格）与后端解耦**，换后端只需重跑同一个实验脚本。
  这也直接满足任务背景里"架构必须后端可替换"的硬要求。

### 7.2 指标：分四层，每层一个小脚本

| 层 | 指标 | 工具 | 说明/阈值建议 |
|---|---|---|---|
| 音高 | **FFE**（F0 frame error，偏差 >20% 即错帧） | RMVPE（仓库已有：`preprocess/tools/f0_extraction.py`、`note_transcription` 里也有 RMVPE） | 对齐 SoulX 论文口径，方便横向比；二阶段目标 ≤ 0.05（中文 GT 级） |
| | 音高轮廓相关性 / 半音误差中位数 | 自写 | 判断"整体移调"（与 F1 相关） |
| | **长音稳定度**：单音内 F0 std、断音帧率 | 自写（RMVPE 逐帧） | **采样器专属**，论文不报；重点看长音末段 |
| 音色 | **SIM**：WavLM 说话人 embedding 余弦 | 论文口径（§3.2 用 WavLM-based SV 模型） | 与论文可比；二阶段目标"优于 S1 基线 ≥0.03" |
| 内容 | CER / WER（Paraformer 中文、Whisper 英文） | 论文口径 | 同时用于**泄漏检测**：统计输出与 prompt 内容的重合 |
| 质量 | SingMOS / Sheet-SSQA | 论文口径（SingMOS [32]） | 客观听感代理，省人耳 |
| 接缝 | 边界处能量跳变、spectral flux、click 检测 | 自写（10–30 ms 窗） | prompt→target 边界单点指标，**用来验证"尾部静音"是否有效** |
| 声学环境 | SNR 估计、混响时间（盲估）、LUFS | 自写 | 验证 F4（prompt 环境被复刻） |
| 人耳 | A/B 或 MOS（5 级，≥8 人） | 只听 **Top-2 策略 × 2 后端** | 每轮 ≤ 40 段，控制疲劳 |

**一个重要的方法论建议**：
`SIM` 必须**同时**报"与 prompt 的相似度"和"与音源参考录音的相似度"。
只报前者会奖励"把 prompt 的瑕疵也学会"；只报后者帮你判断**真实音色保真**。
（SoulX 论文的 SIM 是"与 prompt"的口径 —— 我们在引用时要注意这一点，否则会跟自己的指标混淆。）

### 7.3 实验矩阵（建议先跑一个 3×3×2 的小矩阵，不要一上来就全排列）

- 固定项：目标集 = 12 句（覆盖低/中/高音区各 4 句，来自音源音域内；再另设 4 句**超出 G#3–D5** 作为外推探针）；
  后端 = SoulX（Phase 2 可用），`n_steps=32, cfg=3, auto_shift=False, pitch_shift=0`。
- 因子：
  - **策略**：S1 / S2 / S4a（P0 三选）
  - **prompt 时长**：2.5 / 5 / 10 s（对齐官方示例 5–10 s，`zh_prompt` 实测 10.69 s、`en_prompt` 5.06 s 标注段）
  - **尾部静音**：0 / 0.5 s（验证 F5-TTS 经验在 SVS 是否成立）
- 输出：每格 12 句 × 3 时长 × 2 静音 = 72 渲染/策略 → 3 策略 216 段 ≈ 216 × 30 s ≈ **1.8 h 纯 GPU**（可接受）。
- **预先写死判据**（避免事后挑数据）：
  - 若 S1 的 SIM 已接近 S2（差距 <0.02），说明**音色主要靠元音**，后续策略都应以 S1 为基座做"加辅音"的增量实验；
  - 若 S4a 的 SIM 最高但泄漏 CER 也最高 → 说明模型在做"续写"，需要把策略转向"S3 取目标前 1–2 音"；
  - 若"尾部静音 0.5 s"在接缝指标上显著更好（click 率下降 >30%），则把它设为**所有策略的默认预处理**。

### 7.4 后端替换回归测试（第二阶段交付前必须做一次）

哪怕 Mureka 永远不开源，也要把"换后端"的**成本**测出来：
1. 用 `PromptSpec` 的抽象接口，写一个 stub backend（直接返回 prompt 的 mel/vocoder 结果），
   验证整条实验管线不依赖 SoulX 的字段；
2. 记录"把 S4a 策略迁移到一个新后端"需要改的文件数 / 行数；
3. 结论写回本目录，作为架构决策依据。

---

## 8. 待验证 / 未证实清单（直接可当 TODO）

| # | 问题 | 怎么验 | 优先级 |
|---|---|---|---|
| Q1 | Mureka 的 prompt 是否需要 phoneme/note 标注 | 等它开源；或从 demo 里对比"有/无标注"的输入约束 | 中（阻塞接口设计） |
| Q2 | Mureka 是否真支持多槽、多段参考（SingerDINO） | 开源后用 S5 vs S1 做 A/B | 高（决定 S5 价值） |
| Q3 | score 模式 `auto_shift` 平移 prompt 标注但不平移 prompt mel，是否单独致劣 | `shift ∈ {0,+2,-2}` × 固定 prompt 的消融 | **高**（F1 相关） |
| Q4 | 尾部静音（0 / 0.5 s）对 SVS 边界是否有效 | 7.3 的矩阵 | 高 |
| Q5 | prompt 里的重采样器 artifact 会被复刻吗 | S4a vs S3（同为连续但 artifact 不同），听感 + 高频能量 | 高 |
| Q6 | 单音高长音是否把输出音高拽向 prompt（S1 风险） | S1 用 3 个不同音高各做一次，看 FFE | 高 |
| Q7 | 长音稳定度是否随 prompt 长度变差 | 长音专用目标集 × 时长因子 | 中 |
| Q8 | 跨音域（超出音源 G#3–D5）时哪种策略掉得最少 | 外推探针 4 句 | 中 |
| Q9 | 语言串味在中文音源 + 中英混唱目标上的表现 | 混唱目标 2 句 + CER/Whisper | 低 |

---

## 9. 参考资料（全部可点）

**Mureka-Synth**
- 项目页：<https://mureka-synth.github.io/>
- 仓库（= demo 页源码，无推理代码）：<https://github.com/Mureka-Synth/Mureka-Synth.github.io>
- 仓库元信息（建仓/推送时间）：<https://api.github.com/repos/Mureka-Synth/Mureka-Synth.github.io>
- 能力与对比协议数据：<https://raw.githubusercontent.com/Mureka-Synth/Mureka-Synth.github.io/main/data/catalog.json>
- 训练阶段消融与模型配置：<https://raw.githubusercontent.com/Mureka-Synth/Mureka-Synth.github.io/main/data/ablation.json>

**SoulX-Singer**
- 论文：<https://arxiv.org/abs/2602.07803>（v2 2026-03-16；HTML <https://arxiv.org/html/2602.07803v2>）
- 代码：<https://github.com/Soul-AILab/SoulX-Singer>
- 本地：`_research/sv-research/SoulX-Singer/`（论文 PDF `assets/technical-report.pdf`，11 页）
  - prompt/推理主逻辑：`soulxsinger/models/soulxsinger.py:110-197`
  - 条件注入与 CFG：`soulxsinger/models/modules/flow_matching.py:254-309`、`llama.py:255-262`
  - prompt 标注构造：`soulxsinger/utils/data_processor.py:62-161`
  - mel 归一化：`soulxsinger/models/modules/mel_transform.py:140-151`
  - 配置：`soulxsinger/config/soulxsinger.yaml`

**零样本 prompt 工程参考**
- F5-TTS：<https://github.com/SWivid/F5-TTS>（论文 <https://arxiv.org/abs/2410.06885>）
  - 推理指引：<https://raw.githubusercontent.com/SWivid/F5-TTS/main/src/f5_tts/infer/README.md>
- CosyVoice：<https://github.com/FunAudioLLM/CosyVoice>（CosyVoice2 论文 <https://arxiv.org/abs/2412.10117>）
  - zero-shot 接口：<https://raw.githubusercontent.com/FunAudioLLM/CosyVoice/main/example.py>
- Seed-VC：<https://github.com/Plachtaa/seed-vc>（论文 <https://arxiv.org/abs/2411.09943>）

**UTAU 侧（本地）**
- 音源：`data/voicebanks/东方栀子_Era_CVVCHN -酡颜-/readme.txt`（GBK）、`prefix.map`、`presamp.ini`、`oto.ini`
- oto.ini / prefix.map 解析参考：`_research/hifisampler-main/util/parse_utau.py`、
  `_research/OpenUtau/`
- 第一阶段实现笔记（性能与精度基线）：`docs/NOTES.md`
