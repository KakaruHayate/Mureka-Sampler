# 总流程图：OpenUtau → 采样器 → ggml SoulX-Singer

> 一张图说清现在跑通的全链路（P0 状态）。
> 图形版见 [`flow.svg`](flow.svg)（浏览器直接打开），下面同时给 ASCII 与 Mermaid 两个版本。
>
> 关键前提：**不 fork OpenUtau**。我们只是 OpenUtau 的"外部 resampler + wavtool"
> （双角色 exe），语言学信息靠协议 + 反查重建。

---

## 1. ASCII 全景

```
┌─────────────────────────── 数据资产 ───────────────────────────┐
│ 工程 .ustx           音源（UTAU 式）           模型                │
│ note: lyric/          oto.ini  presamp.ini     models/svs-f16.guq.gguf │
│ position/duration/    *.wav（每音采样）         build/ref/phone_set.json│
│ tone                  （B3 / D#4 / G#4 三层）                         │
└───┬──────────────────┬──────────────────────────────┬──────────┘
    │lyric(声调通道)    │oto/presamp                    │权重/token 表
    │                  ▼                               │
    │   ╔═══════════════════════════════════════════════╪══════════════════╗
    │   ║ ① OpenUtau 主程序（未修改）                    │                  ║
    │   ║                                               │                  ║
    │   ║  A1 UPart.Validate                            │                  ║
    │   ║     把 `+` / `+~` 延音符并进父音符              │                  ║
    │   ║     （ExtendedDuration；note_type 之后恒为 2）  │                  ║
    │   ║            │                                  │                  ║
    │   ║            ▼                                  │                  ║
    │   ║  A2 PhonemizerRunner                          │                  ║
    │   ║     Chinese CVVC 音素器（读 presamp.ini）      │                  ║
    │   ║     每音 → alias + position/duration + 5 点包络 │                  ║
    │   ║            │                                  │                  ║
    │   ║            ▼                                  │                  ║
    │   ║  A3 ClassicRenderer                           │                  ║
    │   ║     每个 phone 一个 ResamplerItem（13 参）      │                  ║
    │   ║     oto.wav 复制成 src-<xxh32(singer)>-        │                  ║
    │   ║                    <xxh32(set)>-<xxh32(wav)>.wav                 │
    │   ║            │                                  │                  ║
    │   ║            ▼                                  │                  ║
    │   ║  A4 ExeWavtool → 写 temp.bat + temp_helper.bat │                  ║
    │   ║     @set tempo/samples/oto/output/cachedir…    │                  ║
    │   ║     每音：@set params/flag/env/stp/vel/temp    │                  ║
    │   ║            @call %helper% in tone dur … idx    │                  ║
    │   ╚════════════╪═══════════════════════════════════╪══════════════════╝
                    │ 执行 temp.bat                     │
                    ▼                                   │
   ╔════════════════════════════════════════════════╗   │
   ║ ② 采样器：mureka-resampler.exe → python          ║   │
   ║    tools/mureka_sampler.py（双角色）              ║   │
   ║                                                 ║   │
   ║  B0 角色识别：13 参 = resampler / 4+11 = wavtool  ║   │
   ║        │                       │                ║   │
   ║   ─── resampler 角色 ───       │                ║   │
   ║  B1 解析 13 参 + 找 temp.bat                     ║   │
   ║     批次指纹：内容+mtime 的 FNV-1a、             ║   │
   ║     expected_steps、output 是否已存在、env 一致   ║   │
   ║        │                                        ║   │
   ║  B2 累积到 state/<batch_id>/（每音一条）          ║   │
   ║        │  等到齐（或超时降级）                    ║   │
   ║        ▼                                        ║   │
   ║  B3 反查 alias：src-xxh32 三元组 → (set,wav) 候选 ║   │
   ║     → offset/consonant/cutoff 打分 → alias       ║   │
   ║     → 类别（start/cv/vc/rest）+ 音节              ║   │
   ║        │                                        ║   │
   ║  B4 组 note：CV 起新音；VC/VV/R 并入前一个音       ║   │
   ║        │                                        ║   │
   ║  B5 音节 → token：zh_<拼音><声调>                 ║   │
   ║     （声调靠 ←── .ustx 歌词 + 我们的 G2P）        ║   │
   ║        │                                        ║   │
   ║   ┌────┴─────────────────┐                      ║   │
   ║   ▼                      ▼                      ║   │
   ║ B6 参考音频（prompt）    B7 target meta          ║   │
   ║  build_cvvc_prompt V6    score_to_meta(melody)   ║   │
   ║  · presamp 规则选采样     · token/dur/pitch/type  ║   │
   ║  · VC+CV 拼单元           · pitchbend → f0 50fps  ║   │
   ║  · oto.overlap 线性接缝                          ║   │
   ║  · capped 变调(≤3 半音)                          ║   │
   ║  · BS.1770 → -20.7 LUFS                          ║   │
   ║   └────┬─────────────────┘                      ║   │
   ║        ▼                                        ║   │
   ║  B8 POST /v1/synthesize（svs/v1，整句一次）───────╬───┐
   ║        │                                        ║   │
   ║  B9 24 kHz → 44.1 kHz，按 stp/包络切片 → res-*.wav║   │
   ║     （缓存：采样集+oto+参数+pitchbend+模型指纹）   ║   │
   ║        │                       │                ║   │
   ║   ─── wavtool 角色 ───         │                ║   │
   ║  B10 解析 4+11 包络 token       │                ║   │
   ║      线性 5 点包络，按            │                ║   │
   ║      start = cursor − overlap    │                ║   │
   ║      追加写 %output%（整句累积）  │                ║   │
   ╚════════╪════════════════════════╪════════════════╝   │
            │ 整句 wav                 │                    │
            ▼                          │                    ▼
   ╔══════════════════════════╗        │   ╔════════════════════════════════╗
   ║ ③ 回到 OpenUtau（A5）     ║        │   ║ ④ svs_serve（ggml + Vulkan）    ║
   ║ Renderers.ApplyDynamics  ║        │   ║ build/svs/svs_serve.exe         ║
   ║   DYN/VOL/ATK/DEC 等表情  ║        │   ║   --root . 路径沙箱，常驻        ║
   ║ → 混音 → 播放/导出        ║        │   ║                                ║
   ╚══════════════════════════╝        │   ║ D1 读 models/svs-f16.guq.gguf   ║
                                       │   ║    （Vulkan0，521 张量）         ║
                                       │   ║ D2 prompt：mel 前缀 + f0        ║
                                       └──▶║    （截到 prompt_frames*480）    ║
                                           ║ D3 target：token/pitch/type +   ║
                                           ║    mel2note + f0（50 fps）      ║
                                           ║ D4 扩散去噪 32 步 + CFG 3.0      ║
                                           ║ D5 声码器 → 24 kHz wav          ║
                                           ║ D6 结果缓存 + 写 output          ║
                                           ╚════════════════════════════════╝
```

**帧数不变量**（贯穿 ②B7 与 ④D3）：
`frames = int(Σduration × 24000 / 480)`、`样本数 = frames × 480`、
`f0` 长度截断 `mel2note`；prompt wav 截到 `prompt_frames × 480`。

---

## 2. Mermaid（GitHub 可直接渲染）

```mermaid
flowchart TD
  subgraph DATA[数据资产]
    USTX[".ustx 工程<br/>lyric/position/duration/tone"]
    VB["UTAU 音源<br/>oto.ini + presamp.ini + wav"]
    MODEL["models/svs-f16.guq.gguf<br/>build/ref/phone_set.json"]
  end

  subgraph OU[① OpenUtau 主程序（未修改）]
    A1["A1 UPart.Validate<br/>合并 + / +~ 延音符"]
    A2["A2 PhonemizerRunner<br/>Chinese CVVC（读 presamp.ini）<br/>每音 alias + position + 5 点包络"]
    A3["A3 ClassicRenderer<br/>每 phone 一个 ResamplerItem（13 参）<br/>oto.wav → src-&lt;xxh32&gt;*.wav"]
    A4["A4 ExeWavtool<br/>写 temp.bat + temp_helper.bat"]
    A5["A5 ApplyDynamics → 混音 → 导出"]
  end

  subgraph SMP[② 采样器 mureka_sampler.py（双角色）]
    B0{"B0 角色识别"}
    B1["B1 解析 13 参 + 批次指纹"]
    B2["B2 累积到 state（每音一条）"]
    B3["B3 反查 alias（src-xxh32 → oto）"]
    B4["B4 组 note（CV 起音 / VC 并入前音）"]
    B5["B5 音节 → token（含声调）"]
    B6["B6 prompt：V6 CVVC 拼接<br/>overlap 接缝 + capped 变调 + −20.7 LUFS"]
    B7["B7 target meta<br/>score_to_meta + pitchbend→f0"]
    B8["B8 POST /v1/synthesize（整句一次）"]
    B9["B9 24k→44.1k + 切片 → res-*.wav"]
    B10["B10 wavtool：4+11 包络<br/>累积写 %output%"]
  end

  subgraph SVS[④ svs_serve（ggml + Vulkan）]
    D1["D1 加载 gguf（Vulkan0）"]
    D2["D2 prompt 条件（mel + f0）"]
    D3["D3 target 条件（token/type/mel2note/f0）"]
    D4["D4 扩散去噪 32 步 + CFG"]
    D5["D5 声码器 → 24 kHz"]
    D6["D6 缓存 + 写 output"]
  end

  USTX --> A1
  VB --> A2
  A1 --> A2 --> A3 --> A4
  A4 -->|执行 temp.bat| B0
  B0 -->|13 参| B1 --> B2 --> B3 --> B4 --> B5
  B5 --> B6 --> B8
  B5 --> B7 --> B8
  B8 --> D1 --> D2 --> D3 --> D4 --> D5 --> D6
  D6 -->|24 kHz wav| B9
  B9 -->|各 res-*.wav| B10
  B0 -->|4+11| B10
  B10 -->|整句 wav| A5
  USTX -.->|声调/重音通道| B5
  MODEL --> D1
```

---

## 3. 每一步的契约（对照实现）

| 步骤 | 输入 | 输出 | 代码/接口 |
|---|---|---|---|
| A1 Validate | notes | 合并后的音符（`ExtendedDuration`） | `OpenUtau.Core/Ustx/UPart.cs:157-165` |
| A2 音素化 | 歌词 + presamp.ini | alias + position/duration + 包络 | `OpenUtau.Plugin.Builtin/ChineseCVVCPhonemizer.cs` |
| A3 ResamplerItem | phone | 13 参 + `src-<xxh32>` 路径 | `OpenUtau.Core/Classic/ResamplerItem.cs:127` |
| A4 temp.bat | 全部 phone | 批处理脚本 | `OpenUtau.Core/Classic/ExeWavtool.cs:103-144` |
| B1–B2 批次 | 13 参 + temp.bat | `state/<batch_id>/` | `tools/mureka_sampler.py` |
| B3 反查 | src 名 + offset | alias / 类别 / 音节 | 同上（`resolve_alias`） |
| B5 token | 音节（+ 歌词） | `zh_<拼音><调>` | `tools/score_to_meta.py:g2p_mandarin`、`tools/ustx_tones.py` |
| B6 prompt | 音符序列 | `prompt_24k.wav` + `prompt_meta.json` | `tools/build_cvvc_prompt.py`（V6） |
| B7 target | 音符 + pitchbend | `target_meta.json` | `tools/score_to_meta.py:build_meta` |
| B8 请求 | 两份 meta | 24 kHz wav | `svs/v1`（`docs/API.md`） |
| B9 切片 | 24 kHz wav | 每音 `res-*.wav`（44.1 kHz） | `tools/mureka_sampler.py` |
| B10 wavtool | res wav + 4+11 | 整句 `%output%` | 同上（5 点线性包络） |
| D1–D6 推理 | 两份 meta | 24 kHz wav | `src/svs`（ggml + Vulkan） |
| A5 后处理 | 整句 wav | 成品 | `ClassicRenderer.cs:97` |

---

## 4. 两条"信息通道"的现状

1. **音频/时长/音高（协议自带）**：13 参 + `temp.bat` + `src-*` 命名足以重建每个音素的
   毫秒区间与 5 tick 音高曲线 —— 见 [`linguistic-info.md`](linguistic-info.md) §3。
2. **歌词/声调/重音（协议没有）**：13 参不传歌词，音素器又把声调剥掉；实测"猜"会错
   96%。当前走 **`.ustx` 歌词 → 我们的 G2P** 这条旁路（`tools/ustx_tones.py`，已用真实
   `temp.bat` 验证），见 [`linguistic-verification.md`](linguistic-verification.md)。

---

## 5. 已知的缺口（图上未画，但有）

| 缺口 | 影响 | 计划 |
|---|---|---|
| 等锁：所有 resampler 进程要等到齐才合成 | 渲染线程数少时会等到超时降级 | P1c：照 melos 的 stub + sidecar + 回填 |
| 每音素一次 Python 冷启动（约 1.1 s/句） | 长乐句慢 | P1：常驻 worker |
| alias 反查仍是启发式（大小+前缀+offset 打分） | 多子库音源可能错 | P1a：用 `res-<xxh32>-<hash>` 的 `RenderPhone.Hash` 反解（未验证） |
| 每音最多 1 个 token（多音素 note 只取首音节） | 英语/日语多音素 note 需细化 | P1b |
