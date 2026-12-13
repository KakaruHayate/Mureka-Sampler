# 日文歌：官方转录 → 日文音源演唱（支线任务记录）

> **结论（2026-12-12，本支线关闭）**：**Mureka-Sampler 目前不具备跨语言能力**。
> 用 ARPAbet 近似日文的 SVS 实测回译相似度只有 42%，试听判为**不可接受**；
> SVC 虽然吐字正确（91.6%），但它不是"用音源采样唱歌"，而是把别人的演唱换音色，
> **超出采样器的规则边界，PASS**。
> 因此日文支持要等**基座模型更新**（音素集里加 `ja_*` + 日文训练数据），
> 本支线产出的工具（`tools/jp_g2p.py`、`tools/jp_meta.py`、`tools/jp_align.py`、
> `tools/build_jp_prompt.py`）在基座支持日文后可以直接复用；下面的记录保留作为
> 复现材料与"为什么不可行"的证据。

## 0. 一句话结论

| 路线 | 吐字 | 旋律/音色 | 是否属于采样器能力 | 判定 |
|---|---|---|---|---|
| SVS（转录后重唱） | 42%（ARPAbet 近似） | 80.2% 帧 ±50 音分 / 音色 0.815 | 是（规则内） | **听感不可接受** |
| SVC（换音色） | 91.6%（沿用原唱） | — | **否**（不是用音源采样唱） | **PASS** |

要根治只能改进基座：给音素集加日文并把日文放进训练分布。在基座更新之前，
**本采样器只应承诺 zh / yue / en**（对应 phone_set 里的三种前缀）。

> 输入：`Sawako碎花 - 帝国少女（Cover 初音ミク）.mp3`（254.3 s，44.1 kHz）
> 音源：`NurseRobotTypeT_caramel_2.zip` → `NurseRobotTypeT_caramel_act2`
> （B3 / D4 / F4 / A4 + `_EX` + `edge`，日文**连続音（CVVC）**，cp932 的 `oto.ini`）
> 目标：用 SoulX-Singer 的官方转录流程把这首歌变成「音符 + 歌词」，再把日文音源当作
> 参考音频，让模型用这个音源的声音把这首日文歌唱出来。

这条支线**不改变**主线的 V6 方案，只是把 V6 的规则套到日文音源上，并暴露两个真实缺口。

---

## 1. 两个必须说清楚的缺口

### 1.1 SoulX-Singer 的音素集没有日文

`build/ref/phone_set.json` / `soulxsinger/utils/phoneme/phone_set.json`（2820 项）实测：

| 语言前缀 | 数量 |
|---|---|
| `yue_`（粤语 jyutping） | 1529 |
| `zh_`（普通话 pinyin） | 1201 |
| `en_`（ARPAbet，带 0/1/2 重音） | 70 |
| 特殊 token（`<SP>` `<BOW>` `<EOW>` `<SEP>` …） | 20 |

**没有 `ja_`**。因此日文只能**借英语音素近似**（`tools/jp_g2p.py`）：

- mora 拆解：`あ→AA1`、`い→IY1`、`う→UW1`、`え→EH1`、`お→OW1`；
- 辅音 1:1：`k→K g→G s→S sh→SH z→Z j→JH t→T ch→CH ts→T+S d→D n→N h→HH f→F b→B p→P m→M y→Y r→R w→W`；
- 拗音按 romaji 组合：`きゃ→K-Y-AA1`；`っ`＝复制后一 mora 的辅音；`ー`＝重复前一元音；`ん→N`；
- 一个 mora 一个 note，token 形如 `en_K-AA1`。模型对 `en_` 前缀的 note 会按 `-` 拆成
  多个 `en_*` 并在其间插 `<SEP>`（`soulxsinger/utils/data_processor.py` 与
  `src/svs/conditioning.cpp:258` 同语义），所以「一个 note 多个音素」是模型原生支持的语法。

代价：**发音是"外国人唱日语"的口音**，不是母语。见 §5 的实测。

### 1.2 官方歌词转录只支持中/粤/英

`preprocess/tools/lyric_transcription.py` 明确只接受
`{"Mandarin", "Cantonese", "English"}`（Paraformer-zh / NeMo Parakeet）。
日文这一环替换为 **faster-whisper large-v3**（本地 HF 缓存，`local_files_only=True`）：
词级时间戳 → pykakasi 转假名 → `mora_split` → 每个 mora 等分该词时长。

其余环节**全部沿用官方实现**：`VocalSeparator`（mel-band-roformer-karaoke + dereverb）、
`F0Extractor`（RMVPE，50 fps / hop 480）、`VocalDetector`（VAD 分段）、
`NoteTranscriber`（ROSVOT + RWBD）、`merge_short_segments`。

---

## 2. 实跑记录（`_research/jp/`，不进 git）

```
python _research\jp\run_transcribe.py            # 官方流程 + whisper 歌词
```

| 环节 | 结果 |
|---|---|
| 分离 + 去混响 | 29.2 s（GPU），`vocal.wav` / `acc.wav` 254.3 s @ 44.1 kHz |
| RMVPE F0 | 12717 帧（50.0 fps），voiced 61.8% |
| VAD | 47 段 → 合并后 **16 段** |
| whisper 歌词 | 每段词级时间戳 → mora；`voiced_ratio < 0.30` 的段直接判静音（防幻听） |
| ROSVOT 音符 | 16 段共 **1195 个 note**（其中 1161 个带词） |
| 输出 | `segments.json` / `notes.json` / `meta.json` / `report.json` |

标题横幅与纯器乐段被正确跳过（`vocal_9` voiced 0.03 → 整段静音）。
`vocal_2` 出现 whisper 的典型幻听（「ご視聴ありがとうございました」），本流程未做幻听过滤，
只保留原始结果供人工核对——这是官方 README 也强调的「必须人工校对歌词」。

---

## 3. 参考音频（prompt）：V6 规则搬到日文连続音

`tools/build_jp_prompt.py`（新）：

| 规则 | 中文 CVVC（V6） | 日文（本音源） |
|---|---|---|
| 句首 / 休止后 | `- {syl}` | `- {mora}`（161 个 `- X` alias） |
| 其余 | `VC {syl}` + CV 韵母体 | `{prevVowel} {mora}`（`a か` / `i か` / `n か` …） |
| 取段 | `[offset+preutterance, end]` + 韵母体 | `[offset, offset+|cutoff|]`，尾部裁到 `pre+220 ms` |
| 接缝 | 下一个音的 `oto.overlap`，线性 | 同上（本音源 overlap ≈ 83 ms） |
| 变调 | capped（≤3 半音） | 同上 |
| 响度 | 整体 −20.7 LUFS + −2 dBTP | 同上 |

本音源**没有单独 CV alias**（无 `か`），也没有 `ー` alias：`ー` 映射到前一元音的 mora
（`a あ`），`っ` 借后一 mora 的 alias。缺 alias 记 `MISS`、无音素记 `SKIP`，都不会破坏
`phoneme`/`duration` 的等长关系。

一个 mora 的 unit 约 470 ms（含 250 ms 前一元音前缀 + 220 ms 韵母体），所以
**prompt 长度约是 target 的 2.46 倍**（25 块合计 447 s / 181 s）。

---

## 4. 合成（`_research/jp/run_sing.py`）

- 按 VAD 段切块，每块 ≤ 12 s（`--max-chunk-s`），**只为本块用到的采样**构造 prompt
  （规则要求），target 用 `control=melody` + 转录得到的 50 fps F0；
- 每块一次 `svs/v1` 请求，返回 24 kHz，按块起点放回整首歌的时间轴；
- 最后：干声归一到 −16 LUFS；与分离出的伴奏按 0.75/−1.0 混音，整体 −14 LUFS / −1 dBTP。

实测（RTX 2070，25 块 / 1194 个发声 note / 181.6 s 人声）：

| 指标 | 值 |
|---|---|
| 墙钟 | 约 4.5 min（含 prompt 构造 0.4 s/块） |
| 输出覆盖（源人声 voiced 帧里有能量） | **94.5%** |
| 音高跟随（YIN vs RMVPE，±50 音分内） | **80.2%**，中位偏差 **−1 音分** |
| 长静音空洞 | 只剩段间器乐部分（转场），段内接缝无空洞 |
| 响度 | 干声 −16 LUFS，成片 −14 LUFS / −1 dBTP |
| 回译可懂度（whisper，副歌 30 s） | SVS 42.2%（见 §5）；**SVC 91.6%**（见 §6） |

---

## 5. 已知问题（重要）

1. **可懂度**：把生成干声再喂给 whisper 做回译，与源人声的假名序列比较，
   副歌 30 s 片段相似度 **42.2%**（CER 57.8%）；整曲更低。也就是说**旋律、音色、节奏
   都对，但日文吐字是"近似口音"**，能听出句子轮廓，逐字不准。
   根因是 §1.1：音素集里没有日文，`en_` 近似无法表达日语的长音/拨音/促音的时长语义。
2. **歌词本身有错字**：whisper 在歌唱上会把同音词写错（例如「盲目的都市構想」被识别成
   「大敗的都市構想」→ 假名也跟着错）。页面保留了 ASR 原文，方便人工校对后重跑
   （只重跑 `run_transcribe` 的歌词部分 + `run_sing`，几分钟）。
3. **`build_prompt.decode_text` 的编码顺序**：它把 `gbk` 排在 `shift_jis` 之前，cp932 的
   日文假名几乎都能被 gbk 解出来 → alias 变乱码。`build_jp_prompt.py` 自带
   `decode_oto()`（utf-8 → cp932 → shift_jis → gbk）绕开；中文路径不受影响，暂不改动旧函数。
4. **一个 note 多音素时的时长分配**是模型内部等分（`mel2note` 重复），所以 `tsu`/`kya`
   这类两三个音素的 mora 在快歌里可能挤；后续可在 prompt 侧把 mora 拆成更细的 note。

---

## 6. SVC 路线：同一首歌，保留原唱日文发音

SoulX-Singer 另发布 **SVC（歌声转换）**`model-svc.pt`（2.79 GB，`cli/inference_svc.py`）：
输入「源人声 + F0」与「音源参考 + F0」，**吐字沿用源人声**，只替换音色。

同一段副歌（148–178 s）用 whisper 回译比较假名序列：

| 路线 | 回译结果（节选） | 与源人声相似度 |
|---|---|---|
| 源人声 | わたしのからだとこころをきずつけないつみをつぐないなさいよ… | — |
| **SVS**（转录后重新唱） | あたしからちゃらたかくこわれつづけ… | **42.2%** |
| **SVC**（换音色） | あたしのからだとこころをきずつけないつみをつくらいなさいよ… | **91.6%** |

结论：**日文歌要"听得懂"，SVC 才是正解**；SVS 那条路的价值是"从头唱"（可以改谱面、
改时长、改音高），但吐字只能是 ARPABET 近似。两条都在 `out/jp/` 里可以直接 A/B。

工程细节（踩过的坑，都已绕过）：

1. 本机 `diffsinger` 环境是 `transformers 5.18`，而官方 SVC 代码用
   `LlamaConfig(0, 256, 1024, 1, 1)` 位置参数，5.x 直接报
   `LlamaConfig accepts only keyword arguments`。用
   `python -m venv --system-site-packages` 建一个 `dsh_svc` 旁路环境，
   里面装 `transformers==4.46.3`，复用主环境的 torch 2.12+cu130 即可，不需要重装 torch。
2. 模型里 `whisper_encoder` 会 `from_pretrained("openai/whisper-base")`，本机 HF 直连被墙：
   用 `HF_ENDPOINT=https://hf-mirror.com` + `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`
   （本机缓存里的 HF token 已过期，镜像会拒）先 `snapshot_download('openai/whisper-base')` 落盘，
   之后 `HF_HUB_OFFLINE=1` 跑。
3. SVC 内部按 30 s 分段 + 交叉淡化，整首 254 s 一次跑完约 4.5 min（RTX 2070）；
   `auto_shift` 会把 prompt 与 target 的中位 F0 对齐（本例 +5 半音），否则会出现"整体偏高/偏低"。

复现：

```powershell
<旁路 venv>\Scripts\python.exe _research\jp\run_svc.py `
  --prompt _research\jp\prompt\smoke_capped.wav `
  --target _research\jp\transcription\vocal.wav `
  --out    _research\jp\svc\svc_full.wav
python _research\jp\check_svc.py     # whisper 回译对比 SVS / SVC
python _research\jp\make_page.py     # 页面同时放 SVS 与 SVC
```

另一条根治路（供决策）：**给模型加日文音素**——需要日文标注数据微调音素嵌入，
工程量大，但能让 SVS 直接唱准日文。

---

## 6b. 验收证据（可直接复核）

| 检查 | 结果 |
|---|---|
| 成片时长 | `song_mix.wav` / `svc_mix.wav` 均 254.33 s（= 原曲） |
| 响度 / 真峰 | 成片 −14.0 / −1.0 dBTP；干声 −16.0 / −1.5 dBTP（BS.1770，见 `tools/loudness.py`） |
| 音色是否真的换成音源 | 与音源 prompt 的平均 MFCC 余弦（副歌 30 s）：源人声 0.659 → **SVS 0.815 / SVC 0.804**，两条路都明显偏向音源 |
| 旋律跟随（SVS） | 与源人声 F0 相差 ±50 音分内的帧 80.2%，中位 −1 音分 |
| 音符覆盖（SVS） | 源人声 voiced 帧中 94.5% 有能量，段内接缝无静音空洞 |
| 吐字可懂度 | SVS 42.2% / **SVC 91.6%**（whisper 回译假名相似度） |
| 工具回归 | `tools/jp_align.py --selftest` 11/11；`tools/build_jp_prompt.py --selftest` 9/9 |
| 页面 | `out/jp/index.html`，8 个音频引用全部存在，`data.json` 含 1151 note / 25 块 / 16 段 |

产物清单（`out/jp/`，不进 git）：

| 文件 | 说明 |
|---|---|
| `song_mix.wav` | **SVS 成片**：转录 → 重唱 + 原曲伴奏 |
| `vocal_only.wav` | SVS 干声 |
| `svc_mix.wav` | **SVC 成片**：换音色 + 原曲伴奏（吐字正确） |
| `svc_only.wav` | SVC 干声 |
| `source_vocal.wav` | 官方分离出的源人声（对照） |
| `ab_source_30s.wav` / `ab_mureka_30s.wav` / `ab_svc_30s.wav` | 副歌 30 s 三方 A/B |
| `index.html` + `data.json` | 试听页（音频、钢琴卷帘、渲染记录、ASR 歌词） |

## 7. 复现

```powershell
# 0) 依赖（difffsinger conda env + faster-whisper）
conda activate diffsinger
pip install faster-whisper g2pM wandb pretty_midi ml_collections beartype omegaconf loralib rotary_embedding_torch

# 1) 解压音源（cp932 文件名，7z/资源管理器会乱码）
python _research\phase2-exp\unzip_cp932.py "<下载目录>\NurseRobotTypeT_caramel_2.zip" "data\voicebanks\NurseRobotTypeT_caramel_2"
python _research\phase2-exp\jp_bank_inventory.py "data\voicebanks\NurseRobotTypeT_caramel_2\NurseRobotTypeT_caramel_act2" "_research\jp-bank"

# 2) 转录（官方流程；SOULX_ROOT 指向带 pretrained_models 的仓库副本）
$env:SOULX_ROOT="<带 pretrained_models 的 SoulX-Singer 仓库副本>"
python _research\jp\run_transcribe.py            # --reuse 复用分离结果

# 3) 演唱（需要 svs_serve 常驻）
build\svs\svs_serve.exe --model models\svs-f16.guq.gguf --phoneset build\ref\phone_set.json --root . --port 7701
python _research\jp\run_sing.py --max-chunk-s 12 --mix

# 4) 验收 + 页面
python _research\jp\verify_render.py
python _research\jp\check_ab30.py                 # whisper 回译可懂度
python _research\jp\make_page.py                  # out/jp/index.html
```

产物（不进 git）：`_research/jp/transcription/`、`_research/jp/out/`、`out/jp/`。
