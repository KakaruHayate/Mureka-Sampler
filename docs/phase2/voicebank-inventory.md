# 音源清单与中文 CVVC / oto 语义分析

音源：`data/voicebanks/东方栀子_Era_CVVCHN -酡颜-`（用户提供，只读；`data/` 已被 `.gitignore` 忽略，禁止提交）
产出工具：`tools/vb_inventory.py`
阶段：Phase 2（把 UTAU 音源作为 SoulX-Singer 的参考音频）

本文回答四个问题：**音源里有什么**、**oto 数值怎么取段**、**该唱什么音高**、**对应 SoulX-Singer 哪个 phone token**。
机器可读的完整数据在（本地生成，不入 git）：

```text
_research/voicebank/voicebank-inventory.json   6.2 MB  逐 alias / 逐 wav 全量清单
_research/voicebank/pinyin-soulx-map.json      105 KB  音节 → SoulX token 映射与覆盖
_research/voicebank/alias-index.csv           ≈836 KiB 人读/Excel 用的扁平索引（6750 行）
```

---

## 0. 摘要（关键数字）

| 指标 | 数值 |
|---|---|
| 主音源目录（5 个） | 1462 个 wav / **6750 条 alias（oto 条目）** |
| 三音高 bank | **B3 / D#4 / G#4**，每 bank 2250 条 alias（完全对称） |
| 音频格式 | 全部 44100 Hz / 单声道 / 16-bit PCM；单 wav 时长 3.62–7.75 s |
| 音高实测（自相关） | 均值 249.7 / 313.9 / 420.3 Hz，中位偏差 +19.5 / +13.3 / +20.3 音分 |
| 可录制音节 | **405 个**（CV 开头音/中间音齐全） |
| 韵母类 / 声母 token | 23 类 / 29 个 |
| VC 连接覆盖 | **667 = 23×29 完整矩阵**（cv&vc 337 + vc_ex 330，互不重叠） |
| VV 连接覆盖 | **299 = 23×13 完整矩阵** |
| DEC 两音节连接表 | 159975 条 = 405×395，VC 别名覆盖率 **100%** |
| SoulX `zh_` token | 1201 个 / 402 个 pinyin base；本音源 **399/406 音节可映射，7 个无 token** |
| oto 取段自洽性 | `offset + |cutoff| ≤ wav 时长` 在 **6750/6750** 条上成立 |

一句话格式结论：**这是「DEC 式中文 CVVC 连呼录音」的 Soft 风格三音阶（B3/D#4/G#4）无调音源，按 UTAU 多目录（- cv / cv&vc / vc_ex / v v / v R）组织，每个 wav 内由 3 段不同音高的 take 拼接而成，oto 的 3 条 alias 分别指向这 3 段。**

---

## 1. 音源是什么

### 1.1 元信息

| 项 | 值 | 来源 |
|---|---|---|
| 显示名 | 東方梔子_Era_CVVCHN_Soft（`character.txt` 为 Shift-JIS，目录名用简体「东方栀子」） | `character.txt` |
| 音源名 | 东方栀子_Era_CVVCHN -酡颜- | `readme.txt` |
| 风格/格式 | Soft 风格中文**三音阶**（B3/D#4/G#4）**CVVC** 音源 | `readme.txt` |
| 录音表 | DEC 式中文 CVVC 连呼录音表（与通行 CVVCHN 命名略有差异） | `readme.txt` |
| 参考音域 | G#3–D5（prefix.map 可把任意音符映射到最近 bank，实际可用范围以参考音域为准） | `readme.txt` |
| 角色 | 东方栀子（女，生日 12.27） | `readme.txt` |
| 制作 | 中之人 苏郢 / 录音策划 浮沉 / 原音处理 桑叶 / 原音设定 顾令 / 立绘 临浮笑 / 管理 东方栀子Era音源管理组 | `readme.txt` |

### 1.2 目录结构（已验证）

```text
东方栀子_Era_CVVCHN -酡颜-/
├─ oto.ini                    0 字节（空；多目录式音源，真正 oto 在各子目录）
├─ presamp.ini                presamp 拆音配置（[VOWEL]/[CONSONANT]/…）
├─ prefix.map                 音符 -> 音高后缀（_B3/_D#4/_G#4）映射
├─ DEC_CVVCHN_for_UTAUIncision.ini
│                             6.08 MB，UTF-16LE，UTAUIncision 用 DEC 式两音节连接词典
├─ character.txt / readme.txt / 音源使用规约.txt / head.bmp / $read
├─ - cv/     405 wav + oto.ini  开头音（含呼吸/不含呼吸的长音素）及通常音尾
├─ cv&vc/    405 wav + oto.ini  中间音 + 本音节自然连读的 VC
├─ vc_ex/    330 wav + oto.ini  其余「跨韵母」VC
├─ v v/      299 wav + oto.ini  所有 VV（前韵母→后韵母）
├─ v R/       23 wav + oto.ini  吐气音尾 R0
├─ ORI/      1462 wav           未经处理的原音（无 oto，勿直接用于取段）
└─ PIC/      3 png（logo、logo描边、立绘） + 根目录 head.bmp
```

补充：每个主目录另有 `OTObackup/`（每目录 5 个备份 ini，共 25 个）；主目录下每个 wav 还附带 1 个 `.frq`（World 频率表，共 1462 个，UTAU 用）。**注意 `ORI/` 的 wav 数与主目录合计相同（1462），是未处理原音，不要拿它替代处理后的音源。**

### 1.3 文本文件编码（脚本已全部正确解码）

| 文件 | 编码 | 备注 |
|---|---|---|
| `readme.txt` | **GBK** | 中文说明 |
| `character.txt` | **Shift-JIS (cp932)** | UTAU 惯例 |
| `音源使用规约.txt` | UTF-8 with BOM | 许可规约 |
| `prefix.map` / `presamp.ini` / 各 `oto.ini` | UTF-8 with BOM | 纯 ASCII 部分也兼容 |
| `DEC_CVVCHN_for_UTAUIncision.ini` | **UTF-16LE**（带 BOM） | 6 MB 词典 |
| `$read` | ASCII，30 字节 `BLQOXXWGIPAONDJEIGBSTKYSQZHU` | 未见用途，非 oto 数据 |

---

## 2. 各目录 / alias 统计

### 2.1 逐目录清单

| 目录 | wav 数 | alias 条目 | 每 bank 条目 | alias 类型（去重前的条目数） | 音色内容 |
|---|---:|---:|---:|---|---|
| `- cv` | 405 | **2568** | 856 | `- X` 开头呼吸音 1215；`X -` 开头/长音 1215；`X R` 音尾 69；`_X` 扩整音尾 69 | 405 音节的 CV（开头 + 长音） |
| `cv&vc` | 405 | **2226** | 742 | `X` 中间音 1215；`X C` VC 1011 | 405 音节的中间音 + 337 个自然连读 VC |
| `vc_ex` | 330 | **990** | 330 | `V C` VC 990 | 330 个跨韵母 VC |
| `v v` | 299 | **897** | 299 | `V V` VV 897 | 299 对 VV |
| `v R` | 23 | **69** | 23 | `V R0` 吐气音尾 69 | 23 个韵母类的呼气尾 |
| **合计** | **1462** | **6750** | **2250** | — | — |

alias 类型总计：`cv_head_breath` 1215、`cv_head_plain` 1215、`cv`（中间音）1215、`vc` 2001、`vv` 897、`tail` 69、`tail_breath` 69、`tail_ext` 69。

### 2.2 wav 文件事实

- 采样率 **44100 Hz**、单声道、16-bit PCM，1462 个文件全部一致。
- 时长：min **3624.67 ms** / max **7749.30 ms** / mean **4945.5 ms** / median **4312.1 ms**。
- 各目录平均时长：`- cv` 7040.7 ms（含 3 段长 take），`cv&vc` 3772.0 ms，`v R` 6769.8 ms，`v v` 4281.9 ms，`vc_ex` 4288.4 ms。
- **每个 wav 是「3 个音高 take 顺序拼接」的单文件**。以 `- cv/a.wav` 为例（总长 7.687 s）：

| alias | offset (ms) | 先行 pre (ms) | 元音起点 = offset+pre | 取段终点 = offset+\|cutoff\| |
|---|---:|---:|---:|---:|
| `- a_B3` | 660.98 | 557.23 | 1218.21 | 2413.16 |
| `- a_D#4` | 2857.82 | 386.79 | 3244.62 | 4439.57 |
| `- a_G#4` | 4868.68 | 386.79 | 5255.47 | 6544.22 |

能量包络显示 3 段发声分别位于 ≈1220–2780 / 3240–4740 / 5240–6780 ms，与 `offset+先行`（元音起点）一一吻合。**因此取某音高片段必须用该 alias 自己的 offset，绝不能整段截取；同一 wav 的 3 条 alias offset 互不相同。**

### 2.3 OTObackup 备份（每目录 5 个、共 25 个备份 ini）

| 备份文件 | 与主 `oto.ini` 的关系 |
|---|---|
| `ALL.ini` | 与主 oto **完全相同**（条目数、数值 0 差异） |
| `B3.ini` / `D#4.ini` / `G#4.ini` | 对应 bank 的**子集**（856/742/23/299/330 条），数值与主 oto 一致 |
| `ALL（快歌用）.ini` | 条目集合相同，但部分条目数值被调整（多为 overlap/先行，用于快歌）：`- cv` 改 141 条、`cv&vc` 改 1014 条、`v R` 改 69 条、`v v` 改 897 条、`vc_ex` 改 990 条 |

本清单以各目录**主 `oto.ini`** 为准；做高速曲式参考音频时可用「快歌用」备份。

---

## 3. alias 命名规律（一句话）

**「音节名（或韵母/声母类名）+ 修饰 + 固定音高后缀 `_B3`/`_D#4`/`_G#4`」**：开头音加 `- ` 前缀（带开头呼吸）或 ` -` 后缀（不带呼吸、可当长音素），音尾加 ` R`（通常）/` R0`（吐气），扩整式音尾前缀 `_`，VC 写作「前韵母 声母」（如 `a b`），VV 写作「前韵母 后韵母」（如 `a a`），中间音就是裸音节名（如 `a`）。

以 `a` 为例（`_B3` 省略）：

| alias 形态 | 含义（readme 语义） | 所在目录 | 条目数 |
|---|---|---|---|
| `- a` | 带开头呼吸的开头音 | `- cv` | 405×3 |
| `a -` | 不带开头呼吸的开头音，同时可在任意位置作为长音素 | `- cv` | 405×3 |
| `a` | 中间音（句中） | `cv&vc` | 405×3 |
| `a R` | 通常音尾 | `- cv` | 23×3 |
| `a R0` | 吐气音尾 | `v R` | 23×3 |
| `_a` | 白区在韵尾部分的扩整式音尾 | `- cv` | 23×3 |
| `a b` | VC：前一个音节的韵母 `a` + 当前音节的声母 `b` | `cv&vc`/`vc_ex` | 见 §6 |
| `a a` | VV：前一个韵母 `a` → 后一个韵母 `a` | `v v` | 见 §6 |
| `a V` | 后接 yu/yue/yun/yuan/yong 组（声母 token `V`）的 VCV 形式 | `cv&vc`/`vc_ex` | 4 组 |

读 readme 的两条使用提示：①「yi」「wu」「yu」可调用 `a i` / `a u` / `a v` 的 VCV 形式；② 纯元音（无辅音）的 `X -` 条目是当「中间音」设定的，若要用作长音需自行改/加 oto 条目。

### 3.1 多音高后缀与 prefix.map

`prefix.map` 共 84 行「音符 → 后缀」，规则非常干净：

| 目标音符范围 | 后缀 | 指向的录音 bank | 标称基频 |
|---|---|---|---|
| C1 – B3（36 个音） | `_B3` | B3 | 246.94 Hz |
| C4 – G4（8 个音） | `_D#4` | D#4 | 311.13 Hz |
| G#4 – B7（40 个音） | `_G#4` | G#4 | 415.30 Hz |

也就是说：**UTAU 按输入音符自动拼后缀选 bank**；我们自建管线时要复刻这条规则（目标音高 ≤ B3 用 B3 bank，C4–G4 用 D#4 bank，≥ G#4 用 G#4 bank）。`prefix.map` 的覆盖面比参考音域宽，实际可用音域以 readme 的 G#3–D5 为准。

---

## 4. oto 字段语义与取段公式（验收核心）

### 4.1 行格式与坐标

`oto.ini` 行格式：`wav文件名=alias,offset,固定,右空白,先行,重叠`，单位 ms（小数保留 2 位）。本音源实测语义（6750 条全部满足）：

| 字段（oto 第几列） | 名称 | 本清单 JSON 字段 | 语义 / 用法 |
|---|---|---|---|
| 1 | alias | `alias` | 见 §3 |
| 2 | offset（左空白） | `offset_ms` = `sample_start_ms` | 样本起点（通常在静音/呼吸处） |
| 3 | 固定（consonant） | `consonant_ms` | 原样保留，本清单不依赖它 |
| 4 | 右空白（cutoff） | `cutoff_ms` | **本音源全部为负值**；`sample_end = offset + |cutoff|` |
| 5 | 先行（preutterance） | `preutterance_ms` | 样本起点 → 元音起点：`vowel_onset = offset + 先行` |
| 6 | 重叠（overlap） | `overlap_ms` | 与前一音符的重叠长度 |

**取段三公式**（可直接照抄）：

```text
sample_start_ms = offset_ms
vowel_onset_ms  = offset_ms + preutterance_ms     # 元音从这里开始，做参考音频时对齐/裁头用
sample_end_ms   = offset_ms + abs(cutoff_ms)      # 样本终点
sample_dur_ms   = sample_end_ms - sample_start_ms
```

> 关于负值 cutoff：通行 UTAU 约定「负 cutoff = 文件内绝对位置」，但**本音源不适用**——若按绝对值解释，在 6750 条里有 0 条成立（大量终点会落在 offset 之前）；按 `offset + |cutoff|` 解释则 6750/6750 条满足 `start ≤ end ≤ wav 时长`，且元音起点在能量包络上与 `offset+先行` 吻合。推测是多音高 take 合并成单 wav 时由原 per-pitch oto 平移而来（`ALL.ini` 与主 oto 完全相同，说明作者自身也按此数值使用）。JSON 的 `geometry_ok` 字段记录了这项校验，全为 `true`。

### 4.2 取一段参考音频的步骤（可交给任意工程师）

1. **选 bank**：目标音高 → §3.1 规则得到后缀（如目标是 A4 → `_G#4`）。
2. **选 alias 形态**：乐句首音 → `- X`（要呼吸）或 `X -`（不要呼吸）；句中 → `X`；长音 → `X -`；收尾 → `X R`（或 `X R0`）。
3. **查坐标**：用 `alias-index.csv`（`folder,wav,alias,...,offset_ms,preutterance_ms,sample_end_ms`）或 `voicebank-inventory.json` 的 `aliases[]`。
4. **截取**：读 `data/voicebanks/.../<folder>/<wav>`，按 `[sample_start_ms, sample_end_ms)` 取；需要干净元音时从 `vowel_onset_ms` 起；按目标音高重采样/修音（录音相对标称值有 ±半音内浮动，见 §5）。
5. **连接两个音节**：用 §6.3 的 DEC 规则选 VC/VV 条目，第二个音节的前置片段用对应 VC alias，而不是直接切当前音节的中间音。

最小示例（Python 标准库，按 CSV 取一条）：

```python
import csv, wave

VB = r"data/voicebanks/东方栀子_Era_CVVCHN -酡颜-"
row = next(r for r in csv.DictReader(open("_research/voicebank/alias-index.csv", encoding="utf-8-sig"))
           if r["folder"] == "cv&vc" and r["alias"] == "ba_D#4")   # 例：ba 中间音，D#4 bank
with wave.open(f"{VB}/{row['folder']}/{row['wav']}", "rb") as src:
    sr = src.getframerate()                       # 44100
    start = int(float(row["sample_start_ms"]) * sr / 1000)
    end   = int(float(row["sample_end_ms"]) * sr / 1000)
    src.setpos(start)
    frames = src.readframes(end - start)
    params = src.getparams()
with wave.open("ba_D4.wav", "wb") as dst:         # 重新封装成合法 wav（保持 44.1k/单声道/s16）
    dst.setnchannels(params.nchannels)
    dst.setsampwidth(params.sampwidth)
    dst.setframerate(params.framerate)
    dst.writeframes(frames)
```

> 需要「干净元音」时把 `start` 换成 `vowel_onset_ms`；需要与前一音节的 VC 衔接时，把第二段换成对应 VC alias 的 `[sample_start_ms, vowel_onset_ms)`（VC 的元音起点之后才进入本音音节）。

---

## 5. 录音音高实测（验证三音阶）

用自相关法对每个 (wav, bank) 的元音稳定段测 F0（每个 bank 810 个样本，来自 `- cv` 长音与 `cv&vc` 中间音）：

| bank | 标称 | 实测量 | 中位偏差 | p10 – p90 | 落 ±50 音分内 |
|---|---|---:|---:|---:|---:|
| B3 | 246.94 Hz | 249.73 Hz | **+19.5 音分** | −9.6 … +49.4 | 90.5% |
| D#4 | 311.13 Hz | 313.91 Hz | **+13.3 音分** | −14.9 … +49.2 | 90.0% |
| G#4 | 415.30 Hz | 420.34 Hz | **+20.3 音分** | −3.7 … +45.0 | 94.4% |

结论：**B3/D#4/G#4 三音阶成立**，但录音并非严格等律——中位偏高约 1/6 半音，单条录音有 ±半音内自然浮动。做参考音频时：只取音色用无妨；若要和 SoulX 的目标音高严格对齐，建议按 JSON 里 `wavs[].measured_f0_hz` 的实测值做变调/重采样，而不是直接信任标称值。

---

## 6. presamp.ini / DEC 词典如何切分

### 6.1 `presamp.ini` 的 [VOWEL] / [CONSONANT]

`[VOWEL]` 每行：`韵母类=VV别名=使用该韵母类的音节列表=优先级`（23 类，均为 `=100`）。例如：

```ini
a=a=a,ba,pa,ma,fa,da,ta,na,la,...=100
e0=e0=ye,bie,pie,mie,die,tie,nie,lie,jie,qie,xie,yue,nue,lue,jue,que,xue=100
i0=i0=zi,ci,si=100
ir=ir=zhi,chi,shi,ri=100
v=v=yu,nv,lv,ju,qu,xu=100
vn=vn=yun,jun,qun,xun=100
```

23 类即：`a ai an ang ao e e0 ei en en0 eng er i i0 in ing ir o ong ou u v vn`。其中 `e0` = ê/üe 类（ye、jue…）、`en0` = ian/üan 类（yan、juan…）、`i0` = 舌尖前（zi/ci/si）、`ir` = 舌尖后（zhi/chi/shi/ri）、`v` = ü、`vn` = ün。**这就是 VC/VV 别名里第一个 token 用 `e0` 而不是 `ye` 的原因**：VC/VV 只关心「韵母类」，不关心具体音节。

`[CONSONANT]` 每行：`声母 token=使用该声母的音节列表=标志`（29 个 token）。其中带 `flag=1` 的只有 `b p d t g k` 六个塞音，`[PRIORITY]` 也恰好是 `k,g,t,d,b,p`；`[ENDTYPE]` 为 `%v% R`（音尾规则）。标志位的确切含义 presamp 文档未在本音源内说明，推测与塞音的辅音速度/固定处理有关（**推断，非结论**）。为支持撮口/合口，声母 token 被拆细：

| 组 | token |
|---|---|
| 唇/舌尖/舌根 | b p m f d t n l g k h |
| h 合口 | **hw**（hua/huang/huai/huan/huo/hun/hui/hu/hong） |
| j/q/x 齐齿 vs 撮口 | j q **xy**（xia…）**xw**（xue/xu/xun/xuan/xiong） |
| z/c/s 开口 vs 合口 | z c s **sw**（suan/suo/sun/sui/su/song） |
| zh/ch/sh 开口 vs 合口 | zh ch sh **shw**（shua…） |
| r 开口 vs 合口 | r **rw**（ru/run/ruan/rui/ruo/rong） |
| 半元音/零声母 | y w **V**（yue/yu/yun/yuan/yong） |

（29 token = 11 + hw + j q xy xw + z c s sw + zh ch sh shw + r rw + y w V，已与 DEC 词典逐一交叉校验，0 处不一致。）

### 6.2 「405 音节 + 10 个零声母 + 3 个半元音」

- **405 个 CV 音节**全部有 `- cv`/`cv&vc` 录音（`presamp.ini` 另列出 `lve`/`nve` 两个别名，但没有对应录音；实际录音是 `lue`/`nue`）。
- **零声母音节（10 个）**：`a ai an ang ao e ei en er ou` —— 没有独立声母，VC 不适用，跨音节用 VV（见 §6.3）。
- `yi / wu / yu` 有 y/w/V 声母 token，可用 VC，也可如 readme 所说用 VV 的 vcv 形式。

### 6.3 DEC 两音节连接词典（`DEC_CVVCHN_for_UTAUIncision.ini`）

文件为 UTF-16LE，`[TwoNote]` 段共 **159975 条 = 405 当前音节 × 395 个带声母的下一音节**。行格式（实测方向）：

```text
当前音节,下一音节=当前音节的CV别名,VC别名
a,ba        = a, a b          # a 之后接 ba：当前音用 a，ba 前用 VC "a b"
ba,lai      = ba, a l         # ba 之后接 lai：当前音用 ba，lai 前用 VC "a l"
ye,ba       = ye, e0 b        # ye 的 CV 别名是 ye，但 VC 用韵母类 e0："e0 b"
yu,ba       = yu, v b         # ü 类写成 v
```

由此可直接得到**任意两个音节的连接方案**：

1. 当前音节用其 CV 中间音（别名 = 词典左值对的第一个输出，405 个全部存在）；
2. 下一音节若带声母：用 VC 别名 `"<当前韵母类> <下一音节声母>"`；
3. 下一音节若零声母（见 §6.2 的 10 个）：改用 VV 别名 `"<当前韵母类> <下一韵母类>"`，不插 VC。

覆盖情况（工具已核验）：

- **VC 别名 100% 覆盖**：`159975/159975` 条连接所需的 VC 别名都能在 `cv&vc` + `vc_ex` 里找到，0 缺失；
- **CV 中间音 405/405** 存在；
- VC 矩阵 = **667 = 23 韵母类 × 29 声母 token，完整**；其中 `cv&vc` 提供 337 个「本音节自然连读」VC，`vc_ex` 提供 330 个跨韵母组合，两者互不重叠且拼成完整矩阵；
- VV 矩阵 = **299 = 23 前韵母 × 13 后韵母类，完整**（13 = 10 个零声母韵母 + `i/u/v`，后者对应 yi/wu/yu 的 VCV 用法）。

JSON 未内嵌 16 万条 pair（体积原因），但已导出推导表：`syllables.onset_from_dec`（405 音节 → 声母 token）、`syllables.vowel_from_dec`（音节 → 韵母类）、`syllables.zero_onset_syllables`、`dec_dictionary.transition_covered_pct`。要用完整 pair 时直接读原词典，或按 `(韵母类(当前), 声母(下一))` 查 `syllables.vc_pairs`（必然存在）。

---

## 7. 与 SoulX-Singer 音素集映射

数据源：`_research/sv-research/SoulX-Singer/soulxsinger/utils/phoneme/phone_set.json`（2820 个 token）。

### 7.1 `zh_` token 结构

- 共 **1201 个 `zh_` token，402 个 pinyin base**，结构为 **`zh_<pinyin><tone>`，tone ∈ {1,2,3,4,5}**（5 = 轻声）。
- 例外/特殊：ü 系 base 用冒号写法 **`nu:`、`lu:`、`nu:e`、`lu:e`**（如 `zh_nu:3`、`zh_lu:e4`），共 6 个冒号 token；另有 **`zh_r`（儿化）**、**`zh_yo`** 等非常规音节。
- **调号并不齐全**（音素集由语料统计而来）：402 个 base 中，只有 1 个调的有 40 个、2 个调 78 个、3 个调 138 个、4 个调 139 个、**1–5 调齐全的只有 7 个**；只有 7 个 base 含轻声音 5。因此「pinyin→token」必须按实际存在的 token 查，不能简单拼 `tone 1..5`。

### 7.2 映射规则

本音源是**无调** CVVC：同一音节的 1–5 调共用同一批录音，调号只影响歌词 token 化与旋律音高，不影响参考音频取材。

| 音源写法 | SoulX base | 例 token |
|---|---|---|
| `nu` 系 `nv` | `nu:` | `zh_nu:3` |
| `lu` 系 `lv` | `lu:` | `zh_lu:2`、`zh_lu:3`、`zh_lu:4` |
| `nue`（nüe） | `nu:e` | `zh_nu:e4` |
| `lue`（lüe） | `lu:e` | `zh_lu:e4` |
| `ju/qu/xu/yu/yuan/yun` | 同名 | `zh_ju1`…、`zh_yu1`… |
| `zi/ci/si` | 同名（音源内部韵母类 `i0`） | `zh_zi1/3/4/5` |
| `zhi/chi/shi/ri` | 同名（音源内部韵母类 `ir`） | `zh_zhi1`… |
| `ye/yan/…` | 同名（音源内部韵母类 `e0`/`en0`） | `zh_ye1`…、`zh_yan1`… |
| 其他 | 同名直达 | `zh_ba1`…`zh_ba5` |

### 7.3 覆盖率

| 指标 | 数值 |
|---|---|
| 音源音节 → SoulX 可映射 | **399 / 406**（406 = 405 个 CV 录制音节 + 仅出现在连读音节上下文里的 `eng`） |
| 无 SoulX token 的音源音节 | **7 个**：`dei`、`den`、`ei`、`kei`、`nou`、`tei`、`zhei` |
| SoulX 有、音源没有的 base | **3 个**：`o`（音源只有 bo/po/…/wo 里的韵母 o，没有独立 `o` 音节录音）、`r`（儿化）、`yo` |

7 个缺口都是稀有/口语变体音节（`dei/tei/kei/zhei/den/nou`）或独立 `ei`。它们**不影响参考音频取材**（音源里有录音），但歌词 token 化阶段需做 OOV 处理：映射到 `<UNK>`，或按业务决定替换近似读音。**验收要求中的「音源里有哪些 pinyin 音节、SoulX 缺哪些」见附录 C。**

完整「音节 → 各调 token」表在 `_research/voicebank/pinyin-soulx-map.json` 的 `syllable_to_tokens`（每音节附 `soulx_base`、`tokens{tone:token}`、`tones`）；`base_to_tones` 给出 SoulX 全部 402 个 base 的调号可用性，可反查。

---

## 8. 音源使用规约（许可限制摘要）

依据 `音源使用规约.txt`（UTF-8 BOM，已完整解码）与 `readme.txt`：

**允许**
- 在**个人使用范围**内修改/修正音源文件（oto、周波数表等）。
- 使用音源创作作品（须在醒目位置标注音源名「东方栀子_Era_CVVCHN」/「东方栀子Era」）。
- 在征得版权方同意后，**移植到其他引擎**并使用（需联系 东方栀子Era 音源管理团队，规约给出 UID:62351857 商议后再配布）。

**禁止**
- 未经版权方同意，以任何形式**二次配布**音源；以任何形式**贩卖/转卖**音源。
- 将音源作为**其他角色**（含其衍生角色）的声音使用。
- 用于违法/侵权用途；R18（性器官/性行为描写）；政治宣传/宗教布教；重度暴力猎奇；侮辱或诋毁该角色或其他角色。
- bilibili UID:37717487（曾用名 火羽，现用名 CCrystal_P）及其本人以任何形式获取/使用该音源、公开发布相关作品。

**对本项目的直接含义**
- 本项目内**本地研究/实验**使用（分析、取参考音频、训练/推理验证）属于个人使用范围；音源文件已在 `.gitignore` 的 `/data/` 下，**不得提交、不得随仓库或模型/数据包再分发**。
- 把该音源做成 SoulX-Singer 的参考音频只是本地数据准备，**不涉及配布音源文件**；但若后续把「基于该音源的转换模型、demo、数据集」公开发布或商用，属于「移植及使用」与「二次配布」范畴，**必须先取得版权方（UID:62351857）同意**。
- 角色形象（立绘/logo，`PIC/`、`head.bmp`）另有版权，不适用于音源规约，同样不可再分发。

> 一句话：**本地研究可用、需标注音源名；再分发 / 商用 / 引擎移植发布均需版权方书面同意；音源与立绘不得进 git。**

---

## 9. 工具与复现

### 9.1 `tools/vb_inventory.py`

只读扫描工具（不修改、不移动、不复制任何音频），标准库即可运行（numpy 仅用于 F0 实测，缺失时用 `--no-f0`）：

```bash
python tools/vb_inventory.py                  # 默认音源 + SoulX phone_set，含 F0 实测（约 10 s）
python tools/vb_inventory.py --no-f0          # 跳过 F0，更快
python tools/vb_inventory.py --vb-root <音源目录> --phone-set <phone_set.json> --outdir <输出目录>
```

默认路径：音源 `data/voicebanks/东方栀子_Era_CVVCHN -酡颜-`、音素集 `_research/sv-research/SoulX-Singer/soulxsinger/utils/phoneme/phone_set.json`、输出 `_research/voicebank/`。

输出字段要点：

| 输出 | 内容 |
|---|---|
| `voicebank-inventory.json` | `voicebank`（元信息）、`folders`（逐目录统计）、`totals`、`audio`、`pitch`（prefix.map 规则 + F0 实测）、`presamp`、`dec_dictionary`（连接规则/覆盖/推导表）、`oto_backups`、`syllables`（405 音节、韵母/声母、VC/VV 矩阵）、`wavs[]`（逐 wav 采样率/声道/时长/实测 F0/pitch alias）、`aliases[]`（6750 条，含 offset/先行/右空白/类型/音节/声母/韵母/bank/取段坐标/`geometry_ok`） |
| `pinyin-soulx-map.json` | `syllable_to_tokens`、`base_to_tones`、`unmapped_syllables`、`soulx_bases_not_in_voicebank`、`tone_count_histogram` |
| `alias-index.csv` | 6750 行扁平索引（UTF-8 BOM，Excel 可直接开） |

### 9.2 本文数字的校验口径

- alias/条目数：按各目录 `oto.ini` 非空行解析，字段不足 6 个的行跳过（本音源 0 行跳过）。
- 取段自洽：`geometry_ok = (0 ≤ offset ≤ offset+|cutoff| ≤ wav_duration+1ms)`，6750/6750 通过。
- F0：自相关，在 `vowel_onset + 25% × (sample_end − vowel_onset)` 处取窗（4096 点 @44.1 kHz），限制在标称值 ±3 半音内；每 bank 810 个样本。
- SoulX 映射：`zh_` token 用正则 `^zh_([a-z:]+)([1-5])$` 拆分；音源音节先按 `nv→nu:` 等 ü 规则规范化再查表。

---

## 10. 已知缺口与风险（工程上必须知道）

| # | 问题 | 影响 / 建议 |
|---|---|---|
| 1 | **`eng` 只有连读片段**：不出现在 `- cv`/`cv&vc`（无 `eng.wav`），但作为上下文出现在 `v v`（`_eng_ou.wav`）、`vc_ex`（`_eng_hua.wav`）、`v R`（`_eng_R.wav`）的小节里，且不在 DEC 当前音节表中 | 歌词遇到 `eng` 需特判：从 `v v`/`v R` 的片段截取，或用 `en` 近似；不要假设 `- cv` 有 eng |
| 2 | **没有独立 `o` 音节录音**（`o` 只是 bo/po/…/wo 的韵母） | 歌词「哦」需用近似（如 wo / bo 取韵母）；SoulX 反而有 `zh_o` token |
| 3 | 7 个音节 SoulX 无 token：`dei den ei kei nou tei zhei` | token 化阶段 OOV 处理（UNK 或近似读音） |
| 4 | `presamp.ini` 列了 `lve`/`nve` 但无录音（实际是 `lue`/`nue`） | 拆音时以实际录音音节为准 |
| 5 | **根目录 `oto.ini` 是空文件**（多目录式音源） | 不能把它当单库 oto 使用；按子目录分别读取（本工具已如此） |
| 6 | 负值 cutoff 语义与常见 UTAU 不同 | 必须用 `offset + |cutoff|`（§4），否则取段会严重错位 |
| 7 | 一个 wav 内混装 3 个音高 take | 必须按 alias 自己的 offset 取段；整段使用会混入其他音高 |
| 8 | 录音音高有 ±半音自然浮动（中位 +13…+20 音分） | 参考音频拼接/对齐时按 `wavs[].measured_f0_hz` 重采样或修音 |
| 9 | `OTObackup/ALL（快歌用）.ini` 部分条目数值不同 | 做快歌式参考时可用；默认用主 oto |
| 10 | `ORI/` 是未处理原音、无 oto/.frq | 不要用它取段；仅作溯源 |
| 11 | 许可：不可再配布/贩卖/商用，移植发布需授权 | 详见 §8；音源文件不入 git（`/data/` 已 ignore） |

---

## 附录 A：文件与编码速查

| 文件 | 编码 | 本清单是否解析 |
|---|---|---|
| `oto.ini` × 5 | UTF-8 BOM | ✅ 6750 条 |
| `prefix.map` | UTF-8 BOM（ASCII 内容） | ✅ 84 行 |
| `presamp.ini` | UTF-8 BOM | ✅ [VOWEL] 23 类 / [CONSONANT] 29 个 |
| `DEC_CVVCHN_for_UTAUIncision.ini` | UTF-16LE BOM | ✅ 159975 条 TwoNote |
| `readme.txt` | GBK | ✅ 元信息正则提取 |
| `character.txt` | Shift-JIS | ✅ |
| `音源使用规约.txt` | UTF-8 BOM | ✅ 摘要见 §8 |
| `ORI/*.wav`、`PIC/*.png`、`head.bmp`、`*.frq`、`$read` | — | ❌ 不解析（仅计数/说明） |

## 附录 B：23 个韵母类（VC/VV 别名的第一个 token）

| 韵母类 | 包含的音节（节选，完整表在 JSON `presamp.vowels`） |
|---|---|
| a | a, ba, pa, ma, fa, da, ta, na, la, ga, ka, ha, zha, cha, sha, za, ca, sa, ya, lia, jia, qia, xia, wa, gua, kua, hua, zhua, shua, dia |
| ai | ai, bai, pai, mai, dai, tai, nai, lai, gai, kai, hai, zhai, chai, shai, zai, cai, sai, wai, guai, kuai, huai, zhuai, chuai, shuai |
| an | an, ban, pan, man, fan, dan, tan, nan, lan, gan, kan, han, zhan, chan, shan, ran, zan, can, san, wan, duan, tuan, nuan, luan, guan, kuan, huan, zhuan, chuan, shuan, ruan, zuan, cuan, suan |
| ang | ang, bang, pang, mang, fang, dang, tang, nang, lang, gang, kang, hang, zhang, chang, shang, rang, zang, cang, sang, yang, liang, jiang, qiang, xiang, wang, guang, kuang, huang, zhuang, chuang, shuang, niang |
| ao | ao, bao, pao, mao, dao, tao, nao, lao, gao, kao, hao, zhao, chao, shao, rao, zao, cao, sao, yao, biao, piao, miao, diao, tiao, niao, liao, jiao, qiao, xiao |
| e | e, me, de, te, ne, le, ge, ke, he, zhe, che, she, re, ze, ce, se |
| e0（ê/üe） | ye, bie, pie, mie, die, tie, nie, lie, jie, qie, xie, yue, nue, lue, jue, que, xue |
| ei | ei, bei, pei, mei, fei, dei, tei, nei, lei, gei, kei, hei, zhei, shei, zei, wei, dui, tui, gui, kui, hui, zhui, chui, shui, rui, zui, cui, sui |
| en | en, ben, pen, men, fen, nen, gen, ken, hen, zhen, chen, shen, ren, zen, cen, sen, wen, den, dun, tun, lun, gun, kun, hun, zhun, chun, shun, run, zun, cun, sun |
| en0（ian/üan） | yan, bian, pian, mian, dian, tian, nian, lian, jian, qian, xian, yuan, juan, quan, xuan |
| eng | beng, peng, meng, feng, deng, teng, neng, leng, geng, keng, heng, weng, zheng, cheng, sheng, reng, zeng, ceng, seng |
| er | er |
| i | bi, pi, mi, di, ti, ni, li, ji, qi, xi, yi |
| i0（舌尖前） | zi, ci, si |
| in | yin, bin, pin, min, nin, lin, jin, qin, xin |
| ing | ying, bing, ping, ming, ding, ting, ning, ling, jing, qing, xing |
| ir（舌尖后） | zhi, chi, shi, ri |
| o | bo, po, mo, fo, wo, duo, tuo, nuo, luo, guo, kuo, huo, zhuo, chuo, shuo, ruo, zuo, cuo, suo |
| ong | dong, tong, nong, long, gong, kong, hong, zhong, chong, rong, zong, cong, song, yong, jiong, qiong, xiong |
| ou | ou, pou, mou, nou, fou, dou, tou, lou, gou, kou, hou, zhou, chou, shou, rou, zou, cou, sou, you, miu, diu, niu, liu, jiu, qiu, xiu |
| u | bu, pu, mu, fu, du, tu, nu, lu, gu, ku, hu, zhu, chu, shu, ru, zu, cu, su, wu |
| v（ü） | yu, nv, lv, ju, qu, xu |
| vn（ün） | yun, jun, qun, xun |

## 附录 C：405 个可录制音节（CV 录音齐全）

```text
a, ai, an, ang, ao, ba, bai, ban, bang, bao, bei, ben, beng, bi, bian, biao, bie, bin,
bing, bo, bu, ca, cai, can, cang, cao, ce, cen, ceng, cha, chai, chan, chang, chao, che,
chen, cheng, chi, chong, chou, chu, chuai, chuan, chuang, chui, chun, chuo, ci, cong, cou,
cu, cuan, cui, cun, cuo, da, dai, dan, dang, dao, de, dei, den, deng, di, dia, dian, diao,
die, ding, diu, dong, dou, du, duan, dui, dun, duo, e, ei, en, er, fa, fan, fang, fei, fen,
feng, fo, fou, fu, ga, gai, gan, gang, gao, ge, gei, gen, geng, gong, gou, gu, gua, guai,
guan, guang, gui, gun, guo, ha, hai, han, hang, hao, he, hei, hen, heng, hong, hou, hu,
hua, huai, huan, huang, hui, hun, huo, ji, jia, jian, jiang, jiao, jie, jin, jing, jiong,
jiu, ju, juan, jue, jun, ka, kai, kan, kang, kao, ke, kei, ken, keng, kong, kou, ku, kua,
kuai, kuan, kuang, kui, kun, kuo, la, lai, lan, lang, lao, le, lei, leng, li, lia, lian,
liang, liao, lie, lin, ling, liu, long, lou, lu, luan, lue, lun, luo, lv, ma, mai, man,
mang, mao, me, mei, men, meng, mi, mian, miao, mie, min, ming, miu, mo, mou, mu, na, nai,
nan, nang, nao, ne, nei, nen, neng, ni, nian, niang, niao, nie, nin, ning, niu, nong, nou,
nu, nuan, nue, nuo, nv, ou, pa, pai, pan, pang, pao, pei, pen, peng, pi, pian, piao, pie,
pin, ping, po, pou, pu, qi, qia, qian, qiang, qiao, qie, qin, qing, qiong, qiu, qu, quan,
que, qun, ran, rang, rao, re, ren, reng, ri, rong, rou, ru, ruan, rui, run, ruo, sa, sai,
san, sang, sao, se, sen, seng, sha, shai, shan, shang, shao, she, shei, shen, sheng, shi,
shou, shu, shua, shuai, shuan, shuang, shui, shun, shuo, si, song, sou, su, suan, sui, sun,
suo, ta, tai, tan, tang, tao, te, tei, teng, ti, tian, tiao, tie, ting, tong, tou, tu, tuan,
tui, tun, tuo, wa, wai, wan, wang, wei, wen, weng, wo, wu, xi, xia, xian, xiang, xiao, xie,
xin, xing, xiong, xiu, xu, xuan, xue, xun, ya, yan, yang, yao, ye, yi, yin, ying, yong,
you, yu, yuan, yue, yun, za, zai, zan, zang, zao, ze, zei, zen, zeng, zha, zhai, zhan,
zhang, zhao, zhe, zhei, zhen, zheng, zhi, zhong, zhou, zhu, zhua, zhuai, zhuan, zhuang,
zhui, zhun, zhuo, zi, zong, zou, zu, zuan, zui, zun, zuo
```

（另：`eng` 只作为连读音节上下文出现，无独立 CV 录音；`lve`/`nve` 仅存在于 presamp 列表中、无录音。）

## 附录 D：7 个无 SoulX token 的音节

| 音源音节 | 建议 |
|---|---|
| `dei` | 稀有口语；OOV → `<UNK>` 或用 `de` 近似 |
| `den` | 同上（或用 `deng`/`de`） |
| `ei` | 独立叹词；SoulX 无 `zh_ei`，建议用 `zh_e4` 或 UNK |
| `kei` | 稀有；UNK / `ke` |
| `nou` | 稀有；UNK / `nu` |
| `tei` | 稀有；UNK / `te` |
| `zhei` | 口语「这」；UNK / `zhe` |

具体替换策略属于第二阶段的歌词 token 化决策，本文只标注缺口。
