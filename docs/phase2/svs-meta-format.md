# SoulX-Singer 元数据格式与 score→meta 转换（phase 2）

> 本文是第二阶段「UTAU 音符 + 歌词 → SoulX target meta」的语义与工具说明。
> 结论都经过三方核对：官方 Python 参考实现、本仓库 C++/ggml 推理实现
> （`src/svs`，已冻结）、以及 `build/ref` 里已跑通的官方样例。
> 复刻校验脚本：`tools/test_score_to_meta.py`（43 项，全部通过）。
>
> 面向读者的最短路径：
>
> ```powershell
> python tools\score_to_meta.py --dump-example > score.json
> python tools\score_to_meta.py --score score.json --out target_meta.json
> ```
>
> 拿 `build\ref\prompt_*` 当 prompt，把 `target_meta.json` 交给 `svs_cli`/`svs_serve` 即可。

参考实现位置（只读）：

| 内容 | 文件 |
|---|---|
| 元数据 → 张量（权威语义） | `_research/sv-research/SoulX-Singer/soulxsinger/utils/data_processor.py` |
| C++ 等价实现 | `src/svs/conditioning.cpp`（`parse_metadata_file` / `build_score`） |
| 模型如何用这些张量 | `_research/sv-research/SoulX-Singer/soulxsinger/models/soulxsinger.py`（`infer`） |
| note_type 的生成规则 | `preprocess/tools/midi_parser.py`、`preprocess/tools/note_transcription/model.py` |
| G2P | `preprocess/tools/g2p.py` |
| f0（RMVPE → 50 fps） | `preprocess/tools/f0_extraction.py` |
| 本项目对外契约 | `docs/API.md`（帧数不变式） |

---

## 1. 文件格式

一个 meta 文件是 **JSON 数组**，每个元素是「一个段（segment）」。本仓库的
`svs_cli` / `svs_serve` **只使用第一段**（`psegs.front()` / `tsegs.front()`，见
`src/svs/main.cpp:268-275`、`src/svs/pipeline.cpp:89-94`）。官方 Python CLI 会遍历
所有 target 段并拼接，所以多段文件在两边行为不同（见 §3）。

`build/ref/target_meta.json` 是已跑通的样例，结构如下（字段值均为**字符串**）：

```json
[
  {
    "index": "vocal_240_51240",
    "language": "Mandarin",
    "time": [240, 51240],
    "duration": "0.21 0.18 0.34 ...",
    "text": "<SP> 只 是 因 为 ...",
    "phoneme": "<SP> zh_zhi3 zh_shi4 zh_yin1 ...",
    "note_pitch": "0 64 64 64 66 68 ...",
    "note_type": "1 2 2 2 2 3 ...",
    "f0": "0.0 0.0 0.0 ... 318.9 332.2 ..."
  }
]
```

| 字段 | 必填 | 语义 | 谁消费 |
|---|---|---|---|
| `index` | 否 | 段名，仅用于命名/调试 | 不参与推理 |
| `language` | 否 | `Mandarin`/`Cantonese`/`English`/`Japanese` | 不参与推理（G2P 阶段用） |
| `time` | 否 | `[start_ms, end_ms]`，源音频上的位置 | 官方 CLI 拼接输出；推理忽略 |
| `duration` | **是** | 每个音符的时长（秒），空白分隔 | Python/C++ 都消费 |
| `text` | 否 | 每个音符的字/词，空白分隔 | 推理不消费；midi/score 工具用来做 G2P |
| `phoneme` | **是** | 每个音符的音素 token，空白分隔 | Python/C++ 都消费 |
| `note_pitch` | **是** | 每个音符的 MIDI 音高；`0` = 无音高/静音 | Python/C++ 都消费 |
| `note_type` | **是** | 每个音符的 `1/2/3`（见 §2.4） | Python/C++ 都消费 |
| `f0` | 否 | **每 mel 帧**的 f0（Hz），50 fps，`0.0` = 清音 | 仅 `control=melody` 时真正生效 |

硬性约束：

- `duration` / `phoneme` / `note_pitch` / `note_type` 四者的 token 数**必须相等**，
  否则 Python 抛 KeyError/IndexError，C++ 抛 `svs: note length mismatch`。
- `text` 若存在，也应该与 note 数相等（推理不用，但 `midi_parser.meta2notes` 和本工具
  的 `--reverse` 依赖它）。
- 所有向量字段都是**空格分隔的字符串**，不是 JSON 数组。
- `duration` 以「秒」为单位、通常保留 2 位小数（官方数据风格）。
- `f0` 是「帧」分辨率：**50 fps = 24000 Hz / hop 480**。
- phoneset 必须同时提供 `<PAD> <SP> <BOW> <EOW> <SEP>` 这些运行时也会用到的 token。

---

## 2. 从 meta 到模型输入：精确语义

推理侧对 meta 做两件事：`merge_phoneme()`（整理音符序列）和 `preprocess()`
（插入边界 token、建立 `mel2note` 帧-音符映射）。C++ 在
`src/svs/conditioning.cpp:183-323` 是逐行等价实现。

### 2.1 merge_phoneme

Python：`data_processor.py:41-60`；C++：`conditioning.cpp:184-227`。

```python
duration  = [float(x) for x in meta["duration"].split()]
phoneme   = [str(x).replace("<AP>", "<SP>") for x in meta["phoneme"].split()]
note_pitch= [int(x) for x in meta["note_pitch"].split()]
note_type = [int(x) if phoneme[i] != "<SP>" else 1
             for i, x in enumerate(meta["note_type"].split())]

for i in range(len(phoneme)):
    if (i > 0 and phoneme[i] == phoneme[i-1] == "<SP>"
            and note_type[i] == note_type[i-1]
            and note_pitch[i] == note_pitch[i-1]):
        merged[-1][1] += duration[i]          # 只累加连续 <SP> 的 duration
    else:
        merged.append([phoneme[i], duration[i], note_pitch[i], note_type[i]])
```

要点：

1. `<AP>` 一律变成 `<SP>`（C++ 是对 token 前缀判断，正常 token 等价）。
2. **`<SP>` 音符的 `note_type` 被强制为 1**，meta 里写 2/3 都会被覆盖。
3. `<SP>` 的 **`note_pitch` 不会被清零**。官方 `build/ref/prompt_meta.json` 里就有
   `<SP>, note_pitch=72` 的例子（`merge_phoneme` 只改 type）。这会参与后面的
   SP 合并判断，也会进入 `note_pitch_encoder`。
4. **只有连续的 `<SP>` 会合并**，条件是完全相同（type 相同、pitch 相同）；
   合并时把 duration 相加。连续两个相同汉字/相同音素的音符**不会**合并——
   拖长/转音要靠 `note_type=3`（见 §2.4）。
5. 其他字段（text/language/time）不参与合并。

### 2.2 preprocess 与 mel2note

Python：`data_processor.py:62-135`；C++：`conditioning.cpp:229-311`。

先算总帧数（注意求和方式）：

```python
duration = 0.0
for d in note_duration:      # 朴素左到右累加，不用 sum()！
    duration += d
n_frames = int(duration * 24000 / 480)     # = int(duration * 50)，但求值顺序要一致
mel2note = zeros(n_frames, dtype=long)
```

然后给每个音符插入边界 token：

- 音符序列变成：`<PAD>` + 对每个音符的 `<BOW> [音素...] <EOW>`。
- 普通音符 `[音素...]` 就是它的 1 个 phoneme token。
- **英文音符**是「一个复合 token」，如 `en_HH-ER0`：按 `-` 拆成
  `en_HH, en_ER0`，再补一个 `<SEP>`。即一个英文音符贡献 `len(parts)+1` 个音素位置
  （`<BOW>` 与 `<EOW>` 另算）。
- `note_pitch` / `note_type` 会按「该音符贡献的每个 token」复制展开。
  所以 **phoneme 张量长度 ≠ meta 里的音符数**；例如 `build/ref/target_meta.json`
  86 个音符 → `target_phoneme.npy` 长度 259 = `1 + 86*3`；
  `en_target.json` 展开后是 129。

每个音符的起始帧与 `mel2note` 填写：

```python
dur_sum = 0.0
for idx, note in enumerate(notes):
    start = int(np.round(dur_sum * 24000 / 480))   # banker's rounding!
    start = min(start, len(mel2note) - 1)
    ...
    dur_sum += note_duration[idx]

ph_idx = 1
for idx, (i, j) in enumerate(locations):   # i = start frame, j = token 数
    next_start = locations[idx+1].start if idx+1 < len else len(mel2note)
    if i >= len(mel2note) or i + j > len(mel2note):
        break                    # 放不下的音符（及之后所有音符）被丢弃
    while mel2note[i] > 0:       # 与前一音符重叠：向右跳过已占用的帧
        i += 1
    mel2note[i] = ph_idx                       # <BOW> 的下标
    k = i + 1
    while k + j < next_start:                  # 填充音素 token 下标
        mel2note[k:k+j] = arange(ph_idx, ph_idx+j) + 1
        k += j
    mel2note[next_start - 1] = ph_idx + j + 1  # 每段最后一帧 = <EOW> 下标
    ph_idx += j + 2                            # <BOW> + j 个 token + <EOW>
```

`mel2note[f]` 的值是 **phoneme 张量的行下标**（0 = `<PAD>`，1 = 第一音符的 `<BOW>`，
2.. = 音素 token，每段最后一个是 `<EOW>`）。模型用 `ggml_get_rows(phoneme_embedding,
mel2note)` 把「每音符特征」展开成「每帧特征」，再接 f0 embedding。前缀 `<PAD>`
的行是 0，`note_pitch[0]/note_type[0]` 分别是 `0/1`。

两个数值细节（都是真 bug 换来的，见 `docs/NOTES.md` bug 2 与 §13）：

1. **`np.round` 是银行家舍入**（round-half-to-even）：`2.5 → 2`、`3.5 → 4`。
   C++ 手写了同样的规则（`conditioning.cpp:245-255`）。不要用 `floor(x+0.5)`。
2. **总帧数依赖浮点求和顺序**：CPython 3.12 起内建 `sum()` 对浮点做补偿求和，
   官方参考跑在 3.10（朴素累加），C++ 也显式朴素累加。`build/ref/target_meta.json`
   正好踩线：朴素 `2547.9999999999995 → 2547` 帧，补偿求和 `2548.0 → 2548` 帧。
   因此：**任何复算帧数的地方都不能用 `sum()`**。

### 2.3 f0 与帧率

`f0` 与 mel 帧一一对应，帧率固定 **50 fps**（24 kHz / hop 480）。官方 preprocess 用
RMVPE 在 16 kHz / hop 160 上出 f0，再线性插值到 24 kHz / hop 480
（`preprocess/tools/f0_extraction.py:428-514`），`0.0` 表示清音。

长度规则（`data_processor.py:137-161`、C++ `conditioning.cpp:313-322`）：

```python
min_frame = min(len(mel2note), len(f0)) if f0 else len(mel2note)
mel2note  = mel2note[:min_frame]
f0        = f0[:min_frame]        # 若 meta 没写 f0，运行时补 0
```

- f0 **比 mel2note 长**（官方数据常见，f0 来自整段音频）→ 截断，安全。
- f0 **比 mel2note 短** → **帧数被缩短**，target 会变短、与预期时长不符。这是
  phase 2 最容易踩的坑：meta 里没有 f0 时反而安全（补 0，帧数不变）。
- `control=score` 时官方 Python 把 f0 通道置零；**C++ 自 2026-12-23 起也置零**（见 §3）。
  score 模式音高只来自 `note_pitch`，f0 的**值**被忽略；f0 的**长度**仍按上面的规则
  截断帧数（与 control 无关，上游 `data_processor.process()` 也如此）。
- 本工具默认**不写 f0**（score 模式），`--control melody` 时按 50 fps 生成与
  `mel2note` **等长**的 f0，从根上避免短 f0 问题。

### 2.4 note_type 语义：1 / 2 / 3

三个值都只是 `note_type_encoder` 的 embedding，模型没有结构分支；但训练数据就是这么
造的，必须按约定写：

| 值 | 含义 | 生成来源 |
|---|---|---|
| **1** | 静音 / 呼吸（`<SP>`） | `_build_ep_types` 里 `w == "<SP>" → 1`；midi 里 lyric `<SP>` → 1；`merge_phoneme` 对 `<SP>` 强制 1 |
| **2** | 新音节起点（这个词/字的第一颗音符） | 该音符对应 word 下标与上一音符不同 → 2；midi 里普通歌词 → 2 |
| **3** | **同一音节的延续**（拖长、转音）：text/phoneme **重复上一音节** | 该音符与上一音符对应同一个 word 下标 → 3；midi 里 lyric `-` → 3（歌词沿用上一颗） |

依据：

- `preprocess/tools/note_transcription/model.py:469-478`：

  ```python
  def _build_ep_types(note2words, align_words):
      prev = -1
      for i, w in zip(note2words, align_words):
          if w == "<SP>": ep_types.append(1)
          else:           ep_types.append(2 if i != prev else 3)
          prev = i
  ```

- `preprocess/tools/midi_parser.py:460-471`：

  ```python
  if not lyric:        note_type = 2; text = "啦"     # 无词 → 一个默认元音
  elif lyric == "<SP>":note_type = 1; text = "<SP>"
  elif lyric == "-":   note_type = 3; text = 上一音符歌词
  else:                note_type = 2; text = lyric
  ```

所以「一个字唱 3 颗音、音高不同」在 meta 里是：

```json
"text":     "了 了 了",
"phoneme":  "zh_le5 zh_le5 zh_le5",
"note_type":"2 3 3",
"note_pitch":"64 66 67"
```

官方 `build/ref/target_meta.json` 完全符合这个规律（`zh_zhe5 zh_zhe5` 对应 `2 3`）。
**不要**把 type 3 写成「新的音素」——它的 token 必须与上一个音节相同。

已知脏数据：官方 `build/ref/prompt_meta.json` 第 8 个音符（0-based）是
`<SP>(type1)` 之后的 `zh_shang4(type3)`，type 3 却跟了不同音素。这是上游 note
transcription 的噪声，不是规则。本工具为了 round-trip，允许「显式 `phone` +
显式 `note_type=3`」重建这种行；正常 score 请只用 `-` 表示 type 3。

---

## 3. C++ 实现 vs Python 参考：差异与影响

总体结论：**note 层（merge_phoneme / preprocess / mel2note / f0 截断）C++ 与官方
Python 逐行等价**，本仓库测试已用官方 `DataProcessor` 对拍。曾经最大的差异
「score 模式仍消费 f0」已于 2026-12-23 修复（下表 1/2/10）；现在剩下的差异是
「多段文件」等实现细节。

| # | 项目 | 官方 Python | 本仓库 C++ | 影响 / 建议 |
|---|---|---|---|---|
| 1 | `control=score` 时的 f0 | `soulxsinger.py:121-153` 把 gt/pt f0 置零，只用 `note_pitch` | **已修（2026-12-23）**：`conditioner.cpp` 在 score 模式把 f0 bin 全部置 0，melody 模式才用 f0 | 修复前「带 f0 的 meta + score」是两个音高通道互相打架（EXPERIMENTS 里 68% 那行）。修复后 f0 的**值**被忽略，**长度**仍参与帧数截断 |
| 2 | 项目内 torch 参考 `tools/ref_svs.py` | 不适用 | 已与官方对齐：`control=score` 时 f0 置零，`melody` 时用 f0 且 `note_pitch` 置零 | conditioning 对拍：修复后 C++ vs 新 ref **cos 0.99999912**；新代码 vs 旧 dump（带 f0）cos 0.623。**修复前生成的 conditioning/vel/waveform 参考 dump 已失效，需用新 `ref_svs.py` 重生成** |
| 3 | 总帧数的浮点求和 | 参考环境 Python 3.10：朴素累加 | 显式朴素累加（`conditioning.cpp:230-237`） | 一致。但 CPython ≥3.12 的 `sum()` 是补偿求和，会差 1 帧；写工具/复刻时禁用 `sum()` |
| 4 | 多段 meta | 官方 CLI 遍历所有 target 段并拼接到长音频 | `svs_cli`/`svs_serve` 只用第一段（`.front()`） | 多段文件在 C++ 里只有第一段生效；本工具固定输出单段 |
| 5 | 越界保护 | `data_processor.py:110-123` 在极端重叠时 `i` 可能走到 `len(mel2note)`，随后 `mel2note[i]` 会 IndexError（或负下标写最后一帧） | 循环里 `if (i >= total) break;`，防御性退出 | 只影响病态输入（音符起点被挤满）；正常递增时间轴无差异 |
| 6 | `<AP>` 归一化 | `str.replace("<AP>", "<SP>")` 子串替换 | 仅 token 前缀 `"<AP>"` → `<SP>` | 正常 token 等价 |
| 7 | 未知 phoneme | `phone2idx[x]` 抛 KeyError | `svs: unknown phoneme 'x'` | C++ 报错带 token 名；本工具在生成阶段就用 phoneset 校验并给最近候选 |
| 8 | JSON 读取 | 标准 `json.load`，数组/对象都行 | 手写扫描器：只认 `"key": <string>`、只取每个 `{}` 段，f0 必须是字符串 | meta 必须写标准 JSON、向量字段必须是字符串；本工具输出满足 |
| 9 | `text/language/index/time` | `DataProcessor` 不消费（time 只被官方 CLI 用于拼接输出） | 不消费（`time` 仅被解析但不使用） | 这些字段可留空/省略；`svs_cli` 不需要 target 对应音频 |
| 10 | `--shift` | score 模式平移 `note_pitch`（prompt 和 target **一起**，clamp 0..255）；melody 模式只平移 target 的 f0（5 bins/半音，prompt 不动） | **已对齐（2026-12-23）**：score 模式下 prompt 与 target 都 `+shift`；melody 只 target 的 f0 `+shift*5` | 修复前 C++ 的 prompt `note_pitch` 不随 `--shift` 平移（而 ref_svs.py 是平移的）；只影响 `--shift != 0` |

C++ 侧报错文本示例（可直接据此排查 meta）：

- `svs: duration/phoneme length mismatch`
- `svs: note length mismatch`（pitch/type 与 phoneme 不等长）
- `svs: unknown phoneme 'zh_xx'`
- `svs: cannot open <path>` / `svs: no segments in <path>`

帧数契约：`docs/API.md` 第 7 节规定
`result.frames.target == 官方 DataProcessor 的 mel2note 长度`。
`tools/test_score_to_meta.py` 用 numpy 逐行复刻 + `build/venv-soulx` 里的官方
`DataProcessor` 双重验证了 C++ 的 `build_score` 语义。

---

## 4. 坑清单（按危险程度排序）

1. **`duration` 求和 + `int()` 截断**：`n_frames = int(sum(dur)*24000/480)`，小数部分
   直接丢。最后一个音符最多丢 <1 帧（20 ms）；工具会在 stderr 报告
   `tail_dropped_frames`。官方数据把 duration 固定成 2 位小数，也是因为这个值会影响帧数。
2. **f0 比 mel2note 短会缩短整个 target**（截的是帧，不只是 f0）。不要手写短 f0；
   用工具生成（等长）或干脆不写（score 模式）。
3. **f0 比 mel2note 长会被截断**，这是安全的，官方数据就是这样（f0 来自整段音频）。
4. **`<SP>` 的 note_type 被强制 1**；但 **pitch 不会被清零**。给 SP 写非 0 pitch 会
   改变 embedding，也会阻止相邻 SP 合并（合并要求 pitch 相同）。正常 score 里 SP 不写 pitch。
5. **只有连续 `<SP>` 会合并**；普通音节重复不会被合并。拖长/转音必须用 `note_type=3`
   + 重复上一音节的 token（本工具用 lyric `-`/`~` 自动生成）。
6. **token 等长**：`duration/phoneme/note_pitch/note_type` 必须等长；`text` 若存在也要
   等长。一个英文音符虽然只有一个 phoneme token，但运行时展开成多个 token，所以
   「音符数」与「phoneme 序列长度」不同，不要拿 phoneset 校验整段展开结果。
7. **英文音符是复合 token**：`en_HH-ER0`（ARPABET，`-` 连接）。phoneset 里只有
   `en_HH`、`en_ER0` 这样的分项；C++/Python 运行时负责拆开并插 `<SEP>`。
8. **ü 在 phoneset 里写作 `u:`**：`zh_lu:4`、`zh_nu:3`、`zh_lu:e4`；pypinyin 默认给
   `lv4/nv3`。工具会自动 `v/ü → u:` 再校验。
9. **duration 舍入到 0.00** 会让该音符在帧轴上消失/异常；工具默认 `--dur-decimals 2`，
   对 <5 ms 的音符直接报错（提示加长或提高精度）。
10. **多段 meta**：C++ 只用第一段。要接长句请在 score 里把所有音符串成一段。
11. **帧率固定 50 fps**（24000/480）。不要用 RMVPE 的 16 kHz/160 hop（100 fps）或
    44.1 kHz 的帧率去写 f0。
12. **`--shift` 的两种语义**：score 模式平移 note_pitch（分数=半音，clamp 0..255）；
    melody 模式平移 f0（5 bins/半音）。score 模式下如果 meta 带 f0，C++ 还会同时平移 f0。
13. **银行家舍入**：音符起点用 `np.round`（half-to-even），C++ 手写同样规则。
14. **Python 3.12+ 的 `sum()` 补偿求和**：不要用它复算帧数/总时长。
15. **`time` 字段只用于官方 CLI 拼接输出**，不参与推理；target meta 不需要有对应音频。
16. **score 模式不要带 f0**（除非你明确要利用 C++ 的这条额外信息），否则与官方语义不一致。
17. **prompt 侧 f0 决定 melody 模式的参考音高**（auto_shift）；phase 2 换 prompt 时先确认其 meta/f0 正常。

---

## 5. 工具：`tools/score_to_meta.py`

把「UTAU 音符（pitch 曲线 / 时值 / 歌词）」转成官方格式的 target meta（单段）。

### 5.1 score 输入格式

```json
{
  "index": "utau_0",
  "language": "Mandarin",
  "time_start_ms": 0,
  "notes": [
    {"start_ms": 0,    "dur_ms": 500, "pitch_midi": 62, "lyric": "天"},
    {"start_ms": 500,  "dur_ms": 250, "pitch_midi": 64, "lyric": "-"},
    {"start_ms": 750,  "dur_ms": 300, "pitch_midi": 0,  "lyric": "<SP>"},
    {"start_ms": 1050, "dur_ms": 400, "pitch_midi": 67, "pinyin": "ni3"},
    {"start_ms": 1450, "dur_ms": 400, "pitch_hz": 293.66, "phone": "zh_ma1"}
  ]
}
```

根字段：

| 字段 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `notes` | 是 | — | 音符数组（也接受顶层直接是数组） |
| `index` | 否 | `score_0` | 输出段名 |
| `language` | 否 | `Mandarin` | `Mandarin`/`Cantonese`/`English`/`Japanese` |
| `time_start_ms` | 否 | 0 | 段起始绝对时间；只在「第一个音符前有空隙」时用于补前导 SP |
| `time_end_ms` | 否 | 自动 | 覆盖输出 `time[1]`（`--reverse` round-trip 用） |

音符字段：

| 字段 | 必填 | 说明 |
|---|---|---|
| `start_ms` | 是 | 起始毫秒（按顺序、不可重叠；乱序会自动排序） |
| `dur_ms` / `duration_ms` | 是 | 时长毫秒，> 0；默认按 2 位小数写成秒 |
| `pitch_midi` | 二选一 | MIDI 音高 0..127；0 = 无音高信息（允许，和官方脏数据一致） |
| `pitch_hz` | 二选一 | 频率 Hz，自动取最近 MIDI（440 Hz → 69） |
| `lyric` | 视情况 | 单字汉字 / 英文单词 / `<SP>`、`<AP>`、`sp`、`rest` 等休止标记 / `-`、`~` 等延续标记；也可以直接写 phoneset token（`zh_ni3`、`en_HH-ER0`、`yue_ngo5`） |
| `pinyin` | 否 | 如 `ni3`、`ni`（缺省音调用 `--tone-default`）、`lv4`、`nü3`、`lu:4` |
| `phone` | 否 | 显式 phoneset token，优先级最高（英文给复合 token `en_HH-ER0`） |
| `tone` | 否 | 1..5，覆盖 pinyin 里的音调；0 = 未指定 |
| `note_type` / `type` | 否 | 1/2/3 显式覆盖；一般不用（`-` 自动 type 3，休止自动 type 1） |
| `rest` / `is_rest` | 否 | 显式标记休止（可带 `pitch`，但通常不必） |

解析优先级：`phone` > `pinyin` > `lyric`（token / 汉字 G2P / 英文 G2P）> 延续标记。
音高解析相反：`pitch_hz` 与 `pitch_midi` 同时出现时以 `pitch_midi` 为准。

### 5.2 转换规则（工具层）

1. 按 `start_ms` 排序；**重叠报错**（给出两个音符的下标与时间）。
2. 间隙处理：`gap > --min-gap-ms`（默认 1 ms）→ 插入 `<SP>`；更小的间隙并入前一音符
   （避免 0 时长音符）。开头空隙 → 前导 `<SP>`；`--append-sp` 追加尾部 `<SP>`。
3. 中文歌词按**整句**做一次 pypinyin（短语上下文），每个汉字一个 `zh_*` token；
   英文单词用 `g2p_en`（可选依赖）或显式 `phone`；粤语用 ToJyutping（可选）或显式 `phone`。
4. `-`/`~` 等延续标记 → `note_type=3`，token/text **重复上一音节**。
5. 休止 → `phoneme/<text>` = `<SP>`、pitch 0、type 1。
6. 连续休止按 `merge_phoneme` 规则合并。
7. duration 写成固定小数位（默认 2），**帧数用朴素累加复算**并打印：
   `frames = int(sum_naive(durations) * 24000 / 480)`。若带小数尾帧，打印提示。
8. `--control melody`（或 `--f0 on`）时按 50 fps 生成与帧数**恰好等长**的 f0：
   每个音符用 `pitch_midi → Hz`，休止为 0，音符边界用 `np.round` 的 half-to-even。
9. 用 phoneset 校验每个 token；英文复合 token 逐段校验。失败时报「最近候选」。

### 5.3 命令行

```powershell
# 1) 看示例 score
python tools\score_to_meta.py --dump-example

# 2) 最常用：score 模式（不写 f0，与官方 score 语义一致）
python tools\score_to_meta.py `
    --score score.json --out build\exp\target_meta.json `
    --phoneset build\ref\phone_set.json

# 3) melody 模式：生成 50 fps f0（跟随音符音高）
python tools\score_to_meta.py `
    --score score.json --out build\exp\target_meta.json `
    --control melody --append-sp --tone-default 5

# 4) 反向：官方 meta -> score（用于改歌词/音高、round-trip 自检）
python tools\score_to_meta.py `
    --reverse --meta build\ref\target_meta.json --out score.json

# 5) 交给运行时
build\svs\svs_cli.exe --model models\svs-f16.guq.gguf `
    --phoneset build\ref\phone_set.json `
    --prompt-meta build\ref\prompt_meta.json --target-meta build\exp\target_meta.json `
    --prompt-wav build\ref\prompt_24k.wav --control score --out build\exp\out.wav
```

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--score/--meta` | — | 输入（`--reverse` 时用 `--meta`） |
| `--out` | stdout | 输出路径；父目录必须存在 |
| `--reverse` | 关 | meta → score |
| `--phoneset` | `build/ref/phone_set.json`（或 `$SVS_PHONESET`） | phoneset 路径 |
| `--control score\|melody` | `score` | 镜像 `svs_cli --control`；melody 自动带 f0 |
| `--fps` | 50 | 仅做校验：只接受 24000/480 = 50 |
| `--tone-default` | 5 | pinyin 无声调时的默认调（1..5） |
| `--append-sp [MS]` | 无（给值 400） | 追加尾部静音，官方数据习惯 0.4 s |
| `--no-fill-gaps` | 关 | 不自动补间隙 `<SP>` |
| `--min-gap-ms` | 1 | 小于该值的间隙并入前一音符 |
| `--dur-decimals` | 2 | duration 小数位（官方风格 2） |
| `--f0 auto\|on\|none` | auto | auto = 仅 melody 写 f0 |
| `--f0-decimals` | 1 | f0 小数位（官方风格 1） |
| `--language/--index` | score 内值 | 覆盖 |
| `--quiet` | 关 | 关掉 stderr 摘要 |

退出码：`0` 成功；`2` score/phoneset 语义错误（信息在 stderr）；其他为意外异常。

错误信息示例（都带出错音符）：

```text
[score_to_meta] ERROR: unknown phoneme 'zh_ni9' (note[3]); nearest phoneset candidates: ['zh_zi5', 'zh_ni4', 'zh_ni3', 'zh_ni2', 'zh_ni1']
[score_to_meta] ERROR: notes overlap: note[0] ends at 500.000 ms, note[1] starts at 400.000 ms (notes must be sequential)
[score_to_meta] ERROR: note[2]: lyric '我们' has 2 Hanzi; one note = one syllable. Split it into separate notes or pass an explicit phone.
```

### 5.4 作为库使用

```python
import sys
sys.path.insert(0, "tools")
import score_to_meta as sm

seg  = sm.build_meta(score_dict, phoneset_path="build/ref/phone_set.json",
                     control="melody", append_sp_ms=400)
meta = [seg]                       # 写成 JSON 数组
sm.write_meta(score_dict, "target_meta.json", control="score")   # 直接落盘
score2 = sm.meta_to_score(seg)     # 反向
info = sm.describe_meta(seg)       # {'notes':..,'frames':..,'f0_frames':..,'tail_dropped_frames':..}
phones = sm.load_phoneset("build/ref/phone_set.json")
```

关键 API：

| 函数 | 作用 |
|---|---|
| `build_meta(score, **opts) -> dict` | 单段 meta |
| `write_meta(score, path, **opts) -> dict` | 构建并写 `[seg]` |
| `meta_to_score(seg, fps=None) -> dict` | 反向解析（保留 phone/type/time） |
| `estimate_frames(durations, sr, hop)` | 运行时帧数（朴素求和） |
| `describe_meta(seg)` | 帧数/f0 长度/尾帧截断诊断 |
| `load_phoneset(path=None)` / `load_score(path)` | IO |

### 5.5 自测

```powershell
python tools\test_score_to_meta.py -v
# 若不想跑 build/venv-soulx 的官方 DataProcessor 对拍：
$env:SVS_TEST_OFFICIAL=0; python tools\test_score_to_meta.py -v
```

测试内容（43 项）：

- `reference_process()` 是 `data_processor.py` 的逐行 numpy 复刻（朴素求和 + 银行家舍入）；
- 与 `build/ref/{prompt,target}_{phoneme,note_pitch,note_type,mel2note}.npy` 对齐；
- 与 `build/venv-soulx`（Python 3.10 + 真 torch）里的官方 `DataProcessor` 对拍
  （prompt / target / 工具新生成的 meta 三者逐元素相等）；
- `build/ref` + 上游 `example/audio` 的 8 份官方 meta（中/粤/英）全部 round-trip：
  duration/text/phoneme/note_pitch/note_type/time 逐 token 相同，且 mel2note 逐元素相同；
- score 层行为与错误分支（音素候选、重叠、0 时长、多汉字、控制参数…）。

---

## 6. 验证证据（本机实测）

### 6.1 官方样例对拍

| 用例 | 帧数 | 音符数（merge 后） | 展开后 phoneme 长度 |
|---|---|---|---|
| `build/ref/prompt_meta.json` | 321 | 11 | 34 |
| `build/ref/target_meta.json` | **2547** | 86 | 259 |
| `example/audio/en_target.json` | 345 | 22 | 129 |

- numpy 复刻与官方 `DataProcessor`（`build/venv-soulx`，Python 3.10）在
  prompt/target/新生成 meta 上 **mel2note / phoneme / note_pitch / note_type 全部逐元素相等**。
- `build/ref/target_mel2note.npy` 是早期用「补偿求和」的 dump，长度 **2548**，
  比当前正确值多 1 帧；除最后一帧外逐元素相同（测试里显式断言了这一点，防止误读旧 dump）。
- C++ 侧：`svs_cli --stage mel --backend CPU`（不占 GPU）实测接受本工具产物：

  ```text
  [svs] prompt segments: 1
  [svs] target segments: 1
  [svs] prompt notes=34 frames=321 | target notes=13 frames=72
  ```

  其中 target 来自本文档的 demo score（4 音符 → merge 后 4 音符 → 13 个展开 token →
  72 帧，与工具 `describe_meta()` 完全一致）。带 f0 的 melody 版本同样是 72 帧；
  英文复合 token 的 round-trip meta 是 `target notes=129 frames=345`，与官方
  `DataProcessor` 的展开长度一致。

### 6.2 G2P 对齐

- pypinyin（`zh_` + 声调数字 + `u:`）对 `zh_prompt.json`、`zh_target.json`
  的 phoneme 与官方 g2pM **逐 token 完全一致**；
- `music.json` 只有 1 处多音字差异（「为」`wei2` vs `wei4`），两种 token 都在 phoneset 里；
- 英文/粤语：本工具不内置对应 G2P，需显式 `phone`（或装 `g2p_en`/`ToJyutping`）。
  `--reverse` + 显式 phone 的 round-trip 已验证 `en_target.json` / `yue_target.json` 完全可重建。

### 6.3 未做的验证

- **完整 GPU 合成 smoke test 没跑**：当时 `svs_serve` 正在占用 GPU（lead 的实验），
  按约定跳过；只做了 CPU `--stage mel`（3 s，不碰 GPU）。stage mel 已经覆盖
  「JSON 扫描 → merge/preprocess → f0 截断 → 帧数」整条 meta 处理链，唯一没覆盖的是
  DiT/vocoder 数值。
- 帧率/时长正确性最终仍建议用一次 8–16 步短合成听一下（音高/时值是否符合预期）。

---

## 7. 给 UTAU 转换的下一步建议

1. **melisma（一字多音）**：UTAU 用「音高曲线把字拖长」或显式 `-` 音符；两者都应映射为
   `note_type=3` + 重复 token（本工具 `-` 已支持）。如果 UTAU 项目把长音表示成
   「一个音符 + pitch bend」，需要先按 bend 拐点拆成多颗音符，再对后续颗用 `-`。
2. **歌词**：UTAU 中文/日文歌詞常见「一个字一个 note」，中文直接给 `lyric` 即可
   （pypinyin 整句上下文）；日文假名目前需要先转成 `zh_`/`yue_`/`en_` token 或扩展 G2P，
   phoneset 里没有日文音素（phase 2 之外）。
3. **音高曲线**：当前 melody 模式给的是「每音符恒定 f0」。要更细腻可以后续扩展：
   在 score 里直接提供每帧 f0 曲线（50 fps），或对 f0 做滑音/颤音后处理；
   注意 f0 长度必须 ≥ `mel2note` 帧数（本工具生成时已保证等长）。
4. **control 选择**：
   - `score`：只靠 `note_pitch`，音准最稳，meta 不写 f0（推荐先跑通）；
   - `melody`：f0 决定音高，能表达滑音/颤音，但要求 f0 完整。
5. **prompt**：沿用已跑通的 `build/ref/prompt_24k.wav` + `prompt_meta.json` 最稳；
   换 prompt 时注意它的 f0 会作为 melody 模式的音高参考（auto_shift）。
6. **帧数对齐**：所有实验的工具/脚本都按「朴素求和 + `int(sum*24000/480)`」计算期望帧数；
   如果输出比预期短 1 帧，先怀疑 Python 3.12+ 的 `sum()`。

---

## 附：命令速查

```powershell
# 自测
python tools\test_score_to_meta.py -v

# 生成 + 看一眼帧数
python tools\score_to_meta.py --score score.json --out target_meta.json

# melody + 尾部 0.4s 静音
python tools\score_to_meta.py --score score.json --out target_meta.json `
    --control melody --append-sp

# 反向检查一份官方 meta
python tools\score_to_meta.py --reverse --meta build\ref\target_meta.json --out score.json

# 不占 GPU 的 C++ meta 解析 smoke test
build\svs\svs_cli.exe --model models\svs-f16.guq.gguf `
    --phoneset build\ref\phone_set.json `
    --prompt-meta build\ref\prompt_meta.json --target-meta target_meta.json `
    --prompt-wav build\ref\prompt_24k.wav --backend CPU --stage mel
```
