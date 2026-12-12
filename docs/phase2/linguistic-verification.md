# 语言学验证（zh / yue / en）— 结果与结论

> 目标：把"采样器能不能说某种语言"从推断变成**可复现的验证**。
> 两个层次：**数据层**（token、G2P、meta 语义，不需要 GPU）与**模型层**（模型是否真的用这些信息）。
>
> 工具：`tools/verify_linguistics.py`（数据层，8 项检查）、
> `_research/phase2-exp/run_lang_verify.py`（模型层，4 组实验，需常驻 `svs_serve`）。
> 全部素材来自官方 example（`zh/yue/en` 的 prompt+target，含**人类录音**，可做参照）。

---

## 0. 结论速览

| # | 结论 | 证据 |
|---|---|---|
| 1 | token 集形状明确：`zh_` 1201（拼音+调 1–5）、`yue_` 1529（粤拼+调 1–6）、`en_` 70（15 元音×重音 0/1/2 + 25 辅音） | V1 |
| 2 | 6 个官方示例 meta 全部合法；我们的转换器 **meta→score→meta 逐音往返一致** | V2 / V4 |
| 3 | `note_type=3` = 同音节延续；**31 处里 29 处 token 与前音完全相同**，2 处例外（`zh_wei4→zh_wei2`、`<SP>` 后的 type 3） | V3 |
| 4 | 中文：音源 presamp 音节 **396/405** 直接可映射（2 个需换拼写 `lv→lu:`）；真缺 9 个罕见音节 | V5a |
| 5 | 中文多音字**必须整句取调**：整句 12/12 正确，逐字单独送只有 8/12 | V5b |
| 5b | **中文 token 复现**：官方歌词 114/115 与我们的 G2P 完全一致（唯一差异是那处转音 `为`）| V5c |
| 6 | 粤语：官方 39 个音节 **39/39** 可由汉字→粤拼+调复现；入声 8 个 token 齐全 | V6 |
| 7 | 英语：词表 100% 在 CMUdict（OpenUtau 内置 g2p-arpabet，133 854 词），**token 级 28/28 与官方逐字符一致**（含重音位） | V7 / V7b |
| 8 | **超音段信息不可猜**：恒猜声调 5 → 中文 96.1% 错、粤语 92.7% 错；英文恒猜重音 0 → 73.9% 元音错 | V8 |
| 9 | **模型确实使用声调/重音**：改声调 = 9.9× 噪声底、改重音 = 10.2× 噪声底（log-mel 中位差） | E1 / E2 |
| 10 | 粤语/英语**端到端可用**：粤语 86.1% ±50c、英语 94.8% ±50c | E3 |
| 11 | **决策 A 通过验证**：把 `type 3` 并成 `type 2` 只改变 2.6× 噪声底，±50c 不掉（96.6% vs 96.2%） | E4 |

---

## 1. 数据层（`tools/verify_linguistics.py`，8 pass / 2 warn / 0 fail）

复现：

```powershell
python tools\verify_linguistics.py --json _research\p0\ling-report.json
```

### V1 token 集形状

```
phoneset 2820 = zh 1201 / yue 1529 / en 70（45 元音×3 + 25 辅音），<SEP>=True
zh 声调分布 1:313 2:242 3:295 4:329 5:22      yue 1:352 2:273 3:294 4:221 5:111 6:278
```

- `zh_` / `yue_` **全部**带声调，没有"无声调/裸声母"token；
- `en_` 是"元音带重音位 + 辅音不带"，必须与 `<SEP>` 配套（`DataProcessor` 用 `-` 拆多音素 note 并插 `<SEP>`）。

### V2 / V4 官方 meta 与往返

6 个示例（`zh_prompt/zh_target/music/yue_target/en_prompt/en_target`）全部合法；
`meta→score→meta` 在 phoneme / note_type / note_pitch / duration 四个数组上**逐音一致**。

### V3 `note_type=3` 的真实分布

| 文件 | type 3 数 | token 与前音相同 | 例外 |
|---|---|---|---|
| music.json | 13 | 13 | 其中 `zh_wei4→zh_wei2`：同一个"为"，转音到另一音高且**调号不同** |
| 其它 5 个文件 | 18 | 16 | `en_target` 有一处 `<SP>` 之后的 type 3（官方数据的瑕疵，语义上不该延续休止） |

→ "同音节"是按 **text** 定义的，不能靠"token 相同"判定；`+~`（VOCALOID 的 `-`）在 zh/yue/ja 上与 `+`
等价（见 [`linguistic-info.md`](linguistic-info.md) §4.3）。

### V5 中文：覆盖与多音字

```
音源 presamp 音节 405 -> token 覆盖 396/405（2 个需换拼写 lv->lu:, nv->nu:）
真缺 9 个：dei den ei kei lue nou nue tei zhei   （SoulX token 集里没有这些罕见音节）
多音字 12 例：整句 12/12，逐字 8/12
```

- **拼写差异是硬坑**：音源用 `lv/lue/nue`，模型用 `lu:/lu:e/nu:e`
  （`zh_lu:3`、`zh_nu:e4`），必须经 `_normalise_zh_syllable` 归一化，否则查不到 token；
- 缺的 9 个音节走 difflib 最近邻回退，**会发音不准**，应在歌手包里提示；
- 多音字（以为/长大/重新）**只有整句上下文才对**，逐字送会错 → `g2p_mandarin` 已按整句跑。

### 一 / 不 的变调约定（本轮修正）

官方数据用**本调**：`music.json` 里 3 次"一"全部是 `zh_yi1`，而 pypinyin 的短语词典会对部分词
施加变调（`一个 → yi2`、`不是 → bu2`）。为了让 token 与训练数据一致，
`g2p_mandarin` 新增 `sandhi="citation"`（默认）：把 **一→调 1、不→调 4**；
`sandhi="spoken"` 保留 pypinyin 的变调以供对照。

### V5c 中文 token 复现（真实歌词）

```
官方歌词 114/115 与我们自己的 G2P 完全一致；唯一不同：为 zh_wei2 → 我们 zh_wei4（music 的转音处）
```

`music.json` 有 86 个音的真实歌词，这一项等于把 pypinyin 与官方 g2pM 在真实语料上对拍：
多音字、轻声（`zh_ma5`）、`u:` 拼写都对。唯一的差异正是 V3 里那处转音——
官方把它标成 `zh_wei2`（同字不同调），我们按本调给 `zh_wei4`，属于**转音约定**而非 G2P 错误。

### 超音段信息怎么进采样器（本轮新增工具）

V8 说明"猜"不可行，于是本轮把通道做出来并验证到"能用"：

1. **机制**：音素器返回的 `Phoneme.expressions` → `note.phonemizerExpressions`
   → `UPhoneme.GetExpression` → `BuildResamplerFlags` → 第 5 参 `flags`
   （`UPart.cs:266-278`、`UPhoneme.cs:278-300`）。理论上可承载"每音素一个整数"。
   **但** JS 音素器沙箱只能读包内文件（`JsSandbox.ReadPackageText` 拒绝绝对路径），
   自己写音素器就读不到音源的 `presamp.ini`/`oto.ini`，也就无法做 alias 选择；
   本版本也不加载原生 DLL 音素器 → **这条路当前走不通**。
2. **可行路**：`.ustx` 工程文件里有 `lyric`/`position`/`duration`/`tone`（`UNote`，
   与 `OpenUtau.Test/Core/USTx/UstxYamlTest.cs` 的序列化 fixture 一致），
   而 OpenUtau 的 `Preferences.RecentFiles` 记录最近工程。于是：

   ```
   temp.bat（每音素 dur@tempo + 音名） ──┐
                                         ├─► 乐句匹配 ─► lyric ─► 我们的 G2P ─► 带调/重音的 token
   project.ustx（note 的 position/duration/tone/lyric）─┘
   ```

   新工具 `tools/ustx_tones.py` 实现这条链，并用**真实 temp.bat** 验证：

   ```
   $env:MUREKA_TEMP_BAT='_research/p0/out/temp.bat'
   python tools\ustx_tones.py --selftest
     [ok]  UstxYamlTest.cs 的 note fixture 可解析
     [ok]  三个音按 position 读出
     [ok]  temp.bat 描述的乐句能匹配到 note 0..3
     [ok]  lyric -> token：你->zh_ni3, 好->zh_hao3, 吗->zh_ma5
     [ok]  真实 temp.bat（3 音素，500/400/600 ms）匹配 -> zh_tian1, zh_ni3, zh_hao3
   ```

   最后一行是本轮的关键证据：**alias 只能给出 `tian/ni/hao`，声调凭空多出来的 `1/3/3`
   是从工程歌词+我们的 G2P 拿到的**。

   局限：还没有在真实 OpenUtau 会话里跑过（本机没有 OpenUtau 可执行文件与工程），
   匹配靠"音符时长序列"对齐；真实工程里若有同拍的重复乐句需要用 position 再确认。

### V6 / V7 粤语与英语

- 粤语：官方 39 个音节 **39/39** 由 `ToJyutping`（汉字→粤拼+调）复现，入声
  （`yue_kit3` 这类 `-p/-t/-k`）8 个在 phone set 内；
- 英语：词表 100% 命中 CMUdict，**token 级 28/28 与官方完全一致**
  （`en_N-AH1-TH-IH0-NG` ← `nothing`），说明"文本→CMUdict→ARPAbet+重音位"这条链是准的，
  且**不需要 ONNX** 就能覆盖官方示例（OOV 才需要 `g2p.onnx`）。
  本轮把这条链做进了发布路径：`score_to_meta.g2p_english` 现在会先试 `g2p_en`，
  再退到 CMUdict（`$MUREKA_CMUDICT` → OpenUtau 的 `g2p-arpabet.zip` → `data/cmudict.dict`），
  所以 **V7b 验证的就是实际会跑的函数**，且英语在库内词上零额外依赖。

### V8 超音段缺口（最重要的一条）

OpenUtau 的 13 参协议**不传歌词**，所以在接入路径上：

| 语言 | 恒猜 | 错率 | 按音节取众数 | 错率 |
|---|---|---|---|---|
| 中文 | 声调 5 | **96.1%** | 每音节最常见调 | 7.8% |
| 粤语 | 声调 5 | **92.7%** | 每音节最常见调 | 0.0% |
| 英语 | 重音 0 | **73.9%** | — | — |

即"猜"必然错，必须**新增通道**（§3）。

---

## 2. 模型层（`run_lang_verify.py`）

方法：同一 prompt、同一 target 时间线，只改一个语言学维度；用**帧对齐 log-mel 中位差（dB）**
度量差异，并用"同 meta 重跑"的差异作为**噪声底**（服务声明 `deterministic=false`，但同 seed 可复现）。

| 实验 | 噪声底 | 改动后 | 倍数 | 判定 |
|---|---|---|---|---|
| **E1 中文声调**（18 个音的调号全部换掉） | 0.016 dB | 0.158 dB | **9.9×** | 模型**使用**声调 |
| **E2 英语重音**（全部元音→重音 0） | 0.019 dB | 0.193 dB | **10.2×** | 模型**使用**重音 |
| **E4 转音表示**（13 处 type 3 并成 type 2） | 0.025 dB | 0.064 dB | **2.6×** | 有差异但不影响指标 → **决策 A 可用** |

端到端（官方 meta，我们的管线 + 24→44.1k 之外的同一套流程）：

| 语言 | prompt | ±50 音分 | 中位音分 | MFCC vs 官方录音 |
|---|---|---|---|---|
| 中文短例 | `zh_prompt.mp3` | 92.2% | 8.0 | 0.901 |
| **粤语** | 中文 prompt（跨语） | **86.1%** | 10.7 | 0.818 |
| **英语** | `en_prompt.mp3` | **94.8%** | 7.7 | 0.852 |
| 51 s 中文 | `zh_prompt.mp3` | 96.2% | 7.2 | —（原曲带伴奏，MFCC 不可比） |

E4 明细：官方（type 3）96.2% / 合并（type 2）96.6%，中位音分都是 7.2 → **合并不劣化**。
这与 §V3 的发现吻合：29/31 的 type 3 只是"同一 token 拖长"，模型拿到的信息（f0 + 时长）没有丢。

---

## 3. 由此确定的通道结论（写给 P1）

1. **音素身份**：靠 `src-{xxh32(singer)}-{xxh32(set)}-{xxh32(wav)}` 反查 oto（见
   [`linguistic-info.md`](linguistic-info.md) §3.4），本轮验证了"alias → 音节 → token"这条链在
   zh/yue/en 上都成立（V5a/V6/V7b）。
2. **声调 / 重音**：**必须新增通道**，且模型敏感（E1/E2）。
   - 机制上存在一条合法通道：音素器返回的 `Phoneme.expressions` → `note.phonemizerExpressions`
     → `UPhoneme.GetExpression` → `BuildResamplerFlags` → **第 5 参 `flags`**（`UPart.cs:266-278`、
     `UPhoneme.cs:278-300`）。只要宿主的工程里有对应的 flag 表达式，我们的 resampler 就能读到
     每个音素的一个整数。
   - **但**：JS 音素器沙箱只能读包内文件（`JsSandbox.ReadPackageText` 拒绝绝对路径与越界），
     自己写音素器就无法读音源的 `presamp.ini`/`oto.ini`，也就无法做 alias 选择；
     而本版本不支持原生 DLL 音素器。**这条通道目前拿不到。**
   - 现实可行的两条：
     (a) **读工程文件**：OpenUtau 的 `Preferences.RecentFiles` 记录了最近工程（`.ustx`），
         里面每个 note 的 `lyric` 直接给出汉字 → 我们自己跑 G2P 得到声调/重音；
         需要按"音素数/时长序列"把工程里的乐句和 `temp.bat` 对齐。
     (b) **歌手包约定**：要求用户把歌词写成"汉字 + 可选调号"或提供一份旁路 JSON，
         这在纯 UTAU 宿主里是唯一可行的口径。
3. **转音 / `note_type`**：维持决策 A（恒 2 + f0 表达），E4 已验证。

---

## 4. 本轮做的改动

| 文件 | 改动 |
|---|---|
| `tools/verify_linguistics.py` | 新增（数据层 9 项检查，含 V7b token 级复现与 V8 缺口量化） |
| `tools/score_to_meta.py` | `g2p_mandarin(chars, sandhi="citation")`：一→调 1、不→调 4，与官方数据一致（43 个单测全过） |
| `_research/phase2-exp/run_lang_verify.py` | 新增（模型层 E1–E4，含噪声底对照） |
| `tools/ustx_tones.py` | 新增：`.ustx` 工程 → 乐句匹配 → 带调/重音 token（`--selftest` 用真实 temp.bat 验证） |
| `tools/verify_linguistics.py` | 增补 V5c（真实歌词的中文 token 复现 114/115） |

---

## 5. 仍未验证 / 下一步

1. **`.ustx` 对齐**：工具与匹配算法已用真实 temp.bat 验证（§超音段信息），
   但**还没在真实 OpenUtau 会话**里跑过（本机没有 OpenUtau 可执行文件/工程文件）；
   真实工程里同段重复乐句需要用 `position` + tempo 再确认。
2. **粤语声调的实际听感**：86.1% ±50c 是音高指标，入声是否清晰需要人耳；
   而且本轮用的是**中文 prompt**（跨语），换粤语音源后应重测。
3. **日文**：`phone_set` 无 `ja_*`，且 [`jp-song-pipeline.md`](jp-song-pipeline.md) 已证明
   ARPAbet 近似日语可懂度仅 42% → **不做**，等基座更新。
4. **英语 OOV**：CMUdict（133 854 词）覆盖官方示例全部词，但真实歌词会有 OOV
   （人名、生造词）。现在 OOV 会明确报错并提示装 `g2p_en`；
   是否引入 `g2p.onnx`（+ OnnxRuntime 依赖）待定。
5. **音源侧**：粤语/英语都还没有可用音源（只有中文 CVVC），所以本轮 V5/V6/V7 只验证到 token 链，
   真正的"用音源采样拼参考音频"要等粤/英音源到位。
