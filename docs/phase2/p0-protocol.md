# P0 实现说明：不 fork OpenUtau 的外部 resampler / wavtool 采样器

- 状态：P0 冒烟完成（可复现，selftest 52 项断言全过）
- 日期：2026-12-11
- 范围：只做「协议层 + 冒烟」：让 OpenUtau/UTAU 的 classic 渲染器按外部
  resampler/wavtool 协议调用 Mureka-Sampler，把一个乐句交给常驻 `svs_serve` 整句合成，
  再把结果按音素切片交回 wavtool 拼接。**不改 `src/svs`、不 fork OpenUtau。**
- 上游设计：[`DESIGN.md`](DESIGN.md) §3–§4（不 fork 架构、13 参协议、乐句批处理、
  44.1k/切片/缓存）；协议调研：[`research-hifisampler.md`](research-hifisampler.md)；
  OpenUtau 侧：[`research-openutau.md`](research-openutau.md)

---

## 0. TL;DR

1. **一个 exe、两个角色**：13 个位置参数 = resampler，4 个位置参数 + 11 个包络 token =
   wavtool（外加 12 参折叠、`$direct` 数字时长等兼容）。角色识别照 melos 的 6 级判定简化：
   `MUREKA_ROLE` 环境变量 → exe 名 / 父目录 → 参数形状。
2. **乐句边界来自 `temp.bat`**：用「文件字节 + mtime」的 FNV-1a 64 哈希得到 `batch_id`，
   从脚本里解析出本批**有序**的每一步 13 参（含 `%stp%/%env%/%vel%`），
   `expected_steps` = 本批发给**本采样器**的 resampler 步数。
3. **累积 + 一次性整句合成**：OpenUtau 用 `Parallel.ForEach` 并行调用每个音素的 resampler，
   所以每个进程先落 `pending/<step>.json`，然后等 `done.json`；**最后一个到齐的进程**抢
   `synthesis.lock`，按 `temp.bat` 的顺序做**一次** `POST /v1/synthesize`，把 24k 结果重采样到
   44.1k、按累积目标时长切成 `res-*.wav`，各进程再把自己的那片拷到 OpenUtau 指定的输出路径。
4. **prompt / target 复用已冻结的 V6 管线**：prompt 直接 `python tools/build_cvvc_prompt.py`
   （规则版 CVVC、整体 -20.7 LUFS）；target = `tools/score_to_meta.py` 的 melody meta，
   但 `f0` 换成 UTAU pitchbend 解码出的 50 fps 曲线（int12 Base64 + `#N` RLE + 5 tick 网格）。
   交付前整句归一到 **-16 LUFS / -1.5 dBTP**（实测 -1.86 dBTP），再做样本级切片。
5. **缓存键不含 `batch_id`**：键 = 采样集合（wav+alias+oto 五项）+ 每音素参数 + pitchbend +
   tempo + flags + 模型/音源/采样器指纹。同一乐句第二次渲染**不再发 HTTP**（实测
   3 进程 5.07 s → 1.12 s，服务端 `requests` 计数不变）。

实测（RTX 2070，3 音 / 1.5 s 短乐句，16 步）：首次渲染 3.7 s（其中 prompt 构造 2.8 s、
SVS 0.75 s、重采样+响度 0.06 s）；缓存命中 1.1 s（其中 ~0.9 s 是 3 个 Python 进程冷启动）。

---

## 1. 交付物

| 文件 | 作用 |
|---|---|
| [`tools/mureka_sampler.py`](../../tools/mureka_sampler.py) | 双角色采样器原型（本文件是唯一实现，~1700 行） |
| [`tools/utau_protocol_sim.py`](../../tools/utau_protocol_sim.py) | UTAU/OpenUtau 协议模拟器 + 回归测试（`--selftest`） |
| [`tools/launcher/mureka_resampler.c`](../../tools/launcher/mureka_resampler.c) | 极小 C 启动器：原样转发命令行给 `python tools/mureka_sampler.py` |
| [`tools/build_launcher.ps1`](../../tools/build_launcher.ps1) | 编译启动器（优先 MSVC/vswhere，其次 gcc/clang） |
| 本文 | 协议实现说明 + 验收记录 + P0 限制/P1 待办 |

产物与日志（`_research/` 已 gitignore，不进 git）：

```
_research/p0/
├── out/                    # 验收产物：cat-phrase.wav / res-note*.wav / prompt_24k.wav /
│                           # target_meta.json / prompt_audit.json / events.jsonl / selftest-final.log
├── sim/                    # selftest 工作目录（pass1/ pass2/ fallback/ cache/ state/ logs/）
├── cache/phrases/<key>/    # 乐句缓存：phrase_44k.wav + meta.json + prompt/target/audit 留档
├── cache/bank/<hash>.pkl   # oto/presamp 解析索引缓存（~2.4 s/进程 → ~0.4 s）
├── state/<batch_id>/       # 一次渲染 pass 的侧车：pending/ done.json synthesis.lock/ phrase/
└── logs/                   # mureka-sampler.log、events.jsonl、last-error.log、svs_serve.log
```

---

## 2. 调用格式

### 2.1 resampler：13 个位置参数

与 `ExeResampler.cs::DoResamplerReturnsFile`（`_research/OpenUtau/OpenUtau.Core/Classic/ExeResampler.cs:104`）
与 melos `args.rs:171-213` 一致：

```
"in" "out" <tone> <velocity> "<flags>" <offset> <length> <consonant> <cutoff> \
    <volume> <modulation> !<tempo> <pitchBase64>
```

| # | 参数 | 本实现用途 |
|---|---|---|
| 0 | `in`（样例 wav） | **反查 alias 的唯一线索**（见 §3.1）；OpenUtau 传的是整段音源 wav 的 `src-<hash>.wav` 拷贝 |
| 1 | `out` | 本音素的 `res-*.wav`（必须存在；失败时写同长静音） |
| 2 | `pitch`（科学音名或 MIDI 数字） | 目标音符音高（`tone`），进 meta 的 `note_pitch` 与 F0 基准 |
| 3 | `velocity` | 子音速度；只用于几何反解（`stretch = 2^(1-v/100)`），P0 不拉伸 |
| 4 | `flags` | 解析后进缓存键；P0 不解释表情语义 |
| 5–8 | `offset/length/consonant/cutoff` | 反查 alias 的几何证据（oto Offset/Consonant/Cutoff）+ 目标时长 `length` |
| 9–10 | `volume/modulation` | 波形域增益/颤音；P0 只进缓存键 |
| 11 | `!tempo` | 5 tick 网格 → ms：`ms = 625/tempo`（`5*60000/(480*tempo)`） |
| 12 | `pitchBase64` | UTAU pitchbend：int12 Base64 + `#N` RLE，解码成 cents 曲线 → 50 fps `f0` |

**12 参折叠**：经典 UTAU 未加引号的空 `@set flag=` 会吞掉 flags 槽位，`!tempo` 从下标 11
滑到 10。处理方式同 melos（`args.rs:156-168`）：`len == 12 && args[10].startswith("!")`
时在第 4 位补 `""`。selftest 覆盖。

### 2.2 wavtool：4 个位置参数 + 11 个包络 token

`percent` 形式由 `ExeWavtool.cs:176-191` 生成，调用形态 `@"%tool%" "%output%" %temp% %stp% %3 %env%`：

```
"output" "input" <stp> <ticks@tempo[±corr]> <p1 p2 p3 v1 v2 v3 v4 ovr p4 p5 v5>
```

| token | 字段 | 语义（OpenUtau classic） |
|---|---|---|
| 0 | `p1` | 恒 0：包络第 1 点（`env[0].X - env[0].X`） |
| 1 | `p2` | attack 长度（= 该音 `GetFadeIn()`：相邻重叠时 = `overlap`，否则 5 ms） |
| 2 | `p3` | release 长度（= `env[4].X - env[3].X`） |
| 3–6 | `v1..v4` | 4 个增益 %（`env[0..4].Y`，默认 `0 100 100 100 0` 里的 4 个） |
| 7 | `ovr` | 该音的 `overlap` ms（P0 只记录） |
| 8 | `p4` | 恒 0（尾部预留） |
| 9–10 | `p5 v5` | 第 5 点相对位置/增益（`env[2]` 相对 `env[1]`） |

包络求值（与 `hifi_core/src/wavtool.rs:331-409`、`UPhoneme.ValidateEnvelope` 一致）：5 个断点
`x0=p1, x1=x0+p2, x2=x1+p5, x3=x4-p3, x4=dur-p4`，断点间**线性**插值；`stp`（skipOver）表示
resampler 输出头部有多少 ms 属于「本音符开始之前」，wavtool 跳过它再从累积输出的末尾叠加：

```
sample i of input  ->  note-relative time t = (i - stp*sr)/sr
                   ->  gain = envelope(t)
output[len(output) + (i - stp)] += input[i] * gain
```

混音后做一次透明软限幅（<0.95 恒等，之上 tanh 膝，上限 0.999），所以「不削波」是构造性的；
selftest 断言 `peak <= 1.0`（实测 0.613）。`$direct` 音符（数字 `stp` + 小数时长 + 7 个包络
token 或纯 `output/input/offset/durMs/env`）也按 wavtool 处理，因此同轨混用原始音频天然可用。

---

## 3. 乐句识别（`temp.bat`）

### 3.1 定位

按以下顺序找 `temp.bat`，取第一个「包含本 out 文件步骤」的脚本；否则用 mtime 最新的一个
（melos `bat_inspector.rs:843-903` 的简化版）：

1. 配置项 `temp_bat`（测试用）；
2. `dirname(out)/temp.bat`；
3. `dirname(in)/temp.bat`；
4. 进程 cwd（OpenUtau 以 `CachePath` 作为工作目录跑 bat）。

### 3.2 解析

只实现协议需要的最小子集（`bat_inspector.rs:586-803`）：

- `@set k=v` + `%k%` 变量展开；跳过 `rem/if/del/mkdir/echo/copy`；
- `@call %helper% "in" <tone> <dur> <preutter> <offset> <durRequired> <consonant> <cutoff> <index>`
  → 结合当时生效的 `%resamp%/%temp%/%vel%/%flag%/%params%/%env%/%stp%` 还原**完整 13 参**；
- `@set params = <volume> <modulation> !<tempo> <pitchBase64>`（pitch 串无空格，`"".join` 拼接）；
- `expected_steps` = 捕获到的 `@call %helper%` 步数（`$direct` 步不进 resampler，也不计入；
  它们由 wavtool 直接吃输入 wav）。

### 3.3 `batch_id`

照 melos `bat_inspector.rs:362-374`：把 `(len:u64 LE, mtime_ns:i128 LE, 字节)` 顺序喂
FNV-1a 64，输出 16 位十六进制：

```python
blob = struct.pack("<Q", len(raw)) + mtime_ns.to_bytes(16, "little", signed=True) + raw
batch_id = "%016x" % fnv1a64(blob)
```

用 mtime 而不是只用内容，是因为**同内容的新一次渲染 pass 必须得到新 `batch_id`**：它是
「本批进行中」的会话 id，而真正的结果复用由 §7 的内容缓存键负责。实测 pass1 `5e172cf9da3a4f20`，
pass2（内容相同、mtime 不同）`8b0214d427ac911a`，两批共享同一个缓存键 `6c77bc7ae14040c3c438`。

---

## 4. 一次渲染 pass 的时序

OpenUtau `ClassicRenderer.RenderExternal`（`ClassicRenderer.cs:97-135`）先并行跑完所有音素的
resampler（`RenderInternal` 用 `Parallel.ForEach`，`MaxDegreeOfParallelism = NumRenderThreads`），
再顺序调 wavtool。所以采样器必须让**先到的 resampler 进程等**，否则它们拿不到整句结果：

```
resampler #0 ──┐  写 pending/000.json ┐
resampler #1 ──┼─  写 pending/001.json ├─ 等 done.json
resampler #2 ──┘  写 pending/002.json ┘        │
        (pending 数 == expected_steps 时抢 synthesis.lock)
                                               ▼
                     唯一持锁者：prompt → target → POST /v1/synthesize
                     24k → 44.1k → 响度 → 按 length 累积切片 → 写 done.json → 放锁
                                               ▼
          所有进程读到 done.json → 从 cache/phrases/<key>/phrase_44k.wav 切自己那片 → 拷到 out
```

- 侧车目录 `state/<batch_id>/`：`pending/<idx>.json`、`done.json`、`synthesis.lock`、`phrase/`
  （本 pass 的 prompt/target 中间文件）。
- 锁是 `O_CREAT|O_EXCL` 文件；持有超过 600 s 视为 stale 并抢占（进程被杀不会永久卡死）。
- **超时**（默认 180 s，`pass_wait_ms`）：写日志、走 §6 的单音素降级，绝不 crash。
- 缓存命中在**等待之前**判断：每个进程都能从 `temp.bat` 算出整句缓存键，命中就直接切自己那片，
  完全不进 pending/等锁。

> 已知 P0 风险：如果 `expected_steps > NumRenderThreads`（OpenUtau 默认渲染线程数一般是 4，
  但长乐句音素数常 >4），先启动的那批进程会一直等到超时，后面的进程才被调度。真实修复是
  melos 的 `prepare/stub + wavtool 阶段回填`（P1 待办第 1 项）。P0 的 3 音短句不受影响，
  超时后会自动降级为逐音素合成（质量降级但可用）。

---

## 5. 前端映射：协议参数 → prompt / target

### 5.1 反查 alias（`in` 只是一个 `src-<hash>.wav` 拷贝）

OpenUtau 先把**整段音源 wav** 拷贝成 `Cache/src-<h8>-<h8>-<h8>.wav`
（`VoicebankFiles.cs:16-22`，`.wav` 是纯 `File.Copy`），因此文件名里没有 alias 信息。
`mureka_sampler.py` 用三步把 `in` 映射回音源与 alias：

1. 按绝对路径 / basename 匹配音源（模拟器/调试直接用原路径时）；
2. 否则按 **文件大小** 筛出候选，再比对前 4 KiB 内容（`src-*.wav` 与音源字节相同）；
3. 该 wav 上的所有 alias 按 13 参几何打分：
   `|oto.Offset - offset| + 0.5*|oto.Consonant - consonant| + 0.5*|oto.Cutoff - cutoff|`
   （cutoff 符号不同 +500；CV alias −8，`- CV` −4），取最小者。

对 5 个 oto 子库共 **6750 alias / 1462 wav** 建反查表，并缓存成
`_research/p0/cache/bank/<hash>.pkl`（解析 2.4 s → 加载 0.4 s；`MUREKA_BANK_CACHE=0` 可关）。
实测 `src-*.wav` → `- tian_B3` / `ni_B3` / `hao_B3` 全部命中（score 分别 0/−8/−8）。

### 5.2 prompt（V6，规则版）

拿到每个音素的 alias 后，按音素的**目标** `(token, 时长, 音高)` 生成一份临时 score，直接调用
冻结的 V6 工具（不改它，只用它的 CLI）：

```
python tools/build_cvvc_prompt.py --bank <bank> --score <pass>/prompt_score.json \
    --out-wav prompt_24k.wav --out-meta prompt_meta.json --audit-json prompt_audit.json \
    --phoneset build/ref/phone_set.json --pitch-mode capped --max-shift 3 \
    --cv-body-ms 380 --tail-silence-ms 500 --target-lufs -20.7 \
    --suffixes B3:59.195,D#4:63.133,G#4:68.203
```

即：句首用 `- X`、其余按 `presamp.ini` 取 `VC(prevVowel+cons)` + `CV 韵母体`、接缝宽度 =
下一个音 CV 的 `oto.overlap`（线性）、capped 移调、**不做逐段 RMS**、整体归一到 -20.7 LUFS。
因此「prompt 只由本乐句用到的采样组成」这条规则由工具本身保证，`prompt_audit.json` 可溯源。
selftest 断言 audit 里每个 `wav` 都存在于音源目录（实测 5 个 unit：2 CV 起句 + 2 VC + 1 CV）。

注意：alias 的**音高后缀**（`_B3/_D#4/_G#4`）由图中的目标音高重新选择（V6 的
`suffix_for_pitch`），所以 `resampler` 收到的取样 take 只用于「是哪个 wav、哪些 oto 参数」，
prompt 里实际用哪一档由 V6 决定——这正是「prompt = f(采样集合, 目标音符)」的确定函数。

### 5.3 target meta（melody）

- 音素序列：每个音素 alias 的 syllable → `zh_<syllable><tone>`；`tone` 顺序
  `[配置默认(5), 5, 1, 2, 3, 4]`，用 `phone_set.json` 校验；OOV 用 difflib 最近 token + 警告，
  全失败退 `fallback_token`（默认 `zh_a5`）。
- 时长：每步的 `length`（`durRequired`，已是 50 ms 网格）；VC/VV/R 采样不新建 note，时长并入
  前一个 note（P0 的简化，见 §9）。
- `note_type`：普通 2、休止 1；`note_pitch` = `tone`。
- `f0`（50 fps = 24000/480）：`pitchBase64` → int12 → `#N` RLE 展开 → cents（末位补 0，RLE 上限
  131072、总点数上限 262144）→ 每个音素从本音符起点起按 `625/tempo` ms 打网格（**5 tick 一格**）
  → 在帧中心 `t=(f+0.5)/50` 处线性插值（P0；P1 换 Akima）→
  `hz = 440*2^((tone + cents/100 - 69)/12)`；休止帧写 `0.0`。
- 结构由 `tools/score_to_meta.py::build_meta(control="melody")` 生成（durations/frames 与运行时
  100% 同口径：朴素左到右累加 + `int(total*24000/480)`），随后**覆盖**其逐 note 常数 f0。

实测：`target_meta.json` = `duration "0.50 0.40 0.60"`、75 帧、note2 头部 348.6 Hz
（E4+100 音分）、尾部 329.6 Hz（E4），即 pitchbend 解码 → F0 → 服务端链路成立。

---

## 6. 44.1 kHz、切片与响度

- 服务端输出 24 kHz、`frames*480` 样本（20 ms 量化）。整句**只重采样一次**：
  `scipy.signal.resample_poly(x, 147, 80)`（14700/8000 = 44.1/24，rational）。
- 切片边界按**累积 `length`** 换算：`b_i = round(cum_ms_i * 44100/1000)`，最后一个边界强制等于
  总样本数（`meta.json` 的 `bounds`，实测 `[0, 22050, 39690, 66150]`）。这样每片长度 =
  该音素目标样本数（500/400/600 ms → 22050/17640/26460），且**各片之和 == 整句样本数**，不会
  因为逐片重采样产生接缝误差。
- 20 ms 量化：`svs` 输出总长 = `frames*480/24000` s，与目标总时长最多差 20 ms；我们用
  「最后一个切片补齐到总样本数」吸收这点误差，wavtool 侧再按 `ticks@tempo` 摆放。
- 响度：整句（44.1k 域）交付前做一次 BS.1770 归一到 **-16 LUFS / -1.5 dBTP 限制**
  （复用 `tools/loudness.py`；实测 -20.95 LUFS → +4.95 dB → -16.0 LUFS / -1.86 dBTP），
  然后才切片 —— 保证同一乐句内部**相对动态不被逐音归一破坏**，也保证 wavtool 相加不削波。

---

## 7. 缓存 / 状态 / 日志

### 7.1 缓存键（内容寻址，与 pass 无关）

```
sha1(
  "mureka-sampler/<sampler_version>"
  bank 绝对路径 + presamp.ini (size,mtime)
  model 指纹 (basename,size,mtime)
  params = {steps,cfg,control,seed,tone_default,pitch_mode,max_shift,
            cv_body_ms,tail_silence_ms,prompt_lufs,deliver_lufs,suffixes}
  for each step: {in basename, tone, velocity, flags, offset, length,
                  consonant, cutoff, volume, modulation, tempo, pitchbend,
                  stp, alias, sample basename, oto[5]}
)[:20]
```

键里天然覆盖 prompt 内容（prompt 是这些采样 + 目标的确定函数，见 DESIGN §4.7），
所以**不需要**单独的 prompt 指纹；`batch_id` 不进键，编辑后同内容重渲直接命中。

### 7.2 布局

```
cache/phrases/<key>/phrase_44k.wav     # 整句 44.1k 16-bit（命中即从这里切片）
cache/phrases/<key>/meta.json          # bounds / notes / timings / svs 帧数 / 响度
cache/phrases/<key>/{prompt_24k.wav,prompt_meta.json,prompt_audit.json,
                    target_meta.json,phrase_24k.wav}   # 溯源留档
cache/bank/<hash>.pkl                  # oto/presamp 解析索引
state/<batch_id>/{pending/,done.json,synthesis.lock,phrase/}
logs/{mureka-sampler.log,events.jsonl,last-error.log}
```

`events.jsonl` 每行一个 JSON（`role/mode/cache/http/batch/key/wall_ms/timings/...`），
selftest 与调试都靠它；清缓存只需要删 `cache/phrases/`，不会碰 OpenUtau 自己的 `res-*.wav` 缓存。

### 7.3 命中路径

1. 每个 resampler 进程解析 `temp.bat` → 全部步骤 13 参 → 缓存键；
2. `phrase_44k.wav` + `meta.json` 存在 → 按本 note 的 slice 序号切出 `res-*.wav`；
3. 记录 `mode=cache, cache=true, http=false`，**不写 pending、不等待、不发 HTTP**。

实测 pass2：3 个进程全部 `cache=True`、无 `mode=pass` 事件、服务端 `requests` 不变；
耗时 5.07 s → **1.12 s**（剩余主要是 3 个 CPython 冷启动 + 索引加载）。

---

## 8. 错误处理

| 情况 | 行为 |
|---|---|
| 没有 `temp.bat` / out 不在脚本里 | 退化：单音素合成（1 note 的 prompt+target，一次 HTTP），日志 WARN，产物仍是有效 wav |
| pass 超时（默认 180 s） | 同上单音素降级 |
| `svs_serve` 未启动 / HTTP 错误 / 契约不符 | 异常→写 `last-error.log`；输出**同长静音 wav**；进程退出码 **0**（否则 OpenUtau 会整句放弃） |
| `resampler` 收到 `nul` 输出 | 直接返回，不做事（兼容 `@if exist %temp% goto A` 之外的空设备调用） |
| wavtool 输入缺失 | 原样保留输出 wav，不崩 |
| 锁 stale（>600 s） | 抢占并继续 |
| `result.wav.samples != frames.target*480` | 记 WARN（契约不变式），继续 |
| `prompt` 构造失败 | 同上，静音兜底 + 错误日志 |

所有失败都以「可播放的静音」收场，用户不会看到渲染中断；原因在
`_research/p0/logs/last-error.log`。

---

## 9. 在 OpenUtau 里部署（P0）

1. **编译启动器**（导入即用，无需 Python 环境变量）：

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\build_launcher.ps1 -Verify
   # 产物 tools\launcher\mureka-resampler.exe（gcc 8.3 实测 17 KB）
   ```

2. **放到 OpenUtau 的两个目录**（同一 exe，双角色自识别）：

   ```
   <OpenUtau>/Resamplers/mureka-resampler.exe
   <OpenUtau>/Wavtools/mureka-resampler.exe
   ```

3. **让启动器找到 Python 与采样器脚本**（二选一）：

   ```powershell
   # 推荐：显式指定，避免 OpenUtau 目录结构下相对路径失效
   setx MUREKA_PYTHON "<你的 python.exe 路径>"
   setx MUREKA_SAMPLER_PY "<仓库>\tools\mureka_sampler.py"
   setx MUREKA_CONFIG     "<仓库>\_research\p0\mureka_sampler.json"
   ```

   > P0 允许依赖本机 CPython（numpy/scipy）；把 Python 运行时嵌进 exe（PyInstaller/静态链接）
   > 是 P1/P2 的分发决策。启动器用 `GetCommandLineW` + `CreateProcessW` 转发，CJK 路径不会乱码。

4. **配置**（JSON，默认从 `$MUREKA_CONFIG` 读，否则依次找 cwd / `tools/` / 仓库根的
   `mureka_sampler.json`；键见 `mureka_sampler.py` 顶部 `DEFAULTS`）：

   ```json
   {
     "bank": "data/voicebanks/东方栀子_Era_CVVCHN -酡颜-",
     "phoneset": "build/ref/phone_set.json",
     "model": "models/svs-f16.guq.gguf",
     "root": ".",
     "server_url": "http://127.0.0.1:7701",
     "cache_dir": "_research/p0/cache",
     "state_dir": "_research/p0/state",
     "log_dir": "_research/p0/logs",
     "steps": 24, "cfg": 3.0, "control": "melody", "seed": 2026,
     "tone_default": 5,
     "pitch_mode": "capped", "max_shift": 3.0
   }
   ```

   **`root` 必须等于 `svs_serve --root`**（请求里所有路径都相对它；默认仓库根，
   这样 `_research/p0/cache/...` 与 `data/voicebanks/...` 都在沙箱内）。

5. **起常驻推理服务**（模型只加载一次，约 20–25 s）：

   ```powershell
   build\svs\svs_serve.exe --model models/svs-f16.guq.gguf `
       --phoneset build/ref/phone_set.json --root . --port 7701
   ```

6. **歌手包**：音源保持原样即可（本音源 = 5 个子库 `- cv / cv&vc / v v / vc_ex / v R` +
   `presamp.ini` + `oto.ini`）。轨道头里把 Resampler 和 Wavtool 都选 `mureka-resampler`，
   音源/音素器仍用 OpenUtau 内置的 Chinese CVVC 音素器（P0 直接吃它给出的 13 参）。
   显式写的 `mureka.json` 歌手包清单（`character.txt`/`character.yaml` 里的模型与端口）
   属于 P1 的打包工作，P0 用上面那份全局 JSON。

> 注意：P0 的 `start.bat` 里 `%resamp%` 若指向我们的 exe，则每个音素都会走到本采样器；
> 混用其他引擎（同轨 `$direct`）由 wavtool 分支天然支持。

---

## 10. 验收记录

### 10.1 复现命令

```powershell
# 终端 1：常驻推理服务
build\svs\svs_serve.exe --model models/svs-f16.guq.gguf `
    --phoneset build/ref/phone_set.json --root . --port 7701

# 终端 2：协议回归（52 项断言；会真实合成 2 次 + 降级 1 次）
powershell -ExecutionPolicy Bypass -File tools\build_launcher.ps1
python tools\utau_protocol_sim.py --selftest
```

`--selftest` 做的事：用**真实音源**的 3 个 alias 组一个假乐句（`- tian_B3 / ni_B3 / hao_B3`，
B3/D4/E4，500/400/600 ms，第 3 个音带 +100 音分 pitchbend），按 OpenUtau 的方式写
`temp.bat`+`temp_helper.bat`、并行起 3 个 resampler（**pass1 走 C 启动器**）、顺序调 wavtool
拼 `cat-phrase.wav`；然后原样重跑一遍验证缓存；最后在无 `temp.bat` 的目录里单跑一次验证降级。

### 10.2 selftest 输出（摘录，完整见 `_research/p0/out/selftest-final.log`）

```
== protocol parsing unit checks ==
  [ok]   13 args -> resampler role
  [ok]   12-arg classic fold re-inserts the empty flags slot
  [ok]   4+11 env tokens -> wavtool role
  [ok]   $direct numeric dur -> wavtool role
  [ok]   pitchbend 'Bk' -> [100,0] (+1 st)
  [ok]   pitchbend RLE 'AA#3' -> 4 points + trailing 0
  [ok]   wavtool dur '480@120+0' -> 500 ms
  [ok]   5-point linear envelope: head silent, middle 1.0, tail silent

== pass 1: real SVS synthesis through the UTAU protocol ==
  [ok]   pass 1 executed through the C launcher: ...\tools\launcher\mureka-resampler.exe
  [ok]   exactly one phrase synthesis triggered (one SVS request)
  [ok]   pass synthesis: steps=3 svs_wall=0.752s
         timings={'plan': 70.6, 'prompt': 2823.0, 'synth': 761.4,
                  'normalize': 58.6, 'total': 3713.5}
  [ok]   server processed exactly 1 new request in pass 1 (now 1)
  [ok]   resampler phase 5.07 s, wavtool phase 2.01 s
  [ok]   note 0 length 22050 samples (expected 22050)
  [ok]   note 0 not silent (rms=0.2533 peak=0.807)
  [ok]   note 1 length 17640 samples (expected 17640) / rms=0.1079 peak=0.354
  [ok]   note 2 length 26460 samples (expected 26460) / rms=0.1594 peak=0.441
  [ok]   phrase wav length 66150 samples (~66150 expected)
  [ok]   wavtool mix did not clip (peak=0.613)
  [ok]   one phrase cache entry written (['6c77bc7ae14040c3c438'])
  [ok]   pitchbend decoded at note 2 head: 348.6 Hz (~+100 cents)
  [ok]   pitchbend resolves to the note pitch at note 2 end: 329.6 Hz
  [ok]   target meta has 75 frames == phrase length at 50 fps
  [ok]   prompt audit: 5 units, every one from the voicebank (rule-compliant)

== pass 2: identical pass must hit the sampler cache ==
  [ok]   all 3 resampler calls report cache=True (3)
  [ok]   no phrase synthesis in pass 2
  [ok]   no new SVS request in pass 2 (requests stay 1)
  [ok]   pass 2 resamplers much faster: 1.12 s vs 5.07 s (cache)

== fallback: a resampler call without temp.bat (degraded single-note path) ==
  [ok]   no temp.bat -> single-note fallback audio (rms=0.1632)
  [ok]   fallback output is 300 ms (13230 samples)
  [ok]   fallback path made exactly one SVS request

== summary ==
PASS: 52 checks
```

### 10.3 真实合成产物（`_research/p0/out/`）

```
cat-phrase.wav    44100 Hz  mono  1.500000 s   66150 samples  peak=0.613  rms=0.169  # wavtool 成句
res-note0.wav     44100 Hz  mono  0.500000 s   22050 samples  rms=0.253
res-note1.wav     44100 Hz  mono  0.400000 s   17640 samples  rms=0.108
res-note2.wav     44100 Hz  mono  0.600000 s   26460 samples  rms=0.159
prompt_24k.wav    24000 Hz  mono  1.946833 s   (V6 参考音频，5 units + 0.5s 尾静音)
target_meta.json  duration="0.50 0.40 0.60"  frames=75  control=melody
prompt_audit.json 5 个 unit：- tian_B3 / en0 n_D#4 / ni_D#4 / i h_D#4 / hao_D#4
events.jsonl      pass / pass_wait / cache / wavtool 事件（含 batch_id、timings、peak）
```

`cat-phrase.wav` 的 100 ms 窗 RMS（三段都有能量，无长静音、无削波）：

```
0.0-0.2s 0.166/0.294   0.4-0.6s 0.143/0.074   0.8-1.0s 0.111/0.087
0.2-0.4s 0.252/0.223   0.6-0.8s 0.095/0.106   1.2-1.5s 0.173/0.185/0.152
```

`ffprobe` 验证：

```
cat-phrase.wav: 44100,1 1.500000
res-note0.wav:  44100,1 0.500000   res-note1.wav: 44100,1 0.400000
res-note2.wav:  44100,1 0.600000   prompt_24k.wav: 24000,1 1.946833
```

缓存验证（`events.jsonl`，`batch_id` 变了、缓存键不变）：

```
pass1: {"mode":"pass","cache":false,"http":true,"batch":"5e172cf9da3a4f20",
        "key":"6c77bc7ae14040c3c438","steps":3,"wall_ms":4552}
pass1: {"mode":"pass_wait","cache":false,"http":false,"batch":"5e172cf9da3a4f20", ...}
pass2: {"mode":"cache","cache":true,"http":false,"batch":"8b0214d427ac911a",
        "key":"6c77bc7ae14040c3c438","index":0..2,"wall_ms":~2850(旧版)/~1100(索引缓存后)}
```

---

## 11. P0 已知限制

1. **并行线程数 < `expected_steps` 时无推进**：等待模型是「所有进程等到齐」，若 OpenUtau
   渲染线程数小于本批音素数，先到的进程会占用线程直到超时（默认 180 s）再降级。短乐句
   （≤渲染线程数）没有问题；这是 P1 必须换成 melos 式 `prepare/stub + wavtool 回填` 的根因。
2. **多音素 note 的归并很粗**：P0 把 VC/VV/R 采样的 `length` 并入前一个 target note，
   不生成 VC 对应音素（`svs/v1` 的 note 粒度是音节 token）。整句听感成立，但 CVVC 衔接信息
   没有进入 target 条件，长句/连音质量一般。P1 需要「VC 归到它所服务的 note + note_type/时长
   分配」的正式映射。
3. **target 只发 1 个 token/note**：设计上 SoulX 的 note 粒度就是音节，所以这不影响契约，
   但 `velocity/consonant` 的咬字时长语义完全没有进 target（P0 只记录）。
4. **`stp`（skipOver）只透传**：我们把整片 `length` 当 note 时长，由 wavtool 跳过 `stp`；
   当 `leading != preutter`（pulledMs>0）时起音会比理想位置长约几 ms，P1 用
   `length - stp` 精修。
5. **20 ms 量化**：输出总长按帧对齐，切片用「最后一片补齐总数」吸收误差；跨乐句导出可能
   累积 ≤20 ms 的边界误差（P1 用 ticks 精确对齐）。
6. **F0 用线性插值**（P0），不是设计里的 Akima；音高曲线在折点处会略「折」。帧中心对齐
   已实现，但 `pitchLeadingMs`（起始网格偏移）按 0 处理，前 20–40 ms 可能有半格误差。
7. **性能**：每次 resampler 调用是一个 CPython 进程（import numpy 0.5 s + 索引 0.4 s），
   即使缓存命中也要 ~1.1 s/句；首次还要 2.8 s 的 prompt 构造（scipy import）+ 0.75 s 起的
   SVS。P1 应把前端改为常驻/原生（或至少把 prompt 构造挪进服务端会话），并做预取。
8. **单音高音源假设**：prompt 用 V6 的 capped 移调；音源多音阶选择、prefix.map/subbank
   没有实现（P0 用最短移调原则由 V6 内部完成）。
9. **声调默认值**：歌词没有声调信息（CVVC 音源无调），P0 用 `tone_default=5`，实际
   `phone_set` 缺 `zh_*5` 时会退到 1（本音源即如此）。听感需要 A/B（DESIGN §8 的开放问题）。
10. **不在协议层做的事**：没有 `DYN/PITD` 等表达式曲线、没有 prefetch、没有 `--managed`
    服务生命周期、没有「只重渲受影响窗口」的分块。全部列为 P1/P2。
11. **分发依赖本机 Python**：启动器只是个转发壳（`MUREKA_PYTHON`/`MUREKA_SAMPLER_PY`），
    不是自包含 exe；也还没有 `Resamplers/*.yaml` 表情清单。
12. **`temp.bat` 是民间协议**：上游若改写法，`locate/parse` 会失效并退化到单音素
    （不崩、质量降级）。

---

## 12. P1 待办（按优先级）

1. **非阻塞整句协议**（照 melos）：resampler 只写 `stub wav + sidecar(13 参/pitchbend)`；
   wavtool 阶段按 `temp.bat` 的 `ordered steps` 判定「本批最后一步」时做整句合成，然后
   **事务性回填**所有 `res-*.wav`。这同时解决第 11.1 条的死锁风险与「resampler 阶段串行等待」。
2. **多音素映射**：CVVC 的 VC 归到所服务的 note、`velocity/consonant` → 目标时长分配、
   `note_type=3`（延续音）合并；与官方 meta 对拍。
3. **`stp`/时长精修 + Akima F0 + pitchLeading**：按 `ResamplerItem` 的几何完整复刻。
4. **缓存分层**：prompt/条件级 + 音符级 sidecar；只重渲受影响窗口（8–15 s 分块）。
5. **性能**：常驻前端（C/Rust 或长期驻留 Python）、bank 索引常驻、`/v1/prepare` 会话式接口、
   乐观拉起 `svs_serve`（`--managed`、健康检查、空闲退出）。
6. **歌手包化**：`mureka.json` 清单 + `character.yaml`（模型/端口/默认声调/prompt 模式）、
   多目录音源 subbank 选择、`Resamplers/mureka-resampler.yaml` 表情 manifest。
7. **混合引擎**：`$direct` 直通已能用（wavtool 吃原始 wav），补上与本采样器混排的
   `DirectAudio` 标记与缓存语义。
8. **诊断**：`/stats`（缓存命中率、P95、各阶段耗时）、`Cache/mureka/` 清理入口、
   `last-error.log` → OpenUtau 错误通道。

---

## 13. 证据索引

| 主题 | 位置 |
|---|---|
| resampler 13 参拼装 | `_research/OpenUtau/OpenUtau.Core/Classic/ExeResampler.cs:104` |
| temp.bat/helper 生成、11 token 包络 | `.../Classic/ExeWavtool.cs:52, 95-101, 103-144, 176-191` |
| 几何换算 / res-*.wav 命名 / pitches 网格 | `.../Classic/ResamplerItem.cs:62-75, 80-124, 127-128` |
| 并行 resampler + 串行 wavtool | `.../Classic/ClassicRenderer.cs:70-79, 97-135` |
| `src-<hash>.wav` 拷贝（字节相同） | `.../Classic/VoicebankFiles.cs:16-22`, `DecodeOrStamp` |
| 包络几何（5 点、fadeIn/out） | `.../Ustx/UPhoneme.cs` `ValidateOverlap/ValidateEnvelope/GetFadeIn/GetFadeOut` |
| 13 参解析 + 12 参折叠 | `_research/hifisampler-melos/rust/crates/hifi_client/src/args.rs:156-213` |
| `temp.bat` FNV batch_id + 步解析 + 定位 | `.../hifi_client/src/bat_inspector.rs:362-374, 586-803, 843-903` |
| 双角色识别 | `.../hifi_client/src/wavtool_cli.rs:423-533` |
| pitchbend int12/RLE | `_research/hifisampler-melos/rust/crates/hifi_core/src/utau.rs:39-136` |
| wavtool 包络/时长 | `.../hifi_core/src/wavtool.rs:215-409, 440-502` |
| V6 prompt 管线 | [`tools/build_cvvc_prompt.py`](../../tools/build_cvvc_prompt.py)、[`DESIGN.md`](DESIGN.md) §4.4/§6 |
| score→meta / melody f0 口径 | [`tools/score_to_meta.py`](../../tools/score_to_meta.py)、[`svs-meta-format.md`](svs-meta-format.md) |
| 响度（BS.1770/真峰值） | [`tools/loudness.py`](../../tools/loudness.py) |
| svs/v1 契约 | [`docs/API.md`](../API.md) §6–§9 |
