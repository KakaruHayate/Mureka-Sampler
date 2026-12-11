# 调研：传统 UTAU 拼接引擎协议 · hifisampler / melos 整句神经采样器

> 任务：弄清楚传统 UTAU「拼接引擎」的原理、以及 `openhachimi/hifisampler` 的 `melos` 分支如何
> 在**不修改 OpenUtau 客户端**的前提下，把「逐音独立合成 + 波形交叉淡化」升级成「整句连续 Mel + F0、
> 单次声码器直出」，用于和 Mureka-Sampler（零样本 SVS 整句渲染）做架构对比。
>
> 结论先行见第 5 节；对 Mureka-Sampler 的硬约束清单见第 6 节。

调研时间：2026-12-11。仓库：

| 仓库 | 分支 / commit | 位置 |
|---|---|---|
| `openhachimi/hifisampler` | `melos` / `e1e888d`（release v0.2.2） | `_research/hifisampler-melos/` |
| `openhachimi/hifisampler` | `main` / `9bd0dfc` | `_research/hifisampler-main/` |
| `openutau/OpenUtau`（master，在线只读引用） | 见第 9 节 URL | — |

克隆方式（`--depth 1`，两个分支各一份，用于 diff）：

```powershell
git clone --depth 1 -b melos https://github.com/openhachimi/hifisampler.git _research/hifisampler-melos
git clone --depth 1                https://github.com/openhachimi/hifisampler.git _research/hifisampler-main
```

---

## 1. 传统 UTAU 引擎：两个进程、两套协议

传统 UTAU / OpenUtau `CLASSIC` 渲染器的音频是**逐音符**产生的，链路固定为两个外部进程：

```
每个音符:  [resampler]  oto 切片 wav ──(拉伸/变调/音高曲线)──> res-xxxx.wav (单音)
整句:      [wavtool]    按毫秒时间轴把 res-xxxx.wav 逐个叠加/交叉淡化 ──> cat-xxxx.wav
```

- OpenUtau 的两个实现路径：`RenderInternal`（`convergence` / `simple`，内置 `SharpWavtool`）与
  `RenderExternal`（外部 exe 的 `temp.bat` 路径）：`OpenUtau.Core/Classic/ClassicRenderer.cs`
  `Render()` 里用 `phrase.wavtool` 是否为 `convergence`/`simple` 分流；外部路径对每个音符并行跑
  resampler（`Parallel.ForEach`），再调 wavtool `Concatenate`。
- 每个音符的 resampler 结果按 **参数全集哈希** 缓存在 OpenUtau 的 `Cache` 目录
  （`ResamplerItem.Hash()` + `outputFile = res-{singer}-{hash}.wav`），见 `ResamplerItem.cs`。
  这解释了为什么「神经重采样器」必须逐音落盘 wav：不落盘就无法复用编辑器缓存。

### 1.1 resampler 协议：13 个位置参数（不是 14 个）

任务描述里写的「14+ 参数」需要更正：OpenUtau 与 melos 双方一致按 **13 个位置参数**调用
（经典 UTAU 亦然，参数名见 UTAU `resampler.txt`）。

OpenUtau 的真实拼装（`ExeResampler.cs::DoResamplerReturnsFile`，`ArgParam` 一行）：

```
"{inputTemp}" "{tmpFile}" {tone} {velocity} "{flags}" {offset} {durRequired} {consonant} {cutoff} {volume} {modulation} !{tempo} {Base64(pitches)}
```

melos 的解析端（`rust/crates/hifi_client/src/args.rs:171-213`）给出逐位定义与默认值：

| # | 参数 | 含义 | 默认 | 证据 |
|---|---|---|---|---|
| 0 | `in_file` | 输入 wav（已由客户端按 oto 切片/拷贝到临时名的**单音音频**） | — | `args.rs:199` |
| 1 | `out_file` | 输出 wav（必须 `.wav` 或空设备 `nul`） | — | `args.rs:185-190` |
| 2 | `pitch` | 音符音高（科学音名 `C#4`，也接受 MIDI 数字） | — | `args.rs:201`；`utau.rs:158-205` |
| 3 | `velocity` | **子音速度**（consonant velocity，0..200，100=不变） | — | `args.rs:202` |
| 4 | `flags` | 表情串（见 1.3） | `""` | `args.rs:203` |
| 5 | `offset` | 从音频头部裁掉的毫秒（oto `Offset`，可被 preutterance 拉长） | `0` | `args.rs:204` |
| 6 | `length` | **需要的输出长度**（`durRequired`，已向上取整到 50 ms 网格） | `1000` | `args.rs:205` |
| 7 | `consonant` | 固定子音部长度（ms），此段不参与拉伸 | `0` | `args.rs:206` |
| 8 | `cutoff` | 尾部裁剪（ms）；负值表示「保留到采样末尾再倒数」（释放/尾音） | `0` | `args.rs:207` |
| 9 | `volume` | 音量 %（0..100） | `100` | `args.rs:208` |
| 10 | `modulation` | 颤音深度 %（0..100，传统引擎用它调制音高） | `0` | `args.rs:209` |
| 11 | `tempo` | 速度，**带 `!` 前缀**（`!120`） | `!100` | `args.rs:210`；`utau.rs:219-232` |
| 12 | `pitch_string` | **pitchbend 基频偏移流**：2 字符一对的 Base64 有符号 12 bit，`#N` 为 RLE 重复 | `AA` | `args.rs:211`；`utau.rs:75-136` |

几个容易踩的协议细节（melos 全部实测处理过）：

- **12 参数兼容**：经典 UTAU 里未加引号的空 `@set flag=` 会吞掉一个槽位，导致 `!tempo` 从下标 11
  滑到 10。melos 专门做了重排修复：`args.rs:156-168`（`raw_args[10]` 以 `!` 开头 ⇒ 在第 4 位补 `""`）。
- **pitchbend 采样率**：OpenUtau 用 **5 tick** 为一格（`MusicMath.TempoTickToMs(tempo, 5)`），
  并且从 `phone.positionMs - pitchLeadingMs` 起算、到包络第 5 点结束：`ResamplerItem.cs`。
  解码端见 `utau.rs:94-136`（末位补 0、RLE 上限 131072、总点数上限 262144 防 OOM）。
- **时长换算**：OpenUtau 把 `durRequired` 按 50 ms 取整
  （`Math.Ceiling(d/50 + 0.5) * 50`）、并 `durRequired = max(durRequired, consonant)`：
  `ResamplerItem.cs`。
  wavtool 侧的时长是另一套语法 `<ticks>@<tempo>[±<corr_ms>]`，melos 的换算：
  `ms = ticks * 125 / tempo + corr`（`rust/crates/hifi_core/src/wavtool.rs:440-502`）。
- **offset / preutterance / overlap 的关系**：`preutterance` 与 `overlap` **不直接**作为 resampler
  参数传入。OpenUtau 先做几何变换再传 `offset/consonant/cutoff/durRequired`：
  `pulledMs = leadingMs/stretchRatio - oto.Preutter`、`offset = oto.Offset - pulledMs`、
  `cutoff = oto.Cutoff < 0 ? oto.Cutoff - pulledMs : oto.Cutoff`，其中
  `stretchRatio = 2^(1 - velocity*0.01)`（`ResamplerItem.cs`）。melos 在 mel 域重写了同一套换算：
  `rust/crates/hifi_dsp/src/pitch.rs:265-390`。
  `overlap` 只出现在 **wavtool 的包络参数**里（第 8 个 token，见 1.2），即交叠是拼接期的事。

### 1.2 wavtool 协议：4 个位置参数 + 最多 11 个包络 token

OpenUtau 的 `temp_helper.bat` 把顺序写死了（`ExeWavtool.cs::WriteHelper`）：

```bat
@if exist %temp% goto A
@"%resamp%" %1 %temp% %2 %vel% %flag% %5 %6 %7 %8 %params%
:A
@"%tool%" "%output%" %temp% %stp% %3 %env%
```

所以 wavtool 收到的位置参数是（melos 解析端 `wavtool.rs:506-603`）：

| # | 参数 | 含义 | 证据 |
|---|---|---|---|
| 0 | `output` | 累积输出 wav（整句 `cat-*.wav` 或 `$direct` 波形） | `wavtool.rs:507` |
| 1 | `input` | 上一步 resampler 产出的单音 wav（`%temp%`） | `wavtool.rs:508` |
| 2 | `stp` | **skip over**：该音符要跳过的头部毫秒（`skipOver = pitchLeadingMs - leadingMs`） | `wavtool.rs:509`；`ResamplerItem.cs` |
| 3 | `dur` | `ticks@tempo±corr` 或纯毫秒（`$direct`） | `wavtool.rs:510, 440-502` |
| 4.. | `env` | 0 / 2 / 7..11 个包络 token | `wavtool.rs:511-512, 258-329` |

`env` 的 11 个 token 就是 UTAU 的「5 点音量包络 + overlap」，OpenUtau 的写法
（`ExeWavtool.cs::GetEnvelope`，按 `phone.envelope` 的 5 个点算）与 melos 的解析命名一一对应：

| token | OpenUtau 表达式 | melos 字段 | 语义（melos 实现） |
|---|---|---|---|
| 0 | `env[0].X - env[0].X` | `p1_ms` | 起点（恒 0），`x0` |
| 1 | `env[1].X - env[0].X` | `p2_ms` | attack 长度 |
| 2 | `env[4].X - env[3].X` | `p3_ms` | release 长度 |
| 3 | `env[0].Y` | `v1` | 起始增益 % |
| 4 | `env[1].Y` | `v2` | attack 后增益 % |
| 5 | `env[3].Y` | `v3` | release 前增益 % |
| 6 | `env[4].Y` | `v4` | 结束增益 % |
| 7 | `item.overlap` | `ovr_ms` | **交叠长度（ms）——交叉淡化区** |
| 8 | `env[4].X - env[4].X` | `p4_ms` | 0（尾部预留） |
| 9 | `env[2].X - env[1].X` | `p5_v5.0` | 第 5 点的相对位置 |
| 10 | `env[2].Y` | `p5_v5.1` | 第 5 点增益 % |

melos 的增益求值（`wavtool.rs:331-409`）：把 token 还原成 `(x0..x4, y0..y4)` 5 个断点，
`x0=p1`、`x4=dur-p4`、`x1=x0+p2`、`x3=x4-p3`、`x2=x1+p5`（4 点包络时退化为 5 点退化序列），
线性插值得到增益；`ovr_ms` 只用于相邻音符的交叠混合。

**包络与 Mel 域的关系是 melos 最关键的一条工程约束**：整句合成时不能用包络去衰减 mel，
否则 HiFi-GAN 会收到「能量饥饿」的帧；因此 `evaluate_mel_blend_weight()` 在乐句最外侧
（`is_head`/`is_tail`）把首尾增益「抬平到 plateau（v2/v3）」，真正的淡入淡出留到声码器之后
在**波形域**做（`wavtool.rs:377-409` 注释与实现）。而 wavtool 传统路径则直接按包络改波形
（`ResamplerItem.cs::ApplyEnvelope`、`SharpWavtool.cs::Concatenate` 里 `item.ApplyEnvelope`）。

传统拼接的「拼接质量」处理（`SharpWavtool.cs`，`convergence` 渲染器）：

- 把每个 resampler 产物按 `posSamples - skipSamples` 叠加进整句缓冲，交叠区**直接相加**；
- 可选相位补偿（`phaseComp`）：取首/尾 880 样本窗做 5 阶 `IirPeak` 零相位滤波估基频相位，
  算相邻音符在交叠处的相位差 `diff`，换算成样本级 `correction` 补偿（`CalcPhase` / 主循环）。
  这正是 melos README 说「逐音独立声码器相位不一致 → `-2.4 ~ -3.2 dB` 凹陷、梳状滤波」的来源。

### 1.3 flags 协议

melos 的 flags 扫描器覆盖 **26 个** UTAU/mel原生 flag，按最长匹配优先、去掉 `/` 分隔符、
同名只取第一次出现：`rust/crates/hifi_core/src/utau.rs:17-20, 237-301`。

原生长 UTAU flag（`fe fl fo fv fp ve vo B V t A g P S p R D C Z` 等，见 `utau.rs:17-20`）中，
melos 只对少数做了语义实现，其余解析后丢弃。它自定义的物理声学参数（`README_zh_cn.md:133-165`）
与 clamp 范围在 `utau.rs:333-441`：`Hb`(0..500) `Hv`(0..150) `Ht`(-100..100) `Ho` `Hr` `g`
`t`(-120..120，单位 10 音分) `A` `HG` `G` `He` `P`(0..100)。

> 注意 `B`/`V` 在传统引擎里分别指 breath/voicing，melos 为避免「同名不同义」改名为
> `Hb`/`Hv`（`README_zh_cn.md:164`），并把 `feature_cache_suffix()` 固定成
> `Hb100_Ht0_Hv100_g0` 这种**特征缓存文件名后缀**（`utau.rs:415-441`）——
> 即 **flags 不只是 DSP 参数，还是缓存键的一部分**。

### 1.4 oto.ini / prefix.map / frq

| 概念 | 作用 | 证据 |
|---|---|---|
| `oto.ini` | 每个 alias 的 `Offset / Preutter / Overlap / Consonant / Cutoff`；resampler 的 5 个几何参数全部由它派生 | `ResamplerItem.cs`（`oto.Offset/Preutter/Overlap/Consonant/Cutoff`） |
| prefix.map（旧）/ `character.yaml` 的 `Subbanks`（新） | 按**音高区间/音色**选择不同的 alias 前后缀，从而换用不同录音（弱混/强混/不同音域采样） | `OpenUtau.Core/Classic/VoicebankConfig.cs`：`Subbank { Prefix, Suffix, ToneRanges }`；`SymbolSet { Head="-", Tail="R" }` |
| `-` / `R` | 乐句首/尾专用采样（`-` 起音、`R` 收尾），wavtool 直接拿它们当 rest/尾音输入 | `VoicebankConfig.cs`（`SymbolSet`）；melos 的 2-token 包络短路注释里明确 `"%oto%\R.wav"`（`wavtool.rs:272-282`） |
| `.frq` / `.mrq` | 采样级逐帧 F0+amp（`FREQ0003`，hop 256；moresampler 的 `mrq ` 格式），传统重采样器用它做**音高同步**拉伸/变调 | `OpenUtau.Core/Classic/Frq.cs`（`Frq.Load`、`Mrq.Load`、`kHopSize=256`）；`OtoFrq` 把 frq 的 `toneDiffFix`/`toneDiffStretch` 按 oto 的 offset/consonant/cutoff 切成「固定段」与「拉伸段」，用于修正变调后的音高偏差 |
| 拉伸变调算法 | 传统 resampler 家族：`resample.exe`（PSOLA/自研）、`worldline`（WORLD 分解：f0+spectral envelope+aperiodicity → 合成）、`fresamp`、`moresampler` 等。它们把「频谱包络/音高」分离后再按目标 F0 重生 | `main` 分支 README：hifisampler 是「straycatresampler 改的，用 pc-nsf-hifigan 替换传统 WORLD 声码器」（`_research/hifisampler-main/README_zh_cn.md:35`），即传统基线就是 WORLD |

**所以「传统拼接」的音质上限瓶颈有两层**：(a) 波形域交叉淡化 = 相位/音色不连续；
(b) 单音级 WORLD/PSOLA 变调 = 每个音独立重估频谱包络，跨音无共享上下文。

---

## 2. hifisampler `main`：单音神经重采样器（传统形态 + 神经声码器）

`main` 分支（`9bd0dfc`）是纯 Python 后端 + C# 客户端，**完全保持单音调用协议**：

- 每个音符一次 `POST /`，服务端把该音 oto 切片 → mel → 按 offset/length/consonant/cutoff 拉伸 →
  F0（音高+pitchbend+t）→ **每个音符单独跑一次 pc-nsf-hifigan 声码器** → 落 `res-*.wav`。
- 优点：与任何 wavtool（`convergence`、`simple`、moreso、第三方）兼容，逐音缓存天然可复用。
- 缺点（melos README 总结，`_research/hifisampler-melos/README_zh_cn.md:13-15`）：
  相位不连续导致交叠区 `-2.4~-3.2 dB` 能量凹陷 / 梳状滤波 / 双影感；20 音符 = 20 次 GPU 调用。
- 模型：`pc_nsf_hifigan_44.1k_hop512_128bin_2025.02`（ONNX/PyTorch 两路）+ 可选 HN-SEP
  谐噪分离（`config.default.yaml`、`melos-server.default.yaml:5-18`）。

> 也就是说：`main` 就是「用神经声码器替换 WORLD 的传统采样器」——它**没有**改变采样器的
> 拼装范式，只换了单音内部的波形发生器。

---

## 3. hifisampler `melos`：整句连续 Mel + 单次声码器

### 3.1 定位与相对 `main` 的 diff

`melos`（`e1e888d`, v0.2.2）不是给 `main` 打补丁，而是**在同一个仓库里新增一整套实现并共存**：

| 维度 | `main` | `melos` |
|---|---|---|
| 运行时 | Python + PyTorch/ONNX Runtime | **纯 Rust 全栈**（`rust/` workspace，11 个 crate） |
| 进程 | `hifisampler.exe`(C#) + `hifiserver.py` | `melos`(客户端/重采样器) + `melos-server`(HTTP/ONNX) + `melos-wavtool`(拼接器) |
| 合成单位 | 单音符 | **乐句（整句）**：连续 Mel + 连续 F0，单次声码器 |
| 服务端启动 | 约 10.2 s（`BENCHMARK_REPORT.md:73`） | 约 1.5–2.1 s（同表，5.1–5.3×） |
| 命名/端口 | `hifisampler` / 默认端口 | `melos` 专属命名、端口 **8574**、信标 `~/.melos/server.json`（`README_zh_cn.md:53, 129`） |
| 新增文件 | — | `rust/`（全部）、`melos.yaml`、`melos-server.default.yaml`、`PROJECT.md`、`TEST_INFRA.md`、`scripts/`、`tests/e2e/` |

两边都可与对方同机并存、同轨混用（`README_zh_cn.md:63, 74`）。

### 3.2 接入 OpenUtau 的方式：不写插件，只当「外部 resampler + 外部 wavtool」

这是本节最重要的结论：**melos 没有修改 OpenUtau 一行代码**，只利用 `CLASSIC` 渲染器本来就有的
两个外部进程接口（`README_zh_cn.md:58-64`）：

1. `melos.exe` + `melos.yaml` 放进 `OpenUtau/Resamplers/`（`melos.yaml` 是 manifest，
   声明 `g/Hb/Hv/Ht/Ho/Hr/HG/norm(P)/t/A/G/He` 12 个表情参数，见 `rust/melos.yaml:4-129`）；
2. `melos-wavtool.exe` 放进 `OpenUtau/Wavtools/`；
3. 轨道头把 Resampler 设为 `melos`、Wavtool 设为 `melos-wavtool`。

`melos` 还是**双角色自识别**的：同一个 exe 拷进 `Wavtools/` 也能当 wavtool 用
（`rust/crates/hifi_client/src/wavtool_cli.rs:423-533`，靠 exe 名/父目录名/`MELOS_ROLE`/
`%tool%`/`%resamp%` 环境变量/参数形状 6 级判定，并区分 13 参数 resampler 与 4 参数 wavtool 的歧义）。
伪「整句」信息全靠 `temp.bat`：客户端会去 `Cache` 目录找 `temp.bat`，解析出**本乐句有多少步、
每步是哪个 resampler、每步的完整 13 参数**（`bat_inspector.rs`，`BatInspection { batch_id,
expected_steps, resampler_args_by_out }`），据此决定走 `/phrase/prepare` 还是降级到单音 `/`
（`hifi_client/src/lib.rs:37-95`）。`batch_id` 由 `temp.bat` 的字节内容+mtime 做 FNV-1a 哈希
（`bat_inspector.rs:586-596`），用于把同一乐句的多进程调用归并成一个会话。

### 3.3 数据流：逐音 prepare → sidecar → 一步 wavtool → 单次声码器 → 回填

```
OpenUtau 并行起 N 个 melos.exe（每音符一个，13 参数）
   │  /phrase/prepare：只算 mel(128×n) + F0 + 时间轴，不跑声码器
   │  结果写 <out>.melos（MELOSNT2 二进制 sidecar）+ 64 样本 silence stub wav
   ▼
OpenUtau 顺序起 N 个 melos-wavtool.exe（temp.bat，4+env 参数，带 --batch-id/--expected-steps）
   │  /phrase/wavtool：把每一步（MelNote / DirectAudio / Silence）追加进 PhraseSession
   │  当步数 == expected_steps（或收尾）：layout 时间轴 → 拼连续 mel+F0 → **声码器 1 次**
   │  → 按样本裁剪 → 波形域逐音 scale/P/growl/包络 → 写整句 cat-*.wav
   │  → 事务性回填每个音符真实的 res-*.wav（消除 stub）
   ▼
OpenUtau 读 cat-*.wav 播放；切回 convergence 时逐音 res-*.wav 也可用
```

关键代码：

- 服务端只有 7 条路由：`GET /`、`POST /`（单音）、`POST /phrase/prepare`、
  `POST /phrase/prefetch`、`POST /phrase/wavtool`、`POST /phrase/render`、`GET /health`、`GET /stats`
  （`rust/crates/hifi_server/src/routes.rs:109-115`）。
- 单音 prepare 的产物结构 `PreparedNote`：`mel_render / f0_render / pitch_render / t_mel /
  new_start / new_end / cut_l / cut_r / scale / p_gain / p_strength / volume / hg / fry_ctx`，
  `build_prepared_note()` 在 `pipeline.rs:487-581`；核心一步是
  `resample_mel_and_pitch(mel_origin, pitchbend_cents, time_params)`（`pipeline.rs:512-514`）。
- sidecar：`<out_file>.melos`（magic `MELOSNT2`，v2），带
  `SidecarConfigFingerprint { sample_rate, hop_size, origin_hop_size, n_mels, n_fft }`
  与 `resampler_args_hash`，配置或参数一变即失效（`phrase_mgr.rs:30-90, 380-560, 606-650`）。
  stub 判定/回填/「外部覆盖则删 sidecar」在 `phrase_mgr.rs:564-606` 与
  `pipeline.rs:677-796`。
- 整句：`synthesize_phrase_steps()`（`phrase_mgr.rs:989-1071`）→ 一次
  `run_vocoder(&spliced.mel, &spliced.f0)`（`:1050-1052`）→ `crop_start` 裁掉上下文 pad
  （`:1054-1058`）。上下文常量 `PHRASE_PAD_FRAMES = 8`
  （`rust/crates/hifi_dsp/src/phrase.rs:10`）；`SplicedPhraseExcitation` 明确带
  `crop_start/crop_end/active_frames/phrase_scale`（`phrase.rs:68-84`）。
- 时间轴与叠加权重：`layout_phrase_timeline()`（`phrase.rs:87-160`）按 UTAU 语义排布
  `[start_ms,end_ms)`，交叠区用**单位分割（partition-of-unity）**权重：
  `w_raw = envelope.evaluate_mel_blend_weight(...)`，归一化后加权平均 mel——
  注意是**功率域加权重构 mel**，不是波形相加（`phrase.rs:400-473`；`README_zh_cn.md:22`）。
- Mel 域只承载音色：所有线性幅度（`1/scale`、`P` LUFS 增益、`volume`）都挪到**声码器之后**的
  波形域（`phrase.rs:388-391`；`phrase_mgr.rs:1086-1122, 1161-1199`）。这是「整句不乱抖动」的根因之一。

### 3.4 参数在 mel 域的映射（可复用的一手结论）

`resample_mel_and_pitch()`（`rust/crates/hifi_dsp/src/pitch.rs:245-482`）：

| UTAU 参数 | mel 域等价操作 | 证据 |
|---|---|---|
| `velocity`（子音速度） | 只缩放 `consonant` 之前的段：`vel = 2^(1 - velocity/100)`；`t<vel*con` 时 `s=t/vel`，其后按 `scaling_ratio` 拉伸 | `pitch.rs:270, 341-343, 376-386` |
| `offset` / `cutoff` | 直接换成时间区间：`start=offset/1000`；`cutoff<0 ⇒ end=start-cutoff`，否则 `end=total_time-cutoff` | `pitch.rs:271-279` |
| `consonant` | `con = start + consonant/1000`，固定段不拉伸 | `pitch.rs:280, 333-339, 379-383` |
| `length` | 目标时长 `length_req`；若「可拉伸段」不足则按 `length_req/stretch_length` 拉升（不压缩） | `pitch.rs:282-285, 333-339` |
| 长音不够长 | `loop_mode`：以 `con..end` 为循环体做**镜像反射**延展（仅在该段非空时） | `pitch.rs:287-322` |
| `fill`（默认 6） | 首尾各留 6 个 mel 帧的裁切余量，配合 `cut_l/cut_r` 做样本级裁剪 | `pitch.rs:349-362`；`melos-server.default.yaml:27` |
| 音高 | `pitch_pts[i] = pitchbend_cents[i]/100 + base_midi + t/10`；Akima 插值到 mel 网格 → Hz | `pitch.rs:417-432`；`pitch.rs` 头部 Akima 实现 |
| mel 网格 | 分析 hop 128（`origin_hop_size`）、重采样到 hop 512 供声码器；mel 帧中心 −0.5 对齐修正 | `melos-server.default.yaml:13-14`；`phrase.rs:429-433` |

### 3.5 flags 怎么处理

- 一部分进入 **mel 域/DSP**：`g`（性别/共振峰，mel 频带平移）、`Ht/Ho/Hr/Hb/Hv`（HN-SEP 谐噪分离 +
  张力/开口度/歌手共振峰滤波）、`HG`（growl，80 Hz 方波 LFO 分频）、`A`（按音高斜率调制幅度）、
  `auto_vocal_fry`（深滑音自动气泡音）。
- 一部分进入 **波形域**：`P`（BS.1770-4 LUFS，−16 LUFS 目标，逐音强度）、`volume`、`peak_limit`。
- 一部分是**行为开关**：`G` 强制重算缓存、`He` 单音强制 loop（`utau.rs:384-400`）。
- 表达参数的对外暴露靠 `melos.yaml`（OpenUtau 表情面板），`skip_output_if_default` 控制不写默认值以
  保持缓存键稳定：`rust/melos.yaml:4-129`。

> 对我们的含义：**flags 在神经采样器里天然分裂成「模型条件」与「后处理」两类**，
> 而「稳态 flags 必须进缓存键、瞬时 flags 不要进」是一条必须遵守的缓存设计纪律。

### 3.6 缓存与实时性

| 层 | 机制 | 证据 |
|---|---|---|
| 源音频特征 | `<wav>_Hb100_Ht0_Hv100_g0.melos.bin`（`MELOSNT2`/前身 `HIFIBIN1`），mtime+size 校验，原子替换 | `utau.rs:415-441`；`phrase_mgr.rs:30-90` |
| 单音 | `<out>.melos` sidecar + 进程内 L1 `NotePrepCache`（≤512 项）+ stub wav 占位 | `phrase_mgr.rs:38-41, 654-760` |
| 乐句 | `PhraseSessionStore`（每 output 一个 session，≤64 会话，TTL 600 s），按 `batch_id` 汇集步 | `phrase_mgr.rs:38-41, 840-944` |
| 预取 | wavtool 首次调用时从 `temp.bat` 抽出后续所有音符参数 → `POST /phrase/prefetch` 后台并发准备（≤128） | `routes.rs:333-405`；`bat_inspector.rs::upcoming_prefetch_jobs_if_first_active` |
| 客户端延迟 | 「300 ms 乐观 POST」：先直接 POST，连不上才拉起服务端；`connect_timeout=150ms` | `rust/crates/hifi_client/src/launcher.rs:104, 170` |
| 服务端生命周期 | `--managed` 自拉起、`idle_timeout`（默认 600 s）、单实例文件锁、`~/.melos/server.json` 信标、父进程 watch | `README_zh_cn.md:33, 121, 129`；`routes.rs:464-544` |
| 幂等 | `request_id`（FNV-1a 派生）去重、`--commit` 显式收尾、`expected_steps` 触发合成 | `wavtool_cli.rs:130-173, 380-427`；`phrase_mgr.rs:838-888` |
| 混合引擎 | 外部 resampler 的片段走 `DirectAudio` 直通，不劫持；`force_direct_audio` 标记 | `phrase_mgr.rs:811-828`；`pipeline.rs:690-710`；`wavtool_cli.rs:626-686` |
| 无服务降级 | 纯外部 wavtool 场景走进程内 standalone（`MWCURS03` 游标 + 原地 RIFF seek），<1 ms/步、零 sidecar | `wavtool.rs:1-35, 2043-2160`；`README_zh_cn.md:71-88` |

### 3.7 实测收益（不是宣传数字，是同仓基准报告）

`rust/BENCHMARK_REPORT.md:161-181`（DirectML ONNX，真实 `temp.bat` 驱动）：

| 场景 | 基线（单音 hifisampler ×N + 波形交叉淡化） | melos 整句 | 结论 |
|---|---|---|---|
| 20 音符 `dur=250ms, ovr=50ms` | 墙钟 3,645.99 ms，20 次声码器，声码器合计 2,884.46 ms，交叠中点 RMS 比 **0.7326** | 2,495.93 ms（**1.46×**），**1** 次声码器，1,220.00 ms（**2.36×**），RMS 比 **1.0411** | 凹陷几乎消失（6.51× 更接近 1.0） |
| 6 音符 legato | 1,703.42 ms，6 次，1,365.69 ms，RMS 比 0.6273 | 929.87 ms（**1.83×**），1 次，497.57 ms（**2.74×**），0.7680 | 同上 |
| 输出样本数 | 178,605 / 79,380 | **完全相同（diff=0）** | 时间轴零漂移 |
| 回填 | — | 20/20、6/6 stub 全部事务性回填 | 缓存可切回单音模式 |

---

## 4. 四方对比：传统拼接 / `main` / `melos` / Mureka-Sampler

| 维度 | 传统 UTAU 拼接（resampler+wavtool） | hifisampler `main` | hifisampler `melos` | **Mureka-Sampler（现状：SoulX-Singer 整句 SVS）** |
|---|---|---|---|---|
| 输入单位 | 单音符（oto 切片音频 + 13 参数） | 单音符（同左） | **单音符 prepare → 乐句合成** | **整段 target meta（乐句/整首）+ prompt 参考音频** |
| 谁产生 mel/频谱内容 | 采样本身（WORLD/PSOLA 重估） | 采样 mel（神经声码器再生波形） | **采样 mel**（时间拉伸 + 拼接，声码器再生波形） | **生成模型（DiT flow-matching）生成 mel** |
| 音高来源 | 客户端 pitchbend 流 + 采样 frq 修正 | 同左 | 同左（Akima → 连续 F0） | 显式 F0/音符条件（需把 pitchbend 翻译成模型 F0 条件） |
| 韵律/时长来源 | 编辑器音符（逐音显式给） | 同左 | 同左 | 显式时长/音符；模型不预测韵律（`control: score`） |
| 音色来源 | oto + prefix.map 选采样 | 同左 | 同左（音色=采样 mel） | prompt 音频零样本推断（音色/风格/发声） |
| 跨音符一致性 | 差（波形域淡化，相位断层） | 差（每音独立声码器） | **好**（mel 域连续 + 单次声码器） | 好（单次生成，但需一次性覆盖整句） |
| 延迟 | 极低（每音几 ms~几十 ms，CPU） | 每音一次 GPU（数十~数百 ms） | 首次 prepare 每音一次特征；整句一次声码器；实测 20 音 2.5 s | 当前：32 步 DiT，20 音级乐句约数百 ms~数秒（受步数/缓存影响） |
| 可编辑性 | 每音全参数可调，逐音缓存 | 同左 | 同左（flags 分流模型/后处理） | 需「句」级重生成；若逐音缓存则编辑一致性需额外保证（见 6.4） |
| 输出采样率 | 44.1 kHz（OpenUtau 世界） | 44.1 kHz | 44.1 kHz / hop 512 | **24 kHz / hop 480**（`docs/API.md:239`，需升采样或改模型） |
| 音质上限 | 采样本身的音质/录音一致性 | 单音音质高，接缝差 | 接缝最好，但**无法超出采样内容的表达能力**（气声/发声态仍来自采样） | 理论最高（可生成采样里没有的演唱态），但**保真度/稳定性风险**（零样本音色漂移、长句不稳定） |
| 可控性 | 完全确定（同参数同结果） | 基本确定 | 确定（+sidecar 指纹） | 默认**不逐位可复现**（`docs/API.md:266-282`；deterministic 模式 2.4–3× 慢） |
| 集成方式 | OpenUtau 原生 `CLASSIC` | 外部 exe / OpenUtau 已内置端口（`HifisamplerResampler.cs`） | 外部 exe 双角色，**零改客户端** | 尚无 OpenUtau 接入（当前只有 `svs/v1` HTTP/C ABI） |

一句话：**melos 证明了「整句单次声码器」在 OpenUtau 协议内可以零改客户端实现**；
Mureka-Sampler 的差异不在「整句」，而在 **mel 由生成模型产出而不是由采样拉伸而来**。

---

## 5. 我们和传统采样器 / hifisampler 到底哪里不同

1. **差异不在「整句拼接」这一层**。melos 已经用「连续 Mel + 连续 F0 + 单次声码器」把相位断层问题
   解决掉了（实测交叠 RMS 0.73 → 1.04）。如果我们的卖点只是「整句」，那是在重复 melos 已完成的工程。
2. **真正的差异是「mel 内容的来源」**：
   - 传统/`main`/`melos`：mel = **音源采样的时间拉伸**。声码器只负责「把已知频谱变成波形」，
     因此音色 100% 忠实于音源，但也**永远跳不出采样里已经录下的发声方式**（气声比例、喉位、咬字力度）。
   - Mureka-Sampler：mel = **零样本 SVS 模型从参考音频推断后生成**。它第一次让「UTAU 音源」
     具备「跨音符统一的演唱态生成」能力——这是 melos 做不到的。
3. **代价是可控性**：melos 的输出是「输入参数的确定性函数」（同参数必同结果，逐音 wav 可缓存）；
   生成模型默认不逐位可复现（`docs/API.md:266-282`），而 OpenUtau 的编辑模型是
   **每次改动都重渲整句、复用逐音缓存**。这两者天然冲突，是本项目最大的协议级风险（见 6.4）。
4. **我们是「第二类引擎」而不是「更好的 resampler」**：resampler 的角色是「把一个已有的音变成
   另一个音高/长度」，我们的角色是「给定音源 + 音符 + F0，重新唱一遍」。这决定了我们**必须**
   接受 pitchbend/F0 曲线作为一等输入（否则用户画的表情全部失效），而**不必**接受 frq。
5. **可复用概念（直接抄作业的清单）**：13 参数协议与其全部默认值/兼容坑、`temp.bat` 乐句抽取、
   `.melos` sidecar + stub + 事务回填、mel 域 partition-of-unity 拼接、`PHRASE_PAD_FRAMES` 上下文、
   波形域包络/P LUFS、双角色自识别 exe、standalone 降级、`--managed` 服务生命周期、
   300 ms 乐观 POST、prefetch。**不可复用**：frq 音高修正、loop 镜像延展（应由模型/时长条件处理）、
   WORLD 拉伸、相位补偿（单次声码器后不再需要）。

---

## 6. 对「整句神经采样器」（Mureka-Sampler）的设计约束清单

按「必须 / 建议 / 可选」分级。凡标 **P0** 的，缺失即无法在 OpenUtau 里正常使用。

### 6.1 P0 — 协议与集成（照 melos 抄，别自创）

1. **双可执行、双角色**：一个 13 参数 resampler 入口 + 一个 4+11 参数 wavtool 入口；
   允许同一 exe 靠 `MELOS_ROLE`/exe 名/父目录/参数形状自识别（`wavtool_cli.rs:423-533`）。
   不要试图只做「一个批量渲染命令」——OpenUtau 只认这两个契约。
2. **13 参数严格按序解析 + 全部默认值 + 12 参数折叠兼容**（`args.rs:171-213`）。参数顺序错一位
   就是错音/错时长，且不同客户端（UTAU 本体、OpenUtau、Mac/Linux 包装脚本）行为不同。
3. **必须解析 `temp.bat`**，拿到本乐句的 `expected_steps` / `batch_id` / 每步 13 参数：
   这是「整句」在 OpenUtau 里唯一可靠的边界信号（`bat_inspector.rs`）。没有它就只能逐音生成。
4. **逐音产物必须真实落盘**（`res-*.wav`）：OpenUtau 的缓存/回放/切回 `convergence` 都依赖它。
   推荐 melos 的 stub + sidecar + 事务回填模式（`phrase_mgr.rs:564-606`）。
5. **缓存键必须覆盖「一切影响声音的输入」**：音源文件、oto 五项、13 参数（含 pitchbend 全流）、
   flags、tempo、模型版本与配置指纹。melos 用 `resampler_args_hash` + `SidecarConfigFingerprint`
   （`phrase_mgr.rs:30-90, 606-650`）；少了任一项用户就会听到「改了参数没变/串音」。
6. **无服务端降级**：服务端没起来时，要么走进程内直通（外部/静音片段），要么明确报错退出码 1，
   绝不允许「服务端和本地各写一遍同一个 output」（melos 的 anti-split-brain 守卫，
   `wavtool_cli.rs:175-381`）。
7. **超时/重试语义**：wavtool 读超时默认 180 s（`wavtool_cli.rs:239`），单音 POST 用
   150–300 ms 乐观探测 + 自动拉起（`launcher.rs:104`）。GPU 冷启动（我们实测模型加载 2.2 s +
   backend 1.0 s，见 `README.md:56`「一次性进程每次要重付约 3.3 s」）必须靠常驻服务摊掉，
   不能让每个音符进程重付。

### 6.2 P0 — 音乐语义映射（不映射就等于功能缺失）

| UTAU 特性 | 我们的映射（建议） | 理由/证据 |
|---|---|---|
| **pitchbend**（Base64 int12 RLE，5 tick 网格） | 解码成 cents → 与音符基频相加 → **逐帧 F0 条件**；必须支持 `#N` RLE 与末位补 0 语义 | 用户画的滑音/颤音/D 曲线全在这里；melos 用它生成连续 F0（`pitch.rs:417-432`），我们应直接作为模型 F0 输入；解码规则 `utau.rs:94-136` |
| **t flag**（10 cents） | 全局移调，加在 F0 上（不要改 mel/音色） | `pitch.rs:417-422` |
| **modulation（颤音深度）** | 二选一：① 若模型有 F0 条件，则颤音本应已由 pitchbend 给出（OpenUtau 默认画在 pitchbend 里）；② 对 `modulation` 仍做后处理周期调制（幅度/F0 微颤） | 传统引擎里 modulation 是音高颤音深度；我们的模型不「自己颤音」，必须显式给 |
| **velocity（子音速度）** | 映射为**辅音帧数/音素边界比例**（缩短或拉长辅音段），必要时改 `duration` 分配；不要做波形拉伸 | `pitch.rs:270, 341-343, 376-386` 说明它是「consonant 段的时间缩放」，这一语义必须保留，否则咬字会怪 |
| **offset / consonant / cutoff** | 映射为**参考音频切片区间**（oto 几何）+ 目标音符的「起音/释放」处理；`cutoff<0` 表示「保留到音源末尾」的释放语义必须支持 | `ResamplerItem.cs`、`pitch.rs:271-280`；`cutoff<0` 在 UTAU 里表示用整段尾音 |
| **length / durRequired（50 ms 网格）** | 目标时长；不足时允许模型「延长」而不是 mirror-loop（我们不需要 `loop_mode`，但需要**长音稳定性**） | `ResamplerItem.cs` 的 50 ms 取整、`pitch.rs:282-285` |
| **envelope（5 点 p1..p5/v1..v5）** | **只作用于波形域后处理增益**；禁止衰减 mel/模型输入（否则声码器/模型能量饥饿）；乐句最外侧按 melos 规则抬平 | `wavtool.rs:377-409`；`phrase.rs:388-391` |
| **overlap（交叠 ms）** | 用于时间轴与**交叠区混合权重**：生成时让相邻音符在交叠区共享上下文（同一次生成内自然连续），不要再做波形交叉淡化 | melos 用 mel 域权重替代波形淡化（`phrase.rs:400-473`）；我们更强：一次生成天然连续 |
| **flags** | 分三类：① 模型条件（`g` 音色、`Ht/Ho/Hr/Hb/Hv/HG` 若可从参考音频/条件注入）② 波形域后处理（`P` LUFS −16、`A`、volume、peak）③ 行为开关（`G` 强刷缓存、`He` 长音） | `melos.yaml:4-129`；`utau.rs:333-441`；LN 归一化目标 −16 LUFS（`melos-server.default.yaml:21-22`） |
| **prefix.map / subbank（音域/音色前后缀）** | 映射为「**参考音频/音色子库选择**」+ 可选音色标签（不是 F0 修正！）。若一个音源只有一条参考，则必须优雅忽略并保持缓存键稳定 | `VoicebankConfig.cs` 的 `Subbank{Prefix,Suffix,ToneRanges}`；传统上它选采样，不选音高 |
| **frq / mrq** | **不需要**（模型自己产生 F0），可作为「参考音频 F0 提取结果」的缓存复用，省一次预处理 | `Frq.cs`；我们的 pipeline 已是「模型出 mel + F0 条件」 |
| **`$direct` 音符 / 外部引擎片段** | 必须支持**混合直通**：整句里某些音符是原始 wav（不经过我们），拼接仍要单次输出 | `phrase_mgr.rs:811-828`、`pipeline.rs:690-710`；`README_zh_cn.md:74` |

### 6.3 P0 — 整句一致性（否则「整句」白做）

1. **单次生成 + 单次声码器**：不要把 N 个音符分别生成再拼。melos 的实测数据（0.7326 → 1.0411）
   就是「逐音 + 波形淡化」的下限证明（`BENCHMARK_REPORT.md:167-170`）。
2. **上下文填充 + 精确裁剪**：句首/句尾各留固定上下文（melos 8 帧）再裁掉，避免声码器/模型边界
   伪影与首尾爆音（`phrase.rs:10, 68-84`；裁切 `phrase_mgr.rs:1050-1058`）。
3. **时间轴必须与 wavtool 语义逐样本对齐**：`[start,end)` 由 `stp`/`dur` 决定，输出样本数必须
   与「基线逐音拼接」完全一致（melos 实测 diff=0）。否则长句会累积漂移、与伴奏错位。
4. **mel/F0 与「音量/包络」解耦**：mel 只承载音色，线性幅度全部后置到波形域
   （`phrase.rs:388-391`、`phrase_mgr.rs:1086-1199`）。否则相邻音符的包络会污染生成条件。
5. **歌词/音素序列是模型必需条件**：melos 不需要（它只拉伸已有音色），我们必须拿
   `phrase.phones`/phonemizer 输出映射到模型的 phone id；这条在 OpenUtau 侧是
   `RenderPhrase.phones`（`ClassicRenderer.cs`），需要实现 phone set 映射与 OOV 策略。

### 6.4 P1 — 可复现性与编辑一致性（本项目的真正难点）

- **矛盾**：OpenUtau 每改一个音符会重渲整个乐句、并复用未变音符的缓存；生成模型默认不逐位可复现
  （`docs/API.md:266-282`）。若我们「整句一次生成」，那么改任何表情都会让**整句音色微小漂移**，
  用户会感觉「越编辑越不像」。
- **可行路线（按优先级）**：
  1. **确定性推理模式**：`deterministic: true` + 固定 noise/seed，接受 2.4–3× 变慢，
     保证「同输入同输出」；这是我们能给出的最强保证，也是与 UTAU 用户心智模型一致的唯一解。
  2. **句子级缓存 + 音符级 sidecar**：缓存键 = 整句条件哈希 + 模型/配置指纹；命中即直接复用
     整句 wav 与回填的逐音 wav（melos 的 `.melos` 模式）。
  3. **局部重生成**（进阶）：以已生成的句级 mel 为上下文做 inpainting，只重生修改的音符区间；
     必须保证 mel 域接缝连续（partition-of-unity），否则等于退回逐音拼接。
- **不可接受**：每次编辑都用未固定噪声重生成整句（音色会「呼吸」），或生成后逐音做波形域拼接
  （相位断层回来了）。

### 6.5 P1 — 采样率与 mel 网格（工程硬点）

- 现状：我们是 **24 kHz / hop 480（50 fps）/ 128 bin**（`docs/API.md:239, 260`；响应里
  `sample_rate: 24000`、`frames.target × 480 == samples`）。
  OpenUtau/UTAU 世界是 **44.1 kHz**；melos 是 44.1 kHz / hop 512（86.13 fps）/ 128 bin
  （`melos-server.default.yaml:10-18`）。
- 必须选一条：
  1. **输出 24 kHz 后在服务端做高质量重采样到 44.1 kHz**（需 rational resampler，注意
     抗镜像与 latency）；f0/mel 仍在 24k 域，包络/PEAK/LUFS 在 44.1k 域做。
  2. **改用/训练 44.1 kHz 声码器**（Vocos 或 pc-nsf-hifigan），彻底消除重采样；
     代价是模型链路变化（当前 Vocos 30 块 ConvNeXtV2 + iSTFT 绑定 24k hop 480）。
- 无论哪条，**逐样本时长对齐**（`frames.target*480` vs UTAU 的 44.1k 毫秒时间轴）必须显式验证，
  melos 的 `layout_phrase_timeline` + `cutoff` 裁剪就是做这件事的（`phrase.rs:87-160`）。

### 6.6 P1 — 性能预算（按 melos 的实测反推）

| 环节 | 预算（参考） | 依据 |
|---|---|---|
| 客户端进程启动 | < 10 ms（原生）/ 不可接受 Python 冷启 | melos 客户端 553 KiB、毫秒级（`BENCHMARK_REPORT.md:163`）；我们当前一次性进程要 3.3 s（`README.md:56`）→ 必须常驻 |
| 单音 prepare | 几十 ms 量级 | melos 特征 51–140 ms（`BENCHMARK_REPORT.md:86-92`） |
| 整句生成 | 20 音符级 ≤ 2.5 s 可接受；> 5 s 用户会感到卡 | melos 20 音 2.50 s（同表）；我们是 32 步 DiT，需靠 DBCache 与句级缓存压住 |
| 声码器调用次数 | **每句 1 次** | `BENCHMARK_REPORT.md:167-170` |
| 服务常驻 | 模型只加载一次；`--managed` 自拉起 + `idle_timeout` 释放显存 | `README_zh_cn.md:33, 121, 129` |
| 预取 | 第一次 wavtool 调用就批量 prepare 后续音符 | `routes.rs:333-405` |

### 6.7 P2 — 可选但强烈建议

- **混合引擎**：同轨混用我们 + `moresampler`/`melos`/原始音频（melos 已证明可行且必要，
  `README_zh_cn.md:74`）。这决定用户能否渐进迁移。
- **standalone wavtool 兼容**：即使不用我们的 resampler，我们的 wavtool 也应能拼任意第三方单音 wav
  （melos 把自己做成了「独立通用 wavtool」，`README_zh_cn.md:69-88`）。这对降低试用门槛很有用。
- **诊断接口**：`/health`、`/stats`（P95、缓存命中率、各阶段耗时）。melos 的 `/stats` schema
  可直接照抄（`routes.rs:112-115, 160+`）。
- **许可合规**：模型权重的分发限制要和 hifisampler 一样写清楚（AIo 包非商用、CC BY-NC-SA 4.0
  声码器、HN-SEP 权重不可再分发，`README_zh_cn.md:168-185`）。我们目前只有 SoulX-Singer 权重，
  需单独确认许可与再分发边界。

---

## 7. 与现有 `svs/v1` 契约的落差（落地时必须解决）

| 现有 `svs/v1`（`docs/API.md`） | OpenUtau 要求 | 缺口 / 动作 |
|---|---|---|
| 文件进文件出、`root` 内相对路径、**串行**（`API.md:299`） | 每音符一次进程调用、并行、毫秒级 | 新增「prepare/step/commit」式会话接口（照 melos 的 `/phrase/*`），不能直接套 `svs/v1` 语义；`svs/v1` 可保留为「离线整首渲染」入口 |
| 一次请求 = 一整段 target meta（`API.md:193`） | 一次 = 一个乐句，且需 `expected_steps` 才知道边界 | 会话里维护「步集合」，收齐才生成 |
| 输出 24 kHz（`API.md:239`） | 44.1 kHz | 见 6.5 |
| 默认不逐位可复现（`API.md:266-282`） | 编辑期缓存复用要求同输入同输出 | 见 6.4；至少提供 `deterministic: true` 并把它用于缓存键 |
| 无取消、无进度 | wavtool 180 s 超时、UI 进度条 | 长句生成需要可中断（至少接受断连取消） |
| 模型/后端/加速不保证（`API.md:304-313`） | 缓存键必须包含「影响声音的实现版本」 | 缓存键里加 model hash + 实现版本；`api` 字段保持只增不删 |

---

## 8. 结论与后续建议

1. **能回答验收问题**：我们与传统采样器的区别是「谁决定 mel 内容」——传统与 melos 用**音源采样
   拉伸**出 mel（忠实但受限于录音），我们用**零样本 SVS 生成** mel（跨音符统一演唱态，但需要
   显式 F0/时长/音素，且不保证逐位可复现）。「整句拼接」本身不是差异点，melos 已证明可行。
2. **能复用的概念远超预期**：13 参数协议、`temp.bat` 乐句抽取、sidecar+stub+回填、mel 域
   partition-of-unity 拼接、8 帧上下文、波形域包络/LUFS、双角色 exe、standalone 降级、
   `--managed` 生命周期、300 ms 乐观 POST、prefetch —— 这一整套都是「协议层」的，与模型无关，
   可以按原样移植到我们的渲染服务之前。
3. **我们必须自己解决的三件事**（melos 没有的）：① 生成结果的**确定性/编辑一致性**；
   ② **44.1 kHz 输出**；③ **phone/歌词条件**与 UTAU 音源参考之间的映射策略
   （整音源一条 prompt vs 当前音符 oto 切片）。
4. **建议的下一步（留给 lead 决策）**：
   - 先做 **1 页协议适配 spec**（13 参数 + wavtool + temp.bat 会话），再决定是「外部 exe 双角色」
     还是「OpenUtau 内置 renderer（像 `HifisamplerResampler.cs` 那样）」——后者要改 OpenUtau 上游，
     但能绕开 `temp.bat` 的所有怪癖。注意：OpenUtau 已经为 hifisampler 开了内置端口的先例
     （`OpenUtau.Core/Classic/HifisamplerResampler.cs`），这条路是可谈的。
   - 用现有 `tests/serve_check.py` 的思路做一个「20 音符、`ovr=50 ms`」的 melos 同款基准，
     拿到我们的整句一致性与墙钟数字，再和 melos 的 0.7326→1.0411、1.46× 对齐口径。

---

## 9. 证据索引

### 9.1 本地仓库（相对 `J:\mureka-sampler`）

| 主题 | 引用 |
|---|---|
| melos 为什么做整句 / 收益表 | `_research/hifisampler-melos/README_zh_cn.md:13-26` |
| OpenUtau 接入步骤（resampler+wavtool） | `_research/hifisampler-melos/README_zh_cn.md:58-64` |
| 独立通用 wavtool / 环境变量 | `_research/hifisampler-melos/README_zh_cn.md:69-88` |
| flags 全表与范围 | `_research/hifisampler-melos/README_zh_cn.md:133-165` |
| 13 参数解析 | `_research/hifisampler-melos/rust/crates/hifi_client/src/args.rs:171-213` |
| 12 参数折叠修复 | `_research/hifisampler-melos/rust/crates/hifi_client/src/args.rs:156-168` |
| pitchbend 解码/RLE | `_research/hifisampler-melos/rust/crates/hifi_core/src/utau.rs:75-136` |
| 26 flags 扫描 + 缓存后缀 | `_research/hifisampler-melos/rust/crates/hifi_core/src/utau.rs:17-20, 237-301, 415-441` |
| wavtool 包络/时长解析 | `_research/hifisampler-melos/rust/crates/hifi_core/src/wavtool.rs:217-329, 440-603` |
| 包络求值与 mel 混合权重 | `_research/hifisampler-melos/rust/crates/hifi_core/src/wavtool.rs:331-409` |
| 双角色识别 | `_research/hifisampler-melos/rust/crates/hifi_client/src/wavtool_cli.rs:423-533` |
| wavtool 降级/防双写 | `_research/hifisampler-melos/rust/crates/hifi_client/src/wavtool_cli.rs:175-381` |
| phrase 路由 | `_research/hifisampler-melos/rust/crates/hifi_server/src/routes.rs:109-115, 304-462` |
| 单音 prepare（mel+F0） | `_research/hifisampler-melos/rust/crates/hifi_server/src/pipeline.rs:487-581` |
| wavtool step 分类（Mel/Direct/Silence/回退） | `_research/hifisampler-melos/rust/crates/hifi_server/src/pipeline.rs:677-796` |
| sidecar/stub/回填 | `_research/hifisampler-melos/rust/crates/hifi_server/src/phrase_mgr.rs:30-90, 564-606` |
| 整句合成 + 单次声码器 + 裁剪 | `_research/hifisampler-melos/rust/crates/hifi_server/src/phrase_mgr.rs:989-1071` |
| 上下文帧 / mel 拼接 | `_research/hifisampler-melos/rust/crates/hifi_dsp/src/phrase.rs:10, 68-84, 343-473` |
| 时间轴布局 | `_research/hifisampler-melos/rust/crates/hifi_dsp/src/phrase.rs:86-160` |
| UTAU 参数 → mel 域映射 | `_research/hifisampler-melos/rust/crates/hifi_dsp/src/pitch.rs:245-482` |
| Mel 配置（44.1k/hop512/128bin） | `_research/hifisampler-melos/rust/crates/hifi_dsp/src/mel.rs:36-49` |
| 服务端默认音频/处理参数 | `_research/hifisampler-melos/melos-server.default.yaml:5-34` |
| OpenUtau 表情 manifest | `_research/hifisampler-melos/rust/melos.yaml:4-129` |
| 客户端 phrase 路由 | `_research/hifisampler-melos/rust/crates/hifi_client/src/lib.rs:37-95` |
| 乐观 POST 250/300 ms | `_research/hifisampler-melos/rust/crates/hifi_client/src/launcher.rs:104` |
| 实测 20 音/6 音基准 | `_research/hifisampler-melos/rust/BENCHMARK_REPORT.md:161-181` |
| main = straycat + 换 WORLD 声码器 | `_research/hifisampler-main/README_zh_cn.md:35` |
| main 的局限与 melos 定位 | `_research/hifisampler-main/README_zh_cn.md:9-17` |
| 我们现有契约（24k/hop480/串行/非确定） | `docs/API.md:183-262, 266-313` |
| 我们的冷启动成本 | `README.md:79-83` |

### 9.2 在线（OpenUtau master，只读引用）

- resampler 参数拼装：<https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/Classic/ExeResampler.cs>
- 几何换算 / 缓存哈希 / 包络应用：<https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/Classic/ResamplerItem.cs>
- `temp.bat` 生成（4 个 wavtool 位置参数 + 11 个 env token）：<https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/Classic/ExeWavtool.cs>
- `convergence`/`simple` 内置拼接与相位补偿：<https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/Classic/SharpWavtool.cs>
- 渲染分流（内置 vs 外部）：<https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/Classic/ClassicRenderer.cs>
- OpenUtau 内置 hifisampler 端口（先例）：<https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/Classic/HifisamplerResampler.cs>
- `.frq`/`.mrq` 格式与 `toneDiffFix/Stretch`：<https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/Classic/Frq.cs>
- subbank（prefix/suffix + 音域）配置：<https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/Classic/VoicebankConfig.cs>

> 说明：`web_search` 在本会话不可用（搜索端点鉴权 401），以上在线证据均通过 `web_fetch`
> 直接读取 OpenUtau master 源码得到；本仓库内证据均为 `--depth 1` 克隆后的实测 `file:line`。
