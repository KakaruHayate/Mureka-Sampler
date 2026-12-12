# 文档索引

| 文档 | 读者 | 内容 |
|---|---|---|
| [../README.md](../README.md) | 所有人 | 项目定位、快速开始、状态、已知限制 |
| [BUILD.md](BUILD.md) | 要构建/打包的人 | 依赖、Windows/Linux 构建、CMake 选项、CI、常见问题 |
| [API.md](API.md) | 集成方 | `svs/v1` 契约：C ABI、HTTP、JSON schema、可复现性、顶替检查清单 |
| [BENCHMARK.md](BENCHMARK.md) | 评估性能的人 | 与 PyTorch 的端到端对比、分阶段耗时、算子级归因、VkFFT 结论 |
| [NOTES.md](NOTES.md) | 要改实现的人 | 工程日志：每步为什么这么做、踩过的坑、验证方法 |
| [phase2/DESIGN.md](phase2/DESIGN.md) | 要做采样器的人 | **第二阶段设计**：把零样本 SVS 做成 UTAU/OpenUtau 采样器（架构、映射、prompt 策略、路线图）|
| [phase2/EXPERIMENTS.md](phase2/EXPERIMENTS.md) | 要评估参考音频的人 | 参考音频策略与 score/melody 模式对照实验、听感包、复现命令 |
| [phase2/research-openutau.md](phase2/research-openutau.md) | 接入 OpenUtau 的人 | OpenUtau 渲染管线、`IRenderer` 最小实现、接入方案对比（源码级证据）|
| [phase2/research-hifisampler.md](phase2/research-hifisampler.md) | 想理解"和传统采样器的区别"的人 | UTAU resampler/wavtool 协议、hifisampler melos 整句化、设计约束 |
| [phase2/research-landscape.md](phase2/research-landscape.md) | 关心后端替换/prompt 工程的人 | mureka-synth 公开信息、SoulX 论文、prompt 工程最佳实践 |
| [phase2/voicebank-inventory.md](phase2/voicebank-inventory.md) | 处理音源的人 | 中文 CVVC 音源清单、oto 取段公式、SoulX 音素映射、音源许可 |
| [phase2/svs-meta-format.md](phase2/svs-meta-format.md) | 生成 meta 的人 | SoulX metadata 语义、mel2note 规则、note_type、坑清单 |
| [phase2/FLOW.md](phase2/FLOW.md) | 想一眼看懂整条链路的人 | **总流程图**（OpenUtau → 采样器 → ggml SoulX-Singer）：ASCII + Mermaid 两版，配 [`flow.svg`](phase2/flow.svg) 图形版与每步的契约表 |
| [phase2/linguistic-verification.md](phase2/linguistic-verification.md) | 要确认"这几种语言到底行不行"的人 | **语言学验证结果**：9 项数据层检查（token/G2P/meta/往返/多音字/粤语/英语/缺口）+ 4 组模型层实验（声调、重音、粤英端到端、note_type A/B），含噪声底对照 |
| [phase2/linguistic-info.md](phase2/linguistic-info.md) | 要改采样器信息流的人 | **语言学信息通道研究**：模型需要的音素/时长/F0 分别从 UTAU 协议的哪个字段来、缺什么、怎么补（`src-*` 反查、声调层、音符边界），以及备选通道评估 |
| [phase2/phonemizer-audit.md](phase2/phonemizer-audit.md) | 决定支持哪些语言/音素器的人 | **音素器审计（中/英/粤/日，仅 UTAU）**：17 个音素器的 alias 形态、音源额外文件、G2P 依赖、每音段数，以及和 SoulX/mureka-synth token 集的缺口 |
| [phase2/p0-protocol.md](phase2/p0-protocol.md) | 要跑/改采样器的人 | **P0 外部 resampler/wavtool 原型**：协议解析、temp.bat 乐句识别、V6 prompt→target→切片、缓存、OpenUtau 部署与限制 |
| [phase2/jp-song-pipeline.md](phase2/jp-song-pipeline.md) | 想用日文音源/日文歌的人 | **日文支线**：官方转录流程（分离→F0→VAD→ROSVOT）+ whisper 歌词、mora→ARPAbet 近似、日文连続音 prompt、可懂度实测与限制 |
| [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) | 法务/合规 | vendored 组件的许可 |

## 建议阅读顺序

- **只想跑起来**：README → BUILD → API 第 2 节
- **要集成到别的系统**：API 全文（尤其第 8、11、12 节），然后跑 `tests/abi_smoke.py`
- **要接手改代码**：README → NOTES（先看「两个真 bug」与「确定性」两节）→ BENCHMARK
- **要做采样器/接 OpenUtau**：phase2/DESIGN → phase2/EXPERIMENTS → phase2/research-openutau
- **只是想知道快多少**：BENCHMARK

## 文档约定

- **数字都带条件**。耗时、余弦、命中率都依赖硬件、步数、prompt 长度；BENCHMARK 里
  每张表都标了口径，跨表数字不可直接互比。
- **过时结论就地标注，不删**。工程日志按时间累积，早期结论可能是错的——被推翻的结论
  保留原文并注明「已修正」，这样后来的人能看到弯路，而不是重走一遍。
- **区分「数值指标」与「感知指标」**。波形余弦对相位极敏感，不能当听感判据；
  要判质量看相位无关的 log-mel 余弦或 mel 余弦。详见 BENCHMARK 的
  「修正后的 DBCache 指标」。
