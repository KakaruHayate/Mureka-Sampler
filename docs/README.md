# 文档索引

| 文档 | 读者 | 内容 |
|---|---|---|
| [../README.md](../README.md) | 所有人 | 项目定位、快速开始、状态、已知限制 |
| [BUILD.md](BUILD.md) | 要构建/打包的人 | 依赖、Windows/Linux 构建、CMake 选项、CI、常见问题 |
| [API.md](API.md) | 集成方 | `svs/v1` 契约：C ABI、HTTP、JSON schema、可复现性、顶替检查清单 |
| [BENCHMARK.md](BENCHMARK.md) | 评估性能的人 | 与 PyTorch 的端到端对比、分阶段耗时、算子级归因、VkFFT 结论 |
| [NOTES.md](NOTES.md) | 要改实现的人 | 工程日志：每步为什么这么做、踩过的坑、验证方法 |
| [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) | 法务/合规 | vendored 组件的许可 |

## 建议阅读顺序

- **只想跑起来**：README → BUILD → API 第 2 节
- **要集成到别的系统**：API 全文（尤其第 8、11、12 节），然后跑 `tests/abi_smoke.py`
- **要接手改代码**：README → NOTES（先看「两个真 bug」与「确定性」两节）→ BENCHMARK
- **只是想知道快多少**：BENCHMARK

## 文档约定

- **数字都带条件**。耗时、余弦、命中率都依赖硬件、步数、prompt 长度；BENCHMARK 里
  每张表都标了口径，跨表数字不可直接互比。
- **过时结论就地标注，不删**。工程日志按时间累积，早期结论可能是错的——被推翻的结论
  保留原文并注明「已修正」，这样后来的人能看到弯路，而不是重走一遍。
- **区分「数值指标」与「感知指标」**。波形余弦对相位极敏感，不能当听感判据；
  要判质量看相位无关的 log-mel 余弦或 mel 余弦。详见 BENCHMARK 的
  「修正后的 DBCache 指标」。
