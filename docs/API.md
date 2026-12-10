# API 契约 · svs/v1

本仓库的 `dev` 分支是 **Mureka-Sampler 的一个推理服务实现**。定位相同的另一个框架未来可能
顶替它，所以这里的契约设计目标不是「描述我们怎么实现的」，而是**任何实现都必须满足的最小
外部行为**。任何只依赖本文档的调用方，应当能替换实现而不改代码。

设计原则：

1. **契约里不出现实现概念**。没有 tensor、graph、GGUF、GGML 类型、采样循环内部状态。
   只出现官方 SoulX-Singer 的产物形态（音频 + 元数据 JSON）和物理量（采样数、毫秒）。
2. **C ABI 只传字符串**。结构体布局一旦发布就不能改；JSON-in / JSON-out 让参数增长不需要
   ABI 升版。ABI 版本只为「函数集」变化而升。
3. **能力要能协商**。调用方通过 `health` 得知对端支持哪些可选特性，再决定请求内容，
   而不是假设。
4. **可复现性要说得准确**。噪声可以外部注入；但「同样的噪声 + 同样参数给出同样的音频」
   只在 `deterministic: true` 下成立。默认模式走 tensor-core 矩阵乘，归约顺序不稳定，
   跨进程结果**不逐位相同**（实测：同一噪声两次运行 max|diff| 2.33，波形余弦 0.9967；
   开 `deterministic` 后两次运行逐位相同）。这条必须写清楚，否则调用方会写出靠哈希比对的
   错误逻辑。

版本：`svs/v1`。主版本不兼容时服务返回 `415 unsupported_api`。

---

## 1. C ABI

头文件 `include/svs_capi.h`，动态库 `svs_capi`。所有字符串为 UTF-8、NUL 结尾。

```c
#include <stdint.h>

#define SVS_ABI_VERSION 1

/* 返回编译进库的 ABI 版本。调用方先比这个再决定能否加载。 */
uint32_t svs_abi_version(void);

/* 静态自述：API 版本、能力、构建信息。JSON。返回内部分配，需 svs_free_string。 */
char * svs_manifest(void);

/* 打开一个服务实例（加载模型）。config_json 见第 3 节。失败返回 NULL 并写 err。 */
void * svs_open(const char * config_json, char ** err);

/* 释放实例。可传 NULL。 */
void svs_close(void * handle);

/* 同步合成一次。request_json 见第 4 节。返回 JSON 见第 5 节。
   返回串由库分配，调用方必须用 svs_free_string 释放。即使失败也返回 JSON（ok=false）。 */
char * svs_synthesize(void * handle, const char * request_json);

/* 释放本库返回的任意字符串。 */
void svs_free_string(char * s);
```

约定：

- **线程**：一个 handle 同时只能有一个 `svs_synthesize` 在跑（单 GPU 上下文）。多线程调用
  需自行串行化，或用多个 handle（除非实现声明支持并发）。
- **所有权**：`svs_synthesize` / `svs_manifest` 返回的串归库所有直到 `svs_free_string`。
  输入的 `request_json` / `config_json` 仍归调用方，库不保留指针。
- **异常**：不得跨越 ABI 边界抛出。实现内部异常必须转成 `ok=false` 的 JSON。

顶替实现只需导出这 6 个符号且行为一致；语言、框架、是否有 GPU 都不限。

---

## 2. HTTP 层

参考实现 `svs_serve`，监听 `--bind` / `--port`（默认 `127.0.0.1:7701`）。HTTP 层是 C ABI
的薄包装：同一 JSON、同一语义。**默认只绑回环地址**，因为请求里带文件路径。

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET`  | `/v1/health` | 服务与模型状态、能力声明 |
| `POST` | `/v1/synthesize` | 合成。请求/响应见第 4、5 节 |

其他路径 404。仅接受 `Content-Type: application/json`（`synthesize`）。响应恒为
`application/json; charset=utf-8`。未知字段一律**忽略**（便于向前扩展）。

错误响应 = 第 5 节的 `ok=false` 形态，HTTP 状态码按下表：

| HTTP | `error.code` | 触发 |
|---|---|---|
| 400 | `invalid_json` / `invalid_request` | 解析失败、缺必填字段、类型错 |
| 404 | `not_found` | 路径不存在 |
| 403 | `path_denied` | 路径越出 `--root`（见第 6 节） |
| 415 | `unsupported_api` | `api` 主版本不认识 |
| 422 | `unsupported_param` | 能力协商后仍给了不支持的可选参数 |
| 500 | `internal` | 合成失败 |
| 503 | `busy` | 队列满（见第 7 节） |

---

## 3. 配置（`svs_open` 的 `config_json`，与服务端启动参数等价）

```json
{
  "model":      "models/svs-f16.gguf",
  "phoneset":   "phone_set.json",
  "backend":    "Vulkan0",
  "root":       "/data/svs",          // 允许访问的根目录，缺省 = 进程 cwd
  "allow_absolute": false,            // 是否接受绝对路径
  "threads":    1,                    // 并发合成数；>1 需实现声明支持
  "deterministic": false               // true = 逐位可复现（实现可用慢路径换取确定性）
}
```

必填：`model`、`phoneset`。其余有默认值。

---

## 4. 请求（`POST /v1/synthesize`）

```json
{
  "api": "svs/v1",
  "prompt": {
    "audio": "zh_prompt_24k.wav",
    "meta":  "zh_prompt.json"
  },
  "target": {
    "meta":  "music.json"
  },
  "params": {
    "steps": 32,
    "cfg": 3.0,
    "control": "score",
    "shift": 0,
    "skip_steps": 0,
    "cache": true,
    "cache_max_accum": 0.10
  },
  "noise":  { "path": "noise.f32" },
  "output": { "wav": "out.wav", "mel": "out.f32" }
}
```

### 字段

| 字段 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `api` | string | 是 | — | 必须为 `"svs/v1"` |
| `prompt.audio` | string | 是 | — | 参考音频。任意采样率/声道由实现负责转 24 kHz 单声道 |
| `prompt.meta` | string | 是 | — | 官方 prompt 元数据 JSON（含 `duration`/`phoneme`/`note_pitch`/`note_type`/`time`） |
| `target.meta` | string | 是 | — | 官方 target 元数据 JSON。**`f0` 由实现自行从音频/元数据推导** |
| `params.steps` | int | 否 | 32 | 采样步数，≥1 |
| `params.cfg` | number | 否 | 3.0 | CFG 强度；≤0 表示关闭 |
| `params.control` | string | 否 | `"score"` | `"score"` 或 `"melody"` |
| `params.shift` | int | 否 | 0 | 音高平移（半音） |
| `params.skip_steps` | int | 否 | 0 | 跳过前 N 次模型评估（**实测有害，见 NOTES，保留仅为兼容**） |
| `params.cache` | bool | 否 | false | DBCache 加速 |
| `params.cache_max_accum` | number | 否 | 0.10 | 缓存漂移上界，越大越快越糙 |
| `noise.path` | string | 否 | — | 外部噪声，raw little-endian f32，行主序 `[frames,128]`（也可接受 `.npy`）。给定时配合 `deterministic` 完全可复现 |
| `output.wav` | string | 是 | — | PCM/F32 WAV 输出路径 |
| `output.mel` | string | 否 | — | 生成 mel，raw f32 行主序 `[frames,128]` |

**契约关键点**：请求里只有「文件 + 参数」。一个实现可以选择任何模型/后端/加速手段，只要
输出满足第 5 节。特别是 `cache` 是**建议**：实现可以忽略它（例如新框架自带更优的加速），
调用方不得依赖命中率或耗时。

---

## 5. 响应

成功：

```json
{
  "ok": true,
  "api": "svs/v1",
  "result": {
    "wav":  { "path": "out.wav", "samples": 1222560, "sample_rate": 24000, "duration_s": 50.940 },
    "mel":  { "path": "out.f32", "frames": 2547, "dims": 128 },
    "frames": { "prompt": 321, "target": 2547 },
    "timings_ms": { "conditioning": 95.2, "denoise": 8009.0, "vocoder": 280.0, "total": 8390.0 },
    "accel": { "cache": { "enabled": true, "full_steps": 13, "cached_steps": 19, "hit_rate": 0.594 } },
    "realtime_factor": 7.92
  }
}
```

失败：

```json
{ "ok": false, "error": { "code": "invalid_request", "message": "prompt.audio is required" } }
```

不变式（调用方可以依赖）：

- `result.frames.target` 必须等于官方 `DataProcessor` 在同输入下给出的 `mel2note` 长度
  （当前参考环境：Python 3.10 + torch 2.12）。这条曾经出过 bug，见 NOTES「两个真 bug」。
- `result.wav.samples` 必须**恰好** `frames.target * 480`（hop = 480，iSTFT 用
  `padding="same"`）。这条也曾出过 bug。
- `realtime_factor` = `(prompt 时长 + 输出时长) / 墙钟时长`，即 1.0 表示与音频等长。
- `accel` 是可选信息块；实现不提供加速时可以整个省略或置 `null`。

---

## 6. 路径安全

请求携带文件路径，服务默认**只绑回环**并且**只允许 `root` 下的相对路径**：

- 相对路径按 `root` 解析；解析后必须仍在 `root` 内（含符号链接解析）否则 `403 path_denied`。
- 绝对路径仅当 `allow_absolute=true` 才接受。
- `output.*` 同样受限。父目录必须已存在，服务不递归创建。

这条是契约的一部分而不是实现细节：替换实现如果放开限制，安全性就退化了。

---

## 7. 并发与生命周期

- `svs_synthesize` 是**串行**的：同一 handle 内排队。HTTP 层队列上限默认 8，超出返回
  `503 busy`，调用方应退避重试。
- 请求内不提供取消。超时由调用方断开连接处理；实现可在检测到断开后放弃本轮。
- 模型只加载一次（常驻）。这是选用常驻形态的原因：一次性进程每次要重付约 3.3 s
  （backend 1.0 s + 模型 2.2 s）。

---

## 8. 顶替实现检查清单

一个新的框架要顶替本实现，必须满足：

1. 导出第 1 节的 6 个符号，`svs_abi_version() == 1`。
2. 接受第 4 节的请求，产出第 5 节的响应，满足第 5 节的三条不变式。
3. 实现第 2 节的两个端点与错误码。
4. 遵守第 6 节的路径限制、第 7 节的串行语义。

不要求：相同的模型格式、相同的后端、相同的加速策略、相同的耗时、逐位相同的音频。

### 关于可复现性的准确表述

- `deterministic: true` + 相同 `noise.path` + 相同参数 ⇒ **同一实现内逐位相同**。
  这是可以依赖的，用于回归测试和缓存。
- `deterministic: false`（默认）⇒ 只保证数值等价，**不保证逐位**。tensor-core 归约顺序
  会漂移，实测同一噪声两次运行的 max|diff| 可达 2.33、波形余弦 0.9967。
- 跨实现永远不比逐位。
