# API 契约 · svs/v1

`dev` 分支是 **Mureka-Sampler 的一个推理服务实现**。定位相同的另一个框架未来可能顶替它，
所以这里的契约描述的不是「我们怎么实现的」，而是**任何实现都必须满足的最小外部行为**。
只依赖本文档的调用方，应当能替换实现而不改代码。

> 目录
>
> 1. [设计原则](#1-设计原则)
> 2. [5 分钟上手](#2-5-分钟上手)
> 3. [C ABI](#3-c-abi)
> 4. [HTTP 层](#4-http-层)
> 5. [配置](#5-配置)
> 6. [请求](#6-请求)
> 7. [响应](#7-响应)
> 8. [可复现性](#8-可复现性)
> 9. [路径安全](#9-路径安全)
> 10. [并发与生命周期](#10-并发与生命周期)
> 11. [调用方不应依赖什么](#11-调用方不应依赖什么)
> 12. [顶替实现检查清单](#12-顶替实现检查清单)

---

## 1. 设计原则

1. **契约里不出现实现概念。** 没有 tensor、graph、GGUF、采样循环内部状态。只出现官方
   SoulX-Singer 的产物形态（音频 + 元数据 JSON）和物理量（采样数、毫秒）。
2. **C ABI 只传字符串。** 结构体布局一旦发布就不能改；JSON-in / JSON-out 让参数增长
   不需要升版。ABI 版本只为**函数集**变化而升。
3. **能力要能协商。** 调用方通过 `health` 得知对端支持哪些可选特性，再决定请求内容，
   而不是假设。
4. **可复现性要说得准确。** 噪声可以外部注入，但「同样输入 → 逐位相同输出」只在
   `deterministic: true` 下成立，见 [第 8 节](#8-可复现性)。

版本：`svs/v1`。主版本不兼容时返回 `415 unsupported_api`。

## 2. 5 分钟上手

```bash
# 构建（见 BUILD.md）
cmake -S . -B build/svs -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/svs -j

# 启动常驻服务（模型加载一次）
build/svs/svs_serve --model models/svs-f16.gguf \
    --phoneset <dir>/phone_set.json --root . --port 7701
```

```bash
curl http://127.0.0.1:7701/v1/health

curl -X POST http://127.0.0.1:7701/v1/synthesize \
  -H "Content-Type: application/json" -d '{
    "api": "svs/v1",
    "prompt": {"audio": "prompt_24k.wav", "meta": "prompt_meta.json"},
    "target": {"meta": "target_meta.json"},
    "params": {"steps": 32, "cfg": 3.0, "cache": true},
    "output": {"wav": "out.wav"}
  }'
```

进程内嵌（C ABI）的等价写法，例如 Python：

```python
import ctypes, json

dll = ctypes.CDLL("build/svs/svs_capi.dll")          # Linux: libsvs_capi.so
dll.svs_abi_version.restype = ctypes.c_uint32
assert dll.svs_abi_version() == 1

dll.svs_open.restype = ctypes.c_void_p
dll.svs_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
dll.svs_synthesize.restype = ctypes.c_void_p
dll.svs_synthesize.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
dll.svs_free_string.argtypes = [ctypes.c_void_p]

err = ctypes.c_void_p()
h = dll.svs_open(json.dumps({
    "model": "models/svs-f16.gguf",
    "phoneset": "<dir>/phone_set.json",
}).encode(), ctypes.byref(err))
assert h, ctypes.string_at(err.value)

out = dll.svs_synthesize(h, json.dumps({
    "api": "svs/v1",
    "prompt": {"audio": "prompt_24k.wav", "meta": "prompt_meta.json"},
    "target": {"meta": "target_meta.json"},
    "output": {"wav": "out.wav"},
}).encode())
result = json.loads(ctypes.string_at(out))
dll.svs_free_string(out)
print(result["result"]["frames"], result["result"]["wav"]["samples"])
```

## 3. C ABI

头文件 `include/svs_capi.h`，动态库 `svs_capi`。所有字符串为 UTF-8、NUL 结尾。

```c
#include <stdint.h>

#define SVS_ABI_VERSION 1

uint32_t svs_abi_version(void);                                  /* 编译进库的 ABI 版本 */
char *   svs_manifest(void);                                     /* 静态自述，JSON */
void *   svs_open(const char * config_json, char ** err);        /* 加载模型，失败 NULL */
void     svs_close(void * handle);                               /* 可传 NULL */
char *   svs_synthesize(void * handle, const char * request_json); /* 同步合成，返回 JSON */
void     svs_free_string(char * s);                              /* 释放本库返回的串 */
```

约定：

- **线程**：一个 handle 同时只能有一个 `svs_synthesize`（单 GPU 上下文）。多线程调用需
  自行串行化，或开多个 handle。
- **所有权**：`svs_synthesize` / `svs_manifest` 返回的串归库所有直到 `svs_free_string`。
  输入的 `request_json` / `config_json` 归调用方，库不保留指针。
- **异常**：不得跨越 ABI 边界抛出。失败也返回合法 JSON（`ok=false`）。
- **失败不返回 NULL**：`svs_synthesize` 只会在内存不足时返回 NULL。

## 4. HTTP 层

参考实现 `svs_serve`，默认 `127.0.0.1:7701`。HTTP 层是 C ABI 的薄包装：同一 JSON、同一语义。
**默认只绑回环地址**，因为请求里带文件路径。

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET`  | `/v1/health` | 服务状态、能力声明、ABI 版本 |
| `POST` | `/v1/synthesize` | 合成 |

其他路径 404。响应恒为 `application/json; charset=utf-8`。**未知字段一律忽略**（便于向前扩展）。

| HTTP | `error.code` | 触发 |
|---|---|---|
| 400 | `invalid_json` / `invalid_request` | 解析失败、缺必填字段、类型错 |
| 403 | `path_denied` | 路径越出 `root`（见第 9 节）|
| 404 | `not_found` | 路径不存在 |
| 413 | `payload_too_large` | 请求体超限 |
| 415 | `unsupported_api` | `api` 主版本不认识 |
| 422 | `unsupported_param` | 能力协商后仍给了不支持的可选参数 |
| 500 | `internal` | 合成失败 |
| 503 | `busy` | 队列满 |

`/v1/health` 示例：

```json
{
  "ok": true, "api": "svs/v1", "abi_version": 1, "status": "ready",
  "service": "mureka-sampler/svs", "backend": "Vulkan0",
  "deterministic": false, "allow_absolute": false, "root": "(cwd)",
  "uptime_s": 42.1, "requests": 3,
  "capabilities": {
    "cache": true, "noise_in": true, "mel_out": true,
    "skip_steps": true, "path_sandbox": true,
    "control": ["score", "melody"]
  }
}
```

## 5. 配置

`svs_open` 的 `config_json`，与 `svs_serve` 的启动参数等价。

| 字段 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `model` | string | 是 | — | GGUF 模型路径 |
| `phoneset` | string | 是 | — | `phone_set.json` |
| `backend` | string | 否 | `Vulkan0` | ggml 后端设备名 |
| `root` | string | 否 | 进程 cwd | 允许访问的根目录 |
| `allow_absolute` | bool | 否 | false | 是否接受绝对路径 |
| `deterministic` | bool | 否 | false | 逐位可复现（实现可用慢路径换取确定性）|
| `threads` | int | 否 | 1 | 并发合成数；>1 需实现声明支持 |

```json
{
  "model": "models/svs-f16.gguf",
  "phoneset": "phone_set.json",
  "root": "/data/svs",
  "deterministic": true
}
```

## 6. 请求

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

| 字段 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `api` | string | 是 | — | 必须为 `"svs/v1"` |
| `prompt.audio` | string | 是 | — | 参考音频。任意采样率/声道由实现转 24 kHz 单声道 |
| `prompt.meta` | string | 是 | — | 官方 prompt 元数据 JSON |
| `target.meta` | string | 是 | — | 官方 target 元数据 JSON |
| `params.steps` | int | 否 | 32 | 采样步数，≥1 |
| `params.cfg` | number | 否 | 3.0 | CFG 强度；≤0 关闭 |
| `params.control` | string | 否 | `"score"` | `"score"` 或 `"melody"` |
| `params.shift` | int | 否 | 0 | 音高平移（半音）|
| `params.skip_steps` | int | 否 | 0 | 跳过前 N 次模型评估（**实测有害**，保留仅为兼容）|
| `params.cache` | bool | 否 | false | DBCache 加速 |
| `params.cache_max_accum` | number | 否 | 0.10 | 缓存漂移上界，越大越快越糙 |
| `params.seed` | int | 否 | 2026 | 未给 `noise` 时的确定性噪声种子 |
| `noise.path` | string | 否 | — | 外部噪声，raw little-endian f32 行主序 `[frames,128]`（也接受 `.npy`）|
| `output.wav` | string | 是 | — | WAV 输出路径 |
| `output.mel` | string | 否 | — | 生成 mel，raw f32 行主序 `[frames,128]` |

**契约关键点**：请求里只有「文件 + 参数」。实现可以选择任何模型/后端/加速手段，只要输出满足
第 7 节。特别是 `cache` 是**建议**：实现可以忽略它（例如新框架自带更优加速）。

## 7. 响应

成功：

```json
{
  "ok": true,
  "api": "svs/v1",
  "result": {
    "wav":  { "path": "out.wav", "samples": 1222560, "sample_rate": 24000, "duration_s": 50.94 },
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

### 不变式（调用方可以依赖）

1. `result.frames.target` 等于官方 `DataProcessor` 在同一输入下给出的 `mel2note` 长度。
   注意它受 Python 版本影响：参考实现用朴素浮点累加（Python ≤ 3.11），**不是** 3.12+
   的补偿求和，两者在某些输入上差一帧。
2. `result.wav.samples` **恰好** `frames.target * 480`（hop = 480，iSTFT 用 `padding="same"`）。
3. `realtime_factor` = `(prompt 时长 + 输出时长) / 墙钟时长`，1.0 表示与音频等长。

前两条都是真实 bug 换来的（见 [NOTES.md](NOTES.md)「两个真 bug」），写进契约就成了永久回归项。
`accel` 是可选信息块，实现不提供加速时可整个省略。

## 8. 可复现性

| 条件 | 保证 |
|---|---|
| `deterministic: true` + 相同 `noise.path` + 相同参数 | **同一实现内逐位相同** |
| `deterministic: false`（默认）| 只保证数值等价，**不保证逐位** |
| 跨实现 | 永远不比逐位 |

默认路径走 tensor-core 矩阵乘，归约顺序会漂移。实测（同一进程、同一噪声）：

| 模式 | mel 逐位相同 | mel 余弦 | 波形余弦 |
|---|---|---|---|
| 默认 | 否 | 0.99999642 | 0.9716 |
| `deterministic: true` | **是** | 1.000000000 | 1.000000 |

跨进程更明显：4 步时默认模式两次运行 `max|diff| = 2.33`（波形余弦 0.9967），
而确定性模式逐位相同。

**判质量看 mel，不要看波形。** 上面同一对输出，mel 余弦 0.99999642、波形余弦 0.9716——
波形余弦对相位极敏感，一个千分位的谱漂移就能把它拉到 0.97。

## 9. 路径安全

请求携带文件路径，所以服务默认**只绑回环**且**只允许 `root` 下的相对路径**：

- 相对路径按 `root` 解析；解析后（含符号链接）必须仍在 `root` 内，否则 `403 path_denied`。
- 绝对路径仅当 `allow_absolute: true` 才接受。
- `output.*` 同样受限。父目录必须已存在，服务不递归创建。

这是契约的一部分而非实现细节：替换实现若放开限制，安全性就退化了。

## 10. 并发与生命周期

- `svs_synthesize` 是**串行**的：同一 handle 内排队，HTTP 层一次处理一个连接。
- 请求内不提供取消。超时由调用方断开连接处理。
- 模型只加载一次（常驻）。这是选常驻形态的原因：一次性进程每次要重付约 3.3 s
  （backend init 1.0 s + 模型加载 2.2 s）。

## 11. 调用方不应依赖什么

明确写出来，避免把实现细节固化进调用方：

- **不保证**任何具体耗时、命中率、显存占用——这些都是实现与硬件相关的建议值。
- **不保证** `accel` 字段存在，也不保证 `cache: true` 真的启用缓存。
- **不保证**默认模式的逐位可复现（见第 8 节）。
- **不保证**模型格式、后端、量化方式。请求里没有这些东西，正是为了允许替换。
- **不保证**错误信息文本；只依赖 `error.code`。
- **不保证**未知字段被拒绝——相反，未知字段一律忽略，这是向前兼容的前提。

## 12. 顶替实现检查清单

新的框架要顶替本实现，必须满足：

1. 导出第 3 节的 6 个符号，`svs_abi_version() == 1`。
2. 接受第 6 节的请求、产出第 7 节的响应，满足第 7 节的三条不变式。
3. 实现第 4 节的两个端点与错误码。
4. 遵守第 9 节的路径限制、第 10 节的串行语义。
5. 在 `deterministic: true` 下满足第 8 节的逐位要求（若声明支持该标志）。

不要求：相同的模型格式、相同的后端、相同的加速策略、相同的耗时、跨实现逐位相同的音频。

满足以上即可被 `tests/abi_smoke.py` 与 `tests/serve_check.py` 直接验证——这两个脚本只用
契约里的东西，不碰内部实现。

## 版本策略

- `svs/v1`：请求里的 `api` 字段。字段只增不删；语义变化才升主版本。
- `SVS_ABI_VERSION`：只在**函数集**变化时升。参数增减走 JSON，不动 ABI。
