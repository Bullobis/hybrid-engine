# 兼容性矩阵（v1.10.0）

这张表只写**已验证**与**已实现但未实测**两类状态，不含推测。

## 1. 平台 × 指令集（35B 内核 `runtime/csrc/q35moe_kernels.cpp`）

| 平台 / 架构 | 状态 | 内核路径 | 验证方式 |
|---|---|---|---|
| Linux x86-64 有 AVX-512 | 已验证 | AVX-512（含 VNNI q8）/ 32 列 fast32 | 本机 2 vCPU Xeon，真实 Qwen4 / Qwen3.5-35B 权重 |
| Linux x86-64 仅 AVX2+FMA | 已验证 | AVX2 手写路径 | `-march=x86-64-v3` 现场构建 + tiny 全模型 |
| Linux x86-64 无 AVX2/FMA | 已验证 | 标量通用路径 | `-mno-avx -mno-avx2 -mno-fma` 构建 + harness 对拍 numpy（`test_kernel_harness_x86_scalar`） |
| Linux aarch64（ARMv8/NEON） | 数值已验证；性能未测 | **NEON**（bf16 / int8 / gptq4 / delta_scan）；q8 走标量 | zig 交叉编译 + qemu-aarch64 对拍全部内核（`tests/test_compat.py`） |
| Linux aarch64 禁用 NEON | 数值已验证 | 标量通用路径 | 同上（`-DQ35MOE_NO_NEON`） |
| macOS（Apple Silicon，NEON） | 未实测 | NEON；`.dylib`；无 libomp 时自动去掉 `-fopenmp` | 代码路径已备，clang 系驱动经 zig c++ 验证构建标志 |
| Windows x64 / ARM64（MinGW / clang / MSVC） | 未实测 | 导出宏 `__declspec(dllexport)`、`.dll`、MSVC 命令模板、`<windows.h>` 守卫 | 仅代码层面；无 Windows 机器 |
| 无任何 C++ 编译器 | 已验证 | 纯 numpy 回退（`Kernels.backend == "numpy"`） | 现有 tiny 测试 `backend="numpy"` 参数化全过 |

构建探测顺序：`$HBE_CXX` → `g++` → `clang++` → `c++`（Windows 另含 `clang-cl`、`cl`）；每个编译器依次尝试
`-march=native -fopenmp` → `-march=native` → `-fopenmp` → 无。线程数通过库内导出函数
`q35moe_set_threads(int)` 设置（无 OpenMP 构建为 no-op，`q35moe_get_threads()==1`）。

## 2. 权重格式 × 运行时

| 权重布局 | qwen4moe（Qwen4-35B-A3B） | q35moe（Qwen3.5-35B-A3B） | 验证 |
|---|---|---|---|
| 路由专家 GPTQ int4（group 16/32/128 由 config 决定，`desc_act=false`），zoff 自动判别 | 支持 | 支持 | 真实权重 + tiny 夹具 |
| 路由专家 bf16 `weight`（未量化） | 支持（v1.10.0） | 支持（v1.10.0） | tiny 夹具改写为 bf16 专家，numpy/cpp 各跑一遍 |
| 稠密权重 bf16 | 支持（mmap 零拷贝 / q4·q8 打包） | 支持 | 真实权重 |
| 稠密权重 f32 / f16 | 支持（numpy 矩阵乘回退，v1.10.0） | 支持（v1.10.0） | 代码路径，无独立夹具 |
| PLE n-gram 表单文件或多分片 | 支持 | 不适用 | tiny（单文件）/ 真实（128 分片） |
| 张量前缀 `model.language_model.` | 支持 | 支持 | 真实权重 |
| 张量前缀 `model.` 或其他 | 支持（自动探测，v1.10.0） | 支持（v1.10.0） | tiny 改名夹具端到端 |
| AWQ / int8 GPTQ / GGUF / `desc_act=true` | 不支持，明确报错 | 不支持，明确报错 | — |

## 3. 调用方式

| 接口 | 引擎 | 状态 |
|---|---|---|
| `python3 -m runtime.qwen4moe.cli` / `runtime.q35moe.cli` | 35B 两个 | 已有 |
| `python3 -m runtime.serve --engine qwen4moe --model <dir>` | Qwen4-35B-A3B | v1.10.0；OpenAI `/v1/chat/completions`（含 SSE）、`/v1/models`、`/health`；tiny 模型 + 玩具 tokenizer 起真实 HTTP 服务验证 |
| `python3 -m runtime.serve --engine q35moe --model <dir>` | Qwen3.5-35B-A3B | 同上（共用 `MoEAdapter` 与 `_chat_moe`） |
| `--engine q35` | Qwen3.5-0.8B（文本+图像） | 已有，未改 |
| `--engine qwen2` | Qwen2.5-0.5B | 已有，未改 |

## 4. Python / 依赖

- Python ≥ 3.9（`from __future__ import annotations`；运行时无 3.10+ 专属语法），numpy ≥ 1.24；
  35B 运行时只依赖 numpy（CLI 聊天模板需要 `jinja2` 与 `tokenizers`，`serve` 同理）。
- 内核构建只需要任意 C++17 编译器；不需要 CMake、OpenMP 或任何第三方库。