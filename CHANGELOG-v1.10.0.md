# v1.10.0 — 兼容性：ARM64 NEON 内核、跨平台按需构建、权重布局/格式自适应、35B 引擎接入 OpenAI 接口

目标：让同一套 35B 运行时在更多机器、更多模型导出格式、更多调用方式下直接可用，同时不牺牲已有路径。

## 1. 跨平台内核构建（`runtime/q35moe/kernels.py`、`runtime/csrc/q35moe_kernels.cpp`）

- **不再写死 `g++ -march=native -fopenmp`**：按 `$HBE_CXX` → `g++` → `clang++` → `c++`
  （Windows 另含 `clang-cl`、`cl`）的顺序探测编译器；每个编译器依次尝试四组标志：
  `-march=native -fopenmp` → `-march=native` → `-fopenmp` → 纯 `-O3 -shared -fPIC`。
  没有 OpenMP（macOS clang 无 libomp、MSVC）时仍能编出可用的单线程库；编译产物后缀按平台
  取 `.so` / `.dylib` / `.dll`；全部失败时 `LAST_BUILD_ERROR` 保留最后一次编译器报错，运行时自动回退 numpy。
- **线程数设置改走库内导出函数** `q35moe_set_threads(int)` / `q35moe_get_threads()`（内部
  `#ifdef _OPENMP` 调 `omp_set_num_threads`），不再从 Python 猜 `libgomp.so.1` / `libomp.dylib` 的名字。
  旧名字回退仍保留。
- **Windows 导出**：`Q35MOE_API` 宏（`__declspec(dllexport)`）标在所有 15 个导出函数上；去掉对
  `<unistd.h>` 的硬包含（`_WIN32` 改含 `<windows.h>`）；MSVC 风格驱动的 `/O2 /std:c++17 /LD /Fe:`
  命令由构建器生成（**未在真实 Windows 机器上验证**，仅 Linux 上以 clang 系驱动 zig c++ 验证了非 g++ 路径）。
- 构建临时文件放在目标库同目录，`os.replace` 跨文件系统失败时退回复制。

## 2. ARM64 NEON 内核（`runtime/csrc/q35moe_kernels.cpp`）

新增 `Q35MOE_NEON` 后端（`__aarch64__` / `_M_ARM64` / `__ARM_NEON`，可用 `-DQ35MOE_NO_NEON` 关闭）：

| 内核 | NEON 实现 |
|---|---|
| `q35moe_bf16_gemv` | bf16→f32（左移 16）后 2 条 4-lane FMA 链 |
| `q35moe_int8_gemv` | `vmovl_s8` → `vcvtq_f32_s32`，2 条 FMA 链 |
| `q35moe_gptq4_gemv` | 每次 16 输出列、4 条累加链；nibble 解码 `(v >> 4j) & 0xF` → `vcvtq_f32_u32` → `vfmaq`；epilogue 用 `vcvt_f32_f16` 转 fp16 scale |
| `q35moe_delta_scan` | 4-lane 向量化（V 非 4 倍数带标量尾） |

`q35moe_has_neon()` 导出；`Kernels.isa` 报告 `avx512` / `avx2` / `neon` / `scalar` / `numpy`。
`q35moe_gptq4_gemv_q8` 在 ARM 上仍走标量通用路径（结果正确，速度不如 x86 VNNI 路径，未另写 NEON 版本）。

**验证方式（无真实 ARM 机器）**：用 `zig c++ -target aarch64-linux-musl -static` 交叉编译
`tests/csrc/kernels_harness.cpp` + 内核（NEON 版与 `-DQ35MOE_NO_NEON` 标量版），在 `qemu-aarch64-static`
下运行，全部内核输出与 numpy 参考对拍（bf16/int8/gptq4/q8/delta/silu/add_scaled），rel ≤ 3e-7（q8 为
int8 激活噪声量级），NEON 与标量版一致（相对差 <1e-5）。测试 `tests/test_compat.py::test_arm64_neon_kernels_under_qemu`
在装有 `ziglang` 与 `qemu-aarch64(-static)` 时自动运行，否则 skip。**未测 ARM 上的性能**，也未在
Apple Silicon / Windows on ARM 上实测（只确认了代码路径会走 NEON）。

## 3. 权重与模型格式自适应（`runtime/q35moe/{ckpt,model}.py`、`runtime/qwen4moe/model.py`）

- **张量名前缀自动探测**：`SafetensorsDir.detect_prefix(marker)` 在 header 表中定位
  `layers.0.mlp.experts.0.gate_proj.` 之前的前缀，`model.language_model.`、`model.` 或无前缀的
  重导出/改名 checkpoint 都能加载（原先写死 `model.language_model.`）。
- **bf16（未量化）路由专家回退**：专家目录下若没有 `qweight/qzeros/scales` 而有 `weight`，自动按
  bf16 专家运行（`expert_fmt="bf16"`，走 `bf16_gemv`，预读改预取 `weight`，跳过 GPTQ `g_idx`/zoff 检查）。
  qwen4moe 与 q35moe 两个运行时都支持。速度远低于 int4 专家（无量化压缩），但形状/加载/前向正确。
- **稠密权重 f32/f16 回退**：`_lin` 遇到非 bf16 的 f32/f16 权重时用 numpy 矩阵乘，不再直接抛错。
- 专家格式/量化配置不满足时给出明确报错（缺权重时说明期望哪些张量；仅支持 4-bit GPTQ、`desc_act=false`）。

## 4. OpenAI 兼容服务接入 35B 引擎（`runtime/serve.py`）

- `--engine qwen4moe --model <HF checkpoint dir>` 与 `--engine q35moe --model <dir>`；`--engine auto`
  按目录名识别；新增 `--act8`、`--mtp D`、`--packed`、`--no-prefetch` 透传。
- `MoEAdapter` 把 `Qwen4MoeChat` / `Q35MoeChat` 适配成与 qwen2 引擎相同的 `generate(ids, ...)` 接口：
  模板渲染、贪心/温度/top-k/top-p、repetition_penalty、stop 字符串、`stream` SSE（逐 token）、
  `stream_options.include_usage`、`usage` 与 `_engine`（tok/s、prefill、backend）。不支持的多模态图片输入
  会被模板拒绝并返回 400。
- 测试：`test_compat.py::test_moe_adapter_generate_and_http` 用 tiny Qwen4 模型 + 玩具 tokenizer 起真实
  HTTP 服务验证非流式与 SSE。

## 测试与实测

- `python3 -m pytest tests/test_qwen4moe.py tests/test_q35moe.py tests/test_q35.py tests/test_serve.py tests/test_compat.py -q`：
  **55 passed, 2 skipped**（skip 为需真实权重的用例）；新增 `tests/test_compat.py` 8 项（前缀改名、bf16 专家
  ×numpy/cpp、四档构建标志、zig 驱动构建、原生夹具、qemu ARM64 NEON/标量对拍、MoEAdapter + HTTP/SSE）。
  `pyflakes` 无告警。
- 真实权重冒烟（2 vCPU / 4 GB 共享 VM，本机 load 高，耗时仅供参考）：
  - Qwen4-35B-A3B `The capital of France is` `--raw -n 3` → ` Paris, and`；load 1.15 s，prefill 34.1 s，
    3 tok 41.3 s；`isa=avx512 experts=gptq4 zoff=1`（与前版一致）。
  - Qwen3.5-35B-A3B `--raw -n 3` → ` Paris.`；load 0.98 s，prefill 35.7 s，3 tok 19.8 s。

## 已知限制

- Windows（MSVC/MinGW）构建命令与导出宏已写好，但没有 Windows 机器实测；macOS（Apple clang 无 libomp、
  `.dylib`）同样未实测，只验证了 clang 系驱动（zig c++）的构建路径与 ARM64 代码本身。
- ARM64 只在 qemu 上验证了数值正确性，未测性能，也未在 Apple Silicon / Windows on ARM 上跑过。
- bf16 专家没有量化，35B 模型用它需要约 60+ GB 内存/磁盘，仅作为格式兼容回退。
- 仅支持 4-bit GPTQ（`desc_act=false`）与 bf16 两类专家；AWQ、int8 GPTQ、GGUF 未支持。
- 服务层仍然一次只处理一个请求（单锁、单份 KV 状态）。