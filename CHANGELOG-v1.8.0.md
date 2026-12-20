# v1.8.0 — 手写 AVX2+FMA 内核、32 列双累加链 Q4 GEMV、MoE 专家后台预读

目标：在没有 AVX-512 的普通家用 CPU 上把上一轮测出的“专家 GEMV 只有 AVX-512 一半吞吐”补上，
并给按需 mmap 的专家权重加上异步预读。参考实现来自 llama.cpp `ggml/src/ggml-cpu/arch/x86/quants.c`
（AVX2 nibble 拆分 + FMA 内积）与 MNN `source/backend/cpu/x86_x64/avx/`（int4/int8 打包矩阵乘）。

## 新增 / 改动

- `runtime/csrc/q35moe_kernels.cpp`
  - **AVX2+FMA 路径**（`__AVX2__ && __FMA__` 且无 `__AVX512F__` 时编译）：`gptq4_gemv`（主循环 + 组尾
    scale/zero 收尾）、`bf16_gemv`、`int8_gemv`、`delta_scan`（V 非 8 倍数时带标量尾）。新增
    `q35moe_has_avx2()`。
  - **q4 GEMV 主循环改 32 输出列/步、多条独立 FMA 链**：AVX-512 两链（a0/a1，各 16 列）、AVX2 四链
    （a0..a3，各 8 列）+ 16/8 列尾巴；x[k] 广播只做一次被所有链复用。原先单链 8 条串行 FMA 受 4 周期
    延迟限制（约 4 MAC/cycle），改后 AVX2 也接近满吞吐。
  - **32 列融合快路径 `gptq4_gemv_t_range_fast32`**：当输出块宽是 32 的倍数、group 数 ≤ 4096 时，
    外层按 32 列步进，把 32 个累加器一直留在寄存器里（AVX-512 用 2 个 `__m512`，AVX2 用 4 个 `__m256`），
    遍历全部 group 后才写回 `y`，去掉了每步 `acc[]` 数组的读改写；`Σx` 按 group 预计算复用。
    条件不满足时回退通用路径。
  - **后台预读**：`q35moe_prefetch_range/clear/flush` —— 一个 detached 工作线程逐页触达（把缺页从主线程
    挪到后台，页表共享因此主线程随后访问不再缺页）。最初用 `MADV_WILLNEED`，但实测该内核上对 200 MB
    范围是同步阻塞约 1.1 s，改为线程触达；又加了“每层清空待做队列”，避免慢盘积压陈旧范围。
  - 构建参数加 `-pthread`。
- `runtime/q35moe/kernels.py`
  - `lib_has_avx2` / `Kernels.avx2`；`Kernels.prefetch/clear_prefetch/flush_prefetch`；
    `HBE_Q35MOE_KERNEL_SO` 环境变量可加载指定 `.so`（用于在 AVX-512 主机上测 AVX2 构建）。
- `runtime/qwen4moe/model.py`、`runtime/qwen4moe/cli.py`、`runtime/q35moe/model.py`、`runtime/q35moe/cli.py`
  - 路由 top-k 提前到共享专家之前计算，`_prefetch_experts()` 在每层开头把本层选中的专家的
    `qweight/qzeros/scales` 入队预读；`prefetch=True` 默认开，`--no-prefetch` 关闭；verbose 打印
    `avx2=… prefetch=…`。
- `tests/test_qwen4moe.py`：新增 `test_avx2_build_and_prefetch` —— 用 `g++ -march=x86-64-v3` 现场构建
  无 AVX-512F 的库并在子进程里跑 tiny 全模型（断言 `avx512 is False and avx2 is True`、logits 与
  transformers 参考 max|d|<1e-4、top-1 全一致），同时冒烟 `prefetch/clear/flush`。

## 实测（2 vCPU Xeon 8457C AVX-512 / 4 GB / 无 GPU / 105 MB/s 盘）

单次 `q35moe_gptq4_gemv`（GPTQ int4, group 32, zoff=1）吞吐（1T → 2T；共享 VM，多轮间有 ±20% 噪声）：

| shape | AVX-512 构建（当前） | AVX2-only 构建（`-march=x86-64-v3`，当前） |
|---|---|---|
| 专家 gate `K=2048,N=512` | 6.47 → 11.72 GB/s | 6.67 → 11.86 GB/s |
| 中等 `K=2048,N=8192` | 3.96 → 7.53 GB/s | 3.58 → 6.78 GB/s |
| 输出层 `K=2048,N=248320`（1.0 GB 未打包，打包 q4 约 0.3 GB） | 2.77 → 5.28 GB/s（106 → 56 ms） | 2.36 → 4.98 GB/s（125 → 59 ms） |

（AVX2 手写路径相对旧的标量+自动向量化回退：专家矩阵 1T 3.49 → 6.67 GB/s，lm_head 2T 4.71 → 4.98 GB/s。）

真实 Qwen4-35B-A3B（稠密 q4 g32 打包 1.3 GB，`--raw -n 6`，prompt `The capital of France is`）：

| 构建 | 输出 | prefill 5 tok | decode 6 tok | VmHWM |
|---|---|---|---|---|
| 默认（AVX-512，prefetch 开） | ` Paris, and the capital of` | 12.0–17.6 s | 8.5–14.4 s（0.42–0.71 tok/s） | ~3.0 GB |
| AVX2-only，prefetch 开 | ` Paris, and the capital of` | 34.6 s（单次冷/噪声态） | 11.5 s（0.52 tok/s） | ~3.3 GB |

（该 VM 为共享宿主，load average 持续 1–2.6，单次测量抖动大；两种构建输出逐 token 一致。
v1.7.0 同条件基线为 prefill 19.7 s、decode 11.1 s = 0.54 tok/s。）

清页缓存（`posix_fadvise(DONTNEED)`）后 8 token decode 对比（4 GB 机器，2 核）：

| 预读 | 每 token（s，取 8 次均值） | 备注 |
|---|---|---|
| 关 | 2.19 s | 冷缓存首 token 3.8 s，随后降到 1.5–2.0 s |
| 开（每层清空队列） | 2.16 s | 冷首 token 3.6 s，大缺页数 5676 vs 6235；在 2 核 4 GB 机器上基本中性 |

说明：4 GB 机器上 decode 的平均墙钟约一半花在等专家页从限速盘读入（CPU 约 0.9–1.1 s/token），
2 核同时被预读线程与计算线程争用，因此预读在此环境只体现为“不亏”；在核数 ≥4、内存 ≥16 GB 的机器上
预读线程可用空闲核，受益以缺页减少为主。预读默认开启，可用 `--no-prefetch` 或 `prefetch=False` 关闭。
小于 64 KiB 的张量不送入预读队列（避免后台线程碰短命堆内存，也省掉无意义的入队开销）。

## 测试

`tests/test_qwen4moe.py` 10 项（9 通过 + 1 真实权重 skip，设 `QWEN4MOE_DIR` 后全过），
`tests/test_q35moe.py` + `tests/test_q35.py` 合计 32 passed, 2 skipped；AVX-512 与 AVX2-only 两套库
各连跑两轮均通过；`pyflakes` 无告警。调试中发现并修复了 `gptq4_gemv_t_range_fast32` 未先清零输出
`y`（旧通用路径会先清零，快路径直接累加，导致 `np.empty` 残留值被叠加）的正确性 bug。

## 已知限制

- AVX2 路径要求 FMA（Haswell 之后的所有 x86，含 Gracemont E-core）；更老的 CPU 仍走标量路径。
- AVX2 是纯浮点 FMA 路径，没有像 llama.cpp 的 `Q4_0 × Q8_0` 那样把激活量化成 int8 用 `vpmaddubsw`，
  因此仍受 FP 端口限制；想再提速需要改数值口径（激活 int8 量化），未做。
- 预读只在单机 mmap 权重上实测；受益大小依赖盘速与内存容量，未在 16 GB/NVMe 机器上验证。