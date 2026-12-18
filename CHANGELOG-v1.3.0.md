# v1.3.0 — 原生 AVX-512 C 内核：读出量从 2.0 GB 降到 761 MB

v1.2.0 修掉 float64 泄漏后，numpy 路径已经贴在这台机器的 DRAM 带宽上限（2.0 GB/token ÷
68 ms ≈ 29 GB/s）。要继续快，只能**少读字节**，而不是继续优化 BLAS。

这一版加了可选的 C 内核后端（`runtime/csrc/hbe_fast.c` + `runtime/fastgemv.py`），由 ctypes 加载、
首次使用时用 `gcc -O3 -march=native -fopenmp -shared -fPIC` 自动编译（无编译器 / 编译失败时
自动退回 numpy 路径，什么都不坏）：`--backend auto|numpy|fast`，`auto` 为有 gcc 即用。

## 做了什么

- **`hbe_qgemm`**：直接吃容器里的 int8 码本 `q[i,j]` 和每 (行, 16/32 列块) 的 `s,z`，
  在寄存器里做 `w = q*s + z` 再与 fp32 激活做 FMA（AVX-512，2 行展开，2 线程单并行区 +
  barrier 归约）。24 层从「1.46 GB 常驻 fp32」变成「391 MB 码本 + 98 MB scale/zero 常驻」。
- **`hbe_head_f16`**：tied lm_head 直接读 f16 嵌入表（272 MB，bf16→f16 无损），不再物化
  544 MB 的 fp32 头。4 个累加器隐藏 FMA 延迟；T>1 时两 token 共享一次权重加载。
- **`runtime/fastgemv.py`**：`FastQwen2(Qwen2)` 复用同一套 `generate()` / `KVCache` /
  `ContextLengthError`，只把 7 个线性层与 lm_head 换成 C 调用；`chat.py` / `serve.py` 加
  `--backend`、`--threads`。
- **数值等价**：反量化公式与 numpy 路径完全一致（`q*s+z`，fp32 激活），只差求和顺序——
  四个 prompt 与 HF 的 logits 对照表不变（argmax 3/3，max 0.45/0.45/0.49），与 numpy 路径的
  logits 最大差 **4.8e-5**，贪心输出逐 token 相同。
- **测试 25 → 31 条**（`tests/test_fast.py`：T=1/批量小矩阵 vs numpy 参考、head f16 vs numpy、
  真实模型 greedy 与 numpy 完全一致 + ContextLengthError、无源码时 load() 软失败回退 numpy）。

## 实测（2 核 / 4 GB / 无 GPU；同一台机器）

| 指标 | numpy（v1.2.0） | **C 内核（v1.3.0）** | 变化 |
|---|---|---|---|
| 单 token 解码 | ~68 ms | **~45 ms** | 1.5× |
| 对话吞吐 | 14–16 tok/s | **~22 tok/s** | 1.5× |
| 30-token prefill（冷启动首轮） | 1.7–2.5 s | **0.27 s** | 6–9× |
| 模型加载（热页缓存） | ~1.8 s | **~0.4 s**（首次含 gcc 编译 ~6 s） | 4× |
| 常驻内存 RSS | ~2.3 GB | **~760 MB** | 3× 更省 |
| 每 token 权重读量 | 2.0 GB | **761 MB**（391 码本 + 98 scale/zero + 272 f16 头） | 2.6× |

补一句诚实的：这台共享云主机有背景噪声，个别时段的 decode 会从 45 ms 漂到 55–60 ms
（16–17 tok/s）；上表是稳定段的中位数（40 步采样：min 44.4 / median 45.5 / p75 45.9 ms）。

## 为什么只能到 1.5×：带宽剖面

| 段 | 读量 | 实测 | 有效带宽 |
|---|---|---|---|
| 24 层 q/k/v/o + gate/up/down | 490 MB | ~29 ms | ~17 GB/s |
| lm_head（f16） | 272 MB | 12.1 ms | 22 GB/s |
| attention / RoPE / RMSNorm（numpy） | — | ~2.5 ms | — |

一台 2 vCPU 的机器 2 线程 `copy` 实测 ~24 GB/s、单线程流读 ~10 GB/s（`np.sum` 9.7 GB/s）：
内核已经贴着带宽上限跑，再往下只能改量化位宽（会动精度，这一版不做）。

## 试过并否决

- **四行展开 f32 内核**：寄存器/依赖链压力，冷缓存下 0.42 ms 反而比两行展开的 0.34 ms 慢。
- **VNNI `vpdpbusd` W8A8**：容器里 scale/zero 是按 (输入行, 输出块) 存的，不能沿 K 提出来做整数点积；
  要改成 llama.cpp 式沿 K 分块的 int8 重排量化（8.5~9 bit/权重），会改变量化误差，不符合
  「能力不变」，这一版不做。
- **把 896×896 的小矩阵也交给多线程**：缓存热时反而慢；阈值保持 `in*out ≥ 2M`（大矩阵才 2 线程）。
- **prompt-lookup 投机在 C 内核上更不划算**：T=4 批量前向是 124 ms（>2× T=1 的 45 ms），
  因为批量核心里每个权重块要跑 4 个 token 的 FMA，带宽红利被算力吃掉；默认仍关。

## 怎么用

```sh
python3 -m runtime.chat --prompt "1+1=？只回答数字。" --n 8          # auto -> fast
python3 -m runtime.chat --backend numpy --prompt ...                # 纯 numpy 对照
python3 -m runtime.serve --port 8080                                # [serve] backend=fast(avx512 c)
```