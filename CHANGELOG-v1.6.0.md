# v1.6.0 — Qwen3.5-35B-A3B 在 4 GB / 2 核 / 无 GPU 上真的跑起来：按需加载 + C++ AVX-512 内核 + 稠密权重 q4 打包

这一版把仓库从「0.5B / 0.8B 级模型」推到 **35B 级 MoE**：`runtime/q35moe/` 从零实现 Qwen3.5-35B-A3B
（官方 `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4`，14 分片 24.5 GB）。测试机器：2 vCPU Xeon（AVX-512）、
4 GB RAM 无 swap、无 GPU、磁盘顺序读 105 MB/s。

## 新增

- `runtime/q35moe/ckpt.py` — `SafetensorsDir`：只读分片 header（0.5 s 扫完 124 611 个张量），
  张量是 `mmap` 零拷贝视图，**用到哪个专家才缺页读哪个**。
- `runtime/q35moe/model.py` — `Q35MoeModel`：40 层（30 层 Gated DeltaNet + 10 层 GQA，partial RoPE + M-RoPE）+
  MoE 256 专家 top-8 + shared expert；GPTQ int4 专家直接在后端 GEMV 里反量化。
- `runtime/csrc/q35moe_kernels.cpp` + `runtime/q35moe/kernels.py` — C++17 内核（g++ 按需编译、ctypes 调用，
  无编译器自动回退 numpy）：bf16 GEMV、**GPTQ int4 GEMV**（按 128 列块 OpenMP）、per-row int8 GEMV、
  GQA delta_scan、`silu_mul`、`add_scaled`。
- `runtime/q35moe/pack.py` — 把稠密层（251 个矩阵、1.91 B 参数，含 `lm_head`）从 bf16 4.4 GB 量化成
  `--bits 4`（AutoGPTQ group-128 布局，**994 MB**，86 s）或 `--bits 8`（~2.4 GB）。
- `runtime/q35moe/cli.py` — `python3 -m runtime.q35moe.cli --model-dir … --prompt … -n … [--raw] [--report]`。
- `tools/download_q35moe.py` — 标准库可续传下载器（HF API 列文件、`.part` + Range、按大小校验后原子改名）。
- `tests/test_q35moe.py` — 8 条：内核单测、tiny 模型对 HF `Qwen3_5MoeForCausalLM` 逐 logit 对拍、真实权重冒烟、packed 路径。
  测试总数 79 → **87 条**（unittest 方法数；pytest 参数化后收集 120 项，全量 12 分钟：116 通过 / 1 跳过；
  3 条 `test_serve` 在与其它重任务并发时曾超时，单独重跑 6/6 通过）。

## 实测（2 vCPU / 4 GB / 105 MB/s 盘）

| 配置 | prefill 5 tok | decode | 备注 |
|---|---|---|---|
| 原始 bf16 稠密（每 token 重读 4.4 GB） | 59.5 s | 37 s/token（0.03 tok/s） | 完全 disk-bound |
| **稠密 q4 打包（`pack.py`）** | **34.9 s** | 8 tok 26.7 s = **0.30 tok/s**；热态单 token **1.0 s** | 工作集 1.5 GB < 页缓存，相对上者 **≈35×** |
| 加载 | 0.4–1.1 s | — | RssAnon 227 MB，RssFile 2.95 GB，VmHWM 3.18 GB |

- 输出：`The capital of France is` → ` Paris.\nThe capital of France is`。
- 质量：同 prompt 末位分布 q4 稠密 vs bf16 稠密 top-1 相同，top-10 重合 9/10，KL=0.052，L1=0.19。
- 修掉的 bug：pack q4 的 nibble 打包索引（`qw[:, n0:n1] |= qk[j::8] << 4j`）、`pack` 的 q4 体积估算少乘 8、
  误差统计里 `rel_rms` 公式对非单位方差矩阵不成立（改为 `sqrt(err/sumsq)`）。

## 说明与边界

- **不是 Qwen4-35B-A3B**：本机 `transformers 5.23` 没有 Qwen4 建模代码也没有可对拍的权重，选了有官方
  `modeling_qwen3_5_moe.py` 与官方 GPTQ-Int4 权重的 Qwen3.5-35B-A3B。
- 专家权重每 token 仍需从盘上读 ~0.5 GB（256 选 8），105 MB/s 下是硬下界；热态 1 s/token 依赖页缓存命中。
- 只做文本路径（`visual`/`mtp` 不在执行路径）；prefill 没有跨 token 专家合批。
- 细节见 [QWEN35MOE.md](QWEN35MOE.md)。