# v1.7.0 — Qwen4-35B-A3B（qwen4_moe）真引擎支持：hyper-connections / PLE n-gram / QSA / DeltaNet + MoE

这一版给引擎加上 **Qwen4-35B-A3B**（`transformers 5.27.1` 的 `Qwen4MoeForCausalLM` / `model_type=qwen4_moe`）的
从零文本推理运行时 `runtime/qwen4moe/`。权重来自社区 GPTQ-Int4 仓库
`palmfuture/Qwen4-35B-A3B-GPTQ-Int4`（42 个文件、66.95 GB、20 个 safetensors 分片、127 336 个张量）。
测试机器同前：2 vCPU Xeon（AVX-512）、4 GB RAM 无 swap、无 GPU。

## 新增

- `runtime/qwen4moe/model.py` — `Qwen4MoeModel`：40 层（30 层 GatedDeltaNet + 10 层 QSA 索引全注意力，
  `full_attention_interval=4`）+ **hyper-connections**（4 条残差流、低秩 256 的 sigmoid 混合与
  `2·sigmoid` 回注、`hyper_connection_mixer`，无最终 norm）+ **PLE n-gram 嵌入**（`ple_layer_ids=[2]`；
  16 个 head、128 个分片、160 M 行 bf16 表，哈希含 uint64 回绕乘与 floor-mod、eos 分段 `shift_right_ignore_eos`、
  门控点积、`sqrt(|g|)·sign(g)`、stride-3 膨胀深度卷积含 9 行状态）+ **QSA indexer**（4-token 压缩 key 组、
  `indexer_budget=2048` → 512 组预算、`Σ relu(q·k)/√128`、超预算时 top-512 展开 + tail 追加）+ GQA 16/2、
  partial RoPE 0.25（文本下 M-RoPE 退化为标准 RoPE）、zero-centred group RMSNorm、DeltaNet `output_gate_type=sigmoid`、
  MoE 256 专家 top-8（group 32 GPTQ int4）+ sigmoid 门控 shared expert。`forward(ids)` 增量式，
  conv / delta / KV / PLE 上下文 / QSA 压缩 key 状态全部延续。
- `runtime/qwen4moe/pack.py` — 稠密层 q4/q8 打包（`hbe-qwen4moe-dense-v1`）：真实权重下 **425 个矩阵、
  2.29 B 参数**（含 1.02 GB `lm_head`），`--bits 4 --group 32` 为 **1.3 GB**（104 s，平均相对 RMS 误差 0.119；
  group 64 为 1.2 GB、误差 0.13）；`--bits 8` 同样支持。专家与 41 GB PLE 表不进包。
- `runtime/qwen4moe/cli.py` — `python3 -m runtime.qwen4moe.cli --model-dir … --prompt … -n … [--raw] [--report]`；
  chat 模板（剥离 HF `{% generation %}` 扩展标记、注入 `raise_exception`、`tools=None`）与贪心/温度采样。
- `runtime/qwen4moe/__init__.py`、`tools/download_qwen4.py`（带 UA / 子目录 / Range 分块续传 / 大小校验的
  标准库下载器）、`tools/make_qwen4_tiny.py`（transformers 5.27.1 生成 tiny 夹具 + 两份参考 logits）。
- `tests/test_qwen4moe.py` — **9 项**（默认 8 通过 + 1 真实权重 skip；设 `QWEN4MOE_DIR` 后 9 项全过）：
  * tiny 夹具对 HF `Qwen4MoeForCausalLM` 逐 logit 对拍：full 与 incremental（prefill 12 + 8 步单 token）、
    numpy 与 cpp 后端，max|d| **3–4e-8**，top-1 全一致；
  * QSA 选择分支：tiny 的 `indexer_budget=8`（2 组预算）在第 11 个位置起触发 top-k，另生成一份
    `indexer_budget=64`（不触发）参考；模型在 budget 64 副本上匹配 4.5e-8，与 QSA 参考差 1.5e-2；
  * 稠密打包 q8（max|d| 0.0014，top-1 0.95）/ q4（max|d| 0.019，top-1 0.85）与 `packed=auto/require/none`；
  * manifest 格式守卫；`gptq4_gemv` 的 `zoff` 校验（AVX-512 宽 N 与标量尾 N=8，cpp 与 numpy 均对上反量化参考）；
  * 真实权重冒烟：`gptq_zoff==1`、logits 有限、`The capital of France is` top-1 = ` Paris`。
- `tests/data/qwen4_tiny/` — tiny 夹具（122 KB，228 个张量：3 层 = 2 DeltaNet + 1 QSA、4 专家 top-2、
  hc=2、PLE 2 分片、eos 位于序列中段）与 `reference.npz` / `reference_nosel.npz`。

## 修复 / 改动（共用内核，Qwen3.5 路径保持兼容）

- `runtime/csrc/q35moe_kernels.cpp` + `runtime/q35moe/kernels.py`
  * `q35moe_gptq4_gemv` / `Kernels.gptq4_gemv(..., zoff=0)` 新增零点偏移参数（默认 0，旧调用不受影响）；
    `Qwen4MoeModel._detect_expert_zoff()` 在加载时自动判定（官方 Qwen 文件 → 0，gptqmodel 文件 → 1）。
  * `q35moe_delta_scan` 的 AVX-512 路径：V 非 16 倍数时原先越界/结果全零，现加标量尾部（新增单测覆盖）。
  * int4 内核标量尾的 scales 由 `(float)uint16` 改为正确的 IEEE half 解码 `fp16_to_f32`（N=8/24 小矩阵不再 1e5 级错误）。
- `runtime/q35moe/pack.py`：`quant_q4` 的 N 对齐断言从 16 放宽到 8（与内核标量尾一致）。
- `.gitignore`：新增 `runtime/qwen4moe/_qwen4moe_kernels.so`、`qwen4moe/`、`models/qwen4_tiny/`。

## 本次踩到并定位的两个真实 bug（详见 QWEN4.md §3）

1. **zero-point 约定不同**：palmfuture（gptqmodel 7.14.0）的专家 `qzeros` 存的是 zero−1（所有 nibble 为 7），
   按零点直接反量化时每个专家权重带 +1 个 scale 的正偏置；Qwen4 的 hyper-connection 混合激活有明显直流
   分量（均值 0.232 / rms 0.321），点积被放大成 4.6（随机应为 0.4），MoE 输出逐层放大，logits 变乱码
   （top-1 `心脏`）。加 `zoff=1` 后第 2 层专家 gate 的 rms 从 20.9 回到合理值，raw prompt 立刻输出 ` Paris`（logit 16.9）。
2. **int4 内核标量尾的 fp16 scales**：只在 N 非 16 倍数时触发；AVX-512 主循环用 `cvtph_ps` 所以真实大矩阵不受影响。

## 实测（2 vCPU / 4 GB / 无 GPU）

| 配置 | prefill（5 tok） | logits | decode | 内存 |
|---|---|---|---|---|
| 稠密 bf16（4.6 GB/token） | 56.1 s | 10.2 s | — | — |
| **稠密 q4 g32 打包（1.3 GB）** | **14.9–28.3 s**（热/冷） | 3.0 s | **0.47–0.55 tok/s**（热态单 token ~2 s，8 tok 17.0 s） | load 0.6–1.1 s；RssAnon 190→251 MB；RssFile 3.0 GB；**VmHWM 3.33 GB** |
| 稠密 q4 g64 打包（1.2 GB） | 28–30 s | 3.0 s | 6 tok 10.9 s = 0.55 tok/s | VmHWM 3.35 GB |

- raw prompt：`The capital of France is` → **` Paris, and the capital of Italy is`**（贪心 8 tok）。
- chat 模板：`What is the capital of France? Answer briefly.` → `The user asks a simple factual question: capital of France. Answer briefly.Paris.`（默认 thinking effort = high，18 tok 48.6 s）。
- q4 g32 稠密 vs bf16 稠密（同一 prompt 末位分布，`/home/user/hbe_work/q4_probs_compare.npz`）：
  top-1 相同（` Paris`），top-10 重合 8/10，KL(bf16‖q4)=**0.133**，L1=0.43；g64：KL 0.179，top-10 重合 9/10。
- 读取 20 个分片 header（127 336 个张量）0.3–1.1 s；`packed="require"` 强制校验 manifest 格式。

## 已知限制

- 只做文本路径：`model.visual.*`（官方 pipeline 标为 image-text-to-text）与 `mtp.*` 未实现/未使用。
- 真实权重未与 HF 逐 logit 对拍（本机 4 GB 内存无法加载 torch 参考）；对齐证据是 tiny 夹具（含 QSA 选择路径、
  PLE 分段、eos 重置、增量状态）上的 3–4e-8，以及真实权重的生成结果与 q4/bf16 分布对比。
- 长上下文（>2048 token 触发真实 QSA top-k）仅在 tiny 夹具上验证；`max_pos` 默认 4096。
- 下载器在本环境多次被外部终止，最终以 `.part` 单流续传 + 前台限时调用完成；`--chunks` 分块模式在进程
  被杀时可能重复下载未合并完成的分块（已在 QWEN4.md 中说明推荐 `--chunks 1`）。