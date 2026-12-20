# Qwen3.5-35B-A3B 在 2 核 / 4 GB / 无 GPU / 105 MB/s 磁盘上跑起来

`runtime/q35moe/` 是本仓库对 **Qwen3.5-35B-A3B**（官方 `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4`，
14 个 safetensors 分片，24.5 GB）的从零推理实现。它不加载整模型：权重全部 `mmap` 按需缺页读入，
稠密层可再压成 int4 打包（`pack.py`），执行走自带的 C++17 / AVX-512 内核（`runtime/csrc/q35moe_kernels.cpp`）。

实测（2 vCPU Xeon AVX-512、4 GB RAM 无 swap、磁盘顺序读 ~105 MB/s）：

| 阶段 | 结果 |
|---|---|
| 加载（读 14 个分片 header，124 611 个张量） | 0.4–1.1 s，RssAnon 227 MB，RssFile 2.95 GB，VmHWM 3.18 GB |
| 稠密权重 bf16（4.4 GB/token） | decode 37 s/token，0.03 tok/s |
| 稠密权重打包 q4（`pack.py`，994 MB 文件） | prefill 5 tok **34.9 s**；decode 8 tok 26.7 s = **0.30 tok/s**（首轮冷 5 s/token，热态单 token **1.0 s ≈ 1 tok/s**）；相对 bf16 稠密 **≈ 35×** |
| 输出 | prompt `The capital of France is` → ` Paris.\nThe capital of France is` |
| q4 稠密 vs bf16 稠密（同一 prompt 的末位分布） | top-1 相同（` Paris`），top-10 重合 9/10，KL(bf16‖q4)=0.052，L1=0.19 |

> **为什么不是 Qwen4-35B-A3B。** 本机 `transformers 5.23` 里没有 Qwen4 的建模代码（也没有可核对的官方
> 权重/配置），而 Qwen3.5-35B-A3B 有官方 `modeling_qwen3_5_moe.py` 与官方 GPTQ-Int4 权重，可以逐
> logit 对拍。所以 v1.6.0 选的是 **Qwen3.5-35B-A3B**，不是 Qwen4。二者在调度/内核这一层是同一套东西：
> 混合线性注意力 + MoE，专家权重 int4、按需从盘上取。

## 1. 模型结构（来自官方 `configuration_qwen3_5_moe.py` / `modeling_qwen3_5_moe.py`）

| 项 | 值 |
|---|---|
| 层数 | 40：30 层 `linear_attention`（Gated DeltaNet）+ 10 层 `full_attention`（索引 3,7,11,…,39） |
| hidden / vocab | 2048 / 248 320（`tie_word_embeddings=False`，`lm_head` 单独 1.02 GB bf16） |
| GQA | 16 个 query head，2 个 KV head，head_dim 256；partial RoPE 0.25（rope dim 64），`rope_theta=1e7`，M-RoPE `mrope_section=[11,11,10]` |
| 注意力门控 | `q_proj` 输出 `(T, H, 2D)`，chunk 成 `q / gate`；`q_norm`/`k_norm` 是 zero-centred RMSNorm；`out = attn_out * sigmoid(gate)` |
| DeltaNet | 16 个 k head / 32 个 v head，k_dim=v_dim=128，短卷积核 4（conv_dim 8192），`repeat_interleave` 映射 `h_k = h // (H_v/H_k)`；`RMSNormGated` 的 weight 是普通（非 zero-centred）权重且 norm 在 gate 之前 |
| MoE | 256 专家 top-8，`moe_intermediate=512`，`shared_expert_intermediate=512`；router softmax(fp32)→top8→重归一；shared expert 输出乘 `sigmoid(shared_expert_gate(x))` |
| 量化 | GPTQ：bits 4，group 128，sym，`desc_act=False`，只量化专家（`experts.E.{gate,up,down}_proj.{qweight,qzeros,scales,g_idx}`），其余张量为 bf16/f32 |

GPTQ 张量布局经官方 bf16 仓库逐元素验证（`layer0.expert0.gate_proj` 反量化 cos 0.982 = 4-bit 量化本征误差）：
`qweight (K/8, N)` int32，每行 8 个 nibble（j 从 LSB）；`qzeros (K/128, N/8)` 全 0x88888888（zero=8）；
`scales (K/128, N)` fp16；`W[k,o] = (q - zero) * scale`。

## 2. 代码

| 文件 | 作用 |
|---|---|
| `runtime/q35moe/ckpt.py` | `SafetensorsDir`：只读 header（0.5 s 扫完 124 611 个张量），`mmap` 惰性视图 |
| `runtime/q35moe/kernels.py` | `Kernels`：按需 `g++ -O3 -march=native -fopenmp` 编译 `q35moe_kernels.cpp` 为 `.so`，ctypes 调用；无编译器/强制 `numpy` 时回退到 numpy 实现 |
| `runtime/csrc/q35moe_kernels.cpp` | C++17 内核：bf16 GEMV、GPTQ int4 GEMV（按 128 列块 OpenMP 并行）、per-row int8 GEMV、GQA delta_scan、`silu_mul`、`add_scaled` |
| `runtime/q35moe/model.py` | `MRoPE`、`Q35MoeModel`：embed → 40 层（DeltaNet / GQA + MoE）→ final norm → logits；`packed="auto"\|"require"\|"none"` 控制是否用打包稠密权重 |
| `runtime/q35moe/pack.py` | 把稠密 bf16 矩阵（二维、≥1e6 元素，排除 `experts.`/`embed_tokens`/`visual`/`mtp`，共 **251** 个、1.91 B 参数，含 `lm_head`）量化成 `packed/packed.safetensors` + `manifest.json`：`--bits 4`（AutoGPTQ group-128 同专家布局，1.0 GB）或 `--bits 8`（per-row int8 + f32 scale，约 2.4 GB） |
| `runtime/q35moe/cli.py` | `python3 -m runtime.q35moe.cli --model-dir … --prompt … -n … [--raw] [--report]`，贪心/温度采样，chat_template 渲染 |

### 按需加载是怎么做的

- 不 `snapshot_download` 进内存、不整模型反序列化：`ckpt.py` 只解析 14 个分片的 JSON header，
  任何张量都是 `np.frombuffer(mmap[off:off+len])` 的零拷贝视图，第一次访问某个专家矩阵时才触发缺页读盘。
- 每 token 真正被读到的只有：**稠密 251 个矩阵**（打包后 994 MB，热态驻留页缓存）+ **40 层 × 8 个专家**（约 0.5 GB int4）。
- 4 GB 机器上页缓存只有 ~3.2 GB：稠密不打包时每 token 要重读 4.4 GB bf16 → 37 s/token；
  打包 q4 后工作集 ≈ 1.5 GB < 页缓存 → 热态 1 s/token。**这是这一版 35× 提速的全部来源**，不是换硬件。

### C++ 加速

`kernels.py` 首次 `import` 时若发现 `_q35moe_kernels.so` 缺失或源码更新，就调用 g++ 现场编译；
CPU 无 AVX-512 时也能编译（`-march=native`），`avx512` 标志只用于报告。所有内核的 numpy 回退路径都在
`kernels.py` 里，`--backend numpy` 可强制走回退（用于对拍）。

## 3. 正确性

- **内核单测**：bf16 GEMV / GPTQ int4 GEMV（vs numpy 反量化，max diff 1.4e-6）/ int8 GEMV / GQA delta_scan / elementwise 全部通过。
- **tiny 随机 Qwen3.5-MoE 模型（hidden 128、4 层、8 专家 top-2）对拍 HF `Qwen3_5MoeForCausalLM`**：
  prefill + 增量 decode + reset 全流程逐 logit max|diff| = **4.2e-7**。
- **真实 35B**：prompt `The capital of France is` 贪心输出 ` Paris.\nThe capital of France is`。
- **packed 路径**：q8、q4 打包 → 内核 GEMV 与 numpy 反量化一致（<1e-4）；`Q35MoeModel` 的 packed 分发
  （q8 / q4 / `packed="none"` 绕过）在 tiny 模型上逐一测试。

## 4. 用法

```sh
# 1) 拉权重（hf-mirror，14 个分片，24.5 GB）
python3 -m tools.download_q35moe --dest /path/to/qwen35moe     # 或任意 HF 下载工具拉 Qwen/Qwen3.5-35B-A3B-GPTQ-Int4
# 2) 打包稠密权重（读 4.4 GB → 写 994 MB，本机 86 s）
python3 -m runtime.q35moe.pack --model-dir /path/to/qwen35moe --bits 4 --group 128
# 3) 生成
python3 -m runtime.q35moe.cli --model-dir /path/to/qwen35moe --prompt "The capital of France is" -n 8 --raw --report
# 对比：不用打包
python3 -m runtime.q35moe.cli --model-dir /path/to/qwen35moe --packed none --prompt "…" -n 2
```

`--report` 打印 `load / prefill / decode tok/s / RssAnon / RssFile / VmHWM`；`--packed auto`（默认）在
`<model-dir>/packed/` 存在时启用打包权重，`require` 缺失即报错，`none` 强制用原始 bf16。

## 5. 限制（照实说）

1. **专家权重仍是每 token 从盘上读**：256 选 8，路由命中率有限，单 token 冷读约 0.5 GB；磁盘 105 MB/s
   时这是硬下界（~3–5 s/token 全冷）。热态 1 s/token 是页缓存命中率高的结果，不是稳定保证。
2. **只做了文本路径**：`embed_tokens`、lm_head、40 层文本塔。`visual` / `mtp` 没有打包也不在执行路径里；
   Qwen3.5-35B-A3B 本身是文本模型。
3. **稠密 q4 是有损的**：KL 0.052 / L1 0.19（见上表）。要近无损可 `--bits 8`，但每 token 工作集变 ~2.9 GB，
   4 GB 机器会重新 thrash，只建议 ≥8 GB 机器用。
4. **prefill 没有做跨 token 的专家合批**：T=5 时每个 token 的 top-8 几乎互不重合，合批省不了字节，
   所以 prefill 仍是 0.5 GB × token 数量的读盘量。
5. **Qwen4 系列未实现**：本机无建模代码/权重可对拍，不凭猜测写。