# Qwen4-35B-A3B 在 2 核 / 4 GB / 无 GPU 上跑起来（`runtime/qwen4moe/`）

`runtime/qwen4moe/` 是本仓库对 **Qwen4-35B-A3B**（社区 GPTQ-Int4 仓库
[`palmfuture/Qwen4-35B-A3B-GPTQ-Int4`](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4)，42 个文件、
66.95 GB、20 个 safetensors 分片、127 336 个张量）的从零文本推理实现。权重原地 `mmap` 按需缺页读入，
稠密层可选再压成 int4 打包（`pack.py`，1.3 GB），执行走自带的 C++17 / AVX-512 内核
（`runtime/csrc/q35moe_kernels.cpp`，与 Qwen3.5 运行时共用）。不依赖 PyTorch / transformers。

模型结构对齐 **transformers 5.27.1** `transformers/models/qwen4_moe/modeling_qwen4_moe.py`，用 tiny 夹具
（`tests/data/qwen4_tiny`，`tools/make_qwen4_tiny.py` 生成）与 HF `Qwen4MoeForCausalLM` 逐 logit 对拍。

## 实测（2 vCPU Xeon AVX-512、4 GB RAM 无 swap、无 GPU）

| 阶段 | 结果 |
|---|---|
| 加载（20 个分片 header，127 336 个张量） | **0.3–1.1 s**；RssAnon 190 MB |
| 权重格式 | 专家 int4 GPTQ group 32（40 层 × 256 专家，按需缺页）；其余 bf16；PLE n-gram 表 128 分片 41 GB **不加载**，每 token 只缺页 16 行 × 256 B |
| 稠密打包 q4 g32（`pack.py`，425 个矩阵、2.29 B 参数，**1.3 GB**，104 s） | prefill 5 tok **14.9–28.3 s**（冷/热），logits 3.0 s；decode **0.47–0.55 tok/s**（热态单 token ~2 s） |
| 稠密 bf16（不打包，约 4.6 GB/token） | prefill 5 tok 56.1 s，logits 10.2 s |
| 内存 | VmHWM **3.33–3.35 GB**（模型磁盘分片 RssFile 3.0 GB，进程匿名内存 ~250 MB） |
| 输出（raw prompt） | `The capital of France is` → **` Paris, and the capital of Italy is`** |
| 输出（chat 模板，thinking 默认 high） | `What is the capital of France? Answer briefly.` → `The user asks a simple factual question: capital of France. Answer briefly.Paris.` |
| q4 g32 稠密 vs bf16 稠密（同一 prompt 末位分布） | top-1 相同（` Paris`），top-10 重合 8/10，KL(bf16‖q4)=**0.133**，L1=0.43（g64：KL 0.179） |

> **与 Qwen3.5 运行时的关系。** 两个运行时共用 `runtime/q35moe/{ckpt,kernels}.py` 与同一份 C++ 内核
> （新增 `zoff` 参数，默认 0，对 Qwen3.5 路径完全兼容）。Qwen4 与 Qwen3.5 在调度/内核层是同一套东西
> （混合线性注意力 + MoE，专家 int4 按需读），区别集中在模型语义：hyper-connections、PLE n-gram 嵌入、
> QSA 索引注意力、output gate = sigmoid、每组 4 层的 full attention 布局。

## 1. 模型结构（核对自 `palmfuture/Qwen4-35B-A3B-GPTQ-Int4/config.json` 与 HF modeling）

| 项 | 值 |
|---|---|
| 层数 | 40 = 30 层 `linear_attention`（Gated DeltaNet）+ 10 层 `indexed_attention`（层 3,7,…,39；`full_attention_interval=4`） |
| hidden / vocab | 2048 / 248 320（`tie_word_embeddings=False`，`lm_head` 1.02 GB bf16 单独存在，无最终 norm） |
| Hyper-connections | `hc_count=4` 条残差流（输入 embed 复制 4 份 → (T, 8192)）；每个 block 前后各一个 `GatedResidual`：`xn = RMSNorm_group(hc_norm)(x)`（zero-centred，group=2048）→ `d = silu(down(xn)/4)`（8192→256）→ `u = sigmoid(up(d))`（256→8192）→ `mixed = mean_hc(u ⊙ xn)`；输出回注 `x = x + y ⊗ inj`，`inj = 2·sigmoid(block_inject(xn)/4)`；全部层之后 `hyper_connection_mixer`（无 block_inject）→ (T, 2048) → `lm_head` |
| PLE（Per-Layer Embedding） | `ple_layer_ids=[2]` → 层索引 1 的 linear_attention 层：`x += ple(x, ids)`。n-gram 表 16 个 head（2-gram 8 + 3-gram 8，head_dim 128，合计 2048），128 个分片、160 003 584 行 bf16（41 GB）。哈希：`XOR_j (shift_s(j) * layer_multiplier_j)`（uint64 回绕乘，`view(int64)` 后取 floor-mod），查表后 `key_proj(8192×2048)` → `norm_key` → 与 `norm_query(x)` 点积 / √2048 → `sqrt(|g|)·sign(g)` → `sigmoid` 门 → `value_proj(2048×2048)` 广播 4 流 → `norm_conv` → 因果膨胀深度卷积（k=4, dilation=3, 状态 9 行）→ `gvf + silu(conv)` |
| GatedDeltaNet | `in_proj_qkv` 2048→8192（=2×2048 + 4096），`in_proj_z` 2048→4096，`in_proj_b/a` 2048→32；短卷积 k=4（conv_dim 8192）；`beta=sigmoid(b)`，`g = -exp(A_log)·softplus(a+dt_bias)`；16 k-head / 32 v-head，k_dim=v_dim=128，`h_k = h // 2`；输出 `RMSNormGated(z)`，**激活按 `output_gate_type`**（本模型 `sigmoid`，缺省 `silu`）→ `out_proj` 4096→2048 |
| Full attention（`indexed_attention`） | `q_proj` 2048→8192 = 16 head × (256 query + 256 gate)；`k/v_proj` 2048→512（KV=2）；`o_proj` 4096→2048；zero-centred RMSNorm over 256；partial RoPE 0.25（rope dim 64，θ=1e7，文本下 M-RoPE 退化为标准 RoPE）；`out = attn · sigmoid(gate)` |
| QSA indexer | `index_qk_proj` 2048→640 = (4 q head + 1 k head) × 128；q 过 zero-centred `q_layernorm`；每 4 个 token 的 raw k 取均值 → `k_layernorm` → 用该组首 token 的 cos/sin 做 partial RoPE 存为压缩 key；`scores = Σ_h relu(q_h·k_g) / √128`；`indexer_budget=2048` → 组预算 512；完整组 ≤ 512 时等价全因果（不建 mask），否则在完整组里 top-512 并展开为原 token + 追加 tail 内 token |
| MoE | 256 专家 top-8，`moe_intermediate=512`，router `gate.weight` bf16（未量化）softmax→top-8→重归一（`norm_topk_prob` 默认 true）；shared expert（intermediate 512）+ `sigmoid(shared_expert_gate(x))`；`hidden_act=silu` |
| 量化 | GPTQ int4，group 32，sym，`desc_act=false`（gptqmodel 7.14.0 生成），**只量化 routed experts**；`qweight (K/8, N) I32`、`qzeros (K/32, N/8) I32`、`scales (K/32, N) F16`、`g_idx I32`。**qzeros 存的是 zero−1（0x77777777 → 7）**，见 §3 |
| 其它 | `mtp.*`（MTP 层）自 v1.9.0 起作为 opt-in 投机解码（`runtime/qwen4moe/mtp.py`，`--mtp D`，默认关；本 4 GB VM 上实测慢于无投机，见 CHANGELOG-v1.9.0.md）；`model.visual.*`（视觉塔）本运行时未实现，只做文本路径 |

## 2. 代码

| 文件 | 作用 |
|---|---|
| `runtime/qwen4moe/model.py` | `MRoPE`、`Qwen4MoeModel`：embed（复制 4 流）→ 40 层（可选 PLE → attn HC → DeltaNet/QSA attention → mlp HC → MoE）→ `hyper_connection_mixer` → `lm_head`；`forward(ids)` 增量式（conv / delta / KV / PLE 上下文 / QSA 压缩 key 状态全部延续）；`packed="auto"\|"require"\|"none"` |
| `runtime/qwen4moe/pack.py` | 稠密 2-D BF16 矩阵（≥1e6 元素、排除 `.experts.`/`embed_tokens`/`ngram_embedding`/`visual`/`mtp`）量化成 `packed/packed.safetensors` + `manifest.json`（格式 `hbe-qwen4moe-dense-v1`）：`--bits 4`（AutoGPTQ 同专家布局，默认 group 32；同内核 `zoff=0`）或 `--bits 8`（per-row int8 + f32 scale） |
| `runtime/qwen4moe/cli.py` | `python3 -m runtime.qwen4moe.cli --model-dir … --prompt … -n … [--raw] [--report]`；chat 模板渲染（剥掉 HF 的 `{% generation %}` 标记、注入 `raise_exception`、`tools=None`）；贪心/温度采样 |
| `runtime/qwen4moe/__init__.py` | 包说明 |
| `tools/download_qwen4.py` | 标准库可续传下载器（带浏览器 UA、子目录、Range 分块/续传、按大小校验后原子改名） |
| `tools/make_qwen4_tiny.py` | 用 transformers 5.27.1 生成 tiny Qwen4-MoE 夹具与两份参考 logits（正常 QSA / 大 budget 关闭 QSA） |
| `tests/test_qwen4moe.py` | 9 项：tiny 全量 vs 增量对拍（numpy/cpp，max|d| 3–4e-8，top-1 全一致）、QSA 选择分支（budget 8 vs 64 两份参考，差异 1.5e-2）、pack q8/q4、manifest 格式守卫、zoff 核校验；真实权重冒烟（`QWEN4MOE_DIR` 设置时运行，断言 ` Paris`） |
| `runtime/csrc/q35moe_kernels.cpp` + `kernels.py` | 共用 C++17 内核；本版改动：`q35moe_gptq4_gemv` 新增 `int zoff` 参数（零点统一加 zoff）；修复 delta_scan AVX-512 在 V 非 16 倍数时的尾部越界；修复 int4 标量尾把 fp16 位模式直接 cast 成 float 的错误（新增 `fp16_to_f32`） |

### 按需加载是怎么做的

- `SafetensorsDir` 只解析 20 个分片的 JSON header（127 336 个张量，0.3–1.1 s），任何张量都是只读 `mmap`
  上的零拷贝视图；数据页由缺页中断按需读入。
- 每 token 真正被读到的只有：稠密 425 个矩阵（q4 g32 打包后 1.3 GB）+ 40 层 × 8 个专家（约 0.6 GB int4，
  来自原始分片）+ PLE 表的 16 行（4 KiB）。
- **41 GB 的 PLE n-gram 表从不整表加载**：按 `row → shard = row // 1 250 028, off = row % 1 250 028` 在
  128 个分片各自的 `mmap` 上 gather 16 行，每行 256 B。

### C++ 加速

`kernels.py` 首次 `import` 时若 `_q35moe_kernels.so` 缺失或源码更新，用 `g++ -O3 -march=native -fopenmp`
现场编译；无编译器或 `--backend numpy` 时回退 numpy。内核：bf16 GEMV、GPTQ int4 GEMV（按 128 列块
OpenMP，组内积分只在组末乘 scale，冷专家顺序流式读一次）、per-row int8 GEMV、`delta_scan`（GQA 递归
delta rule）、`silu_mul`、`add_scaled`。

## 3. 两处必须记住的坑（都已修并测）

1. **GPTQ zero-point 约定因量化器而异。** 官方 Qwen GPTQ 的 `qzeros` 直接存零点（`0x88888888` → 8），
   而 gptqmodel / AutoGPTQ 存的是 **zero−1**（`0x77777777` → 7）。按 zero 直接反量化会让每个专家权重带一个
   正偏置（均值 ≈ scale ≈ +0.0095），而 Qwen4 的 hyper-connection 混合激活带明显直流分量（均值 0.23 /
   rms 0.32），点积被放大成 4.5（随机应为 0.4），第 1–2 层 MoE 输出逐层放大到 10² 量级、logits 变成
   乱码（top-1 `心脏`）。`Qwen4MoeModel._detect_expert_zoff()` 在加载时用 `layers.0.mlp.experts.0.gate_proj`
   比较 zoff ∈ {0,1} 下反量化权重的均值，自动选择（官方文件→0，本仓库→1）；`gptq4_gemv(..., zoff=…)`
   同时支持 cpp 与 numpy 路径。修复后 raw prompt 立即输出 ` Paris`（logit 16.9）。
2. **int4 内核标量尾的 fp16 scales。** AVX-512 路径用 `cvtph_ps` 解 fp16，而标量尾（N 非 16 倍数时）曾把
   uint16 位模式直接 `(float)`，导致 N=8/24 的小矩阵结果 1e5 级错误；新增 `fp16_to_f32` 后与 numpy 一致
   （max|d| ~1e-7）。官方模型的 N 都是 16 的倍数，所以 Qwen3.5 之前未暴露；tiny 夹具的 q4 打包测试会覆盖。

## 4. 运行方式

```sh
# 1) 下载（hf-mirror，可续传；约 67 GB）
python3 -m tools.download_qwen4 --repo palmfuture/Qwen4-35B-A3B-GPTQ-Int4 \
    --dest /path/to/qwen4moe --workers 12 --chunks 1

# 2) 可选：稠密层 int4 打包（425 个矩阵，1.3 GB，约 100 s）
python3 -m runtime.qwen4moe.pack --model-dir /path/to/qwen4moe --bits 4 --group 32

# 3) 贪心续写 / 对话
python3 -m runtime.qwen4moe.cli --model-dir /path/to/qwen4moe \
    --prompt "The capital of France is" -n 8 --raw --report
python3 -m runtime.qwen4moe.cli --model-dir /path/to/qwen4moe \
    --prompt "What is the capital of France? Answer briefly." -n 24

# 4) 测试（tiny 对拍不需要权重；真实冒烟设 QWEN4MOE_DIR）
python3 -m pytest tests/test_qwen4moe.py -q
QWEN4MOE_DIR=/path/to/qwen4moe python3 -m pytest tests/test_qwen4moe.py -q -k real
```

## 5. 限制

- 只实现文本路径：`model.visual.*` 视觉塔、`mtp.*` 投机层均未使用（权重文件里的 `model-mtpq.safetensors`
  被扫描但内容从不缺页）。pipeline 标签是 image-text-to-text，因此图文输入不支持。
- 上下文长度：`max_pos` 默认 4096（配置最大 1M）。超过 `indexer_budget`（2048 token，组预算 512）后
  QSA top-k 选择生效（tiny 夹具已覆盖该分支并对拍，误差 4e-8）；真实权重在 4096 长度下未逐 logit 对拍
  HF（本机 4 GB 内存放不下 torch 参考模型），只做了 5 token 的真实前向/生成验证。
- 与 HF 的数值对拍在 tiny 夹具上完成（3 层、4 专家、hc=2、PLE 2 分片，full 与 incremental 两种路径，
  max|d| 3–4e-8，含 QSA 选择路径与 eos 分段重置）；真实权重的正确性依据是生成质量（` Paris`、chat 回答）
  与 bf16/q4 分布对比，不是逐 logit 的 HF 对拍。
- M-RoPE 只按文本处理（三个位置轴相同 → 标准 RoPE）。