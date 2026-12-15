# v1.1.0 — 真的模型，真的对话

v1.0.0 的 `runtime/` 跑的是自训的 2.6 M 字符级模型：它证明了机制（token 循环、KV、投机回滚、
MoE 专家流式），但问它问题，它只会吐 C++ 风格的碎片。这一版接入**真实权重**。

## 新增

- **Qwen2.5-0.5B-Instruct 推理**（`runtime/qwen.py`）：494 M 参数，24 层，14 查询头 / 2 KV 头，
  head_dim 64，rope_theta 1e6，词表 151936。手写前向：RMSNorm、带 bias 的 QKV、GQA、RoPE、
  因果 attention、SwiGLU、tied lm_head。**没有一行经过 transformers 的 forward**。
- **无依赖 safetensors 读取**（`runtime/st.py`）：读 JSON header + mmap，bf16 用移位转 fp32。
- **HF → HBEM 转换**（`runtime/convert_qwen.py`）：12–16 秒转完 988 MB checkpoint；
  层权重转置成 `(in, out)` 存储，让推理是一行 `x @ W`；层内张量连续排列，一层一次 `pread`。
- **对话 CLI**（`runtime/chat.py`）：ChatML 模板、逐 token 流式输出、
  `--dev-layers` 强制层流式、`--temp/--top-k/--top-p/--rp` 采样参数。
- **容量扫描**（`runtime/bench_qwen.py`）+ `qwen_tier_results.json`。
- **`Qwen实测.md`**：与 transformers 的逐 logits 对照、贪心生成的逐 token 对照、量化块三档曲线、
  层流式扫描、0.9 s/token 的带宽剖析。
- **8 条新测试**（`tests/test_qwen.py`）：f16 表往返、f16 优于 int8、RoPE 保范数、
  repetition penalty 的正负语义、top-k/top-p 的"至少留一个"。

## 修（都是踩出来的）

1. **嵌入表不能 int8。** 第一版把 embedding 也按块 64 量化，模型把 `1+1=` 答成 `3`
   （`3` 的 logit 16.86 反超 `2` 的 16.5）。换成 bf16→f16（**无损**）后答 `2`（17.97），
   与 transformers 的 17.98 一致。原因：embedding 被每个 token 读、又被 tied lm_head 用，
   它的量化误差直接进 logits；transformer 层的误差要过 RMSNorm/softmax/残差，有缓冲。
   现在**不同张量用不同位宽**：层 int8 块量化，嵌入 f16。
2. **量化块 64 → 32。** 同一份权重，max abs logit 偏差 0.74–0.91 → 0.45–0.49，
   mean 0.098–0.144 → 0.063–0.099，代价是容器 675 → 720 MB（+6.7%）。
   `--block 16` 更准（mean 0.04）但要 809 MB。
3. **流式输出的中文半字。** 一个汉字可能跨两个 token，`decode()` 会先给出 U+FFFD；
   旧逻辑把这个替换字符写进了终端，于是显示成 `内存`。现在遇到未完成的 UTF-8 就等下一个 token。
4. **`generate()` 的 prefill 白算。** 它调 `forward(ids)` 算出了全部 T 行的 logits
   （T×151936 的矩阵），却只用最后一行；改成 `last_only=True`。
5. **峰值内存。** 24 层全驻留 + fp32 lm_head 到 3.34 GB，4 GB 机器上贴着上限；
   所以默认块 32 而不是 16——精度和能跑起来之间要留余量。

## 一个假警报，顺手记下来

拿 `transformers.generate` 对比时，第一个 token 就不一样（HF 给 `1`，我们给 `小`），
看着像实现错了。查下来是 Qwen 的 `generation_config.json` 默认 `repetition_penalty: 1.1`，
而 prompt 里出现过"小内存"的"小"，被惩罚后 `1` 反超。**原始 logits 两边都是 `小` 20.74**。
现在 `runtime.chat` 默认 `--rp 1.1`，与官方配置对齐；对齐后贪心生成
**24 个 token 里前 22 个逐位相同**，第 23 个在 logit 差 <0.2 处翻转。

## 数值结论

| 指标 | 值 |
|---|---|
| argmax 一致（4 个 prompt，含 33-token prefill） | 4 / 4 |
| 全词表 max abs logit 偏差 | 0.20 – 0.49 |
| mean abs logit 偏差 | 0.034 – 0.099 |
| 贪心生成逐 token 一致 | 22 / 24 |
| 全驻留速度（dev_layers=24） | 0.99 – 1.20 tok/s |
| 层流式（dev_layers=4） | 0.45 tok/s，每 token 读 504 MB |
| 峰值 RSS | 2.25 GB（dev 4） – 3.34 GB（dev 24） |

## 兼容

- 容器格式加了 `f16` dtype；`read_index` 与 `LayerStore` 对旧 int8 嵌入仍然兼容
  （`_deq_rows` 有两条路径）。
- `runtime.cli`（tiny_moe 路径）、`hybrid_engine/` 仿真层未改动，33 + 9 条旧测试全过。

## 复现

```sh
HF_ENDPOINT=https://hf-mirror.com python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='qwen')"
python3 -m runtime.convert_qwen --src qwen --out models/qwen05b --block 32
python3 -m runtime.chat --prompt "用一句话解释什么是 MoE。"
python3 -m runtime.bench_qwen --n 8 --layers 4 8 12 18 24
```