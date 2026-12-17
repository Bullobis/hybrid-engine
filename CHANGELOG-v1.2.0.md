# v1.2.0 — 全面检查：12× 解码提速、KV 预分配、真流式服务

v1.1.0 让引擎「真的答得对」（~1 tok/s）。这一版是**全面检查、抠剖析、修隐藏 bug、补工程化**：
最大的单项收益不是新算法，而是一处 NumPy 标量类型泄漏。

## 修

1. **float64 泄漏（单 token 800 ms → 68 ms，12×）**。`runtime/qwen.py` 的 attention 里写的是
   `scores = (qh @ kh.T) / np.sqrt(self.hd)`；`np.sqrt(64)` 返回的是 `np.float64` 标量，
   NumPy 2 的 NEP 50 下 `float32 / float64 → float64`，随后 `np.where`、softmax、输出投影、
   残差 `h = x + o` 全被提升成 float64，再往后的每一层 matmul 和 151936 维的 `lm_head`
   都在 float64 上跑（`hf @ head` 从 16 ms 变 450 ms）。
   修复：`self.scale = self.hd ** -0.5`（Python float），`scores = (...) * self.scale`，
   并在 `forward` 首尾加 `assert h.dtype == DT` 防止回归。
   对话 0.99 tok/s → **14–16 tok/s**；4 个 prompt 的贪心生成与 transformers(fp32) 3 个逐位一致、
   1 个 22/32（见 `Qwen实测.md` §4）。
2. **KV cache 每 token `np.concatenate`**。换成预分配的 `KVCache`（按 2 倍增长到 `max_pos`，
   `truncate(n)` 回滚，`n` 为已填位置），支持最大上下文外抛 `ContextLengthError`；
   `forward` 接受 `KVCache` 或 `None`。S=28 解码 73 ms/步，S=1000 77.8 ms/步（基本不随长度涨）。
3. **GQA 用 `np.repeat` 复制 KV**。改成 broadcast：`q.reshape(T, KV, rep, hd).transpose(1,2,0,3) @ kh.transpose(0,1,3,2)`。
4. **serve 的假 SSE**：v1.1.0 是先生成完再按 8 字切片发 chunk；现在 `forward` 逐 token 回调，
   每个 token 一个 `data:` 事件（间隔 ~65 ms），`on_token` 返回 True 可提前停止解码。

## 新增

- **prompt-lookup 投机解码**（`lookup_draft()` + `generate(..., lookup=N)`，CLI `--lookup N`，默认关）：
  从上下文里找最长后缀重复，把它后续 ≤8 个 token 当草稿，一次多位置前向批量验证，
  `KVCache.truncate()` 回滚。**仅贪心路径，与逐 token 贪心逐位一致**（有断言测试）。
  重复文本 prompt：14.3 → 16.95 tok/s（drafted 32 / accepted 20，4 轮）；但无重复时 draft 落空反而变慢，
  所以默认关闭。加速上限只有 ~1.2×，原因是本机 OpenBLAS 小批量 sgemm 没有吞吐优势
  （T=1 gemv 0.4 ms vs T=2..16 sgemm 恒 2.1–2.2 ms）。
- **serve**：真逐 token SSE、`stop`（字符串或列表，流式命中即截断并停止解码）、
  `finish_reason`（`stop`/`length`）、`stream_options.include_usage`、`--max-pos`、
  `ContextLengthError` → 400（附 `context length N exceeds max_pos M`）、`/health`。
- **chat CLI**：`--max-pos`、`--lookup`；多轮用 `kv.n` 记账，将超 `max_pos` 时自动重置对话。
- **测试 16 条**（原 8 + 8）：`KVCache` 增长/截断、`ContextLengthError`、`lookup_draft` 三种情形、
  真实模型集成测试（dtype 保持 float32、增量==整批、truncate+refill 一致、lookup==plain 贪心、
  上下文超限抛错），`@skipUnless(models/qwen05b.hbe)`。全量 25 条通过。
- **`Qwen实测.md` §4.1**：这一轮试过并否决的方向（f16 常驻 + astype、numpy f16 matmul、
  torch int8 `_int_mm` 0.101 ms 的速度与精度代价）。

## 数字更正

- 上一版「内存带宽实测 2.9 GB/s（memcpy 175 ms）」是 `np` 单线程 copy 的速度（3–4 GB/s），
  不是 BLAS GEMV 的带宽。实测 OpenBLAS `896×4864` 单行 GEMV 0.445 ms ≈ 39 GB/s，
  整条解码链 2.0 GB / 68 ms ≈ **28–29 GB/s** 有效读带宽。
- `qwen_tier_results.json` 用修复后的代码重跑（dev 24：15.56 tok/s、55.97 MB/token、192/24 命中、
  RSS 2309 MB；dev 4/12/18：0.99–1.02 tok/s，仍是反量化主导）。
- README / Qwen实测.md / 运行时报告.md §4.5 / 验收.md 中基于 float64 前的旧速率、
  旧 RSS 已全部替换。

## 没做 / 不做

- **torch int8（W8A8）后端**：写了原型（per-row int8 权重 391 MB + per-token int8 激活 +
  `torch._int_mm`），实测**整条 forward 152 ms/token（5.5 tok/s）**，比 numpy 的 68 ms 慢一倍多——
  拆开是 mlp 132 ms / qkv+rope 38 ms / attn 30 ms：batch=1 时几十个小算子的调度开销盖过 int8 的带宽优势，
  而且 logits 误差 mean 0.39（默认块量化 0.063）。**否决、原型已删**；结论记在 `Qwen实测.md` §4.1。
- 训练出的 draft（early-exit 层裁剪 top-1 一致 0–1/4，22 层才 3/4 且 OOM）。
- batch>1、paged attention、chunked prefill、beam search。
