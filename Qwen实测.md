# Qwen2.5-0.5B 实测：这次是真的模型

上一版的 `runtime/` 用的是自训的 2.6 M 字符级模型。它证明了路径通，但它不是"能用的模型"——
问它问题，它只会续写 C++ 风格的字符串碎片。

这一版接入 **Qwen2.5-0.5B-Instruct**：494 M 参数，24 层，14 查询头 / 2 KV 头，head_dim 64，
rope_theta 1e6，真实词表 151936。权重是从 HuggingFace 下载的原始 checkpoint，
转成 HBEM 容器后由**手写的前向**跑，没有任何一行经过 transformers 的 forward。

```
$ python3 -m runtime.chat --prompt "用一句话解释什么是混合专家模型（MoE）。" --n 40
[load 1.9s] dev_layers=24 (max 24), rp=1.1
prompt 30 tok
------------------------------------------------------------
混合专家模型（MoE）是一种将多个专家的知识和经验进行融合，以提高预测准确性的方法。
------------------------------------------------------------
prefill 1.8s | 25 tok in 1.6s = 15.30 tok/s
```

> **v1.3.0 起默认走 C 内核**（`--backend auto`，有 gcc 时自动编译 AVX-512 内核，见 §5.6）：
> 同一条命令现在是 `prefill 0.27s | 25 tok in 1.1s = 22.3 tok/s`，加载 0.4 s、RSS 760 MB。
> 下面 §3–§5.5 的数字是 numpy 路径（`--backend numpy`）的。

> **v1.2.0 提速 12–15×。** 上一版这里写的是 `prefill 4.9s | 0.99 tok/s`。原因是 attention 里
> `np.sqrt(self.hd)` 返回的是 `np.float64` 标量（NEP 50），`float32 / float64 → float64`，
> 于是整条前向——每一层 matmul、最后 151936 维的 lm_head——全部被提升成 float64。
> 改成 `self.scale = self.hd ** -0.5` 后单 token 从 ~800 ms 降到 ~68 ms，细节见 §4。

另外三条，同样的机器、同样的命令行：

```
$ python3 -m runtime.chat --prompt "1+1=？只回答数字。" --n 12
2

$ python3 -m runtime.chat --prompt "你是谁？" --n 30
我是来自阿里云的超大规模语言模型，我叫通义千问。

$ python3 -m runtime.chat --prompt "用三句话说明为什么小内存跑大模型需要分层。" --n 24
1. 小内存无法处理大规模数据，导致训练效率低下。
2. 大模型的复杂性使得……
```

这是 2 核、4 GB、没有 GPU 的机器上，用纯 numpy 跑出来的。

## 1. 先证明它和 transformers 算的是同一件事

三个 prompt，同一份权重，与 transformers fp32 逐 logits 对照（151936 维，比到每一位）：

| prompt | top-1（HF / 本引擎） | argmax 相同 | top-5 重合 | max abs diff | mean abs diff |
|---|---|---|---|---|---|
| `1+1=` | `2` 17.98 / `2` 17.97 | ✓ | 5/5 | 0.45 | 0.063 |
| `The capital of France is` | ` Paris` 17.22 / ` Paris` 17.27 | ✓ | 4/5 | 0.45 | 0.099 |
| `中国的首都是` | `____` 17.88 / `____` 17.89 | ✓ | 5/5 | 0.49 | 0.064 |

偏差全部来自 int8 块量化，不是实现误差：如果实现错了，三个 prompt 的 argmax 不会都刚好落在
同一个 token 上，也不会都只差 0.0x。

**块大小是这条曲线上的旋钮**（同一份权重，只改 `--block`）：

| 量化块 | 容器 | max abs diff | mean abs diff | 结论 |
|---|---|---|---|---|
| 64 | 675 MB | 0.74–0.91 | 0.098–0.144 | 省盘，但边缘 token 会翻 |
| **32（默认）** | **720 MB** | **0.45–0.49** | **0.063–0.099** | 平衡点 |
| 16 | 809 MB | 0.32–0.45 | 0.037–0.041 | 最准，代价 +12% 盘 |

块越小，误差近似单调降低（mean 从 0.10 → 0.064 → 0.04），而磁盘只多 7%/20%。
在 0.5B 这个量级上，`--block 16` 是最便宜的正确性投资。默认取 32 是为了让 4 GB 机器
在 dev_layers=24 时还有余量（峰值 RSS 3.3 GB）。

## 1.5 一个必须记下来的坑：嵌入表不能 int8

第一版把 embedding 也按块 64 量化了，结果它把 `1+1=` 答成 **`3`**（`3` 的 logit 16.86 反超
`2` 的 16.5）。查了三轮才定位：

- 用 fp32 的 embed/lm_head 替掉 int8 那对，同一份层权重立刻答 `2`（17.97），与 HF 的 17.98 一致；
- 原因不是实现，是**精度分配错了**：embedding 被每个 token 读、又被 lm_head 用（tied），
  它的量化误差直接进 logits，而且 151936 行的长尾 token 都在争同一个 8 位；
- 但 transformer 层的输出要过 RMSNorm、softmax、残差，误差有缓冲。

**bf16 → f16 是无损的**（bf16 尾数 7 位 < f16 的 10 位），512 MB 的 f16 表换 272 MB 常驻、
磁盘 +136 MB，换来 `1+1=2`。所以现在 embed 存 f16、层存 int8 块量化——**不同张量用不同位宽**，
这是 MNN 那套「按访问模式选精度」的直接应用，不是统一 int8 能替代的。

## 1.6 贪心生成：24 个 token 里前 22 个逐位相同

logits 对得上是一回事，**生成序列对得上**是另一回事（一个 token 偏了后面全变）。用同一组
token id、同一 `repetition_penalty=1.1`、都贪心：

```
prompt（ChatML，33 token）: <|im_start|>system ... user 用三句话说明为什么小内存跑大模型需要分层。
HF   : [16, 13, 58230, 237, 111390, 101068, 54542, 105483, 20074, 3837, 100673, 104034,
        101991, 111616, 8997, 17, 13, 40666, 100, 104949, 9370, 102181, 26381, 33108]
本引擎: [16, 13, 58230, 237, 111390, 101068, 54542, 105483, 20074, 3837, 100673, 104034,
        101991, 111616, 8997, 17, 13, 40666, 100, 104949, 9370, 102181, 33071, 104193]
        └────────────── 22 个 token 完全一致 ──────────────┘  ↑ 第 23 个分叉
```

第 23 个 token 处 HF 取 `和`、本引擎取 `复杂性`——两者的 logit 差不到 0.2，而这一位置的
量化误差就是 0.2 量级。这正好画出 int8 的边界：**误差小于 top1/top2 间距时序列逐位相同，
误差大于间距时立刻分叉，然后越走越远**（自回归的蝴蝶效应）。

顺便排掉一个假警报：一开始直接拿 `transformers.generate` 对比，发现**第一个 token 就不同**
（HF 给 `1`，我给 `小`）。查下来不是引擎的错——Qwen 的 `generation_config.json` 默认带
`repetition_penalty: 1.1`，而 prompt 里出现过"小内存"的"小"，被惩罚后 `1` 反超。
原始 logits 两边都是 `小` 20.74、一模一样；把 `--rp 1.1` 加上，两边立刻一致。
所以现在 `runtime.chat` 默认 `--rp 1.1`，与官方配置对齐。

prefill 长度不影响正确性（同一份权重，取最后一个位置的 logits）：

| prefill 长度 | 5 | 10 | 20 | 33 |
|---|---|---|---|---|
| max abs diff | 0.31 | 0.94 | 0.23 | 0.20 |
| mean abs diff | 0.058 | 0.142 | 0.035 | 0.034 |
| argmax 相同 | ✓ | ✓ | ✓ | ✓ |
| top-5 重合 | 5/5 | 5/5 | 5/5 | 5/5 |

误差不随长度累积——这符合"块量化是逐块独立误差"，也说明 KV cache 拼接与位置续接没写错。

## 2. 架构：和 HF 一一对应

| 组件 | 实现 |
|---|---|
| RMSNorm | `(x / rms(x)) * w`，eps 从 config 读 |
| QKV | 三个独立投影，**带 bias**（Qwen2 有，Llama 没有） |
| GQA | 2 个 KV 头 → 每个重复 7 次到 14 头 |
| RoPE | rotate_half 布局，theta=1e6，位置从 KV 长度续 |
| 注意力 | 因果 mask，1/sqrt(64) 缩放，softmax 数值稳定化 |
| MLP | SwiGLU：`silu(x@gate) * (x@up) @ down` |
| lm_head | 与 embedding 共享（tied），单独物化成 `(d, vocab)` 以便连续 GEMM |

权重在容器里是**转置存储**的（`(in, out)`）。HF 的 `(out, in)` 布局下，
`x @ W.T` 会让 numpy 每次 matmul 都复制整个矩阵——0.5B 模型上这是 20 倍的浪费。

## 3. 层流式：三级调度在真模型上值多少

`dev_layers` 控制有多少层以 fp32 常驻（每层 61 MB）。超出部分留在盘上（每层 15.4 MB int8），
命中时 `pread` 一次整层、反量化、进缓存。

| dev_layers | tok/s | 每 token 读盘 | 层命中 | 反量化耗时 | 峰值 RSS |
|---|---|---|---|---|---|
| 4 | 0.993 | 503.8 MB | **0 / 216** | 8.5 s | 1203 MB |
| 8 | 1.004 | 503.8 MB | **0 / 216** | 8.6 s | 1449 MB |
| 12 | 1.022 | 503.8 MB | **0 / 216** | 8.6 s | 1669 MB |
| 18 | 1.010 | 503.8 MB | **0 / 216** | 9.0 s | 2018 MB |
| 24 | **15.56** | 56.0 MB | 192 / 24 | 1.5 s | 2309 MB |

（v1.2.0 修复 dtype 后重测，8 个新 token 一轮；`qwen_tier_results.json` 是这次的原始输出。
流式档位（4–18 层）仍是 ~1 tok/s：它们的瓶颈不是 matmul，而是每 token 把 20 层 1.2–1.5 GB 的
int8 反量化成 fp32 再写回内存，所以 float64 修复对它几乎没影响——这本身是一条结论。）块 32 比块 64 的 scale 多一倍，
所以每 token 读盘从 453.6 MB 涨到 503.8 MB——流式路径上，精度是用 IO 换的。）

**注意第三列：只要容量小于 24，命中率恒为 0。** 这不是 bug，是 dense 模型的结构决定的：

- 每个 token 都必须按固定顺序过完 0→23 层；
- 容量 4 时，缓存的是 0–3 层，下一层访问 0 时它们已被 20、21、22、23 挤掉；
- 于是每一层、每个 token 都是冷读——LRU 在循环访问模式下等价于直接映射。

对照 MoE 模型（`runtime/` 里的 tiny_moe，24 条专家记录）：
`dev_records=2` 时命中率也是 0，但 `dev_records=8` 就有 **72% 命中**（407/564）。
因为路由有局部性——热门专家会被反复选中；而 dense 层的访问序列是周期的，没有局部性。

**结论：Magnitude 式「把权重分层放盘上、按需取」对 MoE 有效，对 dense 模型只有在容量够装
全部层时才有效。** 装不下就是全冷读，而且是每 token 一遍。这不是实现问题，是访问模式问题。

## 4. 15 tok/s 是从哪来的，又卡在哪

**先更正上一版的一个错误数字。** 上一版写"这台机器内存带宽实测 2.9 GB/s（256 MB memcpy
175 ms）"，那是 `np` 的单线程 `copy` 速度（实测 3–4 GB/s），不是 BLAS GEMV 能拿到的带宽。

- 整机带宽：OpenBLAS（`scipy-openblas` 0.3.34，SkylakeX 内核，2 线程）做单行 GEMV
  `896×4864` 用 0.445 ms → **~39 GB/s**；整条解码链 2.0 GB 权重 / 68 ms → 有效读带宽 **~28–29 GB/s**。
  对一台双通道机器，这是合理水平。
- 所以上一版"2.0 GB / 2.9 GB/s = 0.69 s 理论下限"的推算方式作废，新的实测是：

| 项目 | 数值 |
|---|---|
| 单 token 解码（24 层全驻留） | **~65–68 ms** |
| 其中 lm_head `h @ head`（1×896 @ 896×151936，544 MB fp32） | ~16–17 ms |
| 其中 24 层 transformer（每层 4 个 896×896 + 3 个 896×4864） | ~50 ms |
| 对话端到端 | **14–16 tok/s** |
| 冷启动（load 1.9 s + 首次 prefill 1.7–2.5 s，含 24 层从盘反量化一次） | ~4 s |

**v1.2.0 修掉的 float64 泄漏**是这一轮最大的单项收益：`scores = qh @ kh.T / np.sqrt(self.hd)`，
`np.sqrt(64)` 是 `np.float64`，NumPy 2 的 NEP 50 下 `float32 / float64 → float64`，随后
`np.where`、softmax、`o`、残差 `h = x + o` 全部变成 float64，再往后的每一层 matmul 和
`logits(hf)` 都在 float64 上跑（`hf @ head` 从 16 ms 变 0.45 s）。修法是一行：
`self.scale = self.hd ** -0.5`（Python float），并在 `forward` 首尾 `assert h.dtype == DT`。
800 ms → 68 ms，**12×**。

**流式（dev=4）为什么还只有 1 tok/s**：每 token 额外从盘读 504 MB（int8），再把 20 层
1.2–1.5 GB 写成 fp32，反量化（8.5 s / 8 token ≈ 1 s/token）完全盖过了计算。这和上一版结论
一致，只是数字从 0.45 → 0.99 tok/s。

> 当 DEVICE 是真正更快的介质（VRAM、HBM）时，多占内存、少读盘才划算；
> 当 DEVICE 只是 RAM、SSD 和 RAM 抢同一条总线时，**反量化 + 读盘的代价高于省下的内存**。
> 2 核 4 GB 的机器属于后者，所以这里的最优解是 `dev_layers=24` —— 尽量全驻留。

仿真层（`hybrid_engine/`）测的是前一种情形（RTX3090 + NVMe），所以它的最优解是流式 + 预取。
两个结论不矛盾，前提不同。

### 4.1 这一轮试过、并明确否决的方向

| 尝试 | 结果 | 结论 |
|---|---|---|
| 权重常驻 f16 + 分块 `astype(f32)` 再 GEMV | 比 f32 慢 ~10× | astype 比 GEMV 还贵，否决 |
| numpy `f16 @ f16` | 14 ms vs f32 0.49 ms | numpy 没有快半精度内核，否决 |
| 批量验证投机（一次前向 T=2..16） | sgemm 在 `896×4864` 上 T=2..16 恒为 2.1–2.2 ms（T=1 gemv 0.4 ms） | 小批量 sgemm 在这颗 CPU 上没有吞吐优势，lookup 加速被吃掉（见 §4.5） |
| torch int8 W8A8 后端（`torch._int_mm`，已写成原型并实测） | 微基准里 (1,896)@(896,4864) int8 0.24 ms vs f32 0.36 ms；但整条 forward **152 ms/token（5.5 tok/s）**，比 numpy 的 68 ms 慢一倍多。拆开看：mlp 132 ms、qkv+rope 38 ms、attn 30 ms —— batch=1 时几十个小算子的调度开销盖过 int8 的带宽优势；logits 误差 mean 0.39（vs 默认块量化 0.063） | **否决，不进仓库**（原型已删）。numpy 路径已贴近这颗 CPU 的 BLAS 读带宽上限 |
| 层裁剪 early-exit draft | top-1 一致 0–1/4 | 不可用，见 §4.5 |

## 4.5 投机解码为什么没有搬到真模型上（负结果）

tiny_moe 上投机解码是有效的（IO 受限时 +29%~39%）。搬到 Qwen 上的第一步是造一个 draft：
最自然的选择是"取前 N 层 + 同一个 lm_head"（early exit，不需要训练）。

`runtime/convert_qwen.py --n-layers N` 就是干这个的。四个 prompt 上，用裁剪模型与完整 24 层
比较**同一个位置的 top-1**：

| 保留层数 | top-1 与 24 层一致 | top-5 里包含 24 层的 top-1 |
|---|---|---|
| 4 | 0/4 | 0/4 |
| 8 | 0/4 | — |
| 12 | 0/4 | 1/4 |
| 16 | 1/4 | 1/4 |
| 18 | 0/4 | 1/4 |
| 20 | 0/4 | 0/4 |
| 22 | 3/4 | 3/4 |
| 24 | 4/4 | 4/4 |

裁剪到 8 层的模型输出是 `//================================================================`
这种代码碎片——它的隐状态还没进入"可解码"的流形。直到 22 层才勉强跟上，而 22 层只省 8% 算力。

样本只有 4 个 prompt，所以"16 层 1/4、20 层 0/4"这种非单调很可能是噪声，不该过度解读；
但**前 18 层整体不可用**这个结论足够稳。这条负结果和 Qwen 自己做 MTP 的做法一致：
**draft 需要专门训练，不能白拿**。在 2 核 CPU 上训一个 0.5B 的 draft 不在可行范围内。

第二条更硬的限制是内存：target 全驻留 3.34 GB，draft（22 层）再要 0.55 GB，
两个同时驻留直接 OOM（实测 exit 137）。投机解码要求 draft 和 target **同时**在内存里，
4 GB 装不下。所以这条路径在这台机器上双重不可行——不是因为算法，是因为模型规模和内存。

### 4.6 prompt-lookup 投机解码：不加 draft 模型的那种

专门训练的 draft 不可行，但还有一条不需要训练的路——**prompt-lookup**：如果当前上下文末尾
的 n-gram 在前面出现过，就把它后面跟的 token 当作草稿（至多 8 个），用一次多位置前向
（`T = 1 + len(draft)`）批量验证，接受最长一致前缀，再用 `KVCache.truncate()` 回滚多余位置。

`runtime/qwen.py` 已实现 `lookup_draft()` 与 `generate(..., lookup=N)`（仅贪心路径），
CLI 用 `--lookup N` 打开（默认关）。性质：

- **与逐 token 贪心逐位一致**（测试里断言，两个 prompt 实测 `equal=True`），不是近似；
- 命中时加速：重复文本 prompt 上 14.3 → 16.95 tok/s（drafted 32 / accepted 20，4 轮）；
- 但在 `1+1=` 这种没有重复上下文的 prompt 上 draft 落空（drafted 6 / accepted 1，反被拖慢到
  5 tok/s，vs 直接解码 26.6 tok/s）——所以**默认关闭**，适合长文总结、代码补全这类重复度高的场景；
- 加速幅度只有 ~1.1–1.2×，上限受 §4.1 里那条"sgemm 小批量无吞吐"限制，不是算法错。

## 5. 复现

```sh
# 1. 下载权重（需要 huggingface_hub；用镜像更快）
HF_ENDPOINT=https://hf-mirror.com python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='qwen')"

# 2. 转成 HBEM（约 15 秒，720 MB：层 int8 块量化 + 嵌入 f16）
python3 -m runtime.convert_qwen --src qwen --out models/qwen05b --block 32
#    更准：--block 16（809 MB）   更省：--block 64（675 MB，边缘 token 会翻）

# 2b. 只保留前 N 层（做 early-exit 实验）
python3 -m runtime.convert_qwen --src qwen --out models/draft8 --n-layers 8

# 3. 对话
python3 -m runtime.chat --prompt "你好" --n 40
python3 -m runtime.chat --prompt "你好" --dev-layers 4   # 强制层流式

# 4. 容量扫描
python3 -m runtime.bench_qwen --n 8
```

`models/qwen05b.hbe`（720 MB）不进 git，仓库里只有转换脚本——一条命令、15 秒就能重新生成。

## 5.5 当一个真正的服务用

`runtime/serve.py` 是纯标准库的 HTTP 层，说 OpenAI 的协议：

```
$ python3 -m runtime.serve --port 8080
[serve] loaded in 1.8s, http://127.0.0.1:8080/v1  model=qwen2.5-0.5b-hbe

$ curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"用一句话介绍你自己。"}],"max_tokens":24}'
{"id": "chatcmpl-hbe-...", "object": "chat.completion",
 "choices": [{"index": 0, "finish_reason": "stop",
              "message": {"role": "assistant",
                          "content": "我是一个AI助手，可以帮助您解决问题和提供信息。"}}],
 "usage": {"prompt_tokens": 13, "completion_tokens": 13, "total_tokens": 26},
 "_engine": {"tok_per_s": 16.66, "prefill_s": 2.79, "wall_s": 3.59}}
```

v1.2.0 起 `stream: true` 是**真的逐 token SSE**（每个 token 一个 `data:` 事件，约每 65 ms 一个），
不再是"先生成完再切片"；支持 `stop`（字符串或列表，流式会在命中处截断并立刻停解码）、
`finish_reason`（`stop` / `length`）、`stream_options.include_usage`、`--max-pos`；
上下文超长返回 400 并给出 `context length N exceeds max_pos M`。

官方 `openai` SDK（这里 3.60）把 `base_url` 指过来就能用，流式也通：

```python
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
for ch in c.chat.completions.create(model="qwen2.5-0.5b-hbe", stream=True,
        messages=[{"role": "user", "content": "1+1=？"}], max_tokens=6):
    print(ch.choices[0].delta.content or "", end="")
# 1+1=2
```

`_engine` 字段是我加的、非标准的：把 prefill 时间、tok/s、读盘统计一起返回。
不支持的请求（`tools`、`n>1`）返回 400 并说明原因，而不是假装支持。

## 5.6 原生 C 内核（v1.3.0）：把每 token 的读量从 2.0 GB 压到 761 MB

numpy 路径已经贴着这台机器的 DRAM 带宽上限（2.0 GB ÷ 68 ms ≈ 29 GB/s），再优化 BLAS 没用。
要继续快只有少读字节：`runtime/csrc/hbe_fast.c`（AVX-512 intrinsics + OpenMP，ctypes 加载，
首次使用 `gcc -O3 -march=native -fopenmp -shared -fPIC` 自动编译，没 gcc 就自动退回 numpy）：

- `hbe_qgemm`：直接读容器里的 int8 码本 + 每 (行, 输出块) 的 `s,z`，在寄存器里 `w = q*s + z`
  再做 fp32 FMA（2 行展开；单并行区 + barrier 归约；`in*out ≥ 2M` 才用 2 线程）。
  24 层不再常驻 1.46 GB fp32，而是 391 MB 码本 + 98 MB scale/zero。
- `hbe_head_f16`：tied lm_head 直接读 272 MB f16 嵌入表（v1.1.0 的 f16 无损事实在这一版终于兑现成
  省内存 + 省带宽），不再物化 544 MB 的 fp32 头。

| 指标（2 核 / 4 GB） | numpy（v1.2.0） | **C 内核（v1.3.0）** |
|---|---|---|
| 单 token 解码 | ~68 ms | **~45 ms**（40 步采样 median 45.5） |
| 对话吞吐 | 14–16 tok/s | **~22 tok/s** |
| 30-token prefill | 1.7–2.5 s | **0.27 s** |
| 加载（热页缓存） | ~1.8 s | **0.4 s** |
| 常驻 RSS | ~2.3 GB | **~760 MB** |
| 每 token 权重读量 | 2.0 GB | **761 MB** |

数值：同一份权重、同一个反量化公式、fp32 激活，只差求和顺序——与 numpy 路径 logits 最大差
**4.8e-5**（mean 6.4e-6），与 HF refs 的对照表完全不变（argmax 3/3，max 0.45/0.45/0.49），
四个对话 prompt 的贪心输出与 numpy/HF 逐位相同（`tests/test_fast.py` 断言）。

带宽剖面（为什么是 1.5× 而不是 3×）：24 层 490 MB 约 29 ms（~17 GB/s）、f16 头 272 MB 12.1 ms
（22 GB/s）、attention/RoPE/RMSNorm numpy 约 2.5 ms；2 线程 copy 实测 ~24 GB/s、单线程流读 ~10 GB/s——
已经贴着带宽上限。再往下要动量化位宽（VNNI W8A8 需要把容器布局改成沿 K 分块再重排量化，
会改精度），这一版不做。

用法：`python3 -m runtime.chat --backend auto|numpy|fast --threads 2`；`runtime.serve` 同样有
`--backend/--threads` 并在启动时打印 `backend=fast(avx512 c)`。

## 6. 与 transformers 的边界

- Qwen 上的投机解码只有无需训练的 prompt-lookup（§4.6），没有训练出的 draft（原因见 §4.5）。
- 采样已实现贪心、温度、top-k、top-p、repetition penalty（与 HF 的同名语义一致），
  没有 beam search、没有 min-p/典型采样等更花哨的截断。
- 我们**没有**实现 batch>1、paged attention、chunked prefill。
- KV cache 自 v1.2.0 起是预分配的 `KVCache`（按 2 倍增长到 `max_pos`，`truncate(n)` 支持投机回滚），
  不再是每 token `np.concatenate`；实测 S=28 解码 73 ms/步，S=1000（cap 1024）77.8 ms/步，基本不随长度涨。
- 位置上限默认 2048（`max_pos`），Qwen 原生支持 32768；这里受内存与速度限制。
  `Qwen2(max_pos=...)` 按 24×2×max_pos×64×4 B 预分配 KV，调大要算内存。
- Qwen 上有 prompt-lookup 投机解码（`--lookup N`，默认关，贪心路径与逐 token 完全一致，见 §4.6），
  但没有训练出来的 draft 模型（early-exit 和内存两条路都走不通，见 §4.5）。
- 没做 torch int8 后端（§4.1 的负结果）；v1.3.0 换成了自己写的 AVX-512 C 内核（§5.6），
  不改量化格式、精度与 numpy 路径等价。Windows / 无 gcc 环境自动退回 numpy。
- 0.5B 的常识本身就有限：分层那题它列了三条理由，但一条也没说到"显存/内存容量"这个点上。
  同 prompt、同参数下 transformers 输出一样——所以这是模型能力问题，不是引擎问题。

这些都不影响"它算得对"这个结论，但会影响"它能当生产引擎用"这个结论。它不是。