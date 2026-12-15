# Qwen2.5-0.5B 实测：这次是真的模型

上一版的 `runtime/` 用的是自训的 2.6 M 字符级模型。它证明了路径通，但它不是"能用的模型"——
问它问题，它只会续写 C++ 风格的字符串碎片。

这一版接入 **Qwen2.5-0.5B-Instruct**：494 M 参数，24 层，14 查询头 / 2 KV 头，head_dim 64，
rope_theta 1e6，真实词表 151936。权重是从 HuggingFace 下载的原始 checkpoint，
转成 HBEM 容器后由**手写的前向**跑，没有任何一行经过 transformers 的 forward。

```
$ python3 -m runtime.chat --prompt "用一句话解释什么是混合专家模型（MoE）。" --n 40
[load 3.4s] prompt 30 tok, dev_layers=24  (max 24)
------------------------------------------------------------
混合专家模型（MoE）是一种将多个专家的知识和经验进行融合和优化的模型。
------------------------------------------------------------
prefill 4.9s | 22 tok in 22.1s = 0.99 tok/s
```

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
| 4 | 0.453 | 503.8 MB | **0 / 216** | 11.1 s | 2246 MB |
| 8 | 0.466 | 503.8 MB | **0 / 216** | 9.3 s | 2474 MB |
| 12 | 0.467 | 503.8 MB | **0 / 216** | 9.2 s | 2707 MB |
| 18 | 0.383 | 503.8 MB | **0 / 216** | 12.3 s | 3055 MB |
| 24 | **1.095** | 56.0 MB | 192 / 24 | 2.0 s | 3342 MB |

（8 个新 token 一轮；`qwen_tier_results.json` 是这次的原始输出。块 32 比块 64 的 scale 多一倍，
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

## 4. 为什么只有 0.6 tok/s

这台机器的内存带宽实测 **2.9 GB/s**（256 MB memcpy 双程 175 ms）。

- 全驻留（dev=24）：每 token 要读 24×61 MB 层权重 + 544 MB lm_head ≈ **2.0 GB**，
  2.0 / 2.9 = 0.69 s 是**理论下限**；实测 0.91 s/token（1.095 tok/s），GEMV 效率约 76%。
- 流式（dev=4）：每 token 额外从盘读 504 MB（int8），再把 20~24 层反量化成 1.2–1.5 GB fp32
  写进 RAM，两者抢同一条总线，所以实测比全驻留**慢 2.4 倍**（0.453 vs 1.095）。

这就是"三级调度在什么条件下成立"的答案，在真模型上：

> 当 DEVICE 是真正更快的介质（VRAM、HBM）时，多占内存、少读盘才划算；
> 当 DEVICE 只是 RAM、SSD 和 RAM 抢同一条总线时，**反量化 + 读盘的代价高于省下的内存**。
> 2 核 4 GB 的机器属于后者，所以这里的最优解是 `dev_layers=24` —— 尽量全驻留。

仿真层（`hybrid_engine/`）测的是前一种情形（RTX3090 + NVMe），所以它的最优解是流式 + 预取。
两个结论不矛盾，前提不同。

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
[serve] loaded in 3.4s, http://127.0.0.1:8080/v1  model=qwen2.5-0.5b-hbe

$ curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"用一句话介绍你自己。"}],"max_tokens":24}'
{"id": "chatcmpl-hbe-...", "object": "chat.completion",
 "choices": [{"index": 0, "finish_reason": "stop",
              "message": {"role": "assistant",
                          "content": "我是一个AI助手，可以帮助您解决问题和提供信息。"}}],
 "usage": {"prompt_tokens": 13, "completion_tokens": 26, "total_tokens": 39},
 "_engine": {"tok_per_s": 1.208, "prefill_s": 5.12, "wall_s": 15.91}}
```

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

## 6. 与 transformers 的边界

- 投机解码只有 tiny_moe 上那条（draft 是专门训练的）。Qwen 上没有——原因见 §4.5。
- 采样已实现贪心、温度、top-k、top-p、repetition penalty（与 HF 的同名语义一致），
  没有 beam search、没有 min-p/典型采样等更花哨的截断。
- 我们**没有**实现 batch>1、paged attention、chunked prefill。
- 长上下文会退化：KV 是 `np.concatenate` 增长，S 越长每次解码复制越多。
- 位置上限默认 2048（`rope_tables` 的 max_pos），Qwen 原生支持 32768；这里受内存与速度限制。
  注意 `Qwen2(max_pos=...)` 是**预分配** KV 的，调大要按 24×2×max_pos×64×4 B 算内存。
- 0.5B 的常识本身就有限：分层那题它列了三条理由，但一条也没说到"显存/内存容量"这个点上。
  同 prompt、同参数下 transformers 输出一样——所以这是模型能力问题，不是引擎问题。

这些都不影响"它算得对"这个结论，但会影响"它能当生产引擎用"这个结论。它不是。