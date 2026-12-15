# models/

两个**真训过**的模型，都是 HBEM 容器（`runtime/` 读得懂），都随仓库一起分发，
所以 clone 下来就能跑，不需要自己训练。

| 文件 | 大小 | 角色 |
|---|---|---|
| `tiny_moe.hbe` + `.tok.json` | ≈ 4.8 MB | 主模型：3 层 / 8 专家 / top-2 / d=128 / 词表 159 |
| `draft.hbe` + `.tok.json` | ≈ 0.3 MB | 草稿模型：1 层 / 单专家（退化为稠密 FFN）/ d=64 |
| `qwen05b.hbe` + `.tokenizer.json` | ≈ 720 MB | **真模型**：Qwen2.5-0.5B-Instruct，494 M 参数。**不随仓库分发**（超 100 MB） |

## 它们是什么

字符级 MoE 语言模型。训练语料是本仓库自身的代码与文档，外加本机
`reference/MNN/source` 的 C++ 源码（截断到 2 MB），所以它学到的是 C++ 风格的字符序列。

**它不是通用的语言模型，也不该被当作文本生成质量来评价。** 它的作用是给引擎一个
有结构、可以对错的输出目标：能续出 `static int forward(const float* x)` 这种形态，
就说明 token 循环、KV cache、采样、int8 反量化这条链是通的。

## 怎么复现

```sh
# 主模型（本机 2 核算力约 3.8 小时）
python3 -m runtime.train --steps 2600 --bs 8 --seq 128 --lr 3e-3 \
  --layers 3 --d 128 --expert-hidden 256 --experts 8 --topk 2 \
  --out models/tiny_moe --limit 2000000

# 草稿模型（约 30 分钟，复用主模型的词表）
python3 -m runtime.train --steps 900 --bs 16 --seq 96 --lr 4e-3 \
  --layers 1 --d 64 --expert-hidden 192 --experts 1 --topk 1 \
  --out models/draft --tok-from models/tiny_moe.tok.json --limit 2000000
```

`*.ckpt.npz` 是训练中途的 fp32 权重快照，用于断点重来，不随仓库分发（`.gitignore`）。

## 真模型：qwen05b.hbe

不提交（720 MB），一条命令、15 秒就能从 HF 原始权重生成，tokenizer 已随仓库给出：

```sh
HF_ENDPOINT=https://hf-mirror.com python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='qwen')"
python3 -m runtime.convert_qwen --src qwen --out models/qwen05b --block 32
python3 -m runtime.chat --prompt "你好，请用一句话介绍你自己。"
```

容器构成：层权重 int8（块 32）+ 嵌入 f16（bf16→f16 无损）+ 每层张量连续排列。

## 超参

| 项 | 主模型 | 草稿 |
|---|---|---|
| n_layer | 3 | 1 |
| d_model / n_head | 128 / 4 | 64 / 2 |
| n_expert / top_k | 8 / 2 | 1 / 1 |
| expert_hidden | 256 | 192 |
| 词表 | 159（字符级） | 同主模型 |
| 量化 | int8，块 64，非对称 | 同 |
| 参数量 | ≈ 2.6 M | ≈ 42 K |