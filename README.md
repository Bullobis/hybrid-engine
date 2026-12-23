# hybrid-engine

**把 Magnitude 的三级专家流式、MiniMax 的稀疏 MoE / MTP、MNN 的低比特执行层接到一起，并测出这个组合什么时候才成立。**

一个纯 Python、无 GPU 依赖的可运行原型：策略层（residency + 预取 + 投机回滚）、真实文件后端（4 KiB 对齐、无缓存直读）、执行层（MNN 风格反量化 + 融合 GEMV 参考实现）、以及把它们验到能给出**成立条件**的校准与相图工具。

> 这是调度/驻留策略原型，**不是** GPU kernel 实现，也不是三个上游引擎的 fork。上游 Rust/C++ 引擎需要 CUDA/Metal/Vulkan 与真实 NVMe 设备；本仓库把决定成败的那一层——「预取命中率 vs 投机读放大」——抽出来做成可测量、可复现的东西。

> **v1.10.0 增强兼容性：ARM64 NEON 内核、跨平台按需构建、权重布局/格式自适应、35B 引擎接入 OpenAI 接口。**
> 内核新增 NEON 后端（bf16 / int8 / gptq4 / delta_scan），在 x86 上用 zig 交叉编译 + qemu-aarch64 对拍
> numpy 参考与标量版全部一致（未测真机 ARM 性能）；构建器不再写死 `g++ -march=native -fopenmp`，而是按
> `$HBE_CXX → g++ → clang++ → c++`（Windows 含 `clang-cl/cl`）探测，并依次尝试 带/不带 OpenMP 与
> `-march=native` 的标志组合，线程数改由库内导出函数 `q35moe_set_threads` 设置，`.so/.dylib/.dll` 按平台取名；
> 加载器自动探测张量名前缀（`model.language_model.` / `model.` / 其他），支持 bf16 未量化专家与 f32/f16 稠密
> 权重回退；`runtime.serve` 新增 `--engine qwen4moe` / `q35moe`，通过 `MoEAdapter` 提供 OpenAI 兼容
> `/v1/chat/completions`（含 SSE 流式）。x86 标量构建经 harness 对拍验证。测试 55 passed, 2 skipped。
> 兼容性矩阵（含未实测项）见 [COMPAT.md](COMPAT.md)，细节见 [CHANGELOG-v1.10.0.md](CHANGELOG-v1.10.0.md)。

> **v1.9.0 加了 Q4×Q8 激活量化内核、多 token 权重复用、MoE 按专家分组、MTP 投机解码。**
> 新增 AVX-512 VNNI / AVX2 的 int8 激活 GEMV（`--act8`，默认关；相对 f32 参考误差 ≤0.7%，tiny logits 相对差 3e-5）；
> Q4 GEMV 循环重排为“权重块在外、token 在内”，MoE 在 T>1 时按专家分组一次 GEMV 处理全部命中 token；
> PLE 分片 `madvise(MADV_RANDOM)`；实现 Qwen4 的 MTP draft 层与逐 token 状态快照/回滚（`--mtp D`，默认关）——
> 它在 tiny 夹具与真实权重上投机输出与无投机贪心逐字一致，但在本 2 核 / 4 GB / 限速盘 VM 上实测比无投机慢
> （plain 2.37 s/tok，D=2 7.35 s/tok：验证 batch 触碰约 1.4 GB 未缓存专家页）。测试 40 passed, 2 skipped。
> 见 [CHANGELOG-v1.9.0.md](CHANGELOG-v1.9.0.md)。

> **v1.8.0 给内核加了手写 AVX2+FMA 路径、32 列寄存器驻留的 Q4 GEMV 快路径，以及 MoE 专家后台预读。**
> 没有 AVX-512 的普通 x86（Haswell 及之后，含 12–14 代 Intel、Zen1–Zen3）现在走手写 AVX2+FMA 内核而不是
> 编译器自动向量化回退：专家矩阵 GEMV 单线程 3.49 → **6.67 GB/s**，2 线程达 **11.9 GB/s**，与 AVX-512 构建同档；
> `lm_head`（K=2048,N=248320）2 线程 56 ms（AVX-512 构建）/ 59 ms（AVX2 构建）。路由 top-k 算出后即把本层
> 命中专家的 `qweight/qzeros/scales` 交给一个后台线程逐页预读（每层清空陈旧队列，`--no-prefetch` 可关）。
> 真实 Qwen4-35B-A3B：两种构建输出逐 token 一致（` Paris, and the capital of`），2 核共享 VM 上
> decode 0.42–0.71 tok/s（宿主 load 1–2.6，抖动大），VmHWM ~3.0–3.3 GB。测试 32 passed, 2 skipped（两套库）。
> 见 [CHANGELOG-v1.8.0.md](CHANGELOG-v1.8.0.md)。

> **v1.7.0 加上了 Qwen4-35B-A3B（`qwen4_moe`）文本运行时 `runtime/qwen4moe/`。** 权重为社区 GPTQ-Int4
> `palmfuture/Qwen4-35B-A3B-GPTQ-Int4`（20 个分片 66.95 GB、127 336 个张量，专家 int4 group 32）。
> 从零实现 40 层：30 层 GatedDeltaNet + 10 层 QSA 索引注意力、**hyper-connections**（4 条残差流）、
> **PLE n-gram 嵌入**（16 个 head × 128 分片的 41 GB 哈希表，mmap 每 token 只缺页 16 行 × 256 B）、
> MoE 256 专家 top-8 + shared expert；共用 C++17/AVX-512 内核（给 GPTQ int4 GEMV 加了零点偏移参数
> `zoff`，加载时自动判别 zero / zero−1 两种存储约定）。稠密层 q4 group-32 打包后 **1.3 GB**（425 个矩阵），
> 实测：raw prompt `The capital of France is` → **` Paris, and the capital of Italy is`**；chat 模板问答
> 输出正确；prefill 5 tok 14.9–28.3 s、logits 3.0 s、decode **0.47–0.55 tok/s**（热态单 token ~2 s）、
> 加载 0.6–1.1 s、VmHWM **3.33 GB**（4 GB 无 swap）；与 bf16 稠密比 top-1 相同、top-10 重合 8/10、
> KL=0.133。与 HF `Qwen4MoeForCausalLM`（transformers 5.27.1）在 tiny 夹具上逐 logit 对拍 max|diff| 3–4e-8
> （含 QSA top-k 选择路径与增量状态）。见 [QWEN4.md](QWEN4.md) 与 [CHANGELOG-v1.7.0.md](CHANGELOG-v1.7.0.md)。
> 测试 +9 项（`tests/test_qwen4moe.py`，含 1 项真实权重冒烟，设 `QWEN4MOE_DIR` 运行）。

> **v1.6.0 把 35B 级 MoE 在 2 核 / 4 GB / 无 GPU / 105 MB/s 磁盘上真的跑起来了。** 新增 `runtime/q35moe/`：
> 从零实现 **Qwen3.5-35B-A3B**（官方 GPTQ-Int4，14 分片 24.5 GB）：`mmap` 按需缺页加载（只读 header，0.5 s）、
> C++17/AVX-512 内核（GPTQ int4 GEMV / bf16 GEMV / int8 GEMV / GQA delta_scan）、
> 稠密层 q4 打包（4.4 GB bf16 → 994 MB，251 个矩阵含 `lm_head`）。实测：prompt `The capital of France is`
> → ` Paris.`；prefill 5 tok 34.9 s，decode **0.30 tok/s**（热态单 token 1.0 s），比原始 bf16 稠密的
> 37 s/token 快 **≈35×**；RssAnon 227 MB、VmHWM 3.18 GB。与 HF `Qwen3_5MoeForCausalLM` 逐 logit 对拍
> max|diff| 4.2e-7。见 [QWEN35MOE.md](QWEN35MOE.md) 与 [CHANGELOG-v1.6.0.md](CHANGELOG-v1.6.0.md)。
> 测试 79 → **87 条**（+8 q35moe）。

> **v1.5.0 补齐另外三种模态。** `runtime/whisper/` 从零实现 Whisper-tiny 语音识别（对 HF transformers
> 逐 token 一致，`jfk.flac` 编码 0.93 s + 解码 1.1 s）；`runtime/tts/` 接 Piper VITS 中/英文语音合成
> （RTF 0.64，Whisper 回转可懂）；`runtime/diffusion/` 从零实现 **sd-turbo 文生图**整条 numpy 管线
> （CLIP ViT-L + SD2.1 UNet + Euler 2 步 + VAE 解码，2 vCPU 68.9 s/张，UNet 对 torch fp16 cos 1.00000、
> 2 步 latent cos 0.9999997、VAE 对 torch fp32 maxdiff 1e-5）；`runtime/serve.py --engine q35`
> 提供 OpenAI 兼容的多模态接口（文本 + 图像 base64 data URI + 逐 token SSE），并修掉 C 内核
> `q35_delta_scan` 的 ctypes argtypes 少一个指针导致工作线程段错误的 bug。测试 47 → **79 条**。
> 见 [MODALITIES.md](MODALITIES.md) 与 [CHANGELOG-v1.5.0.md](CHANGELOG-v1.5.0.md)。

> **v1.4.0 加了 Qwen3.5-0.8B 原生多模态（`runtime/q35/`）。** HF `modeling_qwen3_5.py` 逐段对照
> 从零实现：24 层文本（18 层 Gated DeltaNet + 6 层 GQA，partial RoPE + M-RoPE）+ 12 层视觉塔 +
> 2×2 merger + Conv3d patch embed + smart_resize 预处理；HBQ3 容器（f16 1.71 GB / int8 **1.18 GB**）。
> 2 vCPU 实测：文本 prefill T=4 热态 **158 ms**，decode **76 ms/token ≈ 13.2 tok/s**，
> 256×256 一张图视觉塔 **2.4 s**、图像 prefill T=82 **4.6 s**；CLI 真输出
> 「图里有两个图形：一个红色的圆和一个蓝色的正方形。」。逐层对齐 torch fp32：DeltaNet 2.4e-7、
> attention 1.4e-7、视觉塔 1.2e-3。测试 31 → **47 条**。见 [QWEN35.md](QWEN35.md) 与
> [CHANGELOG-v1.4.0.md](CHANGELOG-v1.4.0.md)。

> **v1.3.0 加了原生 C 内核（AVX-512, ctypes, gcc 按需编译）。** 直接读 391 MB int8 码本 +
> 272 MB f16 嵌入表当 lm_head，不再常驻 1.46 GB fp32 层和 544 MB fp32 头：单 token 68 ms → **45 ms**，
> 对话 **~22 tok/s**，prefill 0.27 s，加载 0.4 s，RSS 2.3 GB → **760 MB**；与 numpy 路径 logits 最大差
> 4.8e-5、贪心输出逐位相同。`--backend auto|numpy|fast`，无 gcc 自动退回 numpy。见 [CHANGELOG-v1.3.0.md](CHANGELOG-v1.3.0.md)。

> **v1.2.0 是全面检查：12× 解码提速。** attention 里 `np.sqrt(int)` 返回 `float64` 标量，把整条前向
> 提升成 float64；修掉后单 token 800 ms → 68 ms，对话 **14–16 tok/s**。同时 KVCache 预分配、
> 可选的 prompt-lookup 投机、serve 真逐 token SSE / stop / finish_reason。见 [CHANGELOG-v1.2.0.md](CHANGELOG-v1.2.0.md)。

> **v1.0.0 加了真引擎。** `runtime/` 会真的加载权重、`pread` 读盘、反量化、走 token 循环并输出 token；
> `hybrid_engine/` 仍然只做策略仿真。**两者的 tok/s 不可互相引用**——前者 3 层 / 8 专家 / 2.6 M 参数，
> 后者 62 层 / 256 专家 / 230 B。见 [对比与取舍.md](对比与取舍.md)。

> **v0.2.0 修了口径，结论因此变了。** 预取字节现在在 DMA 完成时刻才到账（v0.1.0 里它们不进时间轴），命中率拆成「严格 / 含迟到」两列。**最优窗口从 `W=K+1` 变成 `W=1`，MTP 从净负收益变成净正收益**。全部数字已按新口径重跑，逐条差异见 [CHANGELOG-v0.2.0.md](CHANGELOG-v0.2.0.md)。

## 快速开始

无需安装依赖，Python 3.10+ 标准库即可。

```sh
git clone https://github.com/Bullobis/hybrid-engine.git
cd hybrid-engine
python3 -m hybrid_engine.cli --help
python3 -m hybrid_engine.cli test         # 33 条不变量 / 行为测试
python3 -m hybrid_engine.cli run --K 2 --W 3 --bw 7 --mb 2
python3 -m hybrid_engine.cli io-bench     # 真实 128 MB 文件的 uncached / cached 读 A/B
python3 -m hybrid_engine.cli bench        # 39 组单因素扫描
python3 -m hybrid_engine.cli calibrate    # 60 组联合校准 + 4 seed 交叉验证
python3 -m hybrid_engine.cli phase        # MTP 扩窗成立条件相图
```

## 架构

```
MiniMax-M2 形态 (62层 / 256专家 top-8 / GQA / MTP K=2)
        │
        ▼
RouterPredictor ──► PrefetchHorizon (W = K+1)
        │                    │
        │                    ▼
        │          ExpertDirectory (BANK/HOST/FILE + reuse 排名)
        │                    │
        │                    ▼
        │          UncachedReader / MmapReader (4 KiB 对齐、合并、并行小块)
        │                    │
        ▼                    ▼
  draftVerify 接受/回退 ◄── MNN 执行层 (低比特 GEMM、KV 量化、融合算子)
```

| 层 | 取自 | 拿什么 |
|---|---|---|
| 模型形态 | MiniMax | 细粒度 MoE（230B/10B）、MTP 草稿、GQA；或 01 系 7:1 线性注意力 |
| 权重调度 | Magnitude | 三级分层、冷专家只读流式、conveyor 批量落地、共享前缀缓存 |
| 执行内核 | MNN | 反量化融进 GEMV、2/3/4/8-bit、Key int4/int8 + Value fp8、DFlash/Eagle/MTP |

模块与上游源码的逐行对应见 [架构设计.md](架构设计.md) 与 [源码阅读笔记.md](源码阅读笔记.md)。

## 主要结论（v0.2.0 口径）

1. **预取窗口该是 W=1，不是 W=K+1。** 口径修正后，W 每加一格就多读一整个窗口（62 层 × top-8 = 496 条 × 8 MiB ≈ 4 GB），而严格命中率只从 0.901 爬到 0.925，tok/s 从 10.8 掉到 3.19（W=6）。**扩窗买到的是「早发出」，不是「更早到账」**——v0.1.0 之所以推荐 W=3，是因为发出的字节不计时。
2. **MTP 的价值是摊薄每轮固定开销，不是提高命中率。** 同为 W=1：K=0 → 6.67 tok/s（严格命中 0.962，0.62 GB/token）；K=2 → **10.8**（0.901，0.54）；K=3 → 10.03（0.883）。每轮产出从 1 个 token 变成 ~2.4 个，而每轮读的窗口不变。命中率下降是代价。
3. **v0.1.0 的命中率整体虚高 11–16 个百分点。** 旧口径把「已发出但还没到账」既算命中又算停顿。命中率 0.989 严格算下来是 0.773 量级；`calibrate.py` 的目标函数分子用的正是这个被抬高的数。
4. **预测器复杂度没有稳定收益**（未变）：全局热度基线 0.381/0.425/0.510，共现表仅在极强惯性时高 0.4 个百分点，窗口式 reuse 反而略低。命中率靠层级容量与预取窗口，不靠训练复杂 drafter。
5. **冷专家一律 uncached**（判据未变，证据换了）：仿真里 uncached 与 mmap 差异 ≤2%（严格命中率完全相同，0.914）——预取读的是从未读过的块，页缓存帮不上。真实 IO 上，v0.1.0 那组「uncached 1585 MB/s」其实跑在 `/tmp` 的页缓存上（新加的自检显示 `DONTNEED` 在该文件系统上不生效，冷读 = 热读 0.04 ms）。换到 `/home/user`（自检通过）重测：4 MiB 连续读 17.6 ms / 4 次 syscall，512 KiB 碎片读 78.7 ms / 128 次——**字节少 8 倍却慢 4.5 倍**，合并的收益来自系统调用次数，这条判据成立，绝对 MB/s 不外推。
6. **MTP 和窗口宽度是两件事。** 两边都取 W=1 时，K=2 在惯性 >0 的 8 组配置里全胜（1.56–1.77×）；惯性=0 时小负（0.82×）。见 [相图报告.md](相图报告.md) 的「分离变量」表。
7. 最优配置 **10.8 tok/s ≈ 12.8× 无复用最坏情形上界**（0.841 tok/s）。倍数比 v0.1.0 的 4.8× 更高，不是因为更快，而是因为 MTP 让每个 token 摊销的读更少——**倍数本身不是指标，每 token 字节数才是**。

## 三条腿：策略仿真 + 假模型 + 真模型

上面这些结论全部来自 `hybrid_engine/`——**离线仿真**，用公式代替硬件，所以能扫 39 组参数、
画相图，但它跑不出一个 token。

`runtime/` 是**真引擎**：真权重点盘、真 `pread`、真 int8 反量化 GEMM、真 KV cache、
真 token 循环、真投机验证与 KV 回滚。没有 GPU、没有 PyTorch，前向与反传全部手写 numpy。

它跑两个模型，用途不同：

| 模型 | 参数 | 用途 |
|---|---|---|
| `tiny_moe`（自训） | 2.6 M | 验证 token 循环、KV、投机回滚、MoE 专家流式的**装置** |
| **Qwen2.5-0.5B-Instruct** | 494 M | 真的能对话。GQA / RoPE / SwiGLU / 151936 词表，logits 与 transformers 对齐 |

精度不是一刀切：**transformer 层用 int8 块量化（块 32），embedding/lm_head 用 f16**
（bf16→f16 无损）。第一版把嵌入也压成 int8，它把 `1+1=` 答成 `3`——细节见
[Qwen实测.md §1.5](Qwen实测.md)。

Qwen 那条是"能不能真的用"的答案：

```sh
HF_ENDPOINT=https://hf-mirror.com python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='qwen')"
python3 -m runtime.convert_qwen --src qwen --out models/qwen05b   # 15 秒，556 MB int8
python3 -m runtime.chat --prompt "用一句话解释什么是 MoE。" --n 40
python3 -m runtime.chat --repl          # 多轮，KV 跨轮复用，不重新 prefill
```

```
混合专家模型（MoE）是一种将多个专家的知识和经验进行融合，以提高预测准确性的方法。
prefill 0.27s | 25 tok in 1.1s = 22.3 tok/s      # v1.3.0 C 内核（默认，有 gcc 时）
prefill 1.8s  | 25 tok in 1.6s = 15.30 tok/s     # --backend numpy（v1.2.0 修复 float64 泄漏后）
```

2 核、4 GB、无 GPU：C 内核 **~22 tok/s**、RSS 760 MB、30-token prefill 0.27 s、加载 0.4 s；
纯 numpy 路径 14–16 tok/s、RSS 2.3 GB。两条路径 logits 最大差 4.8e-5，贪心输出逐位相同。
三个 prompt 与 transformers fp32 逐 logits 对照：**argmax 全对**、
全词表最大偏差 0.49（int8 块量化造成，不是实现误差）；同一组 token id 下贪心生成
**24 个 token 里前 22 个逐位相同**（另三个 prompt：18/18、25/25 逐位一致）。
KV cache 预分配（不再每 token `concatenate`），context 超长有明确的 `ContextLengthError`；
可选的 prompt-lookup 投机解码（`--lookup N`，与逐 token 贪心逐位一致）。
细节、量化块的三档精度曲线、容量扫描见 [Qwen实测.md](Qwen实测.md)。

小模型那条仍在，用来做投机解码与 MoE 专家分层的实验：

```sh
python3 -m runtime.cli inspect  --model models/tiny_moe.hbe
python3 -m runtime.cli generate --prompt "static int " --n 200 --spec 4
python3 -m runtime.cli bench    --runs 3 --spec 2 4 6
python3 -m runtime.cli parity   --steps 24
python3 -m unittest discover -s tests -v      # v1.6.0：87 条（模型/权重缺失的自动跳过） + 33 条仿真
python3 -m pytest tests/test_qwen4moe.py -q     # v1.7.0：9 项（8 通过 + 1 真实权重 skip；设 QWEN4MOE_DIR 全通过）
```

两种执行模式跑的是**同一份 `forward` 代码**，差别只有一个参数：训练传权重字典，
推理传 `TieredStore`。所以「流式不改变算术」是结构保证，不是声称——`parity` 会打印
流式与常驻 logits 的最大偏差（实测 0.0）。

### 用任何 OpenAI 客户端接进来

```sh
python3 -m runtime.serve --port 8080        # 加载 0.4 秒（C 内核；numpy 约 1.8 秒），纯标准库 http.server
```

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
print(c.chat.completions.create(model="qwen2.5-0.5b-hbe",
      messages=[{"role": "user", "content": "用一句话介绍你自己。"}]).choices[0].message.content)
# 我是一个AI助手，可以帮助您解决问题和提供信息。
```

`/v1/models`、`/v1/chat/completions` 都实现了：`stream: true` 是**逐 token 的真 SSE**
（约 65 ms 一个事件，不是生成完再切片），支持 `stop`、`finish_reason`、`usage`、
`stream_options.include_usage`、`--max-pos`；官方 `openai` SDK 3.x 直接可用。
不支持的参数（`tools`、`n>1`、`logprobs`）返回 400 而不是静默忽略——因为它真的做不到。

设计取舍、容器格式、记账口径见 [运行时设计.md](运行时设计.md)，实测数字见
[运行时报告.md](运行时报告.md)。

## 报告与原始数据

| 文件 | 内容 |
|---|---|
| [架构设计.md](架构设计.md) | 分层方案、4 个硬冲突、5 步落地路线、第二轮实测修正 |
| [源码阅读笔记.md](源码阅读笔记.md) | 三项目逐模块阅读记录 + 一手源码行号 |
| [源码取证清单.md](源码取证清单.md) | 全仓关键词取证（Magnitude 引擎 932,114 行、MNN LLM 引擎 71,623 行） |
| [第二轮进展.md](第二轮进展.md) | 真实 IO 实测、联合校准、对第一轮的修正清单（v0.1.0 口径） |
| [验收.md](验收.md) | 一页命令清单：每条怎么跑、预期输出、数字存在哪个文件 |
| [Qwen实测.md](Qwen实测.md) | 真模型：与 transformers 的 logits 对照、层流式容量扫描、15 tok/s 的来源与踩过的坑 |
| [运行时设计.md](运行时设计.md) | 真引擎的取舍、模型超参、HBEM 容器、三级驻留、投机回滚、记账口径 |
| [运行时报告.md](运行时报告.md) | 真机实测：常驻/流式/投机的 tok/s、每 token 字节、容量扫描、量化误差 |
| [对比与取舍.md](对比与取舍.md) | 仿真层与真引擎各自答什么问题，以及这一轮把哪些「坏」改掉了 |
| [QWEN35.md](QWEN35.md) | Qwen3.5-0.8B 原生多模态：DeltaNet+GQA 文本塔、视觉塔、M-RoPE、HBQ3 容器与 AVX-512 内核 |
| [MODALITIES.md](MODALITIES.md) | Whisper ASR / Piper TTS / sd-turbo 文生图 / serve q35 的架构、数值对齐、实测与限制 |
| [QWEN35MOE.md](QWEN35MOE.md) | Qwen3.5-35B-A3B：按需加载、GPTQ int4 专家、C++ 内核、稠密 q4 打包与 4 GB 机器实测 |
| [QWEN4.md](QWEN4.md) | Qwen4-35B-A3B：hyper-connections、PLE n-gram、QSA 索引注意力、GPTQ int4 专家零点约定、稠密 q4 g32 打包与 4 GB 机器实测 |
| `runtime_results.json` · `tier_spec_results.json` · `qwen_tier_results.json` | 运行时全部原始结果 |
| [基准报告.md](基准报告.md) · [校准报告.md](校准报告.md) · [相图报告.md](相图报告.md) | 三组实验报告 |
| `benchmark_results.json` · `calibration_results.json` · `phase_results.json` · `io_results.json` | 全部原始结果（含两个文件系统的 IO 实测与页缓存自检） |

## 状态与限制

- 所有基准为 **CPU 事件驱动仿真**（固定 seed、参数见 `hybrid_engine/config.py`）；**没有真机 GPU/NVMe tok/s 实测**，绝对数字不可与官方基准直接比较，趋势与相对关系才有意义。
- `compute_ms` 仍是 `active_params × 0.25 B / vram_bw` 的参数化估算，MTP 多验一个位置的代价仍是固定 `+20%/token`；这两个假设**没有被本仓库实测**，它们的真值需要真内核才能得到。
- `predict_accuracy` 是外生旋钮，`1.0` 是上界而非可达值——凡是 `acc=1.0` 的行都该这样读。
- `io-bench` 跑在普通文件系统上，用于验证读路径语义与合并收益，不外推 SSD 规格；`O_DIRECT` 在 Python 无法保证缓冲对齐时安全回退到 `pread + posix_fadvise(DONTNEED)`，并如实记录回退。
- 没有新写 CUDA/Metal kernel（只有 CPU 参考实现）、没有把 MNN 接成 Magnitude 权重后端、没有训练 drafter；相图用单 seed，成立条件边界需在真机路由轨迹上复核。
- 本仓库**不包含**任何上游源码快照；三方代码仅引用与致谢，见 [NOTICE.md](NOTICE.md)。

## 许可证

本仓库原创代码与文档：MIT，见 [LICENSE](LICENSE)。上游项目各自许可见 NOTICE.md。
