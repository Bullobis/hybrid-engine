# Qwen3.5-0.8B：原生多模态推理（文本 hybrid Gated-DeltaNet + 12 层视觉塔）

上一版引擎（v1.3.0）只会跑 Qwen2.5-0.5B 纯文本。这一版加入 `runtime/q35/`：
**从零实现的 Qwen3.5-0.8B**——它本身是原生多模态（Text + Image）模型，所以不需要外挂
CLIP 一类视觉编码器：图像经视觉塔变成 `spatial_merge_size²` 个一组 embedding，直接替换
文本里的 `<|image_pad|>`，位置编码走 M-RoPE。

这一条路线是照着 HuggingFace `transformers 5.23.0` 里的
`transformers/models/qwen3_5/modeling_qwen3_5.py`（1947 行）逐段对出来的，不是猜的；
数值上逐层和 torch fp32 参考对照：

| 对照 | max abs diff |
|---|---|
| 单层 DeltaNet（24 层中的 18 层） | 2.4e-7（标量版）；AVX-512 融合改写后与标量版 ≤1e-5 |
| 单层 full attention（含 causal mask） | 1.4e-7 |
| 12 层视觉塔 + merger | 1.2e-3（cos 1.000000） |
| 整模 24 层逐层 hidden（vs bf16 参考） | stage0 完全一致；1–23 层 0.003–0.04 |

## 为什么是 Qwen3.5-0.8B，不是 Qwen2.5-VL

* Qwen3.5-0.8B 权重 **1.75 GB**（24 层，hidden 1024，词表 248320）；Qwen2.5-VL 的视觉塔
  单独就有 675 M 参数，在 2 核机器上单图要几十秒，不现实。
* Qwen3.5 的视觉塔只有 12 层 / 768 hidden / 12 head，对 256×256 的图（256 个 patch）
  实测 **2.4 s**，已经是这台机器的极限，但能用。
* 架构上有意思：18 层 **Gated DeltaNet**（线性注意力，状态矩阵 `S` 是 (16, 128, 128)）
  + 6 层 GQA full attention（每 4 层一个），所以 KV cache 只有 6 层，其余层只维护一个固定大小的
  递推状态——长上下文的常驻显存不随长度增长。

## 文件

| 文件 | 作用 |
|---|---|
| `tools/pack_qwen35.py` | HF checkpoint → **HBQ3** 容器（magic `HBQ3`，`u32 version｜u32 header_len｜JSON｜4096 对齐 payload`）。`--quant none｜int8｜int4`，`--quant-embed` 可把 tied embedding 也量化 |
| `runtime/q35/container.py` | HBQ3 读取器：大张量 memmap 池化复用、≤256 KB 小张量 `pread`+缓存、`get_q()` 返回 int8 码本与 f32 block scale |
| `runtime/q35/text.py` | 文本塔：zero-centred RMSNorm（`norm(x)*(1+w)`）、partial RoPE + M-RoPE、DeltaNet（causal conv k=4 → SiLU → L2 norm → 递推 → per-head gated RMSNorm → `silu(z)`）、GQA + output gate |
| `runtime/q35/vision.py` | 视觉塔：Conv3d patch embed（kernel `(2,16,16)`）、48×48 位置表按 `align_corners` 双线性插值、轴向 2D RoPE、12 层 GELU-tanh、2×2 merger（先 LayerNorm 再拼） |
| `runtime/q35/model.py` | 图文拼接：M-RoPE 位置重建（`mrope_section [11,11,10]`，h/w 频率 `slice(1,33,3)`/`slice(2,30,3)` 替换后 cat）、`rope_delta` |
| `runtime/q35/image.py` | smart_resize（32 倍数，65536–16M 像素）+ 归一化 `x/255*2-1` + patch 打包（temporal=2 复制，2×2 merge 顺序） |
| `runtime/q35/fast.py` | C 内核加载/编译与分派（无 gcc 或非 AVX-512 时自动退回 numpy），`set_threads()` 设 libgomp 线程数 |
| `runtime/csrc/q35_gemm.c` | 6 个 AVX-512 内核：`q35_gemm`（int8 块量化 GEMV/GEMM）、`q35_gemm_i4`（int4 权重）、`q35_head_f16`（tied f16 头）、`q35_head_i8`（量化头）、`q35_delta_scan`（整段 Gated Delta Rule）、`q35_gelu_inplace` |
| `runtime/q35/cli.py` | 命令行：文本 / 图像（`--image`），贪心或采样，统计 prefill/decode |
| `tests/test_q35.py` | 16 条：容器往返、smart_resize/preprocess、M-RoPE、每个内核 vs numpy 参考、真实模型一轮前向 |

## 用法

```sh
# 1) 转换权重（HF 原始 safetensors → HBQ3；约 18–34 s）
python3 tools/pack_qwen35.py --src /path/to/Qwen3.5-0.8B --out models/qwen35-q8.hbe --quant int8

# 2) 文本 / 图像
python3 -m runtime.q35.cli --model models/qwen35-q8.hbe --prompt "1+1=" -n 16
python3 -m runtime.q35.cli --model models/qwen35-q8.hbe --prompt "图里有什么？" --image test.png -n 48

# 3) 测试（模型文件不存在时自动跳过端到端那一条）
python3 -m pytest tests/test_q35.py -q
```

CLI 会渲染仓库里的 `models/qwen35.chat_template.jinja`（jinja2），把单个 `<|image_pad|>`
（id 248056）扩成 `n_vis` 个再前向。

## 容器档位与实测（2 vCPU Xeon 6986P / 4 GB / 无 GPU）

| 档位 | 文件 | 说明 |
|---|---|---|
| `--quant none` | `models/qwen35.hbe` 1.71 GB | f16 矩阵权重（参考档） |
| `--quant int8`（默认推荐） | `models/qwen35-q8.hbe` 1.18 GB | 2D 权重每 32 元素一块对称 int8（f32 scale/块），embed 保持 f16 |
| `--quant int8 --quant-embed` | `models/qwen35-q8e.hbe` 0.96 GB | 另把 248320×1024 的 tied embedding 也 int8；实验档 |
| `--quant int4` | `models/qwen35-q4.hbe` 0.89 GB | **精度不达标，实验档，见下** |

实测（`qwen35-q8.hbe`，同进程热态）：

| 指标 | 数值 |
|---|---|
| 加载（mmap，未触碰页） | 0.12 s |
| 文本 prefill T=4（冷 / 热） | 4.8 s（首次触碰 1.18 GB 文件页）/ **158 ms** |
| decode（50 步，贪心） | **median 76 ms/token ≈ 13.2 tok/s**（min 74.7 / max 76.1） |
| 视觉塔（1 张 256×256 → 256 patch） | **2.4 s** |
| 图像 prefill T=82（含视觉塔） | **4.6 s**（text 4.5 s + logits 34 ms） |
| 峰值 RSS | ~1.2 GB（= 容器页几乎全部被触碰） |

CLI 实际输出（`图里有什么？` + 红圆蓝方块测试图）：
`图里有两个图形：一个红色的圆和一个蓝色的正方形。`（prefill 82 tokens 4.9 s，11.2 tok/s）

## 数值精度（q8 档 vs HF bf16 参考）

| 输入 | argmax | top-5 | logits max abs diff |
|---|---|---|---|
| `1+1=`（T=4） | 17 一致 | `[17,16,18,15,20]` 完全一致 | 0.241 |
| `中国的首都是`（T=3） | 与 f16 档一致（北京/哪个 并列，差 0.002） | 与 f16 档一致 | 0.230 |
| 图像 prompt（T=82） | 96198 一致 | 前 4 一致，第 5 名是 104749 vs 96747（两者参考差 <0.3） | 0.618 |

f16 档自身对 bf16 参考的 logits 差是 0.127（bf16 舍入噪声），int8 档多出来的 ~0.1 来自
块量化误差；argmax 与贪心输出不变。

## 试过并否决

- **int4（每 32 元素对称，`--quant int4`）**：反量化公式与内核单独对照是 3e-7，打包后单张量
  相对误差 7%（1/15 半幅的理论值），但**整模崩了**：`1+1=` logits max diff **18.6**、argmax 错，
  `中国的首都是` top-5 变成乱码。而且就算精度能接受，速度也没赚：**81.7 vs 84.1 ms/token**
  （同一进程，噪声内）——int4 每 32 权重多做 4 条解包指令（`and/srl/sub/cvt`），把减半的字节
  又吃回去了。内核与容器支持留着（`q35_gemm_i4`、测试 `test_gemm_i4` 通过），但**不当默认、
  不建议用**。要 w4a16 可用得做 GPTQ/AWQ 式误差补偿或分组 LUT，这一版不做。
- **把 tied embedding 量化成 int8（`--quant-embed`）**：精度几乎不变（三条对照 maxdiff
  0.275/0.233/0.614，argmax 全对），但 `q35_head_i8` 是**算力受限**：27.7 → **35.2 ms**
  （f16 头是带宽受限，509 MB / 27.7 ms ≈ 18 GB/s，2 线程正好 2× 扩展）。没有 VNNI 打包重排的
  整数点积吃掉了解包开销，所以不提速；**默认不量化 embedding**。
- **`nthreads` 阈值按 `N*K` 判**：视觉塔 GEMM 的 `N=768, T=256` 时 `N*K<1M` 被误判为小矩阵走
  单线程；改成按 `N*K*T` 判。改完后 decode 从 1958 ms 回到 ~73–84 ms（之前那次退化是
  `q35_gelu_inplace` 编译失败→整个 .so 没加载→静默退回 numpy 路径，不是融合 in_proj 的锅）。
- **`q35_delta_scan` 原本是标量 C**（每层 ~0.8 ms、T=1）：照 MNN
  `avx512/LinearAttentionFunctions.cpp` 的形状改成 AVX-512——衰减状态行与 `S^T k` / `S^T q`
  同一遍扫完，输出用代数式 `out = (S'^T q) + (q·k)·delta` 省掉第三遍 matvec；单层 0.8 → ~0.35 ms
  （含 0.42 ms 的 in_proj 读取），decode 84 → **76 ms/token**，数值与标量路径 1e-5 内一致。
- **gcc 11 没有 `_mm512_exp_ps`**：GELU 里的 exp 自己写了 Cephes 多项式（`q35_exp512`），
  与 numpy `tanh` 版 GELU 最大差 4.8e-7，gelu 一次从 84 ms（numpy tanh 78 万元素）降到 <1 ms。

## 从 MNN 源码里看到并用上的东西

MNN 源码（`alibaba/MNN`，`--depth 1`）里和这个引擎直接相关的部分：

- **weight-only 低比特路径的格式思想**（`source/core/ConvolutionCommon.cpp: ReadQuanData_c`）：
  权重打包存盘、反量化放在计算内核里做，而不是先展开成 f32 再乘。`q35_gemm` /
  `q35_gemm_i4` 的"码本 + 每块 scale、FMA 循环里 `cvt→mul→fmadd`"就是这个思路；
  我们的 int8 每 32 元素一块 scale，对应 MNN 里 per-block scale 的 quark 量化。
- **反量化后用 int32 累加、再乘 scale**（MNN 的 `Int8FunctionsOpt` / x86 `GemmInt8`）：
  我们在 fp32 内做 `cvt→mul(scale)→fmadd`，因为容器没有沿 K 分块重排成 VNNI 需要的布局，
  这条 v1.3.0 已记在"试过并否决"里；v1.4.0 的 int8 head 再次验证了同一结论（算力受限，35 ms）。
- **MNN 的 4-bit 不是直接丢 4 bit，而是带 weightMap 的查表量化**（`weightMap` + `idxBitsCnt`
  4 bit 索引，256 项 LUT）。这正是为什么我们"直接每 32 元素对称 int4"会崩：MNN 用 LUT 把
  非线性分布压进 16 个码值，而不是线性等距的 -8..7。这一条是本轮最有价值的反面证据。

未从 MNN 借的：视觉/音频/图片生成算子（MNN 的 `CPUConvolution` / `MNN_ImageProcess` 是
ARM/NEON 与大核桌面优化的，这台 2 核 AVX-512 机器上以 numpy+手写内核为主更简单）；
MNN 的内存复用（`BufferAllocator`）——我们用 memmap 页缓存，常驻 RSS 已经等于"被触碰的
容器页"，没有另一份可复用的中间缓冲池。

## 还缺什么（如实）

- 没有 VNNI/AMX 打包重排，prefill 的 GEMM（T=82，4.5 s）仍是带宽 + numpy 逐层调度主导；
  把整层 DeltaNet prefill 写成 C 内核（像 `q35_delta_scan` 那样）是下一步最确定的方向。
- 音频：Qwen3.5-0.8B 的 HF 配置只有 Text + Image 两种模态，没有 audio tower；MNN 有音频前端
  但那是给 Qwen2-Audio 一类模型的，本仓库未接。
- serve 还没接 q35（`runtime/serve.py` 只有 Qwen2 路径），q35 目前只有 CLI。