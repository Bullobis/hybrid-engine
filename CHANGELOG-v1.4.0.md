# v1.4.0 — Qwen3.5-0.8B 原生多模态：文本 DeltaNet + 12 层视觉塔，真跑通图文问答

v1.3.0 的引擎只认 Qwen2.5-0.5B（纯文本）。这一版在 `runtime/q35/` 下**从零实现**了
Qwen3.5-0.8B——HF 官方发布里它就带视觉塔，原生 Text+Image——从 safetensors 打包、图像预处理、
视觉塔、M-RoPE 拼接、文本 24 层（18 层 Gated DeltaNet + 6 层 GQA）、采样循环到 CLI 全部打通。
详见 [QWEN35.md](QWEN35.md)。

## 做了什么

- **`tools/pack_qwen35.py`**：HF → **HBQ3** 容器（dtype 无关：f16/f32/int8/int4 混装，
  4096 对齐，JSON 目录）。三档产物：`qwen35.hbe`（f16，1.71 GB）、
  `qwen35-q8.hbe`（int8 每 32 元素一块对称 + f32 scale，**1.18 GB**）、
  `qwen35-q4.hbe`（int4，实验档 0.89 GB）。流式 `seek` 分批写，峰值内存不随文件增长。
- **`runtime/q35/`**：`container.py`（memmap 池 + ≤256 KB 小张量 `pread` 缓存）、
  `text.py`（zero-centred RMSNorm、partial RoPE + M-RoPE、DeltaNet 递推 + 每头 gated RMSNorm、
  GQA + output gate）、`vision.py`（Conv3d patch embed、位置表双线性插值、轴向 2D RoPE、
  2×2 merger）、`model.py`（M-RoPE 位置重建与图文 embedding 拼接）、`image.py`
  （smart_resize + patch 打包）、`fast.py`、`cli.py`。
- **`runtime/csrc/q35_gemm.c`**：AVX-512 C 内核（ctypes，用时 gcc 自动编译，失败静默退回 numpy）：
  `q35_gemm`（int8 块量化 GEMM，反量化在 FMA 里做）、`q35_gemm_i4`（int4 解包）、
  `q35_head_f16` / `q35_head_i8`（tied lm_head 直接读表）、`q35_delta_scan`（整段 Gated Delta Rule，
  16 头并行，82 token 4 ms）、`q35_gelu_inplace`（自带 Cephes exp）。
- **16 条测试**（`tests/test_q35.py`，全套 31 → **47 条**）：容器 f16/f32/int8/int4、smart_resize、
  patch 顺序、M-RoPE、6 个内核逐个对 numpy 参考、真实模型一轮前向（无模型文件自动跳过）。

## 数值对齐

逐层与 HuggingFace `transformers 5.23.0` 的 `modeling_qwen3_5.py` 对照（不是近似）：
单层 DeltaNet max 2.4e-7（标量版；AVX-512 融合版与标量版 ≤1e-5）、单层 attention（带 causal mask）1.4e-7、视觉塔 fp32 max 1.2e-3
（cos 1.000000）、整模逐层 hidden stage0 完全一致、1–23 层 0.003–0.04。
q8 档 vs bf16 参考 logits max diff：`1+1=` 0.241（top-5 完全一致）、`中国的首都是` 0.230、
图像 prompt 0.618（argmax 96198 一致，前 4 一致）。

## 实测（2 vCPU Xeon 6986P / 4 GB / 无 GPU，热态）

| 指标 | 数值 |
|---|---|
| 文本 prefill T=4（冷 / 热） | 4.8 s / **158 ms** |
| decode（50 步贪心） | **median 76 ms/token ≈ 13.2 tok/s** |
| 视觉塔（256 patch，12 层） | **2.4 s** |
| 图像 prefill T=82（含视觉塔） | **4.6 s** |
| 峰值 RSS | ~1.2 GB |

CLI：`--image test.png --prompt "图里有什么？"` →
`图里有两个图形：一个红色的圆和一个蓝色的正方形。`

## 借 MNN 的一处实打实的提速：AVX-512 Gated Delta Rule

`q35_delta_scan` 第一版是标量 C（每层 ~0.8 ms）。照 MNN
`source/backend/cpu/x86_x64/avx512/LinearAttentionFunctions.cpp` 的写法改成 AVX-512：
衰减状态行、`S^T k`、`S^T q` 在同一遍扫 `S` 里做完，输出用代数式
`out = (S'^T q) + (q·k)·delta` 省掉第三遍 matvec（MNN 用 `_AVX512_MNNDualMatVec` +
`_AVX512_MNNFusedGatedDelta` 做的同一件事）。T=1 单层 0.044 ms、82 token 2.3 ms（原来 4.06 ms），
decode 84 → **76 ms/token**，与标量参考 1e-5 内一致（测试 `test_delta_scan` 同时覆盖
V=4 标量回退与 V=32 SIMD 两条路径）。

## 修了 / 定位了

- **"decode 退化到 1958 ms/token" 的根因**：`q35_gelu_inplace` 用了 gcc 11 没有的
  `_mm512_exp_ps` → 编译失败 → `fast.load()` 返回 None → 静默退回 numpy 路径。自己写了
  `q35_exp512`（Cephes 多项式，GELU max diff 4.8e-7）后 .so 正常加载，decode 回到 ~73–84 ms。
  另修：`set_threads()` 经 `libgomp.so.1 omp_set_num_threads` 生效（head 45 → 27 ms）；
  `N*K` 阈值改为 `N*K*T`（视觉塔 N=768,T=256 曾被误判单线程）；`FastGemm.add` 的 K 推断对
  int4 错（K/2 → K）。
- 教训写进代码注释：C 内核编译失败时整个 .so 不加载，`backend` 字段必须看，不能只看 tok/s。

## 试过并否决

- **int4（每 32 元素对称）**：单核对照 3e-7、单张量重建误差 7%，但整模 logits max diff **18.6**、
  argmax 崩；速度 81.7 vs 84.1 ms 也没赚（解包指令抵消了字节减半）。保留代码为实验档，
  文档写明不推荐；MNN 的 4-bit 是带 256 项 weightMap 的查表量化，线性 -8..7 等距是失败原因。
- **int8 量化 tied embedding（`--quant-embed`）**：精度不变但 `q35_head_i8` 算力受限
  35.2 ms > f16 头 27.7 ms（f16 头 509 MB / 27.7 ms ≈ 18 GB/s，2 线程 2× 扩展，是带宽受限）。
- `np.ascontiguousarray(E)` 拷贝 509 MB 表（head 33 → 766 ms）——去掉后只 view。

## 已知未做

- prefill 的 GEMM 仍未做 VNNI/AMX 打包重排（4.5 s 里 numpy 逐层调度是大头，整层 DeltaNet
  写成 C 内核是下一步最确定的方向）。
- q35 只接 CLI，`serve.py` 仍是 Qwen2 路径。
- 音频未接：Qwen3.5-0.8B 配置只有 Text + Image 两种模态。