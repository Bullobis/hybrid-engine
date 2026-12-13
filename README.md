# hybrid-engine

**把 Magnitude 的三级专家流式、MiniMax 的稀疏 MoE / MTP、MNN 的低比特执行层接到一起，并测出这个组合什么时候才成立。**

一个纯 Python、无 GPU 依赖的可运行原型：策略层（residency + 预取 + 投机回滚）、真实文件后端（4 KiB 对齐、无缓存直读）、执行层（MNN 风格反量化 + 融合 GEMV 参考实现）、以及把它们验到能给出**成立条件**的校准与相图工具。

> 这是调度/驻留策略原型，**不是** GPU kernel 实现，也不是三个上游引擎的 fork。上游 Rust/C++ 引擎需要 CUDA/Metal/Vulkan 与真实 NVMe 设备；本仓库把决定成败的那一层——「预取命中率 vs 投机读放大」——抽出来做成可测量、可复现的东西。

## 快速开始

无需安装依赖，Python 3.10+ 标准库即可。

```sh
git clone https://github.com/Bullobis/hybrid-engine.git
cd hybrid-engine
python3 -m hybrid_engine.cli --help
python3 -m hybrid_engine.cli test         # 26 条不变量 / 行为测试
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

## 主要结论

1. **MTP 扩窗有前置条件。** 16 组纯硬件相图（SSD 1.5→14 GB/s、专家记录 1→8 MiB）中 `K=2,W=3` 全败，比值 0.84→0.91×；加入跨步路由局部性后 12 组中 5 组胜出，最高 **1.173×**。判据：`(相邻 token 专家复用度高) ∧ (带宽相对每轮专家读字节宽裕)`。这正是 Magnitude `reuse.rs` 的 carry-forward 与 MiniMax MTP 之间被忽略的耦合。
2. **联合校准最优 `K=0, W=1, acc=1.0`**（5.74 tok/s、命中率 0.989，4 个独立 seed 排名稳定），覆盖单因素扫描得到的 `W=K+1=3`。目标函数为 `tok/s × hit_rate / SSD GB per token`。
3. **预测器复杂度没有稳定收益**：全局热度基线 0.381/0.425/0.510，共现表与窗口式 reuse 均不显著胜出。命中率靠层级容量与预取窗口，不靠训练复杂 drafter。
4. **冷专家一律 uncached**：仿真差异 ≤2%；真实 IO 中 64 个碎片化范围（512 KiB，6.05 ms）比连续 4 MiB（3.53 ms）还慢，证实对齐/合并是必需项。
5. 最优配置约 **4.8× 无复用最坏情形上界**（0.841 tok/s）——命门在命中率，但命中率不是唯一指标。

## 报告与原始数据

| 文件 | 内容 |
|---|---|
| [架构设计.md](架构设计.md) | 分层方案、4 个硬冲突、5 步落地路线、第二轮实测修正 |
| [源码阅读笔记.md](源码阅读笔记.md) | 三项目逐模块阅读记录 + 一手源码行号 |
| [源码取证清单.md](源码取证清单.md) | 全仓关键词取证（Magnitude 引擎 932,114 行、MNN LLM 引擎 71,623 行） |
| [第二轮进展.md](第二轮进展.md) | 真实 IO 实测、联合校准、对第一轮的修正清单 |
| [基准报告.md](基准报告.md) · [校准报告.md](校准报告.md) · [相图报告.md](相图报告.md) | 三组实验报告 |
| `benchmark_results.json` · `calibration_results.json` · `phase_results.json` | 全部原始结果 |

## 状态与限制

- 所有基准为 **CPU 事件驱动仿真**（固定 seed、参数见 `hybrid_engine/config.py`）；**没有真机 GPU/NVMe tok/s 实测**，绝对数字不可与官方基准直接比较，趋势与相对关系才有意义。
- `io-bench` 跑在普通文件系统上，用于验证读路径语义与合并收益，不外推 SSD 规格；`O_DIRECT` 在 Python 无法保证缓冲对齐时安全回退到 `pread + posix_fadvise(DONTNEED)`，并如实记录回退。
- 没有新写 CUDA/Metal kernel（只有 CPU 参考实现）、没有把 MNN 接成 Magnitude 权重后端、没有训练 drafter；相图用单 seed，成立条件边界需在真机路由轨迹上复核。
- 本仓库**不包含**任何上游源码快照；三方代码仅引用与致谢，见 [NOTICE.md](NOTICE.md)。

## 许可证

本仓库原创代码与文档：MIT，见 [LICENSE](LICENSE)。上游项目各自许可见 NOTICE.md。
