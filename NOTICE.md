# 上游项目与致谢

本仓库只包含本项目的原创原型代码、文档与实验数据，**未复制或再分发任何上游源代码**。
研究与实现过程中阅读、引用了以下项目的一手源码，特此致谢。

| 项目 | 用途 | 许可证（已核对其仓库内许可证文件） |
|---|---|---|
| [magnitudedev/magnitude](https://github.com/magnitudedev/magnitude) | 三级专家驻留、reuse 排名、uncached 直读、horizon/watcher、异步 DMA | Apache License 2.0 |
| [alibaba/MNN](https://github.com/alibaba/MNN) | 低比特反量化参考实现、MTP 投机解码、KV 量化、磁盘映射 | Apache License 2.0 |
| [MiniMax-AI/MiniMax-01](https://github.com/MiniMax-AI/MiniMax-01) | 混合线性注意力形态、量化保护清单 | 代码 MIT（模型权重另见 LICENSE-MODEL） |
| [MiniMax-AI/MiniMax-M2](https://github.com/MiniMax-AI/MiniMax-M2) | 230B/10B 稀疏 MoE、MTP、GQA 等模型形态 | MIT |
| [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) | NVMe 4 KiB 块直驱、SSD 卸载约束 | MIT |
| [MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA) | 稀疏注意力路线参考 | 见其仓库 |

`hybrid_engine/` 中的 `kernel.py`、`store.py`、`directory.py`、`prefetch.py` 等为**行为等价的独立实现/抽象**，
用于验证策略层语义，不是上述项目的源码拷贝，也不含其专有内核或权重。
各上游项目的商标、模型权重、论文与代码权利归各自所有者。
