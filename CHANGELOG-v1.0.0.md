# CHANGELOG v1.0.0 — 从仿真到真引擎

v0.2.0 之前，这个仓库只有 `hybrid_engine/`：一个用公式代替硬件的调度仿真。
它能扫 39 组参数、画相图、算出「这套三级调度成不成立」，但它**跑不出一个 token**——
没有权重、没有 KV cache、没有反量化、没有 token 循环。

v1.0.0 新增 `runtime/`：真权重点盘、真 `pread`、真 int8 反量化 GEMM、真 KV cache、
真 token 循环、真投机验证与 KV 回滚。`hybrid_engine/` 原样保留，它是策略验证工具，
不是过渡产物。

## 新增

| 文件 | 作用 |
|---|---|
| `runtime/format.py` | HBEM 容器：4096 对齐、头部在尾、专家记录连续、可尝试 O_DIRECT |
| `runtime/quant.py` | int8 块量化（块 64，非对称 `q*scale+zero`），反量化写进复用 buffer |
| `runtime/store.py` | 三级驻留：DEVICE arena（固定容量 LRU）/ HOST（量化字节 LRU）/ SSD（`pread` + 层内合并） |
| `runtime/model.py` | RMSNorm / RoPE / 因果注意力 / top-k 路由 / SwiGLU 专家；前向、KV decode、手写反传 |
| `runtime/tokenizer.py` | 字符级词表 |
| `runtime/train.py` | Adam + 余弦退火 + 梯度裁剪 + 断点，训练完直接导出 `.hbe` |
| `runtime/engine.py` | token 循环、KV 不变量、投机解码（草稿→验证→接受/残差重采样→KV 回滚） |
| `runtime/cli.py` | `inspect` / `generate` / `bench` / `parity` |
| `runtime/bench_runtime.py` | 真机基准：一致性、速度、DEVICE 容量扫描、量化误差 |
| `tests/test_runtime.py` | 9 条运行时测试（含数值梯度与投机等价性） |
| `models/` | 两个真训过的模型，随仓库分发，clone 即跑 |
| `运行时设计.md` · `运行时报告.md` · `对比与取舍.md` | 取舍、实测、与仿真层的分工 |

## 修掉的「坏」

1. **反传四处错误**，逐项用数值梯度定位：
   - `cache[f"L{layer}"]` 键错（缓存用的是整数键）；
   - `dxe` 里多算了一项 `dy_e @ w2.T`（`h` 对 `xe` 根本没有这条依赖）；
   - `rmsnorm_backward` 收到了 norm 之后的 `h`，应该收 pre-norm 输入；
   - **最隐蔽的一处**：`moe_backward` 的 `dyf` 复制了上游梯度，把残差直通项算了两遍。
     修好后 16 项数值梯度 rel < 2.5e-2 全过。
2. **`dequant_into` 形状 bug**：`(out, nb, block)` 直接写进 `(out, in)`，方阵时侥幸通过，
   非方阵立刻崩。
3. **流式启动把专家也读进内存再丢掉**：加 `skip_experts`，启动从 18.5 ms / 10.29 MB
   降到 3.4 ms / 0.85 MB。这才是"流式"。
4. **逐专家 `ensure()` 让合并读失效**：改为本层被选专家一次性提交，15 条记录压成 7 次
   `pread`。合并读是 v0.2.0 用 `io-bench` 测出来的结论，这里才算真落地。
5. **贪心验证 + 温度采样混用**：不是严格的投机采样。改成标准 `min(1, p/q)` 接受、
   拒绝时从 `normalize(max(0, p-q))` 重采样；温度 0 时自动退化为逐 token 恒等。

## 口径

runtime 的每个计数都来自真实操作：

- `ssd_bytes` = `len(os.pread(...))` 的实际返回，按 span 计（含合并浪费）；
- `preads` = 真实系统调用次数；
- `read_ms` = 围绕 `os.pread` 的 `perf_counter`；
- `dev_hit` / `host_hit` / `ssd_read` 按**记录**计，三者之和 = 请求数；
- `target_tokens` 包含**被拒绝的草稿**——那些 token 真的被算过。

最后一条是 v0.2.0 教训的延伸：v0.1.0 把"已发出但未到账"的预取字节排除在时间轴外，
于是 4 GB/窗口的读白送，结论整体偏向"预取更划算"。runtime 里凡是"真的做过的功"
都计进分子，不因为结果被丢弃就抹掉成本。

## 验证

```sh
python3 -m unittest discover -s tests -v   # 9 条运行时测试
python3 -m hybrid_engine.cli test          # 33 条仿真测试（未受影响）
python3 -m runtime.cli parity --steps 24   # 流式与常驻 logits 最大偏差
```

其中两条是硬约束：

- `test_stream_matches_resident`：流式与常驻跑同一份 `forward`，logits 偏差 < 1e-4（实测 0.0）。
- `test_spec_equivalence_under_argmax`：贪心采样下，投机解码与纯贪心**逐字符相同**。

## 限制（未变的部分）

没有 GPU kernel、没有 SIMD、单线程 numpy/BLAS；模型 2.6 M 参数、语料 2 MB；
DEVICE 层是 numpy arena 而非 VRAM；草稿模型是独立小模型，不是共享主干的 MTP head；
`O_DIRECT` 只是尝试，失败会回退并记录。这些都在 [运行时设计.md](运行时设计.md) §7 写明。