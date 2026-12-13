# v0.2.0：把「到账时刻」和「命中口径」修对

v0.1.0 的结论是「MTP 扩窗只在路由局部性高时成立」。这个结论本身没错，但它建立在两个
记账错误上，两个错误都朝同一个方向偏——**让预取看起来比实际更划算**。本版把它们修掉，
重跑全部实验，并把修掉前后的差值如实写在下面对照表里。

## 1. 致命的一条：预取字节没有进入时间轴

`PrefetchHorizon.schedule()` 在 v0.1.0 里做的是：算出 `read_ms`，把专家**立刻** `land_many`
进 HOST，然后记 `ready[e] = now + read_ms`。

后果是：主循环里 `if self.dir.tier(e) != FILE: continue` 一判断，这些专家已经是 HOST 了，
于是**从来不会等它**。`prefetched_wait` 那个分支（`ready[e] > now`）永远进不去。
也就是说——预取的读耗时只在 `ready` 字典里存在，**从没被计入 elapsed_ms**。

规模有多大：62 层 × top-8 = 496 条专家记录 × 8 MiB ≈ 4 GB/窗口。3.5 GB/s 下要 1150 ms，
而 v0.1.0 报的每轮计算时间是 0.5 ms 量级。**这些字节等于白送。**

修法：`schedule()` 只登记 `ready[e] = now + read_ms`，**不落地**；新增
`drain(now)` 在每轮开始时把 `ready <= now` 的专家真正 `land_many` 进 HOST。
主循环里凡是在 `ready` 里且 `ready > now` 的请求，计为**迟到**，并且真的等它。

## 2. 命中率把「迟到」算成「命中」

v0.1.0：`hit_requests += len(needed) - len(sync)`。没进 `sync` 的请求包括两种：
到账的，和**已发出但还没到账**的。后者同时被计入了 `stall_ms`——同一个请求既算命中又算停顿。

本版拆成三项，且恒等式 `hit + late + miss == expert_requests` 有测试守着：

- `hit_rate`（**严格**，本版起所有报告与目标函数都用它）：字节在需要时已经在 tier 里；
- `late_requests`：发出过、但在需要时还没到账（这些是真实停顿）；
- `miss_requests`：从没预取，或者落地后又被挤回 FILE，只能同步读。

`hit_rate_incl_late` 保留旧定义，只作对照列。实测虚高幅度：

| 配置 | v0.1.0 口径（含迟到） | 严格 | 迟到占请求 |
|---|---:|---:|---:|
| K=0, W=1 | 0.930 | 0.773 | 15.7% |
| K=1, W=2 | 0.889 | 0.739 | 14.9% |
| K=2, W=3 | 0.843 | 0.709 | 13.5% |
| K=2, W=6 | 0.814 | 0.700 | 11.4% |

由于 `calibrate.py` 的目标函数是 `tok/s × hit / GB`，这项偏差直接进了排名。

## 3. 冷启动按 id 播种，而不是按热度

`ExpertDirectory.__init__` 注释写「用最热的专家播种 bank」，代码是
`ranking.order(file)[:vram_records]`，而此刻 `ranking.score` 全是 0，`order` 的
tie-break 是记录 id —— 实际选的是 **id 最小的 768 条**。

修法：`ReuseRanking(prior=...)` + `RouterPredictor.prior_records()`，按路由先验
（Zipf 质量，真实引擎里应替换成校准轨迹的计数）播种。有测试断言 bank 里确实是热点记录。

## 4. `decay_all()` 每轮 O(N) 重建

注释写「cheap global decay via a scalar, applied lazily on read」，实现是
`self.score = [s * d for s in self.score]`：15872 条记录，每个 token 重建一次列表。
修成真正的惰性标量衰减（`_raw` 存 `贡献 / m`，`m` 每轮乘 `decay`，按需 rebase）。
测试用 40 步与「显式重建」逐元素对比，误差 < 1e-9，并断言 `_raw` 是同一个对象（O(1)）。

## 5. 同一个概念两个默认值

`SimCfg.route_inertia` 默认 0.0，`TraceGenerator.__init__` 默认 0.55。相图里 MTP
唯一胜出的区间是 `inertia ≥ 0.7`，而主配置默认跑的却是 0.0——**结论的适用边界挂在
一个默认关闭的开关上**。

修法：`SimCfg.route_inertia` 默认改为 0.55，与轨迹生成器一致；`inertia=0` 的负结果
保留在相图的敏感性表里，不再冒充「默认工况」。

## 6. `rollback()` 清空整个 inflight，且浪费只算 FILE 层

旧实现：`if e in inflight and tier(e)==FILE: wasted += 1`，然后 `inflight.clear()`。
两个问题：(a) 已经落地进 HOST 的投机读不计入浪费；(b) 清空 inflight 后同一专家
下一轮会被重新发出，字节被重复计。

修法：`wasted` 改成属性 `len(issued_set - used_set)`（不依赖 tier 与落地顺序），
`rollback()` 只记录发生了一次回滚。MTP 的 `mMtpMeta->remove` 语义不变。

## 7. 零散但会污染结论的几处

| 位置 | v0.1.0 | v0.2.0 |
|---|---|---|
| `ssd.py` `MmapReader` | `set.pop()` 任意淘汰 → 页缓存收益依赖 Python 哈希序 | FIFO（插入序），有测试 |
| `router.py` | `self.global_cnt.update()` 空调用，看着像记账其实是 no-op | 删除 |
| `config.py` `predict_accuracy` | 注释写「hit rate」，读作测量值 | 明确标注为**外生假设**，报告列名改 `预测精度（假设）` |
| HOST→BANK 提升 | 仿真里从未调用 `promote()`，VRAM 层永远停在初始播种 | 按 `dma_bw` 的后台 DMA 建模，落地时刻与预取共用 `drain()` |
| 未使用变量 | `benchmark.py: s0`、`kernel.py: r`、多处未用 import | 清空，`pyflakes` 零告警 |

## 修完之后，哪些结论变了、哪些没变

（数字见 `基准报告.md` / `校准报告.md` / `相图报告.md`，均由本版代码重新生成。）

- **没变**：`MTP 扩窗只在路由局部性足够高时成立`。这是相图给出的判据，修口令之后方向一致。
- **变了**：v0.1.0 说「W 越大命中率单调越高」——那是含迟到口径的产物。严格口径下
  加宽窗口**只增加已发出字节与迟到数，严格命中率基本不动甚至略降**（有测试固定这一事实）。
- **变了**：绝对 tok/s 全面下降，因为预取字节终于要花时间了。v0.1.0 的 tok/s 与
  「是多少倍于无复用上界」这类表述，在本版里都按新口径重算，不与旧值混用。

## 仍然存在的局限（没有假装解决）

1. `compute_ms` 仍是 `active_params × 0.25B / vram_bw` 的参数化估算，**不是测量值**；
   MTP 多验一个位置的代价仍是固定 +20%/token，本版没有改动这个假设——
   我在另一个可执行原型里实测过它偏乐观（K=1 时每位置几乎不摊薄），但那是另一套代码，
   不能直接搬数字过来。
2. `predict_accuracy` 仍是外生旋钮，`1.0` 是上界，不是可达值。
3. 没有 GPU、没有真实 routing trace，SSD 时序仍是 `waves × lat + bytes / bw`。
4. 没有 prefix cache、没有多请求并发。

判据能外推，数字不能——这句话在 v0.2.0 里比在 v0.1.0 里更成立，因为时间轴终于对上了。

## 8. 副作用：结论的方向变了，不只是数字变小

修完口径重跑 60 组联合校准与 28 组相图，最优解从 v0.1.0 的 `K=0, W=1`（5.74 tok/s）
变成 `K=2, W=1`（10.8 tok/s，严格命中 0.901，0.543 GB/token，4 seed 平均 10.977）。
原因不是 MTP 变好了，而是**v0.1.0 把两件独立的事绑在一起**：

- 窗口宽度 W：决定「提前多久发出读」。加宽只增加已发出字节，严格命中率几乎不动
  （W=1→6：0.901→0.925），tok/s 10.8→3.19。
- MTP 草稿长度 K：决定「每轮产出几个 token」。W 固定为 1 时，K=2 相对 K=0
  在惯性 >0 的 8 组配置里全胜（1.56–1.77×），惯性=0 时小负（0.82×）——
  因为它把每轮固定开销摊到 ~2.4 个 token 上，而每轮读的窗口不变。

v0.1.0 的规则 `W = K + 1` 把这两件事焊死了，于是 MTP 一直在替「加窗」背锅。
本版把 `W` 与 `K` 解耦：`W=1`，MTP 只负责摊销产出。

## 9. 顺手查出来的另一件不体面的事：IO 数字跑在页缓存上

复核真实 IO 时发现本机 `/tmp` 是 overlay + 页缓存，`posix_fadvise(DONTNEED)` **不生效**。
证据是新加的 `cache_drop_effective()` 自检：丢掉缓存后读 1 MiB，冷读 0.04 ms、热读 0.04 ms
——一样快，说明根本没丢。v0.1.0 报的「uncached 1585 MB/s vs cached 4255 MB/s」因此是
**内存带宽对比**，不是磁盘。

改在 `/home/user`（virtiofs，自检 `effective=True`，冷读 5.06 ms / 热读 0.10 ms）重测：

| 情形 | 字节 | 系统调用 | 耗时 |
|---|---:|---:|---:|
| 4 MiB 连续 | 4 MiB | 4 | 17.6 ms |
| 512 KiB 碎片（64 段 × 8 KiB，跨 4 MiB） | 0.5 MiB | 128 | 78.7 ms |

字节少 8 倍反而慢 4.5 倍。**合并读的收益来自系统调用次数，这条判据成立**；
但绝对 MB/s 依赖文件系统，不能外推成 SSD 规格。`io-bench` 现在会把这项自检写进结果，
跑在页缓存上时会直接把数字标成不可信。
