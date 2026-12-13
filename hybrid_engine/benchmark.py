"""Parameter sweep for the hybrid engine prototype.

Run:  python3 -m hybrid_engine.benchmark
Writes: benchmark_results.json and 基准报告.md (in the parent directory).
"""
from __future__ import annotations
import json, time
from pathlib import Path
from .config import ModelCfg, HardwareCfg, SimCfg
from .sim import Simulation, worst_case_toks_per_s
from .kv import report as kv_report

OUT = Path(__file__).resolve().parent.parent


def sweep(name, vary, build, base_tokens=120):
    rows = []
    for label, patch in vary:
        m, hw, s = build(patch)
        t0 = time.time()
        r = Simulation(m, hw, s).run()
        d = r.as_dict()
        d["group"] = name
        d["case"] = label
        d["wall_s"] = round(time.time() - t0, 3)
        rows.append(d)
        print(f"[{name}] {label:28s} {d['toks_per_s']:8.2f} tok/s  "
              f"hit={d['hit_rate']:.3f}  ssd={d['ssd_GB_per_token']:.3f} GB/tok")
    return rows


def main():
    all_rows = []
    m0 = ModelCfg()
    hw0 = HardwareCfg()

    def build(patch):
        m, hw, s = ModelCfg(), HardwareCfg(), SimCfg(tokens=120, seed=20261213)
        for k, v in patch.items():
            if k.startswith("hw."): setattr(hw, k[3:], v)
            elif k.startswith("s."): setattr(s, k[2:], v)
            else: setattr(m, k, v)
        return m, hw, s

    # A. Prefetch horizon x lookahead predictor accuracy
    vary = [(f"W={w}, acc={a}", {"s.prefetch_steps": w, "s.predict_accuracy": a})
            for w in (1, 2, 3, 4, 6) for a in (0.5, 0.85, 1.0)]
    all_rows += sweep("prefetch_window", vary, build)

    # B. SSD bandwidth x read policy (uncached vs mmap page cache)
    vary = [(f"{bw} GB/s, {pol}", {"hw.ssd_bw_GBs": bw, "hw.ssd_policy": pol,
                                    "hw.page_cache_MB": 2048 if pol == "mmap" else 0})
            for bw in (1.5, 3.5, 7.0) for pol in ("uncached", "mmap")]
    all_rows += sweep("ssd_policy", vary, build)

    # C. Expert record size (quantisation level) -- decides the feasible region
    vary = [(f"{mb} MiB/expert", {"expert_bytes": mb * 1024 * 1024})
            for mb in (1, 2, 4, 8)]
    all_rows += sweep("expert_bytes", vary, build)

    # D. MTP draft length (K) with a matched prefetch horizon
    vary = [(f"K={k}", {"s.draft_len": k, "s.prefetch_steps": k + 1,
                        "s.accept_rate": 0.80}) for k in (0, 1, 2, 3, 5)]
    all_rows += sweep("mtp_draft_len", vary, build)

    # E. KV state footprint at several context lengths, two quant modes
    kv_rows = {}
    for q in ("fp16", "mnn"):
        kv_rows[q] = kv_report(m0, q)

    meta = {
        "generated_by": "hybrid_engine.benchmark",
        "worst_case_no_reuse_toks_per_s": round(worst_case_toks_per_s(m0, hw0), 4),
        "model": {"layers": m0.layers, "experts_per_layer": m0.experts,
                  "expert_records": m0.expert_records, "topk": m0.topk,
                  "expert_bytes": m0.expert_bytes,
                  "total_weight_GB": round(m0.expert_records * m0.expert_bytes / 1e9, 1)},
        "hardware": {"vram_records": hw0.vram_records, "ram_records": hw0.ram_records,
                     "ssd_bw_GBs": hw0.ssd_bw_GBs, "dma_bw_GBs": hw0.dma_bw_GBs},
        "kv": kv_rows,
    }
    (OUT / "benchmark_results.json").write_text(
        json.dumps({"meta": meta, "rows": all_rows}, ensure_ascii=False, indent=2))
    write_report(meta, all_rows)
    print(f"\nwrote {OUT/'benchmark_results.json'} and {OUT/'基准报告.md'}")


def write_report(meta, rows):
    lines = [
        "# 三项目结合原型 · 基准报告", "",
        "> 由 `python3 -m hybrid_engine.benchmark` 生成，纯 CPU 事件驱动仿真，"
        "非真实 GPU/NVMe 实测。所有参数见 `hybrid_engine/config.py`。", "",
        "> v0.2.0 口径：预取字节在其 DMA 完成时才到账，未按时到账的请求计入「迟到」，"
        "**不计入严格命中率**；`含迟到命中率` 是 v0.1.0 的旧定义，仅用于对照。"
        "`预测精度` 是外生假设值，不是测量值。", "",
        "## 模型与硬件口径", "",
        f"- 模型：{meta['model']['layers']} 层 × {meta['model']['experts_per_layer']} 专家"
        f" = {meta['model']['expert_records']} 条专家记录，top-{meta['model']['topk']}，"
        f"每条 {meta['model']['expert_bytes']//1024//1024} MiB，"
        f"合计 {meta['model']['total_weight_GB']} GB（2-bit 级量化口径）",
        f"- 硬件：VRAM {meta['hardware']['vram_records']} 条 / RAM "
        f"{meta['hardware']['ram_records']} 条 / SSD 余量，"
        f"SSD {meta['hardware']['ssd_bw_GBs']} GB/s",
        f"- **无复用最坏情形上界：{meta['worst_case_no_reuse_toks_per_s']} tok/s**"
        "（每 token 全部激活专家都从盘读）。实测能否超它，就是预取命中率的价值。", "",
        "## 关键观察", "",
    ]
    def best(group, key="toks_per_s"):
        g = [r for r in rows if r["group"] == group]
        return max(g, key=lambda r: r[key])
    for g in ("prefetch_window", "ssd_policy", "expert_bytes", "mtp_draft_len"):
        b = best(g)
        lines.append(f"- **{g}** 最优：`{b['case']}` → {b['toks_per_s']} tok/s，"
                     f"严格命中率 {b['hit_rate']}（含迟到 {b['hit_rate_incl_late']}），"
                     f"SSD {b['ssd_GB_per_token']} GB/token")
    lines += ["", "## 分组明细", ""]
    for g in ("prefetch_window", "ssd_policy", "expert_bytes", "mtp_draft_len"):
        lines += [f"### {g}", "",
                  "| 用例 | tok/s | 严格命中率 | 含迟到命中率 | 迟到/缺页请求 | SSD GB/token | 预取发出 | 作废 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in [x for x in rows if x["group"] == g]:
            lines.append(f"| {r['case']} | {r['toks_per_s']} | {r['hit_rate']} | "
                         f"{r['hit_rate_incl_late']} | {r['late_requests']}/{r['miss_requests']} | "
                         f"{r['ssd_GB_per_token']} | {r['issued']} | {r['wasted']} |")
        lines.append("")
    lines += ["## KV 状态占用（GiB）", "",
              "| 上下文 | full fp16 | hybrid 7:1 fp16 | linear fp16 | full MNN量化 |",
              "|---:|---:|---:|---:|---:|"]
    for a, b in zip(meta["kv"]["fp16"], meta["kv"]["mnn"]):
        lines.append(f"| {a['seq']} | {a['full']:.3f} | {a['hybrid_linear']:.3f} | "
                     f"{a['linear']:.3f} | {b['full']:.3f} |")
    (OUT / "基准报告.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
