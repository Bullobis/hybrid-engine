"""Real measurements on the real engine.  No simulation, no fitted constants.

Produces runtime_results.json plus a markdown table on stdout:

  1. parity      streaming vs resident logits (must be identical arithmetic)
  2. speed       resident / stream / speculative k=2,4,6 tokens per second
  3. tiers       DEVICE capacity sweep -> what the tiering is actually worth
  4. quant       int8 vs fp32 logits on the draft model (error, not opinion)

Usage:  python3 -m runtime.bench_runtime --model models/tiny_moe.hbe [--quick]
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from .engine import Engine
from .format import read_index


def _mean(xs):
    return round(float(statistics.fmean(xs)), 3) if xs else None


def _median(xs):
    return round(float(statistics.median(xs)), 3) if xs else None


def bench_one(kwargs, prompt, n, spec, seed):
    t0 = time.perf_counter()
    eng = Engine(**kwargs)
    load_s = time.perf_counter() - t0
    text, st = eng.generate(prompt, max_new=n, seed=seed, spec_k=spec)
    out = dict(st)
    out["load_s"] = round(load_s, 4)
    out["text"] = text
    out["dense_bytes"] = eng.dense_bytes
    del eng
    return out


def summarise(runs):
    ks = ["tok_per_s", "target_tokens_per_s", "target_forwards", "target_tokens",
          "drafted", "accepted", "new_tokens", "wall_s", "load_s"]
    agg = {k: _median([r[k] for r in runs]) for k in ks if k in runs[0]}
    if "accept_rate" in runs[0]:
        agg["accept_rate"] = _mean([r["accept_rate"] for r in runs])
    if "store" in runs[0]:
        s = {k: _mean([r["store"][k] for r in runs]) for k in
             ("dev_hit", "host_hit", "ssd_read", "ssd_bytes", "preads",
              "read_ms", "dequant_ms", "evictions_dev", "evictions_host")}
        agg["store"] = s
        nt = agg["new_tokens"] or 1
        agg["ssd_MB_per_token"] = round(s["ssd_bytes"] / nt / 1e6, 3)
        agg["preads_per_token"] = round(s["preads"] / nt, 2)
        agg["read_ms_per_token"] = round(s["read_ms"] / nt, 2)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/tiny_moe.hbe")
    ap.add_argument("--draft", default="models/draft.hbe")
    ap.add_argument("--prompt", default="static int ")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--json", default="runtime_results.json")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    tok = a.model.replace(".hbe", "") + ".tok.json"
    draft = None
    try:
        read_index(a.draft)
        draft = a.draft
    except Exception:
        pass
    base = dict(model_path=a.model, tok_path=tok, stream=True)
    res = {"model": a.model, "prompt": a.prompt, "n": a.n}

    # 1. parity: the streaming path must be bit-comparable to the resident one
    res["parity"] = Engine(a.model, tok, None, stream=True).parity(a.prompt, steps=24)
    print("parity:", json.dumps(res["parity"]))

    # 2. speed
    cfgs = [("resident", dict(base, stream=False), 0),
            ("stream", dict(base, stream=True), 0)]
    if draft:
        for k in (2, 4, 6):
            cfgs.append((f"stream+spec{k}", dict(base, stream=True,
                                                 draft_path=draft), k))
    speed = {}
    for label, kw, spec in cfgs:
        runs = [bench_one(kw, a.prompt, a.n, spec, seed=i) for i in range(a.runs)]
        agg = summarise(runs)
        agg["text"] = runs[-1]["text"][:160]
        speed[label] = agg
        print(f"{label:16s} {agg['tok_per_s']:7.2f} tok/s  "
              f"target_fwd {agg['target_forwards']:6.1f}  "
              f"accept {agg.get('accept_rate', '-')}")
    res["speed"] = speed

    # 3. DEVICE capacity sweep: what does the arena actually buy?
    if not a.quick:
        sweep = []
        for dr in (2, 4, 8, 12, 24):
            for hm in (1, 4, 12):
                kw = dict(base, stream=True, dev_records=dr, host_mb=hm)
                runs = [bench_one(kw, a.prompt, a.n, 0, seed=i)
                        for i in range(max(1, a.runs - 1))]
                agg = summarise(runs)
                row = {"dev_records": dr, "host_mb": hm,
                       "tok_per_s": agg["tok_per_s"],
                       "ssd_MB_per_token": agg.get("ssd_MB_per_token"),
                       "preads_per_token": agg.get("preads_per_token"),
                       "dev_hit": agg["store"]["dev_hit"],
                       "host_hit": agg["store"]["host_hit"],
                       "evictions_dev": agg["store"]["evictions_dev"],
                       "evictions_host": agg["store"]["evictions_host"]}
                sweep.append(row)
                print(json.dumps(row))
        res["tier_sweep"] = sweep

    # 4. quantisation damage: compare int8-on-disk against the fp32 weights
    res["quant"] = {}
    for label, hbe, npz in (("main", a.model, a.model.replace(".hbe", ".fp32.npz")),
                            ("draft", a.draft, a.draft.replace(".hbe", ".fp32.npz"))):
        if not draft and label == "draft":
            continue
        try:
            P32 = dict(np.load(npz))
        except Exception:
            continue
        from .engine import load_dense
        P8, _ = load_dense(hbe)
        worst, rel = 0.0, []
        for k, v in P32.items():
            if k in P8:
                d = float(np.abs(P8[k] - v).max())
                worst = max(worst, d)
                rel.append(d / max(1e-6, float(np.abs(v).max())))
        e8 = Engine(hbe, tok, None, stream=False)
        e32 = Engine(hbe, tok, None, stream=False)
        e32.params = P32
        e32.provider = P32
        ids = e8.tok.encode(a.prompt)
        l8, _ = e8.forward(ids)
        l32, _ = e32.forward(ids)
        same = sum(int(np.argmax(l8[i])) == int(np.argmax(l32[i]))
                   for i in range(len(ids)))
        res["quant"][label] = {
            "max_abs_weight_error": worst,
            "max_rel_weight_error": round(max(rel), 5),
            "max_abs_logit_diff": float(np.abs(l8 - l32).max()),
            "argmax_agree_positions": f"{same}/{len(ids)}",
        }
        print(f"quant[{label}]:", json.dumps(res["quant"][label]))

    with open(a.json, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("wrote", a.json)


if __name__ == "__main__":
    main()