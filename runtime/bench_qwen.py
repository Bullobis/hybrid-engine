"""Measure what the layer tier costs on a real 0.5B model.

Sweeps `dev_layers` (how many dequantised fp32 layers stay resident) and prints
tokens/s, bytes read per token, dequantisation time and peak RSS.  This is the
real-machine version of the simulator's capacity sweep, on Qwen2.5-0.5B.

    python3 -m runtime.bench_qwen --n 8
"""
from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np
from tokenizers import Tokenizer

from .chat import chatml
from .qwen import Qwen2


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run(model, tok, prompt, n, dev_layers):
    m = Qwen2(model, dev_layers=dev_layers)
    text = chatml("You are a helpful assistant.", prompt)
    ids = tok.encode(text).ids
    t0 = time.perf_counter()
    logits, kv = m.forward(ids, last_only=True)
    prefill = time.perf_counter() - t0
    out = list(ids)
    n_new = 0
    t1 = time.perf_counter()
    for _ in range(n):
        nxt = int(np.argmax(logits[-1]))
        out.append(nxt)
        n_new += 1
        if nxt == 151645:
            break
        logits, kv = m.forward([nxt], kv, last_only=True)
    dt = time.perf_counter() - t1
    st = m.store.report()
    new_tokens = len(out) - len(ids)
    return {
        "dev_layers": dev_layers,
        "prefill_s": round(prefill, 2),
        "gen_s": round(dt, 2),
        "new_tokens": new_tokens,
        "tok_per_s": round(new_tokens / max(dt, 1e-9), 3),
        "layer_miss": st["layer_miss"],
        "layer_hit": st["layer_hit"],
        "MB_read": round(st["bytes"] / 1e6, 1),
        "MB_per_token": round(st["bytes"] / 1e6 / max(new_tokens, 1), 2),
        "read_ms": st["read_ms"],
        "dequant_ms": round(st["dequant_ms"], 0),
        "peak_rss_MB": round(rss_mb(), 0),
        "text": tok.decode(out[len(ids):])[:60],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen05b.hbe")
    ap.add_argument("--tok", default="models/qwen05b.tokenizer.json")
    ap.add_argument("--prompt", default="什么是混合专家模型？")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--layers", type=int, nargs="*", default=[4, 8, 12, 18, 24])
    ap.add_argument("--json", default="qwen_tier_results.json")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tok)
    rows = []
    for dl in a.layers:
        r = run(a.model, tok, a.prompt, a.n, dl)
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    with open(a.json, "w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print("wrote", a.json)


if __name__ == "__main__":
    main()