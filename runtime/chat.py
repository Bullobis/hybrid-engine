"""Talk to a real Qwen2.5-0.5B-Instruct through the hand-written engine.

    python3 -m runtime.chat --prompt "你好，用一句话介绍你自己" --n 40
    python3 -m runtime.chat --prompt "..." --dev-layers 4   # force layer streaming

Nothing here goes through transformers: the forward pass, the KV cache, the
sampling and the layer tiering are all in `runtime/qwen.py`.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from tokenizers import Tokenizer

from .qwen import Qwen2

SYS = "You are a helpful assistant."
IM_START, IM_END = 151644, 151645


def chatml(system: str, user: str) -> str:
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen05b.hbe")
    ap.add_argument("--tok", default="models/qwen05b.tokenizer.json")
    ap.add_argument("--prompt", default="你好，请用一句话介绍你自己。")
    ap.add_argument("--system", default=SYS)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--rp", type=float, default=1.1,
                    help="repetition penalty; 1.1 matches Qwen's generation_config")
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-layers", type=int, default=24)
    a = ap.parse_args()

    tok = Tokenizer.from_file(a.tok)
    t0 = time.perf_counter()
    m = Qwen2(a.model, dev_layers=a.dev_layers)
    load_s = time.perf_counter() - t0

    text = chatml(a.system, a.prompt)
    ids = tok.encode(text).ids
    print(f"[load {load_s:.1f}s] prompt {len(ids)} tok, "
          f"dev_layers={a.dev_layers}  (max {m.cfg['n_layer']})", flush=True)
    print("-" * 60, flush=True)

    rng = np.random.default_rng(a.seed)
    buf = list(ids)
    emitted = tok.decode(buf)      # do not echo the prompt back

    def on_token(nxt):
        nonlocal emitted
        buf.append(nxt)
        full = tok.decode(buf, skip_special_tokens=True)
        # a CJK character can be split across tokens; decode() then ends in
        # U+FFFD.  Wait for the next token instead of printing a half glyph.
        if full.endswith("\ufffd"):
            return
        if full.startswith(emitted):
            sys.stdout.write(full[len(emitted):])
        else:
            sys.stdout.write(full)
        sys.stdout.flush()
        emitted = full

    _, st = m.generate(ids, max_new=a.n, temperature=a.temp, rng=rng,
                       repetition_penalty=a.rp, top_k=a.top_k, top_p=a.top_p,
                       eos=IM_END, on_token=on_token)
    print("\n" + "-" * 60)
    print(f"prefill {st['prefill_s']:.1f}s | {st['new_tokens']} tok in "
          f"{st['wall_s'] - st['prefill_s']:.1f}s = {st['tok_per_s']:.2f} tok/s")
    print("store:", st["store"])


if __name__ == "__main__":
    main()