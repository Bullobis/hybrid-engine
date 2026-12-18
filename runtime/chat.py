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

from .qwen import ContextLengthError, Qwen2

SYS = "You are a helpful assistant."
IM_START, IM_END = 151644, 151645


def chatml(system: str, user: str) -> str:
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def make_printer(tok, ids):
    """Stream decoded text, waiting out UTF-8 characters split across tokens."""
    state = {"buf": list(ids), "emitted": tok.decode(ids, skip_special_tokens=True)}

    def on_token(nxt):
        st = state
        st["buf"].append(nxt)
        full = tok.decode(st["buf"], skip_special_tokens=True)
        if full.endswith("\ufffd"):        # half a CJK character: wait
            return
        if full.startswith(st["emitted"]):
            sys.stdout.write(full[len(st["emitted"]):])
        else:
            sys.stdout.write(full)
        sys.stdout.flush()
        st["emitted"] = full

    return on_token


def run_repl(m, tok, a):
    kv = None
    history = []
    turn = 0
    print("多轮对话，Ctrl-D 退出。KV 跨轮复用，第二轮起无需重新 prefill。", flush=True)
    while True:
        try:
            q = input("\n你> ")
        except EOFError:
            print()
            return
        if not q.strip():
            continue
        piece = (chatml(a.system, q) if kv is None
                 else f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n")
        ids = tok.encode(piece).ids
        if kv is not None and kv.n + len(ids) + a.n > kv.max_pos:
            print(f"\n  [上下文将超过 {kv.max_pos} token：已开始的对话已重置]")
            kv, history, turn = None, [], 0
            piece = chatml(a.system, q)
            ids = tok.encode(piece).ids
        sys.stdout.write("AI> ")
        try:
            _, st = m.generate(ids, max_new=a.n, temperature=a.temp,
                               rng=np.random.default_rng(a.seed + turn),
                               repetition_penalty=a.rp, top_k=a.top_k,
                               top_p=a.top_p, eos=IM_END,
                               on_token=make_printer(tok, ids),
                               kv=kv, seen_ids=history, lookup=a.lookup)
        except ContextLengthError as e:
            print(f"\n  [{e}]")
            kv, history, turn = None, [], 0
            continue
        kv = st["kv"]
        history.extend(ids + st["new_ids"])
        turn += 1
        extra = ""
        if a.lookup:
            extra = (f", lookup {st['spec_accepted']}/{st['spec_drafted']} accepted"
                     if st["spec_drafted"] else "")
        sys.stdout.write(f"\n   [{st['new_tokens']} tok, {st['tok_per_s']:.2f} tok/s, "
                         f"ctx {kv.n}{extra}]\n")
        sys.stdout.flush()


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
    ap.add_argument("--dev-layers", type=int, default=24,
                    help="layers resident as fp32 (numpy backend only; < n_layer forces numpy)")
    ap.add_argument("--backend", choices=["auto", "numpy", "fast"], default="auto",
                    help="auto: C AVX-512 kernels when gcc is available, else numpy")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-pos", type=int, default=2048,
                    help="position limit (KV preallocates up to this; 50 MB per 2048)")
    ap.add_argument("--lookup", type=int, default=0,
                    help="prompt-lookup speculative decoding: draft up to N tokens (greedy only)")
    ap.add_argument("--repl", action="store_true",
                    help="interactive multi-turn; KV cache is reused across turns")
    a = ap.parse_args()

    tok = Tokenizer.from_file(a.tok)
    t0 = time.perf_counter()
    used_fast = False
    if a.backend == "fast" or (a.backend == "auto" and a.dev_layers >= 24):
        try:
            from .fastgemv import FastQwen2
            m = FastQwen2(a.model, max_pos=a.max_pos, nthreads=a.threads)
            used_fast = True
        except Exception as e:                       # no gcc / no AVX-512 / build failed
            if a.backend == "fast":
                raise
            print(f"[fast backend unavailable ({e}); using numpy]", flush=True)
            m = Qwen2(a.model, dev_layers=a.dev_layers, max_pos=a.max_pos)
    else:
        m = Qwen2(a.model, dev_layers=a.dev_layers, max_pos=a.max_pos)
    load_s = time.perf_counter() - t0
    if used_fast:
        print(f"[load {load_s:.1f}s] backend=fast(avx512 c) threads={a.threads}, rp={a.rp}",
              flush=True)
    else:
        print(f"[load {load_s:.1f}s] dev_layers={a.dev_layers} "
              f"(max {m.cfg['n_layer']}), rp={a.rp}", flush=True)
    if a.repl:
        run_repl(m, tok, a)
        return

    text = chatml(a.system, a.prompt)
    ids = tok.encode(text).ids
    print(f"prompt {len(ids)} tok", flush=True)
    print("-" * 60, flush=True)

    try:
        _, st = m.generate(ids, max_new=a.n, temperature=a.temp,
                           rng=np.random.default_rng(a.seed),
                           repetition_penalty=a.rp, top_k=a.top_k, top_p=a.top_p,
                           eos=IM_END, on_token=make_printer(tok, ids), lookup=a.lookup)
    except ContextLengthError as e:
        print(f"\n错误: {e}")
        return
    print("\n" + "-" * 60)
    print(f"prefill {st['prefill_s']:.1f}s | {st['new_tokens']} tok in "
          f"{st['wall_s'] - st['prefill_s']:.1f}s = {st['tok_per_s']:.2f} tok/s")
    if a.lookup:
        print(f"lookup: drafted {st['spec_drafted']}, accepted {st['spec_accepted']} "
              f"in {st['spec_rounds']} rounds")
    print("store:", st["store"])


if __name__ == "__main__":
    main()