"""Train the small MoE LM, then export it as a quantised on-disk model.

Everything is hand-written numpy: RMSNorm, RoPE, causal attention, top-k MoE
router, SwiGLU experts.  The gradients are checked against finite differences
in `tests/test_runtime.py`, which is why this file can be trusted at all.

Run:  python3 -m runtime.train --steps 1200 --out models/tiny_moe
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

from . import model as M
from .format import Writer
from .quant import quantize
from .tokenizer import CharTokenizer, build_tokenizer


def build_corpus(roots=(".",), extra_globs=(), limit_chars=0) -> str:
    """Concatenate text: this repo's own code/prose, plus optional extra globs."""
    parts = []
    paths = []
    for root in roots:
        for pat in ("**/*.py", "**/*.md"):
            paths.extend(sorted(glob.glob(os.path.join(root, pat), recursive=True)))
    for pat in extra_globs:
        paths.extend(sorted(glob.glob(pat, recursive=True)))
    for p in paths:
        if "/models/" in p or "/.git/" in p:
            continue
        try:
            parts.append(open(p, encoding="utf-8").read())
        except (UnicodeDecodeError, OSError):
            pass
    text = "\n".join(parts)
    if limit_chars:
        text = text[:limit_chars]
    # keep only what a character model can plausibly learn: ASCII + common CJK
    keep = []
    for ch in text:
        o = ord(ch)
        if ch in "\n\t" or 32 <= o < 127 or 0x4E00 <= o <= 0x9FFF:
            keep.append(ch)
    return "".join(keep)


def init_params(cfg, vocab, rng):
    d = cfg["d_model"]
    P = {"emb.weight": (rng.normal(0, 0.02, (vocab, d))).astype(np.float32)}
    for l in range(cfg["n_layer"]):
        P[f"L{l}.attn_norm.w"] = np.ones(d, np.float32)
        P[f"L{l}.moe_norm.w"] = np.ones(d, np.float32)
        P[f"L{l}.qkv.w"] = (rng.normal(0, 0.02, (3 * d, d))).astype(np.float32)
        P[f"L{l}.out.w"] = (rng.normal(0, 0.02, (d, d))).astype(np.float32)
        P[f"L{l}.gate.w"] = (rng.normal(0, 0.02, (cfg["n_expert"], d))).astype(np.float32)
        for e in range(cfg["n_expert"]):
            P[f"L{l}.expert.{e}.w1"] = rng.normal(0, 0.02, (cfg["expert_hidden"], d)).astype(np.float32)
            P[f"L{l}.expert.{e}.w3"] = rng.normal(0, 0.02, (cfg["expert_hidden"], d)).astype(np.float32)
            P[f"L{l}.expert.{e}.w2"] = rng.normal(0, 0.02, (d, cfg["expert_hidden"])).astype(np.float32)
    P["final_norm.w"] = np.ones(d, np.float32)
    return P


class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.01):
        self.p, self.lr, self.b1, self.b2, self.eps, self.wd = params, lr, b1, b2, eps, wd
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads, clip=1.0):
        self.t += 1
        norm = np.sqrt(sum(float((g * g).sum()) for g in grads.values()))
        scale = min(1.0, clip / (norm + 1e-9)) if clip else 1.0
        b1, b2 = self.b1, self.b2
        for k, g in grads.items():
            g = g * scale
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= self.lr * (mh / (np.sqrt(vh) + self.eps) + self.wd * self.p[k])
        return norm


def lr_at(step, total, base, warmup=100):
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * t)))


def batches(data, bs, seq, rng):
    n = len(data) - seq - 1
    while True:
        ix = rng.integers(0, n, bs)
        x = np.stack([data[i:i + seq] for i in ix])
        y = np.stack([data[i + 1:i + 1 + seq] for i in ix])
        yield x, y


def train(steps=1200, bs=4, seq=96, lr=3e-3, cfg=None, log_every=25, seed=0,
          corpus=None, verbose=True, tokenizer=None, ckpt=None, ckpt_every=200,
          ckpt_tok=None):
    rng = np.random.default_rng(seed)
    text = corpus if corpus is not None else build_corpus()
    tok = tokenizer if tokenizer is not None else build_tokenizer(text)
    data = np.array(tok.encode(text), dtype=np.int64)
    cfg = cfg or dict(n_layer=3, d_model=128, n_head=4, top_k=2, n_expert=8,
                      expert_hidden=256)
    cfg = dict(cfg, vocab=len(tok))
    P = init_params(cfg, len(tok), rng)
    cos, sin = M.rope_tables(4096, cfg["d_model"] // cfg["n_head"])
    opt = Adam(P, lr=lr)
    gen = batches(data, bs, seq, rng)
    t0 = time.time()
    hist = []
    for step in range(steps):
        x, y = next(gen)
        logits, cache = M.forward_train(P, x, cfg, P, cos, sin)
        lg = logits - logits.max(-1, keepdims=True)
        lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
        loss = -lp.reshape(-1, cfg["vocab"])[np.arange(x.size), y.reshape(-1)].mean()
        g = np.exp(lp)
        g.reshape(-1, cfg["vocab"])[np.arange(x.size), y.reshape(-1)] -= 1
        g /= x.size
        grads = {}
        M.backward_seq(P, x, cfg, P, cos, sin, g.astype(np.float32), cache, grads)
        for k in list(grads):
            if grads[k] is None:
                del grads[k]
        opt.lr = lr_at(step, steps, lr)
        opt.step(grads)
        if ckpt and (step + 1) % ckpt_every == 0:
            np.savez(ckpt, **P)
            if ckpt_tok:
                tok.save(ckpt_tok)
        if step % log_every == 0 or step == steps - 1:
            dt = time.time() - t0
            hist.append((step, float(loss)))
            if verbose:
                print(f"step {step:5d} loss {loss:6.4f} lr {opt.lr:.2e} "
                      f"{x.size / max(dt, 1e-9):.0f} tok/s", flush=True)
            t0 = time.time()
    return P, cfg, tok, hist


def export(P, cfg, tok, out_prefix: str, block: int = 64, save_fp32: bool = False):
    """Write a quantised .hbe model + tokenizer next to it."""
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    path = out_prefix + ".hbe"
    w = Writer(path)
    w.write_f32("emb.weight", P["emb.weight"])
    for l in range(cfg["n_layer"]):
        w.write_f32(f"L{l}.attn_norm.w", P[f"L{l}.attn_norm.w"])
        w.write_f32(f"L{l}.moe_norm.w", P[f"L{l}.moe_norm.w"])
        w.write_f32(f"L{l}.qkv.w", P[f"L{l}.qkv.w"])
        w.write_f32(f"L{l}.out.w", P[f"L{l}.out.w"])
        w.write_f32(f"L{l}.gate.w", P[f"L{l}.gate.w"])
        for e in range(cfg["n_expert"]):
            for nm in ("w1", "w3", "w2"):
                A = P[f"L{l}.expert.{e}.{nm}"]
                assert A.shape[1] % block == 0
                codes, sc, ze = quantize(A, block)
                w.write_quant(f"L{l}.expert.{e}.{nm}", codes, sc, ze, A.shape, block)
    w.write_f32("final_norm.w", P["final_norm.w"])
    size = w.close(dict(cfg, quant="int8", block=block, format="hbe/1",
                        trained_tokens=int(cfg.get("trained_tokens", 0))))
    tok.save(out_prefix + ".tok.json")
    if save_fp32:
        np.savez(out_prefix + ".fp32.npz", **P)
    return path, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default="models/tiny_moe")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--expert-hidden", type=int, default=256)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--limit", type=int, default=2_000_000)
    ap.add_argument("--logs", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tok-from", default="")
    ap.add_argument("--ckpt-every", type=int, default=200)
    a = ap.parse_args()
    cfg = dict(n_layer=a.layers, d_model=a.d, n_head=4, top_k=a.topk,
               n_expert=a.experts, expert_hidden=a.expert_hidden)
    corpus = build_corpus(["."], extra_globs=a.extra, limit_chars=a.limit)
    ckpt = a.ckpt or (a.out + ".ckpt.npz")
    tok0 = CharTokenizer.load(a.tok_from) if a.tok_from else None
    P, cfg, tok, hist = train(a.steps, a.bs, a.seq, a.lr, cfg, seed=a.seed,
                              corpus=corpus, ckpt=ckpt, tokenizer=tok0,
                              ckpt_every=a.ckpt_every,
                              ckpt_tok=ckpt.replace(".ckpt.npz", ".ckpt.tok.json"))
    cfg["trained_tokens"] = int(a.steps * a.bs * a.seq)
    path, size = export(P, cfg, tok, a.out)
    with open(a.logs or (a.out + ".hist.json"), "w") as f:
        json.dump(hist, f)
    print(f"\nwrote {path} ({size/1e6:.2f} MB), vocab {len(tok)}")
    print("final loss", hist[-1][1])


if __name__ == "__main__":
    main()