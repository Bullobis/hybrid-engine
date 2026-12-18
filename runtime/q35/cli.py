"""Command line chat for Qwen3.5-0.8B on the hbe engine (text or image + text).

    python3 -m runtime.q35.cli --prompt "1+1=" -n 32
    python3 -m runtime.q35.cli --image photo.jpg --prompt "图里有什么？" -n 64

The chat template is rendered with the checkpoint's own chat_template.jinja, the
single `<|image_pad|>` marker is expanded to one token per merged visual embedding
(`(h/16)*(w/16)/4`), and generation is greedy by default.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from .image import load as load_image
from .model import Q35Model


def render(template_path: str, prompt: str, with_image: bool) -> str:
    import jinja2
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    tpl = env.from_string(open(template_path, encoding="utf-8").read())
    content = []
    if with_image:
        content.append({"type": "image"})
    content.append({"type": "text", "text": prompt})
    return tpl.render(messages=[{"role": "user", "content": content}],
                      add_generation_prompt=True, add_vision_id=False)


class Q35Chat:
    def __init__(self, model: str, tok_json: str, template: str, backend: str = "auto",
                 nthreads: int = 2, max_pos: int = 4096):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(tok_json)
        self.template = template
        use_fast = backend in ("auto", "fast")
        self.m = Q35Model(model, max_pos=max_pos, fast=use_fast, nthreads=nthreads)
        if backend == "fast" and self.m.backend != "fast":
            raise SystemExit("--backend fast requested but the C kernels are unavailable")
        if backend == "numpy" and self.m.backend != "numpy":
            self.m = Q35Model(model, max_pos=max_pos, fast=None, nthreads=nthreads)
        self.image_id = self.m.image_token_id
        self.stop = {248044, 248045}       # <|endoftext|>, <|im_end|>

    def encode(self, prompt: str, image_path: str | None):
        text = render(self.template, prompt, image_path is not None)
        ids = self.tok.encode(text).ids
        pix = grid = None
        if image_path:
            pix, grid = load_image(image_path)
            n_vis = pix.shape[0] // (self.m.merge ** 2)
            out, seen = [], 0
            for t in ids:
                if t == self.image_id and seen == 0:
                    out.extend([t] * n_vis)
                    seen = 1
                else:
                    out.append(t)
            ids = out
        return np.asarray(ids, dtype=np.int64), pix, grid

    def generate(self, prompt: str, image_path: str | None = None, max_new: int = 64,
                 temperature: float = 0.0, seed: int = 0):
        ids, pix, grid = self.encode(prompt, image_path)
        self.m.reset()
        t0 = time.perf_counter()
        h, _ = self.m.forward(ids, pix, grid)
        prefill = time.perf_counter() - t0
        gen = []
        rng = np.random.default_rng(seed)
        t1 = time.perf_counter()
        for _ in range(max_new):
            lg = self.m.text.logits(h[-1:])[0]
            if temperature <= 1e-6:
                nxt = int(lg.argmax())
            else:
                z = lg / temperature
                z -= z.max()
                p = np.exp(z); p /= p.sum()
                nxt = int(rng.choice(p.shape[0], p=p))
            if nxt in self.stop:
                break
            gen.append(nxt)
            h, _ = self.m.forward(np.asarray([nxt]))
        decode = time.perf_counter() - t1
        text = self.tok.decode(gen, skip_special_tokens=True)
        stats = {"prefill_s": prefill, "decode_s": decode, "new_tokens": len(gen),
                 "tok_per_s": len(gen) / max(decode, 1e-9), "prompt_tokens": len(ids),
                 "backend": self.m.backend}
        return text, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Qwen3.5-0.8B (text / image) on the hbe engine")
    ap.add_argument("--model", default="models/qwen35-q8.hbe")
    ap.add_argument("--tok", default="models/qwen35.tokenizer.json")
    ap.add_argument("--template", default="models/qwen35.chat_template.jinja")
    ap.add_argument("--prompt", default="1+1=")
    ap.add_argument("--image", default=None)
    ap.add_argument("-n", "--max-new", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--backend", default="auto", choices=("auto", "fast", "numpy"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--raw", action="store_true", help="no chat template, raw prompt")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    chat = Q35Chat(args.model, args.tok, args.template, args.backend, args.threads)
    load_s = time.perf_counter() - t0
    if args.raw:
        ids = np.asarray(chat.tok.encode(args.prompt).ids, dtype=np.int64)
        chat.m.reset()
        h, _ = chat.m.forward(ids)
        nxt = int(chat.m.text.logits(h[-1:])[0].argmax())
        print("[load %.1fs] backend=%s raw next token=%d (%r)"
              % (load_s, chat.m.backend, nxt, chat.tok.decode([nxt])))
        return 0
    text, st = chat.generate(args.prompt, args.image, args.max_new, args.temperature)
    print("[load %.1fs] backend=%s threads=%d" % (load_s, st["backend"], args.threads))
    print(text)
    print("-" * 60)
    print("prefill %d tokens %.2fs | %d new tokens in %.2fs = %.1f tok/s"
          % (st["prompt_tokens"], st["prefill_s"], st["new_tokens"],
             st["decode_s"], st["tok_per_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())