"""Text -> image.  python -m runtime.diffusion.cli "a red circle and a blue square" -o out.png [--steps 2] [--seed 0]"""
from __future__ import annotations

import argparse
import sys
import time

from .pipeline import DEFAULT_DIR, SDTurbo, save_png


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m runtime.diffusion.cli", description="sd-turbo text-to-image (numpy CPU runtime)")
    ap.add_argument("prompt", nargs="?", help="text prompt (or - to read stdin)")
    ap.add_argument("--model-dir", default=str(DEFAULT_DIR))
    ap.add_argument("-o", "--out", default="sd.png")
    ap.add_argument("--steps", type=int, default=2, help="1-4 Euler steps (sd-turbo is distilled for 1-4)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, nargs=2, default=[512, 512], metavar=("H", "W"))
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if not a.prompt:
        ap.print_help(); return 1
    prompt = sys.stdin.read() if a.prompt == "-" else a.prompt
    t = time.time()
    sd = SDTurbo(a.model_dir)
    img = sd.generate(prompt, steps=a.steps, seed=a.seed, height=a.size[0], width=a.size[1], verbose=not a.quiet)
    save_png(a.out, img)
    print(f"{a.out}: {img.shape[1]}x{img.shape[0]} in {time.time() - t:.1f}s (steps={a.steps}, seed={a.seed})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
