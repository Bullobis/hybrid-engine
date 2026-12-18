"""Fetch piper voices into models/voices (uses hf-mirror.com by default)."""
from __future__ import annotations

import os
import sys
import time

from .piper import REGISTRY, voice_paths


def fetch(lang: str, force: bool = False) -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from huggingface_hub import hf_hub_download
    sub = REGISTRY[lang][0]
    onnx, js = voice_paths(lang)
    onnx.parent.mkdir(parents=True, exist_ok=True)
    base = os.path.dirname(os.path.dirname(os.path.dirname(sub)))
    for fn, dst in ((sub + ".onnx", onnx), (sub + ".onnx.json", js)):
        if dst.exists() and not force:
            print(f"have {dst}"); continue
        t = time.time()
        p = hf_hub_download("rhasspy/piper-voices", fn, local_dir=str(onnx.parent), force_download=force)
        if os.path.abspath(p) != os.path.abspath(dst):
            os.replace(p, dst)
        print(f"got {dst.name} {os.path.getsize(dst) // 1024} KB in {time.time() - t:.1f}s")


if __name__ == "__main__":
    langs = sys.argv[1:] or list(REGISTRY)
    for l in langs:
        fetch(l)
