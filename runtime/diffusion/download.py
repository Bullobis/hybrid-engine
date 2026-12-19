"""Fetch the sd-turbo fp16 weights (diffusers layout) into models/sd-turbo via hf-mirror.com."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "models" / "sd-turbo"
REPO = "stabilityai/sd-turbo"
FILES = [
    "model_index.json", "scheduler/scheduler_config.json",
    "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
    "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
    "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json",
]


def fetch(dest: Path = DEST, force: bool = False) -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from huggingface_hub import hf_hub_download
    for fn in FILES:
        out = dest / fn
        if out.exists() and not force:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        p = hf_hub_download(REPO, fn, local_dir=str(dest), force_download=force)
        if os.path.abspath(p) != os.path.abspath(out):
            os.replace(p, out)
        print(f"got {fn} {os.path.getsize(out) / 1e6:.1f} MB in {time.time() - t:.0f}s")


if __name__ == "__main__":
    fetch(force="--force" in sys.argv)
