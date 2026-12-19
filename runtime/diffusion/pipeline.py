"""sd-turbo text-to-image pipeline in numpy: CLIP text tower -> UNet x N Euler steps -> VAE decoder.

Model files (fp16 safetensors, diffusers layout) live in `models/sd-turbo/`; see
`runtime/diffusion/download.py`.  Everything runs in float32 on the CPU with OpenBLAS.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .clip import CLIPText, CLIPTokenizer
from .nn import F32
from .scheduler import EulerDiscrete
from .st import SafeT
from .unet import UNet
from .vae import VAEDecoder

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "models" / "sd-turbo"
UNET_FILE = "unet/diffusion_pytorch_model.fp16.safetensors"
TEXT_FILE = "text_encoder/model.fp16.safetensors"
VAE_FILE = "vae/diffusion_pytorch_model.fp16.safetensors"


class SDTurbo:
    def __init__(self, model_dir: str | Path = DEFAULT_DIR):
        d = Path(model_dir)
        if not (d / UNET_FILE).exists():
            raise FileNotFoundError(f"sd-turbo weights not found in {d}; run: python -m runtime.diffusion.download")
        self.dir = d
        self.tok = CLIPTokenizer(d)
        self._text_st = SafeT(str(d / TEXT_FILE))
        self._unet_st = SafeT(str(d / UNET_FILE))
        self._vae_st = SafeT(str(d / VAE_FILE))
        self._clip = CLIPText(self._text_st)
        self._unet = UNet(self._unet_st)
        self._vae = VAEDecoder(self._vae_st)
        self.scheduler = EulerDiscrete()

    # ------------------------------------------------------------ prompt
    def encode_prompt(self, prompt: str) -> np.ndarray:
        ids = self.tok.encode(prompt)
        return self._clip.encode(ids).astype(F32)              # (77, 1024)

    # ------------------------------------------------------------ sampling
    def generate(self, prompt: str, *, steps: int = 2, seed: int = 0, height: int = 512, width: int = 512,
                 verbose: bool = False) -> np.ndarray:
        """Returns uint8 (height, width, 3) RGB."""
        if height % 8 or width % 8:
            raise ValueError("height and width must be multiples of 8")
        t0 = time.time()
        ehs = self.encode_prompt(prompt)
        if verbose:
            print(f"[sd] prompt encoded in {time.time() - t0:.1f}s", flush=True)
        sch = self.scheduler
        sch.set_timesteps(steps)
        rng = np.random.default_rng(seed)
        lat = (rng.standard_normal((1, 4, height // 8, width // 8), dtype=np.float32) * F32(sch.init_noise_sigma))
        lat = lat[0].transpose(1, 2, 0).astype(F32).copy()     # NHWC (h, w, 4)
        for i, t in enumerate(sch.timesteps):
            t1 = time.time()
            inp = sch.scale_model_input(lat, i)
            eps = self._unet.forward(np.ascontiguousarray(inp), float(t), ehs)
            lat = sch.step(eps, i, lat)
            if verbose:
                print(f"[sd] step {i + 1}/{steps} (t={int(t)}) unet {time.time() - t1:.1f}s  eps std {eps.std():.3f}", flush=True)
        t1 = time.time()
        img = self._vae.decode(lat)
        if verbose:
            print(f"[sd] vae decode {time.time() - t1:.1f}s, total {time.time() - t0:.1f}s", flush=True)
        return (img * 255.0 + 0.5).clip(0, 255).astype(np.uint8)

    def close(self):
        self._text_st.clear_cache()
        self._unet_st.clear_cache()
        self._vae_st.clear_cache()


def save_png(path: str | Path, rgb: np.ndarray) -> None:
    from PIL import Image
    Image.fromarray(rgb).save(str(path))