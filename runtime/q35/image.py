"""Image preprocessing for Qwen3.5 (Qwen2-VL style smart resize + patch packing).

The pipeline, transcribed from transformers' Qwen2VLImageProcessorFast:

1. resize the image so both sides are multiples of `patch_size * merge_size` (32),
   keeping the pixel count inside [65536, 16777216] -- the same smart_resize used
   by the official processor, so a 224x224 test image lands on 256x256;
2. normalise with mean = std = 0.5, i.e. x/255*2 - 1;
3. emit one row per 16x16 patch of shape (3, temporal=2, 16, 16); a still image
   repeats the frame along the temporal axis, which is what the 3-D patch conv
   expects for `t=1` grids;
4. order the patches as 2x2 spatial-merge blocks, matching the vision tower.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

PATCH = 16
MERGE = 2
FACTOR = PATCH * MERGE
MIN_PIXELS = 65536
MAX_PIXELS = 16777216


def smart_resize(h: int, w: int, factor: int = FACTOR,
                 min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS):
    """Round h, w to `factor` and clamp the area, like Qwen's smart_resize."""
    h_bar = max(factor, int(round(h / factor) * factor))
    w_bar = max(factor, int(round(w / factor) * factor))
    if h_bar * w_bar > max_pixels:
        beta = np.sqrt((h * w) / max_pixels)
        h_bar = max(factor, int(np.floor(h / beta / factor)) * factor)
        w_bar = max(factor, int(np.floor(w / beta / factor)) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = np.sqrt(min_pixels / (h * w))
        h_bar = int(np.ceil(h * beta / factor)) * factor
        w_bar = int(np.ceil(w * beta / factor)) * factor
    return h_bar, w_bar


def preprocess(img: Image.Image):
    """Returns (pixel_values (n_patch, 1536) float32, (1, h/16, w/16))."""
    img = img.convert("RGB")
    w0, h0 = img.size
    h, w = smart_resize(h0, w0)
    if (h, w) != (h0, w0):
        img = img.resize((w, h), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5                                  # (h, w, 3)
    ph, pw = h // PATCH, w // PATCH
    # (ph, PATCH, pw, PATCH, 3) -> one row per patch, channel-major
    patches = arr.reshape(ph, PATCH, pw, PATCH, 3).transpose(0, 2, 1, 3, 4)
    patches = patches.reshape(ph * pw, PATCH * PATCH * 3).astype(np.float32)
    # repeat along the temporal axis: (n, 2, 768) -> layout [C, T, 16, 16] per patch
    per_patch = patches.reshape(ph * pw, PATCH, PATCH, 3).transpose(0, 3, 1, 2)  # (n,3,16,16)
    per_patch = np.repeat(per_patch[:, :, None], 2, axis=2)                      # (n,3,2,16,16)
    rows = per_patch.reshape(ph * pw, -1)
    idx = np.arange(ph * pw).reshape(ph, pw)
    hb, wb = ph // MERGE, pw // MERGE
    order = idx.reshape(hb, MERGE, wb, MERGE).transpose(0, 2, 1, 3).reshape(-1)
    return rows[order], (1, ph, pw)


def load(path: str):
    return preprocess(Image.open(path))