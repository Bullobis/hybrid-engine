"""End-to-end Qwen3.5-0.8B: image patches -> vision tower -> spliced into text tokens.

The pieces are independent numpy modules (vision.py, text.py); this file wires them
the way Qwen3_5Model does:

1. the vision tower turns patch pixels into `spatial_merge_size**2`-merged visual
   embeddings (one per `<|image_pad|>` token);
2. those embeddings replace the embedding of the image-pad tokens;
3. M-RoPE positions are rebuilt: text keeps a 1-D counter, an image block advances
   it by `max(h, w) / merge` and its own tokens carry (t, h, w) coordinates.
"""
from __future__ import annotations

import numpy as np

from . import fast as fastmod
from .container import Q35File
from .text import Q35Text
from .vision import Q35Vision


def mrope_positions(token_type: np.ndarray, grids, ) -> np.ndarray:
    """token_type: 0 = text, 1 = image (one entry per token).  Returns (3, T)."""
    tok = np.asarray(token_type)
    pos = np.zeros((3, tok.shape[0]), dtype=np.int64)
    cur = 0
    i, n = 0, len(tok)
    gi = 0
    while i < n:
        j = i
        while j < n and tok[j] == tok[i]:
            j += 1
        if tok[i] == 0:
            seg = np.arange(j - i) + cur
            pos[:, i:j] = seg
            cur += j - i
        else:
            g = [int(v) for v in grids[gi]]; gi += 1
            llm_t, llm_h, llm_w = g[0], g[1] // 2, g[2] // 2
            tt = np.arange(llm_t)
            hh = np.arange(llm_h) + cur
            ww = np.arange(llm_w) + cur
            T, H, W = np.meshgrid(tt, hh, ww, indexing="ij")
            block = np.stack([T.reshape(-1), H.reshape(-1), W.reshape(-1)])
            pos[:, i:j] = block
            cur += max(g[1], g[2]) // 2
        i = j
    return pos


class Q35Model:
    def __init__(self, path: str, max_pos: int = 4096, fast=None, nthreads: int = 2):
        self.ck = Q35File(path)
        if fast is True or fast is fastmod:
            if fastmod.load() is not None:
                fastmod.set_threads(nthreads)
                gemm = fastmod.FastGemm(self.ck)
            else:
                gemm = None
        elif fast is None or fast is False:
            gemm = None
        else:
            gemm = fast
        self.text = Q35Text(self.ck, max_pos=max_pos, fast=gemm, nthreads=nthreads)
        self.vision = Q35Vision(self.ck, fast=getattr(self.text, "fast", None))
        c = self.ck.config
        self.image_token_id = c["image_token_id"]
        self.merge = self.ck.config["vision_config"]["spatial_merge_size"]
        self.backend = self.text.backend

    def reset(self):
        self.text.reset()

    # ------------------------------------------------------------------ pieces
    def image_embeds(self, pixel_values: np.ndarray, grid_thw) -> np.ndarray:
        return self.vision.forward(pixel_values, grid_thw)

    def build_inputs(self, ids, pixel_values=None, grid_thw=None):
        """Replace image-pad token embeddings by visual embeddings and derive M-RoPE."""
        ids = np.asarray(ids)
        tok_type = (ids == self.image_token_id).astype(np.int32)
        embeds = self.text.embed(ids)
        if pixel_values is not None:
            vis = self.image_embeds(pixel_values, grid_thw)
            mask = tok_type.astype(bool)
            if mask.sum() != vis.shape[0]:
                raise ValueError("image tokens %d != visual embeddings %d"
                                 % (int(mask.sum()), vis.shape[0]))
            embeds = embeds.copy()
            embeds[mask] = vis
        pos = mrope_positions(tok_type, [grid_thw] if grid_thw is not None else [])
        self.text.rope_delta = int(pos.max()) + 1 - len(ids) if tok_type.any() else 0
        return embeds, pos

    # ------------------------------------------------------------------ forward
    def forward(self, ids, pixel_values=None, grid_thw=None, trace=None):
        embeds, pos = self.build_inputs(ids, pixel_values, grid_thw)
        return self.text.forward(ids, pos=pos, inputs_embeds=embeds, trace=trace)

    def next_token(self, h_last: np.ndarray) -> int:
        return int(self.text.logits(h_last)[0].argmax())