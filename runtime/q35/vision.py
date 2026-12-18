"""Qwen3.5 vision tower in numpy: patch-embed conv3d -> 12 ViT blocks -> 2x2 merger.

Transcribed from transformers/models/qwen3_5/modeling_qwen3_5.py (Qwen3_5VisionModel)
with the same conventions:

* patch layout is spatial-merge-block order (a 2x2 block of 16px patches is
  contiguous), which is exactly the order the official image processor emits;
* the learned 48x48 position table is bilinearly resampled to the image grid with
  align_corners=True;
* the ViT uses axial 2-D RoPE: half of the head dim rotates by row position, the
  other half by column position, each with 16 frequencies over a 64-wide head;
* attention is full (non-causal) over all patches of one image.
"""
from __future__ import annotations

import numpy as np

from .container import Q35File

GELU_C = 0.7978845608028654   # sqrt(2/pi)
MERGE = 2


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(GELU_C * (x + 0.044715 * x ** 3)))


def layer_norm(x, w, b, eps=1e-6):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def patch_order_perm(h: int, w: int) -> np.ndarray:
    """Row-major (h, w) patch grid -> spatial-merge-block order."""
    idx = np.arange(h * w).reshape(h, w)
    hb, wb = h // MERGE, w // MERGE
    blocks = idx.reshape(hb, MERGE, wb, MERGE).transpose(0, 2, 1, 3)
    return blocks.reshape(-1)


def pos_embed_table(pos_tab: np.ndarray, h: int, w: int) -> np.ndarray:
    """Bilinear resample of the (side*side, d) learned table to (h, w), align_corners=True."""
    side = int(round(pos_tab.shape[0] ** 0.5))
    tab = pos_tab.reshape(side, side, -1)
    ys = np.arange(h, dtype=np.float64) * (side - 1) / max(h - 1, 1)
    xs = np.arange(w, dtype=np.float64) * (side - 1) / max(w - 1, 1)
    y0 = np.floor(ys).astype(int); y1 = np.minimum(y0 + 1, side - 1)
    x0 = np.floor(xs).astype(int); x1 = np.minimum(x0 + 1, side - 1)
    wy = (ys - y0)[:, None, None]; wx = (xs - x0)[None, :, None]
    out = ((tab[y0][:, x0] * (1 - wy) * (1 - wx)) + (tab[y0][:, x1] * (1 - wy) * wx)
           + (tab[y1][:, x0] * wy * (1 - wx)) + (tab[y1][:, x1] * wy * wx))
    return out.reshape(h * w, -1)


def rope_2d(seq_h, seq_w, head_dim=64, theta=10000.0):
    spatial = head_dim // 2
    inv = 1.0 / (theta ** (np.arange(0, spatial, 2, dtype=np.float64) / spatial))
    rows = np.repeat(np.arange(seq_h), seq_w)[:, None].astype(np.float64)
    cols = np.tile(np.arange(seq_w), seq_h)[:, None].astype(np.float64)
    fh = rows * inv[None, :]
    fw = cols * inv[None, :]
    cos = np.cos(np.concatenate([fh, fw], 1)); sin = np.sin(np.concatenate([fh, fw], 1))
    return np.concatenate([cos, cos], 1), np.concatenate([sin, sin], 1)   # (N, 64)


class Q35Vision:
    def __init__(self, ck: Q35File, fast=None):
        self.ck = ck
        vc = ck.config["vision_config"]
        self.depth = vc["depth"]
        self.hidden = vc["hidden_size"]
        self.heads = vc["num_heads"]
        self.head_dim = self.hidden // self.heads
        self.merge = vc["spatial_merge_size"]
        self.out_dim = vc["out_hidden_size"]
        self.patch_size = vc["patch_size"]
        self.temporal = vc["temporal_patch_size"]
        self.fast = fast

    def _w(self, n):
        return self.ck.get("model.visual." + n)

    def _act(self, x):
        if self.fast is not None:
            return self.fast.gelu(x)
        return gelu_tanh(x)

    def _mm(self, x, n):
        full = "model.visual." + n + ".weight"
        if self.fast is not None and self.ck.tensors[full].dtype in ("i8", "i4"):
            return self.fast.gemm(x, full)
        return x @ self._w(n + ".weight").T

    def patch_embed(self, pixels: np.ndarray) -> np.ndarray:
        """pixels: (n_patch, 3*temporal*ps*ps) float -> (n_patch, hidden)."""
        W = self._w("patch_embed.proj.weight").reshape(self.hidden, -1)
        b = self._w("patch_embed.proj.bias")
        return pixels @ W.T + b

    def forward(self, pixels: np.ndarray, grid_thw) -> np.ndarray:
        """pixels: (n_patch, 3*t*ps*ps) in merge-block order. grid_thw: (t,h,w) patches.
        Returns merged visual embeddings (n_merged, out_dim)."""
        t, h, w = [int(v) for v in grid_thw]
        x = self.patch_embed(pixels.astype(np.float32))
        pos = pos_embed_table(self._w("pos_embed.weight"), h, w)
        order = patch_order_perm(h, w)
        if not np.array_equal(order, np.arange(h * w)):
            pos = pos[order]
        x = x + pos
        cos, sin = rope_2d(h, w, self.head_dim)
        if not np.array_equal(order, np.arange(h * w)):
            cos, sin = cos[order], sin[order]
        # one frame (t=1): patches of a single grid; video would stack t grids
        n, d = x.shape
        nh = self.heads
        for i in range(self.depth):
            p = "blocks.%d." % i
            h1 = layer_norm(x, self._w(p + "norm1.weight"), self._w(p + "norm1.bias"))
            qkv = self._mm(h1, p + "attn.qkv") + self._w(p + "attn.qkv.bias")
            qkv = qkv.reshape(n, 3, nh, self.head_dim)
            q = qkv[:, 0] * cos[:, None, :] + _rotate_half(qkv[:, 0]) * sin[:, None, :]
            k = qkv[:, 1] * cos[:, None, :] + _rotate_half(qkv[:, 1]) * sin[:, None, :]
            v = qkv[:, 2]
            q = q.transpose(1, 0, 2); k = k.transpose(1, 0, 2); v = v.transpose(1, 0, 2)
            scores = (q @ k.transpose(0, 2, 1)) * (self.head_dim ** -0.5)
            scores -= scores.max(-1, keepdims=True)
            att = np.exp(scores); att /= att.sum(-1, keepdims=True)
            out = (att @ v).transpose(1, 0, 2).reshape(n, d)
            x = x + self._mm(out, p + "attn.proj") + self._w(p + "attn.proj.bias")
            h2 = layer_norm(x, self._w(p + "norm2.weight"), self._w(p + "norm2.bias"))
            ff = self._act(self._mm(h2, p + "mlp.linear_fc1") + self._w(p + "mlp.linear_fc1.bias"))
            ff = self._mm(ff, p + "mlp.linear_fc2") + self._w(p + "mlp.linear_fc2.bias")
            x = x + ff
        # 2x2 merge: tokens are already grouped per block, so concat 4 rows
        nm = n // (self.merge ** 2)
        xn = layer_norm(x, self._w("merger.norm.weight"), self._w("merger.norm.bias"))
        merged = xn.reshape(nm, self.merge ** 2 * d)
        merged = self._mm(merged, "merger.linear_fc1") + self._w("merger.linear_fc1.bias")
        merged = self._act(merged)
        merged = self._mm(merged, "merger.linear_fc2") + self._w("merger.linear_fc2.bias")
        return merged