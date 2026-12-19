"""SD 1.5 / sd-turbo UNet2DConditionModel forward in numpy (NHWC activations).

Layout follows diffusers: conv_in -> CrossAttnDownBlock2D x3 + DownBlock2D -> mid
(Res, Attn, Res) -> UpBlock2D + CrossAttnUpBlock2D x3 -> GroupNorm/SiLU/conv_out.
Every tensor is fetched from fp16 safetensors on demand as float32 (`SafeT.get`), so
the 860 M-parameter UNet streams through ~4 GB of RAM.
"""
from __future__ import annotations

import numpy as np

from .nn import (F32, conv2d, gelu_tanh, group_norm, linear, silu,
                 upsample_nearest2x)

# (in_channels, out_channels, has_attn, heads) for each down block; resnet 0 of blocks 1,2,3
# projects from the previous block's channels.
DOWN = [(320, 320, 2, 5), (320, 640, 2, 10), (640, 1280, 2, 20), (1280, 1280, 0, 0)]
# up blocks: (out_channels, in_channels_from_prev, skip_last_channels, has_attn, heads)
UP = [(1280, 1280, 1280, False, 0), (1280, 1280, 640, True, 20), (640, 1280, 320, True, 10), (320, 640, 320, True, 5)]
HEADS = {320: 5, 640: 10, 1280: 20}
MAX_TIMESTEP = 1000


def sinusoidal(t: float, dim: int = 320, max_period: float = 10000.0) -> np.ndarray:
    """diffusers get_timestep_embedding(flip_sin_to_cos=True, downscale_freq_shift=0)."""
    half = dim // 2
    freqs = np.exp(-np.log(max_period) * np.arange(half, dtype=np.float64) / half)
    args = float(t) * freqs
    return np.concatenate([np.cos(args), np.sin(args)]).astype(F32)


class UNet:
    def __init__(self, st):
        self.st = st
        self.eps = 1e-5

    # ---------------------------------------------------------- pieces
    def _w(self, name):
        return self.st.get(name)

    def _conv(self, x, prefix, stride=1, pad=1, pad_br=False):
        w = self._w(prefix + ".weight")
        b = self._w(prefix + ".bias")
        return conv2d(x, w, b, stride=stride, pad=pad, pad_br=pad_br)

    def _gn(self, x, prefix, eps=None):
        return group_norm(x, self._w(prefix + ".weight"), self._w(prefix + ".bias"), groups=32, eps=eps or self.eps)

    def time_embed(self, t: float) -> np.ndarray:
        e = sinusoidal(t)
        e = linear(e, self._w("time_embedding.linear_1.weight"), self._w("time_embedding.linear_1.bias"))
        e = silu(e)
        return linear(e, self._w("time_embedding.linear_2.weight"), self._w("time_embedding.linear_2.bias"))

    def resnet(self, x: np.ndarray, temb: np.ndarray, p: str) -> np.ndarray:
        h = silu(self._gn(x, p + ".norm1"))
        h = self._conv(h, p + ".conv1")
        tp = silu(temb)
        tp = linear(tp, self._w(p + ".time_emb_proj.weight"), self._w(p + ".time_emb_proj.bias"))
        h = h + tp
        h = silu(self._gn(h, p + ".norm2"))
        h = self._conv(h, p + ".conv2")
        if self.st.has(p + ".conv_shortcut.weight"):
            x = self._conv(x, p + ".conv_shortcut", pad=0)
        return (x + h).astype(F32, copy=False)

    def _attention(self, x: np.ndarray, ctx: np.ndarray, p: str, heads: int) -> np.ndarray:
        """x: (L, C) queries, ctx: (Lk, Ck) context -> (L, C).  head_dim = 64."""
        C = x.shape[1]
        dh = C // heads
        q = linear(x, self._w(p + ".to_q.weight"))
        k = linear(ctx, self._w(p + ".to_k.weight"))
        v = linear(ctx, self._w(p + ".to_v.weight"))
        L, Lk = q.shape[0], k.shape[0]
        q = (q.reshape(L, heads, dh) * F32(dh ** -0.5)).transpose(1, 0, 2)
        k = k.reshape(Lk, heads, dh).transpose(1, 0, 2)
        v = v.reshape(Lk, heads, dh).transpose(1, 0, 2)
        s = q @ k.transpose(0, 2, 1)
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        e /= e.sum(-1, keepdims=True)
        o = (e @ v).transpose(1, 0, 2).reshape(L, C)
        return linear(o, self._w(p + ".to_out.0.weight"), self._w(p + ".to_out.0.bias"))

    def transformer(self, x: np.ndarray, ehs: np.ndarray, p: str, heads: int) -> np.ndarray:
        """Spatial Transformer2DModel: GroupNorm -> proj_in -> [self, cross, GEGLU FF] x1 -> proj_out."""
        H, W, C = x.shape
        res = x
        h = self._gn(x, p + ".norm")
        h = h.reshape(H * W, C)
        h = linear(h, self._w(p + ".proj_in.weight"), self._w(p + ".proj_in.bias"))
        b = p + ".transformer_blocks.0."
        # self attention
        t = _ln(h, self._w(b + "norm1.weight"), self._w(b + "norm1.bias"))
        h = h + self._attention(t, t, b + "attn1", heads)
        # cross attention
        t = _ln(h, self._w(b + "norm2.weight"), self._w(b + "norm2.bias"))
        h = h + self._attention(t, ehs, b + "attn2", heads)
        # GEGLU feed-forward
        t = _ln(h, self._w(b + "norm3.weight"), self._w(b + "norm3.bias"))
        proj = linear(t, self._w(b + "ff.net.0.proj.weight"), self._w(b + "ff.net.0.proj.bias"))
        inner = proj.shape[1] // 2
        ff = proj[:, :inner] * gelu_tanh(proj[:, inner:])
        h = h + linear(ff, self._w(b + "ff.net.2.weight"), self._w(b + "ff.net.2.bias"))
        o = linear(h, self._w(p + ".proj_out.weight"), self._w(p + ".proj_out.bias")).reshape(H, W, C)
        return (o + res).astype(F32, copy=False)

    # ---------------------------------------------------------- full forward
    def forward(self, x: np.ndarray, t: float, ehs: np.ndarray) -> np.ndarray:
        """x: (H, W, 4) scaled latent, t: float timestep, ehs: (77, 1024) -> (H, W, 4) epsilon."""
        temb = self.time_embed(t)
        h = self._conv(x, "conv_in")
        skips = [h]
        # ---- down
        prev_c = 320
        for bi, (cin, cout, nattn, heads) in enumerate(DOWN):
            assert cin == prev_c
            for ri in range(2):
                p = f"down_blocks.{bi}.resnets.{ri}"
                h = self.resnet(h, temb, p)
                if nattn:
                    h = self.transformer(h, ehs, f"down_blocks.{bi}.attentions.{ri}", heads)
                skips.append(h)
            if bi < 3:
                h = self._conv(h, f"down_blocks.{bi}.downsamplers.0.conv", stride=2, pad=1)      # symmetric pad=1 (diffusers Downsample2D, padding=1)
                skips.append(h)
            prev_c = cout
        # ---- mid
        h = self.resnet(h, temb, "mid_block.resnets.0")
        h = self.transformer(h, ehs, "mid_block.attentions.0", 20)
        h = self.resnet(h, temb, "mid_block.resnets.1")
        # ---- up
        for ui, (cout, prev, skip_last, has_attn, heads) in enumerate(UP):
            for ri in range(3):
                skip = skips.pop()
                h = np.concatenate([h, skip], axis=-1)
                h = self.resnet(h, temb, f"up_blocks.{ui}.resnets.{ri}")
                if has_attn:
                    h = self.transformer(h, ehs, f"up_blocks.{ui}.attentions.{ri}", heads)
            if ui < 3:
                h = upsample_nearest2x(h)
                h = self._conv(h, f"up_blocks.{ui}.upsamplers.0.conv")
        assert not skips
        h = silu(self._gn(h, "conv_norm_out"))
        return self._conv(h, "conv_out")


def _ln(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return ((x - mu) * (1.0 / np.sqrt(var + eps)) * w + b).astype(F32, copy=False)