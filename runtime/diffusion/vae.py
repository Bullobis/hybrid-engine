"""AutoencoderKL decoder (SD 1.5 / sd-turbo VAE) in numpy: 64x64x4 latent -> 512x512x3 RGB."""
from __future__ import annotations

import numpy as np

from .nn import F32, conv2d, group_norm, silu, upsample_nearest2x

# (out_channels, n_resnets, upsample) per decoder up block, in execution order
VAE_UP = [(512, 3, True), (512, 3, True), (256, 3, True), (128, 3, False)]
EPS = 1e-6


class VAEDecoder:
    def __init__(self, st, scaling_factor: float = 0.18215):
        self.st = st
        self.scaling_factor = scaling_factor

    def _w(self, name):
        return self.st.get(name)

    def _conv(self, x, p, pad=1):
        return conv2d(x, self._w(p + ".weight"), self._w(p + ".bias"), stride=1, pad=pad)

    def _resnet(self, x, p):
        h = silu(group_norm(x, self._w(p + ".norm1.weight"), self._w(p + ".norm1.bias"), 32, EPS))
        h = self._conv(h, p + ".conv1")
        h = silu(group_norm(h, self._w(p + ".norm2.weight"), self._w(p + ".norm2.bias"), 32, EPS))
        h = self._conv(h, p + ".conv2")
        if self.st.has(p + ".conv_shortcut.weight"):
            x = self._conv(x, p + ".conv_shortcut", pad=0)
        return (x + h).astype(F32, copy=False)

    def _attention(self, x, p):
        """Single-head self attention over H*W tokens with grouped-norm pre-norm + residual."""
        H, W, C = x.shape
        res = x
        h = group_norm(x, self._w(p + ".group_norm.weight"), self._w(p + ".group_norm.bias"), 32, EPS)
        h = h.reshape(H * W, C)
        q = h @ self._w(p + ".to_q.weight").T + self._w(p + ".to_q.bias")
        k = h @ self._w(p + ".to_k.weight").T + self._w(p + ".to_k.bias")
        v = h @ self._w(p + ".to_v.weight").T + self._w(p + ".to_v.bias")
        s = (q @ k.T) * F32(C ** -0.5)
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        e /= e.sum(-1, keepdims=True)
        o = e @ v
        o = o @ self._w(p + ".to_out.0.weight").T + self._w(p + ".to_out.0.bias")
        return (o.reshape(H, W, C) + res).astype(F32, copy=False)

    def decode(self, latent: np.ndarray) -> np.ndarray:
        """latent: (H, W, 4) unscaled UNet latent -> (8H, 8W, 3) float32 in [0, 1]."""
        x = (latent / F32(self.scaling_factor)).astype(F32)
        # post_quant_conv 1x1
        x = x.reshape(-1, 4) @ self._w("post_quant_conv.weight").reshape(4, 4).T + self._w("post_quant_conv.bias")
        x = x.reshape(latent.shape[0], latent.shape[1], 4).astype(F32)
        x = self._conv(x, "decoder.conv_in")
        # mid block: res, attn, res
        x = self._resnet(x, "decoder.mid_block.resnets.0")
        x = self._attention(x, "decoder.mid_block.attentions.0")
        x = self._resnet(x, "decoder.mid_block.resnets.1")
        for ui, (cout, nres, upsample) in enumerate(VAE_UP):
            for ri in range(nres):
                x = self._resnet(x, f"decoder.up_blocks.{ui}.resnets.{ri}")
            if upsample:
                x = upsample_nearest2x(x)
                x = self._conv(x, f"decoder.up_blocks.{ui}.upsamplers.0.conv")
        x = silu(group_norm(x, self._w("decoder.conv_norm_out.weight"), self._w("decoder.conv_norm_out.bias"), 32, EPS))
        x = self._conv(x, "decoder.conv_out")
        return np.clip(x * F32(0.5) + F32(0.5), 0.0, 1.0).astype(F32)