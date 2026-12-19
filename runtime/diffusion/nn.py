"""float32 numpy kernels for the diffusion runtime (NHWC activations, OIHW weights).

Everything is plain OpenBLAS sgemm: 3x3 convs become chunked im2col GEMMs (row chunks
keep the im2col buffer under ~64 MB), 1x1 convs and linears are a single GEMM.
Weights are streamed from fp16 safetensors one tensor at a time (see `st.py`).
"""
from __future__ import annotations

import numpy as np

F32 = np.float32


# ------------------------------------------------------------------ activations / norms

def silu(x: np.ndarray) -> np.ndarray:
    # clip the exponent argument so float32 exp() never overflows to inf (silu(-inf)=0)
    return (x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))).astype(F32, copy=False)


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    """diffusers' GELU(approximate='tanh') used by GEGLU in the transformer FFN."""
    c = np.float32(0.7978845608028654)            # sqrt(2/pi)
    return (0.5 * x * (1.0 + np.tanh(c * (x + np.float32(0.044715) * x * x * x)))).astype(F32)


def gelu_erf(x: np.ndarray) -> np.ndarray:
    """Exact GELU (erf) via Abramowitz-Stegun 7.1.26 polynomial (|err| < 1.5e-7)."""
    a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
    z = x.astype(F32, copy=False) * F32(0.70710678)
    t = F32(1.0) / (F32(1.0) + F32(0.3275911) * np.abs(z))
    y = F32(1.0) - (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t) * np.exp(-z * z)
    y = np.copysign(y, z)
    return (F32(0.5) * x * (F32(1.0) + y)).astype(F32, copy=False)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return ((x - mu) * (1.0 / np.sqrt(var + eps)) * w + b).astype(F32, copy=False)


def group_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, groups: int = 32, eps: float = 1e-5) -> np.ndarray:
    """x: (H, W, C) -> normalised (H, W, C)."""
    H, W, C = x.shape
    xg = x.reshape(H * W, groups, C // groups)
    mu = xg.mean(axis=(0, 2), keepdims=True)
    var = xg.var(axis=(0, 2), keepdims=True)
    y = (xg - mu) * (1.0 / np.sqrt(var + eps))
    return (y.reshape(H, W, C) * w + b).astype(F32, copy=False)


# ------------------------------------------------------------------ conv / linear

def linear(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """w: (out, in)."""
    y = x @ w.T
    if b is not None:
        y = y + b
    return y.astype(F32, copy=False)


def conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1, pad: int = 1,
           pad_br: bool = False, chunk_bytes: int = 64 << 20) -> np.ndarray:
    """x: (H, W, Cin), w: (Cout, Cin, kh, kw), b: (Cout,) -> (Hout, Wout, Cout).

    pad: symmetric zero padding on all sides; pad_br: additionally pad one extra row at
    the bottom and one column at the right (diffusers' Downsample2D asymmetric pad)."""
    H, W, Cin = x.shape
    Cout, _, kh, kw = w.shape
    if kh == 1 and kw == 1 and stride == 1 and pad == 0 and not pad_br:
        return (x.reshape(H * W, Cin) @ w.reshape(Cout, Cin).T + b).reshape(H, W, Cout).astype(F32, copy=False)
    pt = pl = pad
    pb = pad + (1 if pad_br else 0)
    pr = pad + (1 if pad_br else 0)
    xp = np.pad(x, ((pt, pb), (pl, pr), (0, 0))) if (pt or pb or pl or pr) else x
    Hp, Wp = xp.shape[0], xp.shape[1]
    Hout = (Hp - kh) // stride + 1
    Wout = (Wp - kw) // stride + 1
    out = np.empty((Hout, Wout, Cout), dtype=F32)
    wt = np.ascontiguousarray(w.reshape(Cout, Cin * kh * kw).T)          # (Cin*kh*kw, Cout)
    k = Cin * kh * kw
    xv = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(0, 1))  # (Hv, Wv, Cin, kh, kw)
    rows_per = max(1, chunk_bytes // max(1, Wout * k * 4))
    for h0 in range(0, Hout, rows_per):
        h1 = min(Hout, h0 + rows_per)
        n = h1 - h0
        cols = np.empty((n, Wout, Cin, kh, kw), dtype=F32)
        for i in range(n):
            cols[i] = xv[(h0 + i) * stride, ::stride][:Wout]
        out[h0:h1] = (cols.reshape(n * Wout, k) @ wt).reshape(n, Wout, Cout) + b
    return out


def upsample_nearest2x(x: np.ndarray) -> np.ndarray:
    return x.repeat(2, axis=0).repeat(2, axis=1)


def downsample_asymmetric(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """diffusers Downsample2D: pad (bottom, right) by one, then conv3x3 stride 2 pad 0."""
    return conv2d(x, w, b, stride=2, pad=0, pad_br=True)