"""Blockwise int8 quantisation, MNN's `q * scale + zero` convention.

The quantiser is asymmetric per block (default 64 elements along the row), which
is what MNN's `q41_dequant_ref` family does with a per-block scale/zero pair.
Dequantisation is vectorised and writes into a caller-owned buffer so the
streaming path never allocates a fresh fp32 matrix per expert.
"""
from __future__ import annotations

import numpy as np

BLOCK = 64


def quantize(w: np.ndarray, block: int = BLOCK):
    """(out, in) float32 -> (codes int8, scales f32, zeros f32)."""
    w = np.asarray(w, dtype=np.float32)
    out, inn = w.shape
    assert inn % block == 0, f"in={inn} not a multiple of block={block}"
    wb = w.reshape(out, inn // block, block)
    lo = wb.min(axis=2)
    hi = wb.max(axis=2)
    scale = np.where(hi > lo, (hi - lo) / 255.0, 1.0).astype(np.float32)
    zero = lo.astype(np.float32)
    q = np.rint((wb - zero[..., None]) / scale[..., None])
    q = np.clip(q, 0, 255).astype(np.uint8)
    codes = q.reshape(out, inn)
    # reinterpret, do not cast: 200 -> -56 keeps the original byte
    return (codes.view(np.int8), scale.reshape(-1), zero.reshape(-1))


def dequant_into(codes: np.ndarray, scales: np.ndarray, zeros: np.ndarray,
                 shape, block: int, out: np.ndarray | None = None):
    """int8 codes -> fp32 matrix; reuses `out` when given (streaming path)."""
    out_r, in_r = shape
    nb = in_r // block
    if out is None:
        out = np.empty(shape, dtype=np.float32)
    c = codes.view(np.uint8)
    q = c.reshape(out_r, nb, block)          # keep uint8; numpy upcasts in the product
    s = scales.reshape(out_r, nb)
    z = zeros.reshape(out_r, nb)
    out[...] = (q * s[..., None] + z[..., None]).reshape(out_r, in_r)
    return out


def dequant(codes, scales, zeros, shape, block: int = BLOCK):
    return dequant_into(codes, scales, zeros, shape, block)


def max_abs_error(w: np.ndarray, w_hat: np.ndarray) -> float:
    return float(np.max(np.abs(w - w_hat)))