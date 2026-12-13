"""MNN-style low-bit dequant + fused GEMV reference implementation.

Ported from MNN-master/transformers/llm/engine/src/diskembedding.cpp:16-59:
  q41_dequant_ref / q81_dequant_ref / q21_dequant_ref / q31_dequant_ref
3-bit is MSB-first bit-packed (value i at bit offset 3*i), matching
SplitBufToArray.  The fused kernel is the MNN-LLM paper's "dequant fused into
the GEMM kernel so int4/int8 weights are read directly" -- no materialised
fp32 weight matrix, no intermediate buffer.

This is a CPU reference, not a CUDA/Metal kernel; it exists to make the
execution layer of the three-project join runnable and testable.
"""
from __future__ import annotations


def dequant(src: bytes, size: int, scale: float, zero: float,
            quant_bit: int = 4, bit_offset: int = 0) -> list[float]:
    """Return `size` fp32 values starting at `bit_offset` packed values."""
    out = []
    if quant_bit == 8:
        start = bit_offset
        for i in range(size):
            out.append(src[start + i] * scale + zero)
    elif quant_bit == 4:
        for i in range(size):
            p = (bit_offset + i) // 2
            x = src[p]
            v = (x // 16) if (bit_offset + i) % 2 == 0 else (x % 16)
            out.append(v * scale + zero)
    elif quant_bit == 2:
        for i in range(size):
            p = (bit_offset + i) // 4
            x = src[p]
            shift = 6 - 2 * ((bit_offset + i) % 4)
            out.append(((x >> shift) & 3) * scale + zero)
    elif quant_bit == 3:
        bitpos = bit_offset * 3
        for _ in range(size):
            r = bitpos % 8
            shift = 8 - 3 - r
            if shift < 0:
                v = ((src[bitpos // 8] << (-shift)) |
                     (src[bitpos // 8 + 1] >> (8 + shift))) & 7
            else:
                v = (src[bitpos // 8] >> shift) & 7
            out.append(v * scale + zero)
            bitpos += 3
    else:
        raise ValueError(quant_bit)
    return out


def dequant_ref(src: bytes, size: int, scale: float, zero: float,
                quant_bit: int) -> list[float]:
    """Single-pass reference (equivalent to MNN's *_dequant_ref with offset 0)."""
    return dequant(src, size, scale, zero, quant_bit, 0)


def fused_dequant_gemv(src: bytes, x: list[float], rows: int, cols: int,
                       scale: float, zero: float, quant_bit: int = 4,
                       block: int = 64) -> list[float]:
    """Compute y = W @ x without materialising W.

    `block` is the loop-tile over columns (MNN: loop blocking chosen from
    register count / instruction width / memory access pattern).  Returns y
    of length `rows`.
    """
    assert len(x) == cols
    y = [0.0] * rows
    for r in range(rows):
        acc = 0.0
        for c0 in range(0, cols, block):
            n = min(block, cols - c0)
            w = dequant(src, n, scale, zero, quant_bit, r * cols + c0)
            for j, v in enumerate(w):
                acc += v * x[c0 + j]
        y[r] = acc
    return y


def naive_gemv(src: bytes, x: list[float], rows: int, cols: int,
               scale: float, zero: float, quant_bit: int = 4) -> list[float]:
    """Materialise W first, then multiply (the thing MNN fuses away)."""
    nvals = rows * cols
    w = dequant_ref(src, nvals, scale, zero, quant_bit)
    return [sum(w[r * cols + c] * x[c] for c in range(cols)) for r in range(rows)]


def packed_bytes(nvals: int, quant_bit: int) -> int:
    return (nvals * quant_bit + 7) // 8


def make_packed(values: list[int], quant_bit: int) -> bytes:
    """Pack integer codes (for tests / on-disk layout generation)."""
    out = bytearray(packed_bytes(len(values), quant_bit))
    for i, v in enumerate(values):
        if quant_bit == 8:
            out[i] = v & 255
        elif quant_bit == 4:
            out[i // 2] |= (v & 15) << (4 if i % 2 == 0 else 0)
        elif quant_bit == 2:
            out[i // 4] |= (v & 3) << (6 - 2 * (i % 4))
        elif quant_bit == 3:
            p = i * 3
            r, shift = p % 8, 8 - 3 - (p % 8)
            if shift < 0:
                out[p // 8] |= (v & 7) >> (-shift)
                out[p // 8 + 1] |= (v & ((1 << (-shift)) - 1)) << (8 + shift)
            else:
                out[p // 8] |= (v & 7) << shift
        else:
            raise ValueError(quant_bit)
    return bytes(out)
