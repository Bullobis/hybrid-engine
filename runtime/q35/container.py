"""HBQ3 container reader: one aligned blob + a JSON directory.

The v1.x runtime streamed int8 experts out of HBEM.  Qwen3.5-0.8B is a different
beast (hybrid Gated-DeltaNet text tower + a 12-layer vision tower + a 3D patch
convolution), so HBQ3 is dtype agnostic: every tensor keeps its own dtype (f16 for
matrices, f32 for norm/gate vectors) and is exposed as a read-only memmap view, so
loading a 1.7 GB checkpoint costs page-cache, not RSS duplication.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"HBQ3"
ALIGN = 4096


@dataclass
class TensorRef:
    name: str
    dtype: str            # "f16" | "f32" | "i8" | "i4"
    shape: list
    offset: int
    nbytes: int
    scales_offset: int = 0
    scales_nbytes: int = 0

    @property
    def np_dtype(self):
        return {"f16": np.float16, "i8": np.int8, "i4": np.uint8}.get(self.dtype, np.float32)


def _pread(fh, n: int, off: int) -> bytes:
    fd = fh.fileno()
    return os.pread(fd, n, off)


class Q35File:
    def __init__(self, path: str):
        self.path = path
        self._fh = open(path, "rb")
        head = self._fh.read(12)
        if head[:4] != MAGIC:
            raise ValueError("not an HBQ3 container: %r" % head[:4])
        ver, hlen = struct.unpack("<II", head[4:12])
        if ver != 1:
            raise ValueError("unsupported HBQ3 version %d" % ver)
        hb = self._fh.read(hlen)
        header = json.loads(hb.decode())
        self.config = header["config"]
        self.base = 12 + hlen
        self.base += (-self.base) % ALIGN
        self.tensors = {}
        for e in header["tensors"]:
            self.tensors[e["name"]] = TensorRef(
                e["name"], e["dtype"], e["shape"], self.base + e["offset"], e["nbytes"],
                self.base + e.get("scales_offset", 0), e.get("scales_nbytes", 0))
        self._cache = {}
        self._maps = {}

    def has(self, name: str) -> bool:
        return name in self.tensors

    def get_q(self, name: str):
        """(codes, f32 scales (N, K/32)) for a quantised matrix.

        int8 codes are (N, K) int8; int4 codes are (N, K/2) packed uint8 (two
        weights per byte, see runtime/csrc/q35_gemm.c)."""
        ref = self.tensors[name]
        if ref.dtype not in ("i8", "i4"):
            raise KeyError("%s is %s, not quantised" % (name, ref.dtype))
        codes = np.int8 if ref.dtype == "i8" else np.uint8
        shape = tuple(ref.shape) if ref.dtype == "i8" else (ref.shape[0], ref.shape[1] // 2)
        q = np.memmap(self.path, dtype=codes, mode="r", offset=ref.offset, shape=shape)
        s = np.memmap(self.path, dtype=np.float32, mode="r", offset=ref.scales_offset,
                      shape=(ref.shape[0], ref.shape[1] // 32))
        return q, s

    def bias(self, name: str):
        if name not in self.tensors:
            return None
        return self.get(name)

    def get(self, name: str, dtype=np.float32) -> np.ndarray:
        """Memmap view; `dtype` casts are made on demand (never cached as f32 except
        small vectors, to keep RSS bounded)."""
        ref = self.tensors[name]
        if ref.dtype != "i8" and ref.nbytes <= 1 << 18:      # <=256 KB: pread + cache
            key = (name, None if dtype is None else np.dtype(dtype).str)
            hit = self._cache.get(key)
            if hit is not None:
                return hit
            raw = _pread(self._fh, ref.nbytes, ref.offset)
            arr = np.frombuffer(raw, dtype=ref.np_dtype).reshape(ref.shape)
            out = arr if (dtype is None or arr.dtype == dtype) else arr.astype(dtype)
            self._cache[key] = out
            return out
        view = self._maps.get(name)
        if view is None:
            view = np.memmap(self.path, dtype=ref.np_dtype, mode="r",
                             offset=ref.offset, shape=tuple(ref.shape))
            self._maps[name] = view
        if ref.dtype in ("i8", "i4"):             # numpy fallback: dequantise per block
            q, sc = self.get_q(name)
            n, k = ref.shape
            if ref.dtype == "i8":
                w = np.asarray(q, dtype=np.float32).reshape(n, k // 32, 32)
            else:
                u = np.asarray(q, dtype=np.uint8).reshape(n, k // 32, 16)
                lo = (u & 15).astype(np.float32) - 8.0
                hi = (u >> 4).astype(np.float32) - 8.0
                w = np.concatenate([lo, hi], axis=2)          # 16 lo + 16 hi per block
            return (w * np.asarray(sc, dtype=np.float32)[:, :, None]).reshape(n, k)
        if dtype is None or view.dtype == dtype:
            return view
        return view.astype(dtype)

    def close(self):
        self._cache.clear()
        self._maps.clear()
        self._fh.close()