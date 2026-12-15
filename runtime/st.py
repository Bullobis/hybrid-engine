"""Minimal safetensors reader (no dependency), with bfloat16 -> float32.

Only what we need: read the JSON header, then pull tensors by name out of an
mmapped file.  bf16 is converted by shifting the 16-bit payload into the high
half of a float32 -- that is exactly what bfloat16 is.
"""
from __future__ import annotations

import json
import mmap
import struct

import numpy as np


class SafeTensors:
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.header = json.loads(self.f.read(n))
        self.header.pop("__metadata__", None)
        self.data_start = 8 + n
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.bytes = len(self.mm)

    def names(self):
        return list(self.header)

    def shape(self, name):
        return self.header[name]["shape"]

    def dtype(self, name):
        return self.header[name]["dtype"]

    def get(self, name: str) -> np.ndarray:
        h = self.header[name]
        a, b = h["data_offsets"]
        raw = self.mm[self.data_start + a:self.data_start + b]
        dt = h["dtype"]
        shape = h["shape"]
        if dt == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return u.view(np.float32).reshape(shape).copy()
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"{name}: unsupported dtype {dt}")

    def close(self):
        self.mm.close()
        self.f.close()