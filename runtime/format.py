"""On-disk model container for the real runtime.

Layout (all offsets absolute, all payload 4096-byte aligned):

    "HBEM" | u32 version | u32 header_len | header(JSON, padded to 8) | payload

The header lists every tensor by name with dtype/shape/offset/nbytes and, for
quantised tensors, the block size and bit width.  Expert FFN tensors are written
contiguously per (layer, expert) so one router miss maps to one short read.

Nothing here is simulated: `pread` reads these bytes off the device, and the
engine dequantises exactly what came back.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field

MAGIC = b"HBEM"
VERSION = 1
ALIGN = 4096


def _align(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


@dataclass
class TensorInfo:
    name: str
    dtype: str            # "f32" | "i8"
    shape: list[int]
    offset: int
    nbytes: int
    block: int = 0         # quant block size (0 => not quantised)
    bits: int = 0
    scales_offset: int = 0
    scales_nbytes: int = 0

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def quantised(self) -> bool:
        return self.dtype == "i8"


@dataclass
class ModelIndex:
    tensors: dict[str, TensorInfo] = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    path: str = ""
    file_size: int = 0

    def expert_tensors(self, layer: int) -> list[list[TensorInfo]]:
        """Per-expert list of its FFN tensors, in file order."""
        out: dict[int, list[TensorInfo]] = {}
        for name, t in self.tensors.items():
            if name.startswith(f"L{layer}.expert."):
                e = int(name.split(".")[2])
                out.setdefault(e, []).append(t)
        for v in out.values():
            v.sort(key=lambda t: t.offset)
        return [out[e] for e in sorted(out)]


class Writer:
    """Streams tensors to disk; only one tensor is held in RAM at a time."""

    def __init__(self, path: str):
        self.path = path
        self.offsets: dict[str, dict] = {}
        self.f = open(path, "wb")
        self.f.write(MAGIC + struct.pack("<II", VERSION, 0))
        self._pad_to(ALIGN)
        self.pos = ALIGN

    def _pad_to(self, n: int):
        cur = self.f.tell()
        if n > cur:
            self.f.write(b"\0" * (n - cur))

    def write_f32(self, name: str, arr):
        import numpy as np
        a = np.ascontiguousarray(arr, dtype=np.float32)
        self.pos = _align(self.pos)
        self._pad_to(self.pos)
        off = self.f.tell()
        self.f.write(a.tobytes())
        self.offsets[name] = {"dtype": "f32", "shape": list(a.shape),
                              "offset": off, "nbytes": a.nbytes}
        self.pos = off + a.nbytes

    def write_f16(self, name: str, arr):
        """Embedding table: bf16 -> f16 is lossless (f16 has 10 mantissa bits vs
        bf16's 7) and costs 2 bytes/elem, so it beats block-int8 for a tensor
        that every token touches but never streams."""
        import numpy as np
        a = np.ascontiguousarray(arr, dtype=np.float16)
        self.pos = _align(self.pos)
        self._pad_to(self.pos)
        off = self.f.tell()
        self.f.write(a.tobytes())
        self.offsets[name] = {"dtype": "f16", "shape": list(a.shape),
                              "offset": off, "nbytes": a.nbytes}
        self.pos = off + a.nbytes

    def write_quant(self, name: str, codes, scales, zeros, shape, block: int):
        """codes: uint8 view of int8 codes, shape = logical (out, in)."""
        import numpy as np
        c = np.ascontiguousarray(codes, dtype=np.uint8)
        s = np.ascontiguousarray(scales, dtype=np.float32)
        z = np.ascontiguousarray(zeros, dtype=np.float32)
        self.pos = _align(self.pos)
        self._pad_to(self.pos)
        off = self.f.tell()
        self.f.write(c.tobytes())
        self.pos = off + c.nbytes
        self.pos = _align(self.pos)
        self._pad_to(self.pos)
        soff = self.f.tell()
        self.f.write(s.tobytes())
        self.f.write(z.tobytes())
        self.pos = soff + s.nbytes + z.nbytes
        self.offsets[name] = {"dtype": "i8", "shape": list(shape),
                              "offset": off, "nbytes": c.nbytes,
                              "block": int(block), "bits": 8,
                              "scales_offset": soff,
                              "scales_nbytes": s.nbytes + z.nbytes}

    def close(self, config: dict):
        header = json.dumps({"config": config, "tensors": self.offsets},
                            ensure_ascii=False, separators=(",", ":")).encode()
        header += b" " * ((8 - len(header) % 8) % 8)
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.seek(4)
        self.f.write(struct.pack("<II", VERSION, len(header)))
        self.f.seek(0, 2)
        self._pad_to(ALIGN)
        self.f.write(header)
        self.f.flush()
        os.fsync(self.f.fileno())
        size = self.f.tell()
        self.f.close()
        return size


def read_index(path: str) -> ModelIndex:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != MAGIC:
            raise ValueError(f"{path}: not a HBEM file (magic={magic!r})")
        version, hlen = struct.unpack("<II", f.read(8))
        if version != VERSION:
            raise ValueError(f"unsupported version {version}")
        f.seek(-hlen, os.SEEK_END)
        header = json.loads(f.read(hlen))
    idx = ModelIndex(config=header["config"], path=path,
                     file_size=os.path.getsize(path))
    for name, d in header["tensors"].items():
        idx.tensors[name] = TensorInfo(name=name, dtype=d["dtype"],
                                       shape=list(d["shape"]), offset=d["offset"],
                                       nbytes=d["nbytes"], block=d.get("block", 0),
                                       bits=d.get("bits", 0),
                                       scales_offset=d.get("scales_offset", 0),
                                       scales_nbytes=d.get("scales_nbytes", 0))
    return idx


class File:
    """Minimal read-only handle with optional O_DIRECT attempt."""

    def __init__(self, path: str, direct: bool = False):
        self.path = path
        self.direct = False
        self.direct_failed = False
        flags = os.O_RDONLY
        if direct and hasattr(os, "O_DIRECT"):
            try:
                self.fd = os.open(path, flags | os.O_DIRECT)
                self.direct = True
            except OSError:
                self.fd = os.open(path, flags)
                self.direct_failed = True
        else:
            self.fd = os.open(path, flags)
        self.preads = 0
        self.bytes_read = 0
        self.read_ms = 0.0

    def pread(self, off: int, n: int) -> bytes:
        import time
        t0 = time.perf_counter()
        b = os.pread(self.fd, n, off)
        self.read_ms += (time.perf_counter() - t0) * 1e3
        self.preads += 1
        self.bytes_read += len(b)
        if len(b) != n:
            raise IOError(f"short read at {off}: {len(b)} != {n}")
        return b

    def close(self):
        if getattr(self, "fd", None) is not None:
            os.close(self.fd)
            self.fd = None