"""Zero-copy view over a Hugging Face safetensors directory.

Only the JSON headers are parsed at start-up (the 14 shards of the 35B model
take about half a second).  Tensor data is never read eagerly: every tensor is
a numpy view on a read-only ``mmap`` of its shard, so pages are faulted in by
the OS only when the kernels actually touch them.  That is what makes "load
only the part you need" true at both the Python and the kernel level: a decode
step maps the 8 chosen experts per layer and leaves the other 248 experts of
that layer on disk.
"""
from __future__ import annotations

import glob
import json
import mmap
import os
import struct

import numpy as np

_DTYPES = {
    "I32": np.int32, "I64": np.int64, "F32": np.float32, "F16": np.float16,
    "BF16": np.uint16, "U8": np.uint8, "I8": np.int8, "I16": np.int16,
}


class SafetensorsDir:
    def __init__(self, path: str):
        self.path = os.fspath(path)
        self.tensors: dict[str, tuple] = {}
        self._files = []            # (name, mmap)
        self._views: dict[str, np.ndarray] = {}
        shards = sorted(glob.glob(os.path.join(self.path, "*.safetensors")))
        if not shards:
            raise FileNotFoundError(f"no *.safetensors in {self.path}")
        for fn in shards:
            f = open(fn, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            n = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8:8 + n])
            hdr.pop("__metadata__", None)
            fi = len(self._files)
            self._files.append((os.path.basename(fn), mm))
            base = 8 + n
            for name, t in hdr.items():
                self.tensors[name] = (fi, t["dtype"], tuple(t["shape"]),
                                      base + t["data_offsets"][0],
                                      t["data_offsets"][1] - t["data_offsets"][0])

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def info(self, name: str):
        fi, dt, shape, off, nb = self.tensors[name]
        return dt, shape

    def get(self, name: str) -> np.ndarray:
        """Read-only numpy view of a tensor (no copy, demand-paged)."""
        v = self._views.get(name)
        if v is not None:
            return v
        fi, dt, shape, off, nb = self.tensors[name]
        dt_np = _DTYPES[dt]
        mm = self._files[fi][1]
        arr = np.frombuffer(mm, dtype=dt_np, count=nb // dt_np().itemsize, offset=off)
        arr = arr.reshape(shape)
        self._views[name] = arr
        return arr

    def detect_prefix(self, marker: str) -> str:
        """Return the tensor-name prefix that precedes ``marker`` (e.g. pass
        ``"layers.0.mlp.experts.0.gate_proj."`` to get ``"model.language_model."``).

        Different checkpoints / re-exports wrap the same decoder under different
        names (``model.language_model.``, ``model.``, ``language_model.model.``,
        no prefix).  Rather than hard-coding one layout, locate the marker in the
        header table once."""
        for name in self.tensors:
            i = name.find(marker)
            if i >= 0:
                return name[:i]
        raise KeyError(f"no tensor containing {marker!r} in {self.path} "
                       f"({len(self.tensors)} tensors)")

    def advise(self, name: str, advice: int = 1) -> bool:
        """madvise() the mmap that holds ``name`` (1 = MADV_RANDOM, 2 = MADV_SEQUENTIAL)."""
        try:
            import ctypes
            fi = self.tensors[name][0]
            mm = self._files[fi][1]
            arr = np.frombuffer(mm, dtype=np.uint8)
            libc = ctypes.CDLL(None, use_errno=True)
            libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            return libc.madvise(ctypes.c_void_p(arr.ctypes.data), ctypes.c_size_t(arr.size),
                                ctypes.c_int(advice)) == 0
        except Exception:
            return False

    def close(self):
        self._views.clear()
        for _, mm in self._files:
            try:
                mm.close()
            except (BufferError, ValueError):
                pass
        self._files.clear()