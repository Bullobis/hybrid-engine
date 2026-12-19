"""Streaming reader for fp16 safetensors: one tensor at a time, converted to float32.

`safetensors.safe_open(..., framework="np")` memory-maps the file; `get_tensor(name)`
copies just that tensor, so a 1.7 GB UNet never has to live in RAM as a whole.
"""
from __future__ import annotations

import numpy as np


class SafeT:
    def __init__(self, path: str):
        from safetensors import safe_open
        self.path = str(path)
        self._f = safe_open(self.path, framework="np")
        self._keys = set(self._f.keys())
        self._cache: dict[str, np.ndarray] = {}
        self.cache_bytes = 0

    def has(self, name: str) -> bool:
        return name in self._keys

    def keys(self):
        return sorted(self._keys)

    def shape(self, name: str):
        return tuple(self._f.get_slice(name).get_shape())

    def get(self, name: str, cache: bool = False) -> np.ndarray:
        if cache:
            hit = self._cache.get(name)
            if hit is not None:
                return hit
        a = np.asarray(self._f.get_tensor(name), dtype=np.float32)
        if cache:
            self._cache[name] = a
            self.cache_bytes += a.nbytes
        return a

    def clear_cache(self):
        self._cache.clear()
        self.cache_bytes = 0
