"""Optional AVX-512 kernels for the Qwen3.5 runtime (built on demand with gcc).

Falls back to plain numpy when gcc is missing or the CPU/OS cannot load the .so, so
`Q35Model(...)` always works; `backend` only says which path is live.

What the kernels buy (measured on 2 vCPU / 4 GB, see QWEN35.md):
* quantised 2-D weights stay int8 in the container: one decode step reads ~370 MB
  of matrices instead of ~740 MB of f16, and the dequant happens inside the FMA;
* the tied head reads the f16 embedding table directly (509 MB) instead of
  materialising a 1 GB fp32 copy.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "csrc", "q35_gemm.c")
_LIB = os.path.join(_HERE, "_q35_gemm.so")

_lib = None
_tried = False


def build(force: bool = False):
    if not force and os.path.exists(_LIB) and os.path.getmtime(_LIB) >= os.path.getmtime(_SRC):
        return _LIB
    if not os.path.exists(_SRC):
        return None
    try:
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=_HERE)
        os.close(fd)
        cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", tmp, _SRC, "-lm"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            r = subprocess.run([c for c in cmd if c != "-march=native"],
                               capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            os.unlink(tmp)
            return None
        os.replace(tmp, _LIB)
        return _LIB
    except (OSError, subprocess.SubprocessError):
        return None


def set_threads(n: int):
    """libgomp reads OMP_NUM_THREADS once at init, so set the pool explicitly."""
    for name in ("libgomp.so.1", "libgomp.so", "libomp.so"):
        try:
            ctypes.CDLL(name).omp_set_num_threads(ctypes.c_int(max(1, int(n))))
            return True
        except (OSError, AttributeError):
            continue
    return False


def load():
    """Returns the ctypes library or None (cached)."""
    global _lib, _tried
    if _tried:
        return _lib
    _tried = True
    p = build()
    if not p:
        return None
    try:
        lib = ctypes.CDLL(p)
        vp = ctypes.c_void_p
        lib.q35_gemm.argtypes = [vp, vp, vp, vp, vp,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.q35_gemm.restype = None
        lib.q35_gemm_i4.argtypes = [vp, vp, vp, vp, vp,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.q35_gemm_i4.restype = None
        lib.q35_head_i8.argtypes = [vp, vp, vp, vp,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.q35_head_i8.restype = None
        lib.q35_head_f16.argtypes = [vp, vp, vp,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.q35_delta_scan.argtypes = [vp] * 7 + [ctypes.c_int] * 4   # q,k,v,g,beta,S,out,T,H,K,V
        lib.q35_gelu_inplace.argtypes = [vp, ctypes.c_int]
        lib.q35_head_f16.restype = None
        lib.q35_has_avx512.restype = ctypes.c_int
        lib.q35_delta_scan.restype = None
        if not lib.q35_has_avx512():
            return None
        _lib = lib
    except (OSError, AttributeError):
        _lib = None
    return _lib


class FastGemm:
    """Thin adapter: numpy in, numpy out, weights stay in the container's memmap."""

    def __init__(self, ck, lib=None):
        self.ck = ck
        self.lib = lib or load()
        if self.lib is None:
            raise RuntimeError("q35 kernels unavailable")
        self._cache = {}
        self._synth = {}

    def add(self, name: str, q, s, bias=None):
        """Register a runtime-built weight (e.g. four projections fused into one)."""
        q = np.ascontiguousarray(q)
        s = np.ascontiguousarray(s, dtype=np.float32)
        K = q.shape[1] if q.dtype == np.int8 else q.shape[1] * 2
        self._synth[name] = (q, s, bias, K, q.shape[0])
        self._cache.pop(name, None)

    def has(self, name: str) -> bool:
        return name in self._synth or (
            name in self.ck.tensors and self.ck.tensors[name].dtype in ("i8", "i4"))

    def _args(self, name):
        hit = self._cache.get(name)
        if hit is not None:
            return hit
        if name in self._synth:
            self._cache[name] = self._synth[name]
            return self._synth[name]
        q, s = self.ck.get_q(name)
        q = np.ascontiguousarray(q)
        s = np.ascontiguousarray(s)
        N = q.shape[0]
        K = q.shape[1] if q.dtype == np.int8 else q.shape[1] * 2
        blk = self.ck.bias(name + ".bias")
        self._cache[name] = (q, s, blk, K, N)
        return self._cache[name]

    def gemm(self, x: np.ndarray, name: str) -> np.ndarray:
        q, s, bias, K, N = self._args(name)
        x = np.ascontiguousarray(x, dtype=np.float32)
        T = x.shape[0]
        y = np.empty((T, N), dtype=np.float32)
        fn = self.lib.q35_gemm if q.dtype == np.int8 else self.lib.q35_gemm_i4
        fn(x.ctypes.data, q.ctypes.data, s.ctypes.data,
           None if bias is None else bias.ctypes.data, y.ctypes.data, T, K, N)
        return y

    def delta_scan(self, q, k, v, g, beta, S) -> np.ndarray:
        """Gated delta rule over the whole chunk; S is updated in place."""
        T, H, K = q.shape
        V = v.shape[2]
        out = np.empty((T, H, V), dtype=np.float32)
        self.lib.q35_delta_scan(q.ctypes.data, k.ctypes.data, v.ctypes.data,
                                g.ctypes.data, beta.ctypes.data,
                                S.ctypes.data, out.ctypes.data, T, H, K, V)
        return out

    def gelu(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        self.lib.q35_gelu_inplace(x.ctypes.data, x.size)
        return x

    def head(self, h: np.ndarray, name: str) -> np.ndarray:
        ref = self.ck.tensors[name]
        h = np.ascontiguousarray(h, dtype=np.float32)
        if ref.dtype == "i8":
            q, s = self.ck.get_q(name)
            q = np.ascontiguousarray(q)
            s = np.ascontiguousarray(s)
            T, K = h.shape
            V = ref.shape[0]
            out = np.empty((T, V), dtype=np.float32)
            self.lib.q35_head_i8(h.ctypes.data, q.ctypes.data, s.ctypes.data,
                                 out.ctypes.data, T, K, V)
            return out
        E = self.ck.get(name, dtype=None)         # (V, K) float16 memmap, no cast
        T, K = h.shape
        V = E.shape[0]
        out = np.empty((T, V), dtype=np.float32)
        e16 = E.view(np.uint16) if E.flags.c_contiguous else np.ascontiguousarray(E).view(np.uint16)
        self.lib.q35_head_f16(h.ctypes.data, e16.ctypes.data, out.ctypes.data, T, K, V)
        return out