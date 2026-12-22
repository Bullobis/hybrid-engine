"""C++17 kernels for the Qwen3.5-MoE runtime (built on demand with g++).

Primary path: ``runtime/csrc/q35moe_kernels.cpp`` compiled to
``_q35moe_kernels.so``: AVX-512+FMA when the host has it, an explicit AVX2+FMA
path when it only has AVX2, plain C otherwise.  Set ``HBE_Q35MOE_KERNEL_SO`` to
load a prebuilt library instead (e.g. an AVX2 build to test on an AVX-512 host).
Pure-numpy fallbacks with the same semantics keep the runtime usable on
machines without a compiler; ``Kernels.backend`` reports which one is live.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "csrc", "q35moe_kernels.cpp")
_LIB = os.path.join(_HERE, "_q35moe_kernels.so")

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
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
               "-std=c++17", "-o", tmp, _SRC, "-lm", "-pthread"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if r.returncode != 0:
            r = subprocess.run([c for c in cmd if c != "-march=native"],
                               capture_output=True, text=True, timeout=240)
        if r.returncode != 0:
            os.unlink(tmp)
            return None
        os.replace(tmp, _LIB)
        return _LIB
    except (OSError, subprocess.SubprocessError):
        return None


def set_threads(n: int):
    for name in ("libgomp.so.1", "libgomp.so", "libomp.so"):
        try:
            ctypes.CDLL(name).omp_set_num_threads(ctypes.c_int(max(1, int(n))))
            return True
        except (OSError, AttributeError):
            continue
    return False


def load():
    global _lib, _tried
    if _tried:
        return _lib
    _tried = True
    p = os.environ.get("HBE_Q35MOE_KERNEL_SO") or build()
    if not p:
        return None
    try:
        lib = ctypes.CDLL(p)
        vp, ci = ctypes.c_void_p, ctypes.c_int
        lib.q35moe_has_avx512.restype = ci
        if hasattr(lib, "q35moe_has_avx2"):
            lib.q35moe_has_avx2.restype = ci
        if hasattr(lib, "q35moe_prefetch_range"):
            lib.q35moe_prefetch_range.argtypes = [vp, ctypes.c_size_t]
            lib.q35moe_prefetch_range.restype = None
        if hasattr(lib, "q35moe_prefetch_flush"):
            lib.q35moe_prefetch_flush.argtypes = []
            lib.q35moe_prefetch_flush.restype = None
        if hasattr(lib, "q35moe_prefetch_clear"):
            lib.q35moe_prefetch_clear.argtypes = []
            lib.q35moe_prefetch_clear.restype = None
        lib.q35moe_bf16_gemv.argtypes = [vp, vp, vp, ci, ci, ci]
        lib.q35moe_gptq4_gemv.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, ci]
        if hasattr(lib, "q35moe_gptq4_gemv_q8"):
            lib.q35moe_gptq4_gemv_q8.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, ci]
            lib.q35moe_gptq4_gemv_q8.restype = None
        lib.q35moe_int8_gemv.argtypes = [vp, vp, vp, vp, ci, ci, ci]
        lib.q35moe_delta_scan.argtypes = [vp] * 7 + [ci] * 5
        lib.q35moe_silu_mul.argtypes = [vp, vp, ci]
        lib.q35moe_add_scaled.argtypes = [vp, vp, ctypes.c_float, ci]
        for fn in ("q35moe_bf16_gemv", "q35moe_gptq4_gemv", "q35moe_int8_gemv",
                   "q35moe_delta_scan", "q35moe_silu_mul", "q35moe_add_scaled"):
            getattr(lib, fn).restype = None
        _lib = lib
    except (OSError, AttributeError):
        _lib = None
    return _lib


def lib_has_avx2(lib) -> bool:
    f = getattr(lib, "q35moe_has_avx2", None)
    return bool(f()) if f is not None else False


# --------------------------------------------------------------------------- numpy fallbacks
def _bf16_rows_to_f32(w: np.ndarray) -> np.ndarray:
    return (w.astype(np.uint32) << 16).view(np.float32)


def _np_bf16_gemv(x, w, y):
    T, K = x.shape
    y[...] = x @ _bf16_rows_to_f32(np.asarray(w)).T


def _gptq4_dequant(qw, qz, sc, K, N, G, zoff=0):
    """Reference dequantiser (also used by the tests): returns W (K, N) f32.
    ``zoff`` is added to the packed zero points (1 for AutoGPTQ/gptqmodel files
    that store zero-1, 0 when the zero point is stored directly)."""
    ng = K // G
    sh = np.array([[0, 4, 8, 12, 16, 20, 24, 28]], dtype=np.uint32)
    q = (qw[:, :, None].astype(np.uint32) >> sh) & 0xF          # (K/8, N, 8)
    q = q.transpose(0, 2, 1).reshape(-1, N)[:K].astype(np.float32)  # (K, N)
    z = (qz[:, :, None].astype(np.uint32) >> sh) & 0xF          # (ng, N/8, 8)
    z = z.reshape(ng, N).astype(np.float32) + np.float32(zoff)
    zero = np.repeat(z, G, axis=0)
    scale = np.repeat(np.asarray(sc, dtype=np.float32), G, axis=0)
    return (q - zero) * scale


def _np_gptq4_gemv(x, qw, qz, sc, y, K, N, G, zoff=0):
    W = _gptq4_dequant(qw, qz, sc, K, N, G, zoff)
    for t in range(x.shape[0]):
        y[t] = x[t] @ W


def _np_delta_scan(q, k, v, g, beta, S, out):
    T, Hk, K = q.shape
    Hv = v.shape[1]
    rep = Hv // Hk
    for h in range(Hv):
        hk = h // rep
        Sh = S[h]
        for t in range(T):
            Sh *= np.exp(np.float32(g[t, h]))
            kk = k[t, hk]
            kv = kk @ Sh
            delta = (v[t, h] - kv) * beta[t, h]
            Sh += np.outer(kk, delta)
            out[t, h] = q[t, hk] @ Sh


class Kernels:
    def __init__(self, lib="auto", threads: int | None = None):
        if threads:
            set_threads(threads)
        self.lib = load() if lib == "auto" else lib
        self.backend = "cpp" if self.lib is not None else "numpy"
        self.avx512 = bool(self.lib.q35moe_has_avx512()) if self.lib is not None else False
        self.avx2 = bool(lib_has_avx2(self.lib)) if self.lib is not None else False
        self._prefetch_range = (self.lib.q35moe_prefetch_range
                                if self.lib is not None and hasattr(self.lib, "q35moe_prefetch_range")
                                else None)
        self._q8_gemv = (self.lib.q35moe_gptq4_gemv_q8
                         if self.lib is not None and hasattr(self.lib, "q35moe_gptq4_gemv_q8")
                         else None)

    PREFETCH_MIN_BYTES = 64 * 1024

    def prefetch(self, arr: np.ndarray) -> None:
        """Queue a (normally mmap-backed) weight array for background read-ahead.
        Tiny buffers are skipped: they cost nothing to fault in, and keeping the
        background worker away from short-lived heap arrays avoids touching
        memory that may already have been freed by the time the worker runs."""
        if self._prefetch_range is not None and arr.nbytes >= self.PREFETCH_MIN_BYTES:
            self._prefetch_range(arr.ctypes.data, arr.nbytes)

    def clear_prefetch(self) -> None:
        """Forget all queued (not yet started) prefetch ranges."""
        f = getattr(self.lib, "q35moe_prefetch_clear", None) if self.lib is not None else None
        if f is not None:
            f()

    def flush_prefetch(self) -> None:
        """Wait until all queued read-ahead ranges have been touched."""
        f = getattr(self.lib, "q35moe_prefetch_flush", None) if self.lib is not None else None
        if f is not None:
            f()

    # -- y[T,N] = x[T,K] @ W[N,K]^T, W is bf16 stored as uint16
    def bf16_gemv(self, x: np.ndarray, w: np.ndarray, y: np.ndarray | None = None):
        x = np.ascontiguousarray(x, dtype=np.float32)
        T, K = x.shape
        N = w.shape[0]
        if y is None:
            y = np.empty((T, N), dtype=np.float32)
        if self.lib is not None:
            assert w.dtype == np.uint16 and w.flags.c_contiguous, "bf16 weight view expected"
            self.lib.q35moe_bf16_gemv(x.ctypes.data, w.ctypes.data, y.ctypes.data, T, K, N)
        else:
            _np_bf16_gemv(x, w, y)
        return y

    # -- y[T,N] = scales[N] * (x[T,K] @ W_i8[N,K]^T)   (per-output-channel int8)
    def int8_gemv(self, x: np.ndarray, w: np.ndarray, scales: np.ndarray, y=None):
        x = np.ascontiguousarray(x, dtype=np.float32)
        T, K = x.shape
        N = w.shape[0]
        if y is None:
            y = np.empty((T, N), dtype=np.float32)
        if self.lib is not None:
            assert w.dtype == np.int8 and w.flags.c_contiguous
            assert scales.dtype == np.float32 and scales.flags.c_contiguous
            self.lib.q35moe_int8_gemv(x.ctypes.data, w.ctypes.data, scales.ctypes.data,
                                      y.ctypes.data, T, K, N)
        else:
            y[...] = (x @ w.astype(np.float32).T) * scales[None, :]
        return y

    # -- y[T,N] = x[T,K] @ dequant(qw)^T  (AutoGPTQ int4, group G, symmetric)
    # act8=True quantises the activation to int8 per group and runs an integer
    # dot product (AVX-512 VNNI / AVX2 maddubs) -- faster, slightly lossy.
    def gptq4_gemv(self, x, qw, qz, sc, K, N, G, y=None, zoff=0, act8=False):
        if not (isinstance(x, np.ndarray) and x.dtype == np.float32 and x.flags.c_contiguous):
            x = np.ascontiguousarray(x, dtype=np.float32)
        T = x.shape[0]
        if y is None:
            y = np.empty((T, N), dtype=np.float32)
        if self.lib is not None:
            assert qw.dtype == np.int32 and qw.flags.c_contiguous
            assert qz.dtype == np.int32 and qz.flags.c_contiguous
            assert sc.dtype == np.float16 and sc.flags.c_contiguous
            fn = self._q8_gemv if (act8 and self._q8_gemv is not None) else self.lib.q35moe_gptq4_gemv
            fn(x.ctypes.data, qw.ctypes.data, qz.ctypes.data,
               sc.ctypes.data, y.ctypes.data, T, K, N, G, int(zoff))
        else:
            _np_gptq4_gemv(x, qw, qz, sc, y, K, N, G, int(zoff))
        return y

    def delta_scan(self, q, k, v, g, beta, S, out=None):
        q = np.ascontiguousarray(q, dtype=np.float32)
        k = np.ascontiguousarray(k, dtype=np.float32)
        v = np.ascontiguousarray(v, dtype=np.float32)
        g = np.ascontiguousarray(g, dtype=np.float32)
        beta = np.ascontiguousarray(beta, dtype=np.float32)
        T, Hk, K = q.shape
        Hv, V = v.shape[1], v.shape[2]
        if out is None:
            out = np.empty((T, Hv, V), dtype=np.float32)
        if self.lib is not None:
            self.lib.q35moe_delta_scan(q.ctypes.data, k.ctypes.data, v.ctypes.data,
                                       g.ctypes.data, beta.ctypes.data,
                                       S.ctypes.data, out.ctypes.data, T, Hk, Hv, K, V)
        else:
            _np_delta_scan(q, k, v, g, beta, S, out)
        return out

    def silu_mul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = np.ascontiguousarray(a, dtype=np.float32)
        b = np.ascontiguousarray(b, dtype=np.float32)
        if self.lib is not None:
            self.lib.q35moe_silu_mul(a.ctypes.data, b.ctypes.data, a.size)
            return a
        return a / (1.0 + np.exp(-a)) * b

    def add_scaled(self, y: np.ndarray, x: np.ndarray, alpha: float) -> np.ndarray:
        if self.lib is not None and y.flags.c_contiguous and x.flags.c_contiguous:
            self.lib.q35moe_add_scaled(y.ctypes.data, x.ctypes.data, float(alpha), y.size)
            return y
        y += alpha * x
        return y