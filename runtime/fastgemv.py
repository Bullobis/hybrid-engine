"""Optional native backend for Qwen2: AVX-512 C kernels via ctypes.

The numpy path keeps the 24 layers dequantised in fp32 (1.46 GB) plus a 544 MB
fp32 lm_head and is bound by DRAM bandwidth (~28-30 GB/s, 68 ms/token).  This
backend reads the container's int8 codes directly (391 MB codes + 98 MB
scale/zero) and the f16 embedding table as the tied lm_head (272 MB): 761 MB
per token instead of 2.0 GB, and 0.76 GB of resident memory instead of 2.3 GB.

Numerics: the dequant formula `w = q*s + z` is the same, activations stay fp32;
only the summation order differs -> logits differ from the numpy path by ~1e-4
(relative ~1e-6), greedy output is identical (see test_fast.py).

The C source lives in `csrc/hbe_fast.c` and is compiled on first use with
`gcc -O3 -march=native -fopenmp -shared -fPIC` into `_hbe_fast.so` (cached; the
file is ignored by git).  If there is no compiler or the build fails, `load()`
returns None and the caller keeps the numpy path -- nothing breaks.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
import time

import numpy as np

from .qwen import DT, Qwen2, apply_rope, rmsnorm, silu

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "csrc", "hbe_fast.c")
_LIB = os.path.join(_HERE, "_hbe_fast.so")

_lib = None
_tried = False


def build(force: bool = False):
    """Compile the shared library if needed; returns the path or None."""
    if not force and os.path.exists(_LIB) and os.path.getmtime(_LIB) >= os.path.getmtime(_SRC):
        return _LIB
    if not os.path.exists(_SRC):
        return None
    out = _LIB
    try:
        os.makedirs(_HERE, exist_ok=True)
        # compile next to the source, atomically (so two processes cannot clash)
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=_HERE)
        os.close(fd)
        cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
               "-o", tmp, _SRC]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            # retry without -march=native (non-AVX512 CPUs still get the scalar path)
            r = subprocess.run([c for c in cmd if c != "-march=native"],
                               capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            os.unlink(tmp)
            return None
        os.replace(tmp, out)
        return out
    except (OSError, subprocess.SubprocessError):
        return None


def load():
    """Return the ctypes library (building it on first use) or None."""
    global _lib, _tried
    if _tried:
        return _lib
    _tried = True
    path = build()
    if not path:
        return None
    try:
        lib = ctypes.CDLL(path)
    except OSError:
        return None
    vp = ctypes.c_void_p
    lib.hbe_qgemm.argtypes = [vp, vp, vp, vp, vp, vp] + [ctypes.c_int] * 5
    lib.hbe_qgemm.restype = None
    lib.hbe_head_f16.argtypes = [vp, vp, vp] + [ctypes.c_int] * 4
    lib.hbe_head_f16.restype = None
    lib.hbe_set_threads.argtypes = [ctypes.c_int]
    lib.hbe_has_avx512.restype = ctypes.c_int
    _lib = lib
    return _lib


class FastStore:
    """Drop-in for the stats object that `generate()` / CLI expect."""

    def __init__(self, n_layer=0):
        self.n_layer = n_layer

    def report(self):
        return {"layer_hit": 0, "layer_miss": 0, "preads": 0, "bytes": 0,
                "read_ms": 0.0, "dequant_ms": 0.0, "evictions": 0,
                "dev_capacity": 0, "dev_used": 0, "backend": "fast"}


_MATS = (("q_w", "q_b"), ("k_w", "k_b"), ("v_w", "v_b"), ("o_w", None),
         ("gate_w", None), ("up_w", None), ("down_w", None))


class FastQwen2(Qwen2):
    """Qwen2 with the C kernels.  Same public surface as `Qwen2`."""

    def __init__(self, path: str, max_pos: int = 2048, nthreads: int = 2):
        lib = load()
        if lib is None:
            raise RuntimeError("fast backend unavailable: gcc build failed")
        self.lib = lib
        self.threads = max(1, int(nthreads))
        lib.hbe_set_threads(self.threads)
        t0 = time.perf_counter()
        # no fp32 head (544 MB): the head kernel reads `emb_f16` directly
        super().__init__(path, dev_layers=1, max_pos=max_pos, embed_fp32=False)
        from .format import File
        f = File(path)
        self.layers_fast = []
        for l in range(self.cfg["n_layer"]):
            d = {}
            for key in ("ln1", "ln2"):
                t = self.index.tensors[f"L{l}.{key}"]
                d[key] = np.frombuffer(f.pread(t.offset, t.nbytes), dtype=np.float32).copy()
            for key, bkey in _MATS:
                t = self.index.tensors[f"L{l}.{key}"]
                assert t.quantised and t.block % 16 == 0
                codes = np.frombuffer(f.pread(t.offset, t.nbytes), dtype=np.int8).reshape(t.shape)
                sc = np.frombuffer(f.pread(t.scales_offset, t.scales_nbytes), dtype=np.float32)
                n = t.numel // t.block
                bias = None
                if bkey is not None:
                    tb = self.index.tensors[f"L{l}.{bkey}"]
                    bias = np.frombuffer(f.pread(tb.offset, tb.nbytes), dtype=np.float32).copy()
                d[key] = {"codes": codes, "s": sc[:n], "z": sc[n:], "bias": bias,
                          "in": int(t.shape[0]), "out": int(t.shape[1]),
                          "block": int(t.block)}
            self.layers_fast.append(d)
        f.close()
        self.store = FastStore(self.cfg["n_layer"])
        self.load_s = time.perf_counter() - t0

    # -- kernels ------------------------------------------------------------
    def _mm(self, x: np.ndarray, w: dict) -> np.ndarray:
        T = x.shape[0]
        y = np.empty((T, w["out"]), dtype=DT)
        lib = self.lib
        lib.hbe_qgemm(x.ctypes.data, w["codes"].ctypes.data, w["s"].ctypes.data,
                      w["z"].ctypes.data,
                      w["bias"].ctypes.data if w["bias"] is not None else 0,
                      y.ctypes.data, T, w["in"], w["out"], w["block"], self.threads)
        return y

    def logits(self, h: np.ndarray, chunk: int = 0) -> np.ndarray:
        h = np.ascontiguousarray(h, dtype=DT)
        T = h.shape[0]
        y = np.empty((T, self.vocab), dtype=DT)
        self.lib.hbe_head_f16(h.ctypes.data, self.emb_f16.ctypes.data, y.ctypes.data,
                              T, self.d, self.vocab, self.threads)
        return y

    # -- forward (same graph as Qwen2.forward, GEMMs go to the C kernel) ----
    def forward(self, ids, kv=None, pos0=None, last_only=False):
        from .qwen import KVCache
        tokens = np.asarray(ids, dtype=np.int64)
        T = len(tokens)
        if kv is None:
            if pos0 not in (None, 0):
                raise ValueError("pos0>0 requires an explicit kv cache")
            pos0 = 0
            kv = KVCache(self.cfg["n_layer"], self.KV, self.hd, self.max_pos, init=T)
        elif pos0 is None:
            pos0 = kv.n
        kv.reserve(pos0 + T)
        S = pos0 + T
        h = np.ascontiguousarray(self._deq_rows(tokens))
        assert h.dtype == DT
        for l in range(self.cfg["n_layer"]):
            w = self.layers_fast[l]
            x = rmsnorm(h, w["ln1"], self.eps)
            q = self._mm(x, w["q_w"]).reshape(T, self.H, self.hd)
            k = self._mm(x, w["k_w"]).reshape(T, self.KV, self.hd)
            v = self._mm(x, w["v_w"]).reshape(T, self.KV, self.hd)
            q = apply_rope(q, self.cos, self.sin, pos0)
            k = apply_rope(k, self.cos, self.sin, pos0)
            kv.k[l, pos0:S] = k
            kv.v[l, pos0:S] = v
            qh = q.reshape(T, self.KV, self.rep, self.hd).transpose(1, 2, 0, 3)
            kh = kv.k[l, :S].transpose(1, 0, 2)[:, None]
            vh = kv.v[l, :S].transpose(1, 0, 2)[:, None]
            scores = (qh @ kh.transpose(0, 1, 3, 2)) * self.scale
            neg = np.finfo(DT).min / 2
            mask = np.arange(S)[None, :] <= (pos0 + np.arange(T))[:, None]
            scores = np.where(mask[None, None], scores, neg)
            scores = scores - scores.max(axis=-1, keepdims=True)
            e = np.exp(scores)
            att = e / e.sum(axis=-1, keepdims=True)
            o = (att @ vh).transpose(2, 0, 1, 3).reshape(T, self.H * self.hd)
            h = h + self._mm(np.ascontiguousarray(o), w["o_w"])
            x = rmsnorm(h, w["ln2"], self.eps)
            g = silu(self._mm(x, w["gate_w"])) * self._mm(x, w["up_w"])
            h = h + self._mm(np.ascontiguousarray(g), w["down_w"])
        kv.n = S
        assert h.dtype == DT
        hf = rmsnorm(h, self.final_norm, self.eps)
        if last_only:
            hf = hf[-1:]
        return self.logits(hf), kv


def make_model(path: str, backend: str = "auto", max_pos: int = 2048,
               nthreads: int = 2):
    """Build the requested backend; 'auto' = fast if it builds, else numpy."""
    if backend == "numpy":
        return Qwen2(path, dev_layers=24, max_pos=max_pos)
    if backend in ("fast", "auto"):
        try:
            return FastQwen2(path, max_pos=max_pos, nthreads=nthreads)
        except Exception:
            if backend == "fast":
                raise
    return Qwen2(path, dev_layers=24, max_pos=max_pos)