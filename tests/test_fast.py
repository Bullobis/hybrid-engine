"""Tests for the optional C backend (runtime/fastgemv.py + csrc/hbe_fast.c).

The kernels are cross-checked against the numpy reference on small random
matrices; the full-model test (skipped when models/qwen05b.hbe is absent) checks
that the fast backend's greedy output is identical to the numpy path.
"""
import gc
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runtime import fastgemv                              # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(HERE, "models", "qwen05b.hbe")
TOK = os.path.join(HERE, "models", "qwen05b.tokenizer.json")

lib = fastgemv.load()


def ref_qgemm(x, q, s, z, bias, block):
    T, in_ = x.shape
    out = q.shape[1]
    nb = out // block
    qi = np.arange(in_)[:, None]
    bi = np.arange(out)[None, :] // block
    w = q.view(np.uint8).astype(np.float32) * s.reshape(in_, nb)[qi, bi] \
        + z.reshape(in_, nb)[qi, bi]
    y = x @ w
    return y + bias if bias is not None else y


@unittest.skipUnless(lib is not None, "C backend not built (no gcc?)")
class TestKernels(unittest.TestCase):
    def _run_qgemm(self, T, in_, out, block, with_bias, threads):
        rng = np.random.default_rng(in_ * 1000 + out + T)
        q = rng.integers(-128, 128, (in_, out)).astype(np.int8)
        n = in_ * out // block
        s = rng.uniform(1e-3, 1e-2, n).astype(np.float32)
        z = rng.uniform(-0.5, 0.5, n).astype(np.float32)
        bias = rng.standard_normal(out).astype(np.float32) if with_bias else None
        x = np.ascontiguousarray(rng.standard_normal((T, in_)).astype(np.float32))
        y = np.empty((T, out), np.float32)
        lib.hbe_qgemm(x.ctypes.data, q.ctypes.data, s.ctypes.data, z.ctypes.data,
                      bias.ctypes.data if bias is not None else 0,
                      y.ctypes.data, T, in_, out, block, threads)
        return y, ref_qgemm(x, q, s, z, bias, block)

    def test_qgemm_t1_matches_numpy(self):
        for (in_, out) in [(64, 96), (128, 256), (96, 64)]:
            for threads in (1, 2):
                y, ref = self._run_qgemm(1, in_, out, 32, True, threads)
                self.assertLess(float(np.abs(y - ref).max()),
                                1e-4 * max(1.0, float(np.abs(ref).max())),
                                (in_, out, threads))

    def test_qgemm_batch_matches_numpy(self):
        for T in (2, 3, 7):
            y, ref = self._run_qgemm(T, 128, 256, 32, True, 2)
            self.assertLess(float(np.abs(y - ref).max()),
                            1e-4 * max(1.0, float(np.abs(ref).max())), T)

    def test_qgemm_no_bias_and_odd_rows(self):
        y, ref = self._run_qgemm(1, 33, 64, 32, False, 2)
        self.assertLess(float(np.abs(y - ref).max()),
                        1e-4 * max(1.0, float(np.abs(ref).max())))

    def test_head_f16_matches_numpy(self):
        rng = np.random.default_rng(0)
        d, V = 96, 200
        emb = rng.standard_normal((V, d)).astype(np.float16)
        for T in (1, 2, 5):
            h = np.ascontiguousarray(rng.standard_normal((T, d)).astype(np.float32))
            y = np.empty((T, V), np.float32)
            lib.hbe_head_f16(h.ctypes.data, emb.ctypes.data, y.ctypes.data, T, d, V, 2)
            ref = h @ emb.astype(np.float32).T
            self.assertLess(float(np.abs(y - ref).max()),
                            1e-4 * max(1.0, float(np.abs(ref).max())), T)


class TestFallback(unittest.TestCase):
    def test_load_returns_none_when_source_missing(self):
        # without the C source the loader must fail softly (caller keeps numpy)
        old = (fastgemv._tried, fastgemv._lib, fastgemv._SRC, fastgemv._LIB)
        try:
            fastgemv._tried = False
            fastgemv._lib = None
            fastgemv._SRC = "/nonexistent/hbe_fast.c"
            fastgemv._LIB = "/nonexistent/_hbe_fast.so"
            self.assertIsNone(fastgemv.load())
            with self.assertRaises(RuntimeError):
                fastgemv.FastQwen2(MODEL if os.path.exists(MODEL) else "/x.hbe")
        finally:
            fastgemv._tried, fastgemv._lib, fastgemv._SRC, fastgemv._LIB = old


@unittest.skipUnless(lib is not None and os.path.exists(MODEL) and os.path.exists(TOK),
                     "needs models/qwen05b.hbe and the C backend")
class TestFastModel(unittest.TestCase):
    def test_greedy_identical_to_numpy(self):
        from tokenizers import Tokenizer
        from runtime.qwen import Qwen2
        tok = Tokenizer.from_file(TOK)
        ids = tok.encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                         "<|im_start|>user\n1+1=？只回答数字。<|im_end|>\n"
                         "<|im_start|>assistant\n").ids
        # numpy first, then free it before building the fast model (4 GB box)
        nm = Qwen2(MODEL, dev_layers=24, max_pos=128)
        lg_np, _ = nm.forward(ids, last_only=True)
        out_np, _ = nm.generate(ids, max_new=12, repetition_penalty=1.1, eos=151645)
        del nm
        gc.collect()
        fm = fastgemv.FastQwen2(MODEL, max_pos=128, nthreads=2)
        # kernel output must have the same dtype and stay float32
        self.assertEqual(lg_np.dtype, np.float32)
        lg_fast, _ = fm.forward(ids, last_only=True)
        self.assertEqual(lg_fast.dtype, np.float32)
        rel = float(np.abs(lg_fast - lg_np).max() / max(1.0, float(np.abs(lg_np).max())))
        self.assertLess(rel, 1e-4, "fast vs numpy logits differ too much")
        out_fast, st = fm.generate(ids, max_new=12, repetition_penalty=1.1, eos=151645)
        self.assertEqual(out_fast, out_np)
        self.assertGreater(st["tok_per_s"], 5.0)
        # ContextLengthError still raised past max_pos
        from runtime.qwen import ContextLengthError
        _, kv = fm.forward(ids[:4])
        with self.assertRaises(ContextLengthError):
            fm.forward(list(range(130)), kv=kv)


if __name__ == "__main__":
    unittest.main()