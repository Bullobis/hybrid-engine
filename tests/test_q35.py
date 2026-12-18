"""Tests for the Qwen3.5 path (runtime/q35) that do not need the 1.7 GB checkpoint.

Everything here is checkable on a laptop: the HBQ3 container round-trip, the
image processor (smart resize / patch order / value range), M-RoPE position
construction, and each C kernel against a numpy reference written straight from
the equations in transformers' modeling_qwen3_5.py.  The end-to-end test at the
bottom is skipped unless models/qwen35-q8.hbe and the tokenizer are present.
"""
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runtime.q35 import image as q35image                  # noqa: E402
from runtime.q35.container import ALIGN, MAGIC, Q35File   # noqa: E402
from runtime.q35.fast import FastGemm, load as load_kernels   # noqa: E402
from runtime.q35.model import mrope_positions             # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q8 = os.path.join(HERE, "models", "qwen35-q8.hbe")
TOK = os.path.join(HERE, "models", "qwen35.tokenizer.json")
TPL = os.path.join(HERE, "models", "qwen35.chat_template.jinja")

lib = load_kernels()


def write_container(path, arrays, config=None):
    """Minimal HBQ3 writer mirroring tools/pack_qwen35.py's layout."""
    entries, blobs, off = [], [], 0
    for name, arr in arrays.items():
        arr = np.ascontiguousarray(arr)
        blobs.append(arr.tobytes())
        entries.append({"name": name, "dtype": {"float16": "f16", "int8": "i8"}
                        .get(str(arr.dtype), "f32"), "shape": list(arr.shape),
                        "offset": off, "nbytes": arr.nbytes})
        off += arr.nbytes
        pad = (-off) % ALIGN
        if pad:
            blobs.append(b"\0" * pad)
            off += pad
    header = json.dumps({"config": config or {}, "tensors": entries}).encode()
    header += b" " * ((-len(header)) % 8)        # the packer pads JSON with spaces
    with open(path, "wb") as fo:
        fo.write(MAGIC + struct.pack("<II", 1, len(header)))
        fo.write(header)
        pad = (-(12 + len(header))) % ALIGN
        fo.write(b"\0" * pad)
        for b in blobs:
            fo.write(b)


class TestContainer(unittest.TestCase):
    def test_roundtrip_f16_f32_f32large(self):
        rng = np.random.default_rng(7)
        a = rng.standard_normal((5, 3)).astype(np.float16)
        b = rng.standard_normal(4).astype(np.float32)
        c = rng.standard_normal((300, 300)).astype(np.float32)   # > 256 KB, memmap path
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.hbe")
            write_container(p, {"a": a, "b": b, "c": c}, {"hello": 1})
            ck = Q35File(p)
            self.assertEqual(ck.config["hello"], 1)
            np.testing.assert_array_equal(ck.get("a", np.float16), a)
            np.testing.assert_allclose(ck.get("a"), a.astype(np.float32), rtol=0, atol=0)
            np.testing.assert_array_equal(ck.get("b"), b)
            np.testing.assert_array_equal(np.asarray(ck.get("c")), c)
            self.assertIsNone(ck.bias("missing"))
            np.testing.assert_array_equal(ck.bias("b"), b)
            ck.close()

    def test_bad_magic(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bad.hbe")
            with open(p, "wb") as fo:
                fo.write(b"XXXX" + b"\0" * 32)
            with self.assertRaises(ValueError):
                Q35File(p)

    def test_i8_with_scales_shape(self):
        # pack_qwen35.py stores int8 payload + a separate scales block; the reader
        # exposes both and the numpy fallback dequantises per 32-element block.
        q = np.zeros((2, 64), np.int8)
        q[0, :] = 100
        s = np.ones((2, 2), np.float32)
        s[0] = 0.5
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "q.hbe")
            write_container(p, {"w": q})
            ck = Q35File(p)
            # patch in a scales region by hand: append it, then re-point the ref
            with open(p, "ab") as fo:
                off = fo.tell()
                fo.write(s.tobytes())
            ref = ck.tensors["w"]
            ref.scales_offset = off
            ref.scales_nbytes = s.nbytes
            ref.dtype = "i8"
            w = ck.get("w")
            self.assertEqual(w.shape, (2, 64))
            self.assertTrue(np.allclose(w[0], 50.0))
            ck.close()


class TestImage(unittest.TestCase):
    def test_smart_resize_rules(self):
        self.assertEqual(q35image.smart_resize(224, 224), (256, 256))
        self.assertEqual(q35image.smart_resize(200, 1000)[0] % 32, 0)
        h, w = q35image.smart_resize(200, 1000)
        self.assertEqual((h % 32, w % 32), (0, 0))
        h, w = q35image.smart_resize(4000, 3000)          # over max pixels
        self.assertLessEqual(h * w, q35image.MAX_PIXELS + 32 * 3000)
        h, w = q35image.smart_resize(20, 20)              # under min pixels
        self.assertGreaterEqual(h * w, q35image.MIN_PIXELS // 4)

    def test_preprocess_shape_and_range(self):
        from PIL import Image
        img = Image.new("RGB", (224, 224), (255, 0, 0))
        rows, grid = q35image.preprocess(img)
        self.assertEqual(grid, (1, 16, 16))
        self.assertEqual(rows.shape, (256, 3 * 2 * 16 * 16))
        self.assertEqual(rows.shape[1], 1536)
        self.assertAlmostEqual(float(rows.min()), -1.0, places=6)
        self.assertAlmostEqual(float(rows.max()), 1.0, places=6)
        # channel-major packing: first 512 values of a patch are the red channel
        self.assertTrue(np.allclose(rows[:, :512], 1.0))


class TestMRoPE(unittest.TestCase):
    def test_text_only(self):
        pos = mrope_positions(np.zeros(4, np.int32), [])
        np.testing.assert_array_equal(pos, np.stack([np.arange(4)] * 3))

    def test_image_block(self):
        # text(1) + image_pad(4) with grid (1, 4, 4) -> 2x2 merged = 4 tokens + text(1)
        tok = np.array([0, 1, 1, 1, 1, 0], np.int32)
        pos = mrope_positions(tok, [(1, 4, 4)])
        self.assertEqual(pos.shape, (3, 6))
        np.testing.assert_array_equal(pos[:, 0], [0, 0, 0])
        # llm grid is (1, 2, 2): t stays 0, h/w run 1..2 (rebuilt like HF's block)
        np.testing.assert_array_equal(pos[0, 1:5], [0, 0, 0, 0])
        np.testing.assert_array_equal(pos[1, 1:5], [1, 1, 2, 2])
        np.testing.assert_array_equal(pos[2, 1:5], [1, 2, 1, 2])
        np.testing.assert_array_equal(pos[:, 5], [3, 3, 3])   # cur = 1 + max/2 = 3


@unittest.skipUnless(lib is not None, "C kernels not built (no gcc / no AVX-512?)")
def fast_with(synth, ck=None):
    """A FastGemm over a (possibly empty) container with runtime-built weights."""
    class _Empty:
        tensors = {}
    g = FastGemm.__new__(FastGemm)
    g.lib = lib
    g.ck = ck if ck is not None else _Empty()
    g._cache = {}
    g._synth = {}
    for k, (q, s, b) in synth.items():
        g.add(k, q, s, b)
    return g


class TestKernels(unittest.TestCase):
    def _gemm_case(self, T, K, N, bias):
        rng = np.random.default_rng(K + N + T)
        q = rng.integers(-127, 128, size=(N, K), dtype=np.int16).astype(np.int8)
        s = (rng.random((N, K // 32)) * 0.02 + 1e-4).astype(np.float32)
        x = rng.standard_normal((T, K)).astype(np.float32)
        b = rng.standard_normal(N).astype(np.float32) if bias else None
        w = q.astype(np.float32).reshape(N, K // 32, 32) * s[:, :, None]
        ref = x @ w.reshape(N, K).T + (b if b is not None else 0.0)
        g = fast_with({"w": (q, s, b)})
        got = g.gemm(x, "w")
        np.testing.assert_allclose(got, ref, rtol=2e-5, atol=2e-4)

    def test_gemm_decode(self):
        self._gemm_case(1, 1024, 131, False)

    def test_gemm_prefill_with_bias(self):
        self._gemm_case(4, 256, 97, True)

    def test_gemm_tail_k(self):
        self._gemm_case(1, 96, 33, False)       # K not a multiple of 64

    def test_gemm_i4(self):
        # 32-weight blocks: 16 bytes, low nibble = w[k], high nibble = w[k+16], value - 8
        rng = np.random.default_rng(21)
        N, K = 37, 128
        vals = rng.integers(-8, 8, size=(N, K // 32, 32)).astype(np.int16)
        u = (vals + 8).astype(np.uint8)
        packed = (u[:, :, :16] | (u[:, :, 16:] << 4)).reshape(N, K // 2)
        sc = (rng.random((N, K // 32)) * 0.05 + 1e-3).astype(np.float32)
        x = rng.standard_normal((3, K)).astype(np.float32)
        w = (vals.astype(np.float32) * sc[:, :, None]).reshape(N, K)
        g = fast_with({})
        g.add("w", packed, sc)          # uint8 codes -> int4 kernel
        np.testing.assert_allclose(g.gemm(x, "w"), x @ w.T, rtol=1e-5, atol=1e-4)

    def test_head_i8(self):
        rng = np.random.default_rng(22)
        V, K = 29, 128
        q = rng.integers(-127, 128, size=(V, K), dtype=np.int16).astype(np.int8)
        sc = (rng.random((V, K // 32)) * 0.02 + 1e-4).astype(np.float32)
        h = rng.standard_normal((1, K)).astype(np.float32)
        w = (q.astype(np.float32).reshape(V, K // 32, 32) * sc[:, :, None]).reshape(V, K)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.hbe")
            write_container(p, {"head": q})
            ck = Q35File(p)
            # append scales and point the ref at them (same layout as the packer)
            with open(p, "ab") as fo:
                off = fo.tell()
                fo.write(sc.tobytes())
            ref = ck.tensors["head"]
            ref.scales_offset, ref.scales_nbytes = off, sc.nbytes
            out = fast_with({}, ck).head(h, "head")
        np.testing.assert_allclose(out, h @ w.T, rtol=2e-5, atol=2e-4)

    def test_gelu(self):
        g = FastGemm.__new__(FastGemm)
        g.lib = lib
        x = (np.random.default_rng(3).standard_normal((8, 64)) * 4).astype(np.float32)
        ref = 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))
        np.testing.assert_allclose(g.gelu(x.copy()), ref, rtol=0, atol=2e-6)

    def test_head_f16(self):
        rng = np.random.default_rng(11)
        E = rng.standard_normal((17, 64)).astype(np.float16)
        h = rng.standard_normal((1, 64)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "e.hbe")
            write_container(p, {"e": E})
            g = fast_with({}, Q35File(p))
            out = g.head(h, "e")
        self.assertEqual(out.shape, (1, 17))
        np.testing.assert_allclose(out, h @ E.astype(np.float32).T, rtol=2e-5, atol=2e-4)

    def test_delta_scan(self):
        for V in (4, 32):                 # V%16: scalar fallback and AVX-512 path
            self._delta_case(V)

    def _delta_case(self, V):
        rng = np.random.default_rng(5 + V)
        T, H, K = 5, 2, 8
        q = rng.standard_normal((T, H, K)).astype(np.float32)
        k = rng.standard_normal((T, H, K)).astype(np.float32)
        v = rng.standard_normal((T, H, V)).astype(np.float32)
        g = (-rng.random((T, H)) * 0.1).astype(np.float32)
        be = rng.random((T, H)).astype(np.float32)
        S = np.zeros((H, K, V), np.float32)
        out = fast_with({}).delta_scan(q, k, v, g, be, S)
        S2 = np.zeros((H, K, V))
        for h_ in range(H):
            for t in range(T):
                S2[h_] *= np.exp(g[t, h_])
                kv = S2[h_].T @ k[t, h_]
                S2[h_] += np.outer(k[t, h_], (v[t, h_] - kv) * be[t, h_])
                np.testing.assert_allclose(out[t, h_], S2[h_].T @ q[t, h_],
                                           rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(S, S2, rtol=1e-5, atol=1e-5)


@unittest.skipUnless(os.path.exists(Q8) and os.path.exists(TOK),
                     "models/qwen35-q8.hbe or tokenizer missing")
class TestEndToEnd(unittest.TestCase):
    def test_one_token_greedy(self):
        from runtime.q35 import cli
        from runtime.q35.model import Q35Model
        self.assertTrue(callable(cli.main))
        m = Q35Model(Q8, fast=lib is not None, nthreads=2)
        ids = np.array([9707, 11, 1879, 13], np.int64)
        m.reset()
        h, _ = m.forward(ids)
        logits = m.text.logits(h[-1:])
        self.assertEqual(logits.shape, (1, 248320))
        self.assertTrue(np.isfinite(logits).all())
        self.assertGreater(float(np.abs(logits).max()), 1.0)
        nxt = int(logits[0].argmax())
        self.assertTrue(0 <= nxt < 248320)


if __name__ == "__main__":
    unittest.main()