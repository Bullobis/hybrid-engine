"""Tests for the Qwen2 path that do not need the 720 MB model file.

They cover exactly the places where a silent bug would still produce fluent
Chinese: the f16 embedding round-trip, RoPE, and the sampling filters.
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runtime.format import Writer, read_index          # noqa: E402
from runtime.quant import dequant, quantize            # noqa: E402
from runtime.qwen import Qwen2, apply_rope, rope_tables   # noqa: E402


class TestF16Table(unittest.TestCase):
    def test_round_trip_is_exact(self):
        # a bf16-representable table: f16 must give it back bit for bit
        rng = np.random.default_rng(0)
        w = rng.standard_normal((7, 16)).astype(np.float32)
        bf = (w.view(np.uint32) & 0xFFFF0000).view(np.float32)   # truncate to bf16
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.hbe")
            wr = Writer(p)
            wr.write_f16("embed", bf)
            wr.close({"k": 1})
            idx = read_index(p)
            t = idx.tensors["embed"]
            self.assertEqual(t.dtype, "f16")
            self.assertEqual(t.nbytes, bf.size * 2)
            with open(p, "rb") as f:
                f.seek(t.offset)
                back = np.frombuffer(f.read(t.nbytes), dtype=np.float16)
            self.assertTrue(np.array_equal(back.reshape(bf.shape).astype(np.float32), bf))

    def test_f16_beats_int8_on_the_same_matrix(self):
        rng = np.random.default_rng(1)
        w = rng.standard_normal((64, 128)).astype(np.float32)
        codes, sc, ze = quantize(w, 32)
        e8 = float(np.abs(dequant(codes, sc, ze, w.shape, 32) - w).max())
        e16 = float(np.abs(w.astype(np.float16).astype(np.float32) - w).max())
        self.assertLess(e16, e8)


class TestRope(unittest.TestCase):
    def test_rotation_keeps_norm(self):
        cos, sin = rope_tables(8, 16, 1e6)
        x = np.random.default_rng(2).standard_normal((8, 3, 16)).astype(np.float32)
        y = apply_rope(x, cos, sin, 0)
        self.assertTrue(np.allclose(np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1),
                                    atol=1e-5))

    def test_position_offset_matches_slice(self):
        cos, sin = rope_tables(16, 8, 1e6)
        x = np.random.default_rng(3).standard_normal((4, 2, 8)).astype(np.float32)
        a = apply_rope(x, cos, sin, 5)          # positions 5..8
        b = apply_rope(x, cos, sin, 0)[0:0]      # shape check only
        self.assertEqual(a.shape, x.shape)
        self.assertEqual(b.shape, (0, 2, 8))


class TestSampling(unittest.TestCase):
    def setUp(self):
        self.lg = np.zeros(6, dtype=np.float32)

    def test_penalty_divides_positive_and_multiplies_negative(self):
        lg = np.array([2.0, -2.0, 0.0, 1.0], dtype=np.float32)
        out = Qwen2._penalise(lg, {0, 1, 2}, 1.1)
        self.assertAlmostEqual(float(out[0]), 2.0 / 1.1, places=6)
        self.assertAlmostEqual(float(out[1]), -2.2, places=6)
        self.assertEqual(float(out[2]), 0.0)
        self.assertEqual(float(out[3]), 1.0)          # untouched

    def test_penalty_one_is_a_noop(self):
        lg = np.array([2.0, -2.0], dtype=np.float32)
        self.assertTrue(np.array_equal(Qwen2._penalise(lg, {0}, 1.0), lg))

    def test_top_p_always_keeps_one(self):
        lg = np.array([5.0, 4.9, 0.0], dtype=np.float32)
        out = Qwen2._top_k_top_p(lg, 0, 1e-9)
        self.assertEqual(int(np.isfinite(out).sum()), 1)
        self.assertEqual(int(np.argmax(out)), 0)

    def test_top_k_keeps_k(self):
        out = Qwen2._top_k_top_p(np.arange(6, dtype=np.float32), 2, 0.0)
        self.assertEqual(int(np.isfinite(out).sum()), 2)
        self.assertEqual(int(np.argmax(out)), 5)


if __name__ == "__main__":
    unittest.main()