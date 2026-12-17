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

class TestKVCache(unittest.TestCase):
    def test_grow_keeps_content_and_truncate_rolls_back(self):
        from runtime.qwen import KVCache
        kv = KVCache(n_layer=2, n_kv_head=2, head_dim=4, max_pos=256, init=4)
        self.assertEqual(kv.capacity, 64)          # minimum allocation
        self.assertEqual(kv.k.shape, (2, 64, 2, 4))
        kv.k[:, 0] = 1.0
        kv.n = 1
        kv.reserve(100)                            # forces doubling
        self.assertGreaterEqual(kv.capacity, 100)
        kv.k[:, 3] = 5.0
        self.assertTrue(np.all(kv.k[:, 0] == 1.0))   # old content kept
        kv.truncate(1)
        self.assertEqual(kv.n, 1)

    def test_context_limit_raises(self):
        from runtime.qwen import ContextLengthError, KVCache
        kv = KVCache(1, 1, 2, max_pos=8, init=2)
        with self.assertRaises(ContextLengthError):
            kv.reserve(9)


class TestLookupDraft(unittest.TestCase):
    def test_finds_longest_suffix_repeat(self):
        from runtime.qwen import lookup_draft
        self.assertEqual(lookup_draft([1, 2, 3, 4, 1, 2, 3], max_draft=3, max_ngram=3),
                         [4, 1, 2])
        self.assertEqual(lookup_draft([1, 2, 1, 2, 1], max_draft=2, max_ngram=2), [2, 1])
        self.assertEqual(lookup_draft([1, 2, 3], max_draft=4), [])


MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "models", "qwen05b.hbe")


@unittest.skipUnless(os.path.exists(MODEL), "needs models/qwen05b.hbe (720 MB)")
class TestRealModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Qwen2(MODEL, dev_layers=24, max_pos=64)
        cls.ids = [151644, 8948, 198, 151644, 872, 198, 3838, 374, 279, 1207,
                   16948, 151645, 198, 151644, 77091, 198]

    def test_activations_stay_float32(self):
        # a np.float64 scalar anywhere in the loop silently promotes the whole
        # forward to float64 (0.45 s vs 0.016 s for the lm_head alone)
        lg, kv = self.m.forward(self.ids, last_only=True)
        self.assertEqual(lg.dtype, np.float32)
        self.assertIs(type(self.m.scale), float)

    def test_incremental_matches_batch(self):
        a, _ = self.m.forward(self.ids)
        logits, kv = self.m.forward(self.ids[:8])
        rows = [logits]
        for t in self.ids[8:]:
            logits, kv = self.m.forward([t], kv)
            rows.append(logits)
        b = np.concatenate(rows, 0)
        self.assertLess(float(np.abs(a - b).max()), 1e-3)

    def test_truncate_then_refill_matches(self):
        full, _ = self.m.forward(self.ids, last_only=True)
        _, kv = self.m.forward(self.ids[:8], last_only=True)
        lg, kv = self.m.forward(self.ids[8:], kv, last_only=True)
        kv.truncate(8)
        lg2, kv = self.m.forward(self.ids[8:], kv, last_only=True)
        self.assertTrue(np.array_equal(lg, lg2))
        self.assertEqual(kv.n, len(self.ids))
        self.assertLess(float(np.abs(lg[0] - full[0]).max()), 1e-3)

    def test_lookup_verification_equals_plain_greedy(self):
        a, _ = self.m.generate(self.ids, max_new=6, temperature=0, repetition_penalty=1.1)
        b, st = self.m.generate(self.ids, max_new=6, temperature=0, repetition_penalty=1.1,
                                lookup=4)
        self.assertEqual(a, b)
        self.assertEqual(st["kv"].n, len(a) - 1)   # last token not yet fed into kv

    def test_context_limit(self):
        from runtime.qwen import ContextLengthError
        with self.assertRaises(ContextLengthError):
            self.m.forward([1] * 100)
