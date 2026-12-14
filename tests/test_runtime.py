"""Runtime tests: quantisation, gradients, container, tiering, token loop.

Self-contained: builds a tiny model from scratch, trains it for a few steps,
exports it to .hbe and then exercises the real path end to end.  Run with

    python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest

import numpy as np

from runtime import model as M
from runtime.engine import Engine, kv_len, kv_truncate
from runtime.format import File, Writer, read_index
from runtime.quant import dequant, max_abs_error, quantize
from runtime.train import export, train

CFG = dict(n_layer=2, d_model=64, n_head=4, top_k=2, n_expert=4, expert_hidden=64)
DRAFT = dict(n_layer=1, d_model=64, n_head=2, top_k=1, n_expert=1, expert_hidden=64)
CORPUS = ("static int forward(const float* x) { return x[0] + x[1]; }\n"
          "void free_buffer(void* p) { /* release */ }\n"
          "struct tensor { int dims; float* data; };\n") * 40
PROMPT = "static int "


class TestQuant(unittest.TestCase):
    def test_roundtrip_small_error(self):
        rng = np.random.default_rng(0)
        w = rng.normal(0, 0.5, (32, 64)).astype(np.float32)
        codes, sc, ze = quantize(w, 64)
        back = dequant(codes, sc, ze, w.shape, 64)
        self.assertEqual(back.shape, w.shape)
        self.assertLess(max_abs_error(w, back), 0.02)

    def test_zero_block_stays_zero(self):
        w = np.zeros((2, 64), np.float32)
        w[0] = 3.0
        codes, sc, ze = quantize(w, 64)
        back = dequant(codes, sc, ze, w.shape, 64)
        self.assertTrue(np.all(back[1] == 0))


class TestGradients(unittest.TestCase):
    """Finite differences against the hand-written backward pass."""

    def setUp(self):
        rng = np.random.default_rng(3)
        d, eh, E = 8, 12, 3
        self.cfg = dict(n_layer=1, d_model=d, n_head=1, top_k=3, n_expert=E,
                        expert_hidden=eh)
        P = {"L0.gate.w": rng.normal(0, .4, (E, d)).astype(np.float32),
             "L0.moe_norm.w": (1 + rng.normal(0, .1, d)).astype(np.float32)}
        for e in range(E):
            P[f"L0.expert.{e}.w1"] = rng.normal(0, .3, (eh, d)).astype(np.float32)
            P[f"L0.expert.{e}.w3"] = rng.normal(0, .3, (eh, d)).astype(np.float32)
            P[f"L0.expert.{e}.w2"] = rng.normal(0, .3, (d, eh)).astype(np.float32)
        self.P = P
        self.x = rng.normal(0, 1, (3, d)).astype(np.float32)
        self.W = rng.normal(0, .5, (d, d)).astype(np.float32)
        self.tgt = rng.normal(0, 1, (3, d)).astype(np.float32)

    def _loss(self):
        h = M.rmsnorm(self.x, self.P["L0.moe_norm.w"])
        y, _ = M.moe_forward(h, self.P, 0, self.cfg, self.P)
        z = y @ self.W.T
        return float(((z - self.tgt) ** 2).mean())

    def test_expert_and_router_grads(self):
        # top_k == n_expert keeps routing stable, so finite differences are clean
        h = M.rmsnorm(self.x, self.P["L0.moe_norm.w"])
        mc = {}
        y, _ = M.moe_forward(h, self.P, 0, self.cfg, self.P, cache=mc)
        z = y @ self.W.T
        dz = (2 * (z - self.tgt) / z.size).astype(np.float32)
        grads = {}
        dx_moe = M.moe_backward(dz @ self.W, self.P, 0, self.cfg, self.P, mc, grads)
        _, dwn = M.rmsnorm_backward(self.x, self.P["L0.moe_norm.w"], dx_moe)
        grads["L0.moe_norm.w"] = dwn
        rng = np.random.default_rng(7)
        for name in ("L0.expert.0.w1", "L0.expert.0.w2", "L0.expert.1.w3",
                     "L0.gate.w", "L0.moe_norm.w"):
            for _ in range(2):
                idx = tuple(int(rng.integers(0, s)) for s in self.P[name].shape)
                A = self.P[name]
                b = float(A[idx])
                eps = 2e-3
                A[idx] = b + eps
                lp = self._loss()
                A[idx] = b - eps
                lm = self._loss()
                A[idx] = b
                num = (lp - lm) / (2 * eps)
                ana = float(grads[name][idx])
                rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
                self.assertLess(rel, 5e-2, f"{name}{idx} num={num} ana={ana}")


class TestContainer(unittest.TestCase):
    def test_write_read_roundtrip(self):
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "m.hbe")
            rng = np.random.default_rng(1)
            a = rng.normal(0, 0.1, (6, 8)).astype(np.float32)
            b = rng.normal(0, 0.1, (8, 64)).astype(np.float32)
            codes, sc, ze = quantize(b, 64)
            w = Writer(path)
            w.write_f32("a", a)
            w.write_quant("b", codes, sc, ze, b.shape, 64)
            size = w.close({"vocab": 6})
            self.assertGreater(size, 0)
            idx = read_index(path)
            self.assertEqual(idx.config["vocab"], 6)
            self.assertEqual(idx.tensors["a"].shape, [6, 8])
            self.assertTrue(idx.tensors["b"].quantised)
            f = File(path)
            got = np.frombuffer(f.pread(idx.tensors["a"].offset,
                                        idx.tensors["a"].nbytes),
                                dtype=np.float32).reshape(6, 8)
            t = idx.tensors["b"]
            scb = np.frombuffer(f.pread(t.scales_offset, t.scales_nbytes),
                                dtype=np.float32)
            codes2 = np.frombuffer(f.pread(t.offset, t.nbytes), dtype=np.int8)
            f.close()
            self.assertTrue(np.array_equal(got, a))
            back = dequant(codes2, scb[:scb.size // 2], scb[scb.size // 2:],
                           b.shape, 64)
            self.assertLess(max_abs_error(b, back), 0.02)
        finally:
            shutil.rmtree(tmp)


class TestRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        P, cfg, tok, _ = train(8, 2, 16, 3e-3, dict(CFG), seed=0, corpus=CORPUS,
                               verbose=False)
        cls.prefix = os.path.join(cls.tmp, "tiny")
        cls.path, _ = export(P, cfg, tok, cls.prefix)
        cls.tok_path = cls.prefix + ".tok.json"
        Pd, cfgd, tokd, _ = train(8, 2, 16, 3e-3, dict(DRAFT), seed=0,
                                  corpus=CORPUS, verbose=False, tokenizer=tok)
        cls.draft_path, _ = export(Pd, cfgd, tokd, os.path.join(cls.tmp, "draft"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_stream_matches_resident(self):
        a = Engine(self.path, self.tok_path, None, stream=False)
        b = Engine(self.path, self.tok_path, None, stream=True)
        ids = [1, 2, 3, 4]
        la, _ = a.forward(ids)
        lb, _ = b.forward(ids)
        self.assertLess(float(np.abs(la - lb).max()), 1e-4)
        rep = b.store.report()
        self.assertGreater(rep["ssd_bytes"], 0)
        self.assertGreater(rep["preads"], 0)

    def test_tiered_decode_path(self):
        eng = Engine(self.path, self.tok_path, None, stream=True)
        _, st = eng.generate(PROMPT, max_new=10, temperature=0.0)
        self.assertEqual(st["new_tokens"], 10)
        self.assertGreater(st["store"]["ssd_bytes"], 0)
        self.assertGreater(st["target_forwards"], 1)

    def test_kv_truncate(self):
        a = Engine(self.path, self.tok_path, None, stream=False)
        _, kv = a.forward([1, 2, 3, 4, 5])
        self.assertEqual(kv_len(kv), 5)
        kv_truncate(kv, 3)
        self.assertEqual(kv_len(kv), 3)

    def test_spec_equivalence_under_argmax(self):
        eng = Engine(self.path, self.tok_path, self.draft_path, stream=False)
        text_g, g = eng.generate(PROMPT, max_new=16, temperature=0.0)
        text_s, s = eng.generate(PROMPT, max_new=16, temperature=0.0, spec_k=3)
        self.assertEqual(g["mode"], "plain")
        self.assertEqual(s["mode"], "spec")
        self.assertEqual(text_g, text_s,
                         "speculative decoding must be exact under argmax")
        self.assertEqual(g["new_tokens"], s["new_tokens"])
        self.assertGreater(s["drafted"], 0)
        self.assertLessEqual(s["accept_rate"], 1.0)
        self.assertGreaterEqual(s["bonus"], 0)

    def test_spec_reduces_target_forwards(self):
        eng = Engine(self.path, self.tok_path, self.draft_path, stream=False)
        _, g = eng.generate(PROMPT, max_new=24, temperature=0.0)
        _, s = eng.generate(PROMPT, max_new=24, temperature=0.0, spec_k=4)
        self.assertLessEqual(s["target_forwards"], g["target_forwards"])


if __name__ == "__main__":
    unittest.main()