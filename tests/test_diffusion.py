"""Diffusion (sd-turbo) runtime tests.

Pure-numpy tests always run.  Model-level tests run only when `models/sd-turbo`
(fp16 safetensors) is present; references were produced with diffusers fp32/fp16
torch on CPU (see tests/data/sd_turbo_ref.npz).
"""
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "models" / "sd-turbo"
REF = np.load(Path(__file__).resolve().parent / "data" / "sd_turbo_ref.npz")
HAVE_MODEL = (MODEL / "unet/diffusion_pytorch_model.fp16.safetensors").exists()


def cos(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


class TestNN(unittest.TestCase):
    def test_conv2d_matches_naive(self):
        from runtime.diffusion.nn import conv2d
        rng = np.random.default_rng(0)
        x = rng.standard_normal((7, 9, 3)).astype(np.float32)
        w = rng.standard_normal((4, 3, 3, 3)).astype(np.float32)      # (out, in, kh, kw)
        b = rng.standard_normal(4).astype(np.float32)
        y = conv2d(x, w, b, stride=1, pad=1)
        self.assertEqual(y.shape, (7, 9, 4))
        # naive reference
        xp = np.pad(x, ((1, 1), (1, 1), (0, 0)))
        ref = np.zeros((7, 9, 4), np.float32)
        for oy in range(7):
            for ox in range(9):
                patch = xp[oy:oy + 3, ox:ox + 3].reshape(-1)
                for oc in range(4):
                    ref[oy, ox, oc] = patch @ w[oc].transpose(1, 2, 0).reshape(-1) + b[oc]
        self.assertLess(np.abs(y - ref).max(), 1e-3)

    def test_conv2d_stride2_sym_pad(self):
        from runtime.diffusion.nn import conv2d
        rng = np.random.default_rng(1)
        x = rng.standard_normal((8, 8, 4)).astype(np.float32)
        w = rng.standard_normal((4, 4, 3, 3)).astype(np.float32)
        b = np.zeros(4, np.float32)
        y = conv2d(x, w, b, stride=2, pad=1)
        self.assertEqual(y.shape, (4, 4, 4))
        xp = np.pad(x, ((1, 1), (1, 1), (0, 0)))
        ref = np.zeros((4, 4, 4), np.float32)
        for oy in range(4):
            for ox in range(4):
                ref[oy, ox] = xp[oy * 2:oy * 2 + 3, ox * 2:ox * 2 + 3].reshape(-1) @ w.transpose(0, 2, 3, 1).reshape(4, -1).T
        self.assertLess(np.abs(y - ref).max(), 1e-3)

    def test_activations_stable(self):
        import warnings
        from runtime.diffusion.nn import silu, gelu_erf, gelu_tanh
        x = np.asarray([-1e4, -50.0, -1.0, 0.0, 1.0, 50.0, 1e4], np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            y = silu(x)
        self.assertTrue(np.isfinite(y).all())
        self.assertLess(abs(float(y[0])), 1e-20)            # no overflow / nan at x=-1e4
        self.assertAlmostEqual(float(y[6]), 1e4, places=1)
        self.assertLess(np.abs(gelu_erf(x) - gelu_tanh(x)).max(), 1e-3)

    def test_group_norm_and_upsample(self):
        from runtime.diffusion.nn import group_norm, upsample_nearest2x
        rng = np.random.default_rng(2)
        x = rng.standard_normal((4, 4, 8)).astype(np.float32)
        w = np.ones(8, np.float32)
        b = np.zeros(8, np.float32)
        y = group_norm(x, w, b, groups=4)
        g = y.reshape(4, 4, 4, 2)
        self.assertLess(np.abs(g.mean(axis=(0, 1, 3))).max(), 1e-5)
        self.assertLess(np.abs(g.std(axis=(0, 1, 3)) - 1).max(), 1e-4)
        u = upsample_nearest2x(x)
        self.assertTrue(np.array_equal(u[2:4, 4:6], np.repeat(np.repeat(x, 2, 0), 2, 1)[2:4, 4:6]))


class TestScheduler(unittest.TestCase):
    def test_timesteps_and_sigmas(self):
        from runtime.diffusion.scheduler import EulerDiscrete
        sch = EulerDiscrete()
        sch.set_timesteps(2)
        self.assertEqual(sch.timesteps.tolist(), [999, 499])
        self.assertEqual(len(sch.sigmas), 3)
        self.assertAlmostEqual(float(sch.sigmas[0]), 14.614641, places=4)
        self.assertAlmostEqual(float(sch.sigmas[1]), 1.6128862, places=4)
        self.assertEqual(float(sch.sigmas[-1]), 0.0)
        sch.set_timesteps(4)
        self.assertEqual(sch.timesteps.tolist(), [999, 749, 499, 249])

    def test_step_is_euler(self):
        from runtime.diffusion.scheduler import EulerDiscrete
        sch = EulerDiscrete()
        sch.set_timesteps(2)
        rng = np.random.default_rng(0)
        x = rng.standard_normal((8, 8, 4)).astype(np.float32)
        eps = rng.standard_normal((8, 8, 4)).astype(np.float32)
        out = sch.step(eps, 0, x)
        exp = x + eps * (sch.sigmas[1] - sch.sigmas[0])
        self.assertLess(np.abs(out - exp).max(), 1e-4)


@unittest.skipUnless(HAVE_MODEL, "models/sd-turbo fp16 weights not present")
class TestSDTurboModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from runtime.diffusion.clip import CLIPText, CLIPTokenizer
        from runtime.diffusion.st import SafeT
        from runtime.diffusion.unet import UNet
        from runtime.diffusion.vae import VAEDecoder
        cls.tok = CLIPTokenizer(MODEL)
        cls.clip = CLIPText(SafeT(str(MODEL / "text_encoder/model.fp16.safetensors")))
        cls.unet = UNet(SafeT(str(MODEL / "unet/diffusion_pytorch_model.fp16.safetensors")))
        cls.vae = VAEDecoder(SafeT(str(MODEL / "vae/diffusion_pytorch_model.fp16.safetensors")))

    def test_tokenizer(self):
        ids = self.tok.encode("a red circle and a blue square on a white background")
        self.assertEqual(ids, REF["ids"].tolist())

    def test_clip_last_hidden_state(self):
        ehs = self.clip.encode(REF["ids"].tolist())
        self.assertEqual(ehs.shape, (77, 1024))
        self.assertGreater(cos(ehs, REF["ehs"]), 0.9999)
        self.assertAlmostEqual(float(ehs.std()), 1.02, places=2)      # final-LN output, NOT hidden_states[-2] (0.76)

    def test_unet_eps_matches_torch(self):
        from runtime.diffusion.scheduler import EulerDiscrete
        lat = REF["latent0"][0].transpose(1, 2, 0).astype(np.float32)   # NCHW -> HWC, sigma-scaled noise (std ~14.6)
        sch = EulerDiscrete()
        sch.set_timesteps(2)
        lat = sch.scale_model_input(lat, 0)                             # model input = lat / sqrt(sigma^2 + 1) (std ~1)
        eps = self.unet.forward(lat, 999.0, REF["ehs"].astype(np.float32))
        self.assertGreater(cos(eps, REF["eps0"][0].transpose(1, 2, 0)), 0.999)
        self.assertLess(abs(float(eps.std()) - float(REF["eps0"].std())), 0.01)

    def test_two_step_loop_matches_torch(self):
        from runtime.diffusion.scheduler import EulerDiscrete
        sch = EulerDiscrete()
        sch.set_timesteps(2)
        ehs = REF["ehs"].astype(np.float32)
        lat = REF["latent0"][0].transpose(1, 2, 0).astype(np.float32).copy()
        for i in range(2):
            inp = sch.scale_model_input(lat, i)
            eps = self.unet.forward(inp, float(sch.timesteps[i]), ehs)
            lat = sch.step(eps, i, lat)
        self.assertGreater(cos(lat, REF["lat_final"][0].transpose(1, 2, 0)), 0.999)

    def test_vae_decoder_matches_torch(self):
        raw = REF["vae_in"][0].transpose(1, 2, 0).astype(np.float32)     # raw latent (not yet divided by scaling factor)
        out = self.vae.decode(raw * np.float32(0.18215))
        ref = np.clip(REF["vae_out"][0].transpose(1, 2, 0).astype(np.float32) * 0.5 + 0.5, 0, 1)
        self.assertEqual(out.shape, (512, 512, 3))
        self.assertLess(np.abs(out - ref).max(), 2e-3)
        self.assertLess(np.abs(out - ref).mean(), 1e-4)

    def test_cli_help(self):
        r = subprocess.run([sys.executable, "-m", "runtime.diffusion.cli", "--help"], cwd=ROOT,
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0)
        self.assertIn("--steps", r.stdout)


if __name__ == "__main__":
    unittest.main()