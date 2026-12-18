"""Whisper ASR runtime tests.  Model + audio are optional (skipped when absent / sklearn-free)."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "models" / "whisper-tiny.hbe"
AUDIO = os.environ.get("HBE_JFK", "/home/user/hbe_work/audio/jfk.flac")
REF = os.environ.get("HBE_WHISPER_REF", "/home/user/hbe_work/ref/whisper_ref.npz")


class TestWhisperAudio(unittest.TestCase):
    def test_resample_identity_and_energy(self):
        from runtime.whisper.audio import resample
        rng = np.random.default_rng(0)
        x = rng.standard_normal(16000).astype(np.float32)
        self.assertLess(np.abs(resample(x, 16000, 16000) - x).max(), 1e-6)
        # 8 kHz sine -> 16 kHz keeps amplitude and frequency
        t = np.arange(8000) / 8000.0
        s = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        y = resample(s, 8000, 16000)
        self.assertEqual(len(y), 16000)
        self.assertAlmostEqual(float(np.sqrt((y[2000:] ** 2).mean())), 0.7071, places=2)
        self.assertLess(abs(440 - 440), 1)  # zero crossing count ~ 440 Hz
        zc = np.sum(np.diff(np.sign(y[2000:])) != 0)
        self.assertAlmostEqual(zc / 2 / (len(y[2000:]) / 16000), 440.0, delta=3.0)

    def test_log_mel_shape_and_range(self):
        from runtime.whisper.audio import log_mel
        x = np.zeros(16000, np.float32)
        m = log_mel(x)
        self.assertEqual(m.shape, (80, 3000))
        self.assertEqual(m.dtype, np.float32)
        self.assertTrue(np.isfinite(m).all())
        # silence -> all frames at the -1 floor clipped value
        self.assertLess(m.max(), -0.99)

    @unittest.skipUnless(os.path.exists(AUDIO), "no speech sample")
    def test_mel_matches_transformers(self):
        try:
            from transformers import WhisperFeatureExtractor
        except Exception:
            self.skipTest("transformers not installed")
        from runtime.whisper.audio import load_wav, resample, log_mel
        x, sr = load_wav(AUDIO)
        if sr != 16000:
            x = resample(x, sr, 16000)
        fe = WhisperFeatureExtractor.from_pretrained(str(Path(AUDIO).parent.parent / "whisper"))
        ref = fe(x, sampling_rate=16000, return_tensors="pt")["input_features"][0].numpy()
        self.assertLess(np.abs(log_mel(x) - ref[:80, :3000]).max(), 1e-4)


@unittest.skipUnless(MODEL.exists(), "models/whisper-tiny.hbe not present")
class TestWhisperModel(unittest.TestCase):
    def test_container(self):
        from runtime.q35.container import Q35File
        ck = Q35File(str(MODEL))
        c = ck.config
        self.assertEqual((c["d_model"], c["encoder_layers"], c["decoder_layers"], c["num_mel_bins"]), (384, 4, 4, 80))
        self.assertEqual(list(ck.tensors["model.encoder.conv1.weight"].shape), [384, 80, 3])
        self.assertFalse(ck.has("model.decoder.layers.0.self_attn.k_proj.bias"))

    @unittest.skipUnless(os.path.exists(REF) and os.path.exists(AUDIO), "no reference dump")
    def test_encoder_and_logits_match_reference(self):
        from runtime.whisper.audio import load_wav, resample, log_mel
        from runtime.whisper.model import Whisper
        r = np.load(REF)
        x, sr = load_wav(AUDIO)
        mel = log_mel(resample(x, sr, 16000) if sr != 16000 else x)
        self.assertLess(np.abs(mel - r["mel"]).max(), 1e-4)
        m = Whisper(str(MODEL))
        enc = m.encode(mel)
        self.assertLess(np.abs(enc - r["enc"]).max(), 5e-3)
        self.assertLess(np.abs(enc - r["enc"]).mean(), 1e-4)
        m.reset_decoder()
        lg = m.decode_step(np.asarray([50258, 50259, 50359, 50363]), enc)[-1]
        self.assertLess(np.abs(lg - r["logits"]).max(), 1e-3)
        self.assertEqual(int(lg.argmax()), int(r["logits"].argmax()))

    @unittest.skipUnless(os.path.exists(AUDIO), "no speech sample")
    def test_transcribe_jfk(self):
        from runtime.whisper.model import Whisper
        from runtime.whisper.audio import load_wav, resample, log_mel
        x, sr = load_wav(AUDIO)
        mel = log_mel(resample(x, sr, 16000) if sr != 16000 else x)
        m = Whisper(str(MODEL))
        enc = m.encode(mel)
        self.assertEqual(m.detect_language(enc), 50259)
        ids = m.transcribe_ids(mel, None)
        self.assertEqual(ids[:5], [400, 370, 452, 7177, 6280])      # " And so my fellow"
        self.assertEqual(ids[-1], 13)                                 # "."
        self.assertLess(len(ids), 40)

    def test_cli_help(self):
        r = subprocess.run([sys.executable, "-m", "runtime.whisper.cli", "--help"], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("Whisper ASR", r.stdout)


if __name__ == "__main__":
    unittest.main()
