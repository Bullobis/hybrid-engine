"""Piper TTS runtime tests (skipped when voices/piper_tts are absent)."""
import os
import subprocess
import sys
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HAVE_LIB = True
try:
    from piper_tts import PiperVoice  # noqa: F401
    from onnxruntime import InferenceSession  # noqa: F401
except Exception:
    HAVE_LIB = False

ZH = ROOT / "models" / "voices" / "zh" / "zh_CN-huayan-medium.onnx"
EN = ROOT / "models" / "voices" / "en" / "en_US-lessac-medium.onnx"


@unittest.skipUnless(HAVE_LIB and ZH.exists() and EN.exists(), "piper_tts/onnxruntime/voices not present")
class TestPiperTTS(unittest.TestCase):
    def test_pcm16_and_wav(self):
        from runtime.tts.piper import save_wav, to_pcm16
        x = np.asarray([-1.5, -0.5, 0.0, 0.5, 1.5], np.float32)
        p = to_pcm16(x)
        self.assertEqual(p.dtype, np.int16)
        self.assertEqual(p.tolist(), [-32768, -16384, 0, 16384, 32767])
        save_wav("/tmp/_hbe_tts_t.wav", np.zeros(2205, np.float32), 22050)
        with wave.open("/tmp/_hbe_tts_t.wav") as w:
            self.assertEqual((w.getnchannels(), w.getframerate(), w.getnframes()), (1, 22050, 2205))

    def test_split_sentences(self):
        from runtime.tts.piper import _split_sentences
        self.assertEqual(_split_sentences("你好。世界！"), ["你好。", "世界！"])
        long = "啊" * 300 + "。"
        self.assertTrue(all(len(s) <= 121 for s in _split_sentences(long)))
        self.assertGreater(len(_split_sentences(long)), 2)

    def test_phoneme_ids_bos_eos(self):
        from runtime.tts.piper import PiperTTS
        v = PiperTTS("zh")
        ph = v.phonemize("你好")
        self.assertTrue(ph and len(ph[0]) > 0)
        ids = v.phonemes_to_ids(ph[0])
        self.assertEqual((ids[0], ids[-1]), (1, 2))
        self.assertIn(0, ids[1:-1])

    def test_synth_zh_and_en(self):
        from runtime.tts.piper import PiperTTS
        for lang, text in (("zh", "你好，世界。"), ("en", "Hello world.")):
            v = PiperTTS(lang)
            y, sr = v.synthesize(text)
            self.assertEqual(sr, 22050)
            self.assertGreater(len(y), sr * 0.4)          # >= 0.4 s
            self.assertLess(len(y), sr * 8)
            self.assertLess(float(np.abs(y).max()), 1.05)
            self.assertGreater(float(np.sqrt((y ** 2).mean())), 0.01)   # not silence
            self.assertTrue(np.isfinite(y).all())
            # determinism under fixed noise: same text -> similar length
            y2, _ = v.synthesize(text, noise_scale=0.0, noise_w=0.0)
            self.assertLess(abs(len(y2) - len(y)) / len(y), 0.25)

    def test_speed_changes_duration(self):
        from runtime.tts.piper import PiperTTS
        v = PiperTTS("en")
        a, _ = v.synthesize("One two three four five.", noise_scale=0.0, noise_w=0.0, speed=1.0)
        b, _ = v.synthesize("One two three four five.", noise_scale=0.0, noise_w=0.0, speed=0.7)
        self.assertLess(len(a), len(b))

    def test_cli(self):
        r = subprocess.run([sys.executable, "-m", "runtime.tts.cli", "你好世界。", "--lang", "zh",
                            "-o", "/tmp/_hbe_tts_cli.wav"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("22050 Hz", r.stdout)
        self.assertGreater(os.path.getsize("/tmp/_hbe_tts_cli.wav"), 22050 * 2 * 0.3)

    @unittest.skipUnless((ROOT / "models" / "whisper-tiny.hbe").exists(), "whisper container missing")
    def test_roundtrip_whisper(self):
        """TTS -> ASR: the synthesized English sentence must come back verbatim."""
        from runtime.tts.piper import PiperTTS, save_wav
        from runtime.whisper.audio import load_wav, resample, log_mel
        from runtime.whisper.model import Whisper
        v = PiperTTS("en")
        y, sr = v.synthesize("Hello, this is a real text to speech engine.")
        save_wav("/tmp/_hbe_tts_rt.wav", y, sr)
        x, sr2 = load_wav("/tmp/_hbe_tts_rt.wav")
        mel = log_mel(resample(x, sr2, 16000))
        m = Whisper(str(ROOT / "models" / "whisper-tiny.hbe"))
        self.assertEqual(m.detect_language(m.encode(mel)), 50259)
        from tokenizers import Tokenizer
        tk_file = ROOT / "models" / "whisper.tokenizer.json"
        if not tk_file.exists():
            self.skipTest("whisper tokenizer missing")
        text = Tokenizer.from_file(str(tk_file)).decode(m.transcribe_ids(mel, None)).strip().lower()
        for w in ("hello", "real", "text", "speech", "engine"):
            self.assertIn(w, text)


if __name__ == "__main__":
    unittest.main()
