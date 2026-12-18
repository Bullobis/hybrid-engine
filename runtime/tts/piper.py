"""Text -> speech with piper VITS voices (zh_CN-huayan-medium, en_US-lessac-medium).

Pipeline:  text -> espeak-ng IPA phonemes (piper_tts) -> phoneme ids (voice .onnx.json
`phoneme_id_map`) -> VITS single-speaker ONNX graph (onnxruntime CPU) -> float32 PCM
at the voice's sample rate -> 16-bit WAV written by `runtime.whisper.audio.save_wav`.

The ONNX graph takes `input` (1, N) int64 phoneme ids, `input_lengths` (1,) int64 and
`scales` (3,) float32 = [noise_scale, length_scale, noise_w]; it returns (1, 1, 1, T)
audio.  `length_scale` > 1 slows speech; `noise_scale` / `noise_w` control prosody.

Voices live in `models/voices/<name>/<name>.onnx` (+ `.onnx.json`); `python -m
runtime.tts.download` fetches them from rhasspy/piper-voices via hf-mirror.com.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VOICES = Path(os.environ.get("HBE_VOICES", ROOT / "models" / "voices"))

# registry: short name -> (repo path inside rhasspy/piper-voices, sample rate, espeak voice)
REGISTRY = {
    "zh": ("zh/zh_CN/huayan/medium/zh_CN-huayan-medium", 22050, "cmn"),
    "en": ("en/en_US/lessac/medium/en_US-lessac-medium", 22050, "en-us"),
}

_SENT = re.compile(r"([^。！？!?；;\n]+[。！？!?；;\n]?)")


def voice_paths(lang: str) -> tuple[Path, Path]:
    sub = REGISTRY[lang][0]
    name = Path(sub).name
    d = VOICES / lang
    return d / f"{name}.onnx", d / f"{name}.onnx.json"


class PiperTTS:
    def __init__(self, lang: str = "zh", voice: str | None = None):
        if voice:                                  # explicit .onnx path
            self.onnx = Path(voice)
            self.cfg_path = self.onnx.with_suffix(".onnx.json")
        else:
            self.onnx, self.cfg_path = voice_paths(lang)
        if not self.onnx.exists():
            raise FileNotFoundError(
                f"voice not found: {self.onnx}\nrun: python -m runtime.tts.download {lang}")
        self.cfg = json.loads(self.cfg_path.read_text())
        self.id_map: dict[str, list[int]] = self.cfg["phoneme_id_map"]
        self.sr = int(self.cfg["audio"]["sample_rate"])
        self.default_scales = (
            float(self.cfg["inference"].get("noise_scale", 0.667)),
            float(self.cfg["inference"].get("length_scale", 1.0)),
            float(self.cfg["inference"].get("noise_w", 0.8)),
        )
        self.espeak_voice = self.cfg["espeak"]["voice"]
        self._sess = None
        self._pv = None

    # ------------------------------------------------------------ lazily load heavy bits
    @property
    def sess(self):
        if self._sess is None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, os.cpu_count() or 1)
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(str(self.onnx), sess_options=so,
                                              providers=["CPUExecutionProvider"])
        return self._sess

    def _piper_voice(self):
        """piper_tts voice object used only for espeak-ng phonemization."""
        if self._pv is None:
            from piper_tts import PiperVoice
            self._pv = PiperVoice.load(str(self.onnx), str(self.cfg_path))
        return self._pv

    # ------------------------------------------------------------ text -> ids
    def phonemize(self, text: str) -> list[list[str]]:
        return [p for p in self._piper_voice().phonemize(text) if p]

    def phonemes_to_ids(self, phonemes: list[str]) -> list[int]:
        ids = [1]                                     # "^" BOS
        for ph in phonemes:
            if ph not in self.id_map:
                continue
            ids.extend(self.id_map[ph])
            ids.append(0)                             # "_" separator between phonemes
        ids.append(2)                                 # "$" EOS
        return ids

    # ------------------------------------------------------------ inference
    def synthesize(self, text: str, *, speed: float = 1.0, noise_scale: float | None = None,
                   noise_w: float | None = None) -> tuple[np.ndarray, int]:
        """Returns (float32 mono samples, sample_rate).  speed < 1 = faster."""
        ns, ls, nw = self.default_scales
        scales = np.asarray([ns if noise_scale is None else noise_scale,
                             ls / max(speed, 1e-3),
                             nw if noise_w is None else noise_w], dtype=np.float32)
        chunks = []
        for sent in _split_sentences(text):
            for phon in self.phonemize(sent):
                ids = self.phonemes_to_ids(phon)
                if len(ids) <= 3:
                    continue
                feed = {"input": np.asarray([ids], dtype=np.int64),
                        "input_lengths": np.asarray([len(ids)], dtype=np.int64),
                        "scales": scales}
                y = self.sess.run(None, feed)[0]
                chunks.append(np.asarray(y, dtype=np.float32).reshape(-1))
                chunks.append(np.zeros(int(self.sr * 0.08), dtype=np.float32))   # 80 ms pause
        if not chunks:
            return np.zeros(0, np.float32), self.sr
        return np.concatenate(chunks), self.sr


def _split_sentences(text: str) -> list[str]:
    out = []
    for m in _SENT.finditer(text.replace("\n", "。") if any(ord(c) > 0x2E80 for c in text) else text):
        s = m.group(1).strip()
        if not s:
            continue
        # espeak handles ~200 chars well; split very long sentences on commas
        while len(s) > 120:
            k = max(s.rfind("，", 0, 120), s.rfind(",", 0, 120), 80)
            out.append(s[: k + 1]); s = s[k + 1:].strip()
        if s:
            out.append(s)
    return out


def to_pcm16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x * 32767.0), -32768, 32767).astype(np.int16)


def save_wav(path: str | Path, x: np.ndarray, sr: int) -> None:
    import wave
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(to_pcm16(x).tobytes())