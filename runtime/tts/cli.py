"""Text -> speech.  python -m runtime.tts.cli "你好，世界" --lang zh -o out.wav [--speed 1.0]"""
from __future__ import annotations

import argparse
import sys
import time

from .piper import REGISTRY, PiperTTS, save_wav


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m runtime.tts.cli", description="piper VITS text-to-speech")
    ap.add_argument("text", nargs="?", help="text to speak (or - to read stdin)")
    ap.add_argument("--lang", default="zh", choices=sorted(REGISTRY))
    ap.add_argument("--voice", default=None, help="explicit .onnx voice path")
    ap.add_argument("-o", "--out", default="tts.wav")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=None)
    ap.add_argument("--noise-w", type=float, default=None)
    a = ap.parse_args(argv)
    if not a.text:
        ap.print_help(); return 1
    text = sys.stdin.read() if a.text == "-" else a.text
    t = time.time()
    v = PiperTTS(a.lang, a.voice)
    y, sr = v.synthesize(text, speed=a.speed, noise_scale=a.noise, noise_w=a.noise_w)
    save_wav(a.out, y, sr)
    dur = len(y) / sr
    print(f"{a.out}: {dur:.2f}s audio @ {sr} Hz, rtf {((time.time() - t) / max(dur, 1e-9)):.3f}, gen {time.time() - t:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
