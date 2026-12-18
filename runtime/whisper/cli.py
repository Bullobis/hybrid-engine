"""Speech -> text.  `python -m runtime.whisper.cli AUDIO [--lang zh|en|...] [--model PATH] [--json]`"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ..q35.container import Q35File
from .model import Whisper, load_mel

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "models" / "whisper-tiny.hbe"


def lang_id(name: str, model: str = str(DEFAULT)) -> int:
    """`zh` / `<|zh|>` -> token id via the container's lang_to_id map."""
    return _lookup(name.strip().strip("<>|"), model)


def _lookup(name: str, model: str = str(DEFAULT)) -> int:
    c = Q35File(model).config
    m = c.get("lang_to_id") or {}
    key = f"<|{name}|>"
    if key in m:
        return int(m[key])
    # small built-in map for the common cases if a container omits lang_to_id
    fixed = {"en": 50259, "zh": 50260, "ja": 50266, "ko": 50264, "de": 50261, "fr": 50265, "es": 50262, "ru": 50263}
    if name in fixed:
        return fixed[name]
    raise SystemExit(f"unknown language {name!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m runtime.whisper.cli", description="Whisper ASR on the HBQ3 runtime")
    ap.add_argument("audio", nargs="?", help="wav / flac / ogg file")
    ap.add_argument("--model", default=str(DEFAULT))
    ap.add_argument("--lang", default=None, help="en/zh/ja/... (default: auto-detect)")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if not a.audio:
        ap.print_help(); return 1
    t0 = time.time()
    m = Whisper(a.model)
    mel = load_mel(a.audio, a.max_seconds)
    lid = lang_id(a.lang) if a.lang else None
    ids = m.transcribe_ids(mel, lid, max_new=a.max_new)
    dt = time.time() - t0
    from tokenizers import Tokenizer
    tk_path = Path(a.model).with_suffix("").with_suffix(".tokenizer.json")
    text = None
    for cand in (Path(a.model).parent / "whisper.tokenizer.json", Path(a.model).parent / "whisper-tiny.tokenizer.json"):
        if cand.exists(): tk_path = cand; break
    if tk_path.exists():
        text = Tokenizer.from_file(str(tk_path)).decode(ids).strip()
    if a.json:
        print(json.dumps({"text": text, "tokens": ids, "seconds": round(dt, 2), "lang": lid}, ensure_ascii=False))
    else:
        print(text if text is not None else ids)
        print(f"[{len(ids)} tokens, {dt:.2f}s]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
