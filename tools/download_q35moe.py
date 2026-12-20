#!/usr/bin/env python3
"""Resumable parallel downloader for a Hugging Face repo directory (e.g. the 14-shard
Qwen3.5-35B-A3B-GPTQ-Int4 checkpoint, 24.5 GB).

Standard library only. Each file is fetched into ``<name>.part`` with HTTP Range
resume, verified against the size reported by the Hub API, then atomically renamed.
Already-complete files are skipped, so re-running after an interruption resumes.

    python3 -m tools.download_q35moe --dest /path/to/qwen35moe
    python3 -m tools.download_q35moe --dest ... --repo Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 --list
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
import urllib.parse
import urllib.request

DEFAULT_REPO = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
DEFAULT_ENDPOINT = "https://hf-mirror.com"
# files that are not needed for text inference
SKIP_SUFFIX = (".bin", ".pt", ".pth", ".onnx", ".msgpack", ".h5", ".tflite")

_print_lock = threading.Lock()


def log(*a):
    with _print_lock:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def list_repo(repo: str, endpoint: str) -> list[tuple[str, int]]:
    """Return [(filename, size)] for every file in the repo."""
    url = f"{endpoint}/api/models/{repo}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        info = json.load(r)
    out = []
    for s in info.get("siblings", []):
        nm = s["rfilename"]
        size = s.get("size")
        lfs = s.get("lfs") or {}
        if not size and "size" in lfs:
            size = lfs["size"]
        out.append((nm, int(size or 0)))
    return out


def fetch_file(endpoint: str, repo: str, dest: str, nm: str, want: int, attempts: int = 80) -> bool:
    fn = os.path.join(dest, nm)
    part = fn + ".part"
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    if os.path.exists(fn) and (want == 0 or os.path.getsize(fn) == want):
        return True
    url = f"{endpoint}/{repo}/resolve/main/{urllib.parse.quote(nm)}"
    for attempt in range(attempts):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > want > 0:                       # corrupt oversized part: restart
            os.remove(part)
            have = 0
        if want and have == want:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status not in (200, 206):
                    raise RuntimeError(f"http {r.status}")
                if r.status == 200 and have:      # server ignored Range: start over
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
        except Exception as e:                    # noqa: BLE001 - retry on any network error
            got = os.path.getsize(part) if os.path.exists(part) else 0
            log(f"retry {nm} attempt={attempt} have={got} err={e!r}")
            time.sleep(min(2 + attempt, 10))
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have and (want == 0 or have == want):
        os.replace(part, fn)
        return True
    log(f"FAILED {nm} size={have} want={want}")
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", DEFAULT_ENDPOINT))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--list", action="store_true", help="only print the file list and exit")
    args = ap.parse_args(argv)

    files = list_repo(args.repo, args.endpoint)
    files = [(nm, sz) for nm, sz in files
             if "/" not in nm and not nm.startswith(".") and not nm.endswith(SKIP_SUFFIX)]
    total = sum(sz for _, sz in files) / 1e9
    log(f"{args.repo}: {len(files)} files, {total:.1f} GB -> {args.dest}")
    if args.list:
        for nm, sz in files:
            print(f"{sz:>14d}  {nm}")
        return 0
    os.makedirs(args.dest, exist_ok=True)
    q: queue.Queue = queue.Queue()
    for item in files:
        q.put(item)
    ok = []

    def worker():
        while True:
            try:
                nm, sz = q.get_nowait()
            except queue.Empty:
                return
            t0 = time.time()
            good = fetch_file(args.endpoint, args.repo, args.dest, nm, sz)
            ok.append(good)
            if good:
                got = os.path.getsize(os.path.join(args.dest, nm))
                dt = max(time.time() - t0, 1e-3)
                log(f"done {nm} {got / 1e9:.2f} GB {dt:.0f}s {got / dt / 1e6:.0f} MB/s")

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if all(ok) and len(ok) == len(files):
        log("ALLDONE")
        return 0
    log(f"INCOMPLETE {sum(ok)}/{len(files)}")
    return 1


if __name__ == "__main__":
    sys.exit(main())