#!/usr/bin/env python3
"""Resumable parallel downloader for Hugging Face repos served through hf-mirror.

Extends the v1.6 downloader with (a) a browser User-Agent (hf-mirror rejects the
default urllib agent with 403), (b) sub-directory files (``tokenizer-compat/``),
and (c) intra-file range chunks so one 3.8 GB shard can use several connections.

    python3 -m tools.download_qwen4 --repo palmfuture/Qwen4-35B-A3B-GPTQ-Int4 \
        --dest /home/user/hbe_work/qwen4moe --workers 8 --chunks 4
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

DEFAULT_ENDPOINT = "https://hf-mirror.com"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) hbe-downloader/1.7"}
SKIP_SUFFIX = (".bin", ".pt", ".pth", ".onnx", ".msgpack", ".h5", ".tflite", ".gguf")
_print_lock = threading.Lock()


def log(*a):
    with _print_lock:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def list_repo(repo: str, endpoint: str) -> list[tuple[str, int]]:
    url = f"{endpoint}/api/models/{repo}?blobs=true"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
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


def _download_range(url: str, start: int, end: int, path: str, attempts: int = 60) -> None:
    """Fetch bytes [start, end] (inclusive) into `path` (a .partN file)."""
    want = end - start + 1
    for attempt in range(attempts):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have > want:
            os.remove(path)
            have = 0
        if have == want:
            return
        req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status not in (200, 206):
                    raise RuntimeError(f"http {r.status}")
                if r.status == 200 and (start + have) > 0:   # server ignored Range: restart piece
                    have = 0
                with open(path, "ab" if have else "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
        except Exception as e:  # noqa: BLE001 - retry on any network error
            got = os.path.getsize(path) if os.path.exists(path) else 0
            log(f"retry range {start}-{end} attempt={attempt} have={got}/{want} err={e!r}")
            time.sleep(min(2 + attempt, 10))
    if os.path.getsize(path) != want:
        raise RuntimeError(f"incomplete range {start}-{end}: {os.path.getsize(path)}/{want}")


def fetch_file(endpoint: str, repo: str, dest: str, nm: str, want: int, chunks: int = 1,
               chunk_threads: int = 1) -> bool:
    fn = os.path.join(dest, nm)
    part = fn + ".part"
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    if os.path.exists(fn) and (want == 0 or os.path.getsize(fn) == want):
        return True
    url = f"{endpoint}/{repo}/resolve/main/{urllib.parse.quote(nm)}"
    if chunks <= 1 or want < (64 << 20):
        ok = _single(url, part, want)
    else:
        step = (want + chunks - 1) // chunks
        bounds = [(i * step, min(want, (i + 1) * step) - 1) for i in range(chunks)]
        errs = []

        def run(i, a, b):
            try:
                _download_range(url, a, b, f"{part}.{i}")
            except Exception as e:  # noqa: BLE001
                errs.append(e)

        ts = [threading.Thread(target=run, args=(i, a, b)) for i, (a, b) in enumerate(bounds)]
        if len(ts) <= chunk_threads:
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        else:  # process chunk groups sequentially
            for j in range(0, len(ts), chunk_threads):
                grp = ts[j:j + chunk_threads]
                for t in grp:
                    t.start()
                for t in grp:
                    t.join()
        if errs:
            log(f"FAILED {nm} err={errs[0]!r}")
            return False
        with open(part, "wb") as out:
            for i in range(len(bounds)):
                pi = f"{part}.{i}"
                with open(pi, "rb") as f:
                    while True:
                        b = f.read(1 << 22)
                        if not b:
                            break
                        out.write(b)
                os.remove(pi)
        ok = (want == 0 or os.path.getsize(part) == want)
    if ok:
        if want and os.path.getsize(part) != want:
            ok = False
        else:
            os.replace(part, fn)
            return True
    if os.path.exists(part):
        os.remove(part)
    return False


def _single(url: str, part: str, want: int, attempts: int = 80) -> bool:
    for attempt in range(attempts):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > want > 0:
            os.remove(part)
            have = 0
        if want and have == want:
            break
        req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status not in (200, 206):
                    raise RuntimeError(f"http {r.status}")
                if r.status == 200 and have:
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
        except Exception as e:  # noqa: BLE001
            got = os.path.getsize(part) if os.path.exists(part) else 0
            log(f"retry {os.path.basename(part)} attempt={attempt} have={got} err={e!r}")
            time.sleep(min(2 + attempt, 10))
    have = os.path.getsize(part) if os.path.exists(part) else 0
    return bool(have) and (want == 0 or have == want)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", DEFAULT_ENDPOINT))
    ap.add_argument("--workers", type=int, default=4, help="files downloaded concurrently")
    ap.add_argument("--chunks", type=int, default=1, help="range chunks per large file")
    ap.add_argument("--chunk-threads", type=int, default=2, help="concurrent range chunks")
    ap.add_argument("--include", default="", help="only files containing this substring")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    files = list_repo(args.repo, args.endpoint)
    skip_dirs = ("evaluation/", "gguf/", ".git")
    files = [(nm, sz) for nm, sz in files
             if not nm.startswith(skip_dirs) and not nm.startswith(".") and not nm.endswith(SKIP_SUFFIX)
             and (not args.include or args.include in nm)]
    total = sum(sz for _, sz in files) / 1e9
    log(f"{args.repo}: {len(files)} files, {total:.2f} GB -> {args.dest}")
    if args.list:
        for nm, sz in files:
            print(f"{sz:>14d}  {nm}")
        return 0
    os.makedirs(args.dest, exist_ok=True)
    q: queue.Queue = queue.Queue()
    for item in sorted(files, key=lambda x: -x[1]):   # big first
        q.put(item)
    ok, failed = [], []

    def worker():
        while True:
            try:
                nm, sz = q.get_nowait()
            except queue.Empty:
                return
            t0 = time.time()
            good = fetch_file(args.endpoint, args.repo, args.dest, nm, sz, args.chunks, args.chunk_threads)
            (ok if good else failed).append(nm)
            dt = time.time() - t0
            if good:
                log(f"ok {nm} {sz / 1e9:.2f}GB {dt:.0f}s {sz / 1e6 / max(dt, 1e-3):.1f}MB/s")

    ts = [threading.Thread(target=worker) for _ in range(max(1, args.workers))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log(f"done: {len(ok)} ok, {len(failed)} failed")
    for nm in failed:
        log("FAILED", nm)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())