"""Real on-disk expert store + uncached read path.

This is the step that turns the simulator's SSD model into actual file I/O.
Layout follows the constraints read from the three upstream codebases:

  * 4 KiB aligned blocks (MFlashKV README: "NVMe: 4 KiB"; Magnitude source.rs:
    "aligns, coalesces and splits them into pieces"), one expert per aligned
    record so a router miss maps to one contiguous range.
  * A GGUF-like sidecar index with quant_bit / quant_block / scale information,
    mirroring MNN's LlmConfig::parseTieEmbeddings quant_info fields.
  * Strictly read-only streaming (Magnitude FAQ); writes happen only once at
    store creation, never during a decode session.

Read semantics:
  "uncached" = os.pread + posix_fadvise(POSIX_FADV_DONTNEED) so the page cache
  does not retain the streamed bytes (equivalent intent to Magnitude's
  CachePolicy::Uncached).  O_DIRECT is attempted first where the buffer and
  offset are aligned; Python cannot guarantee an aligned user buffer for
  os.pread, so we fall back and record that fact rather than faking it.
"""
from __future__ import annotations
import os, json, time, hashlib
from pathlib import Path
from .ssd import align

DIRECT = getattr(os, "O_DIRECT", 0)
DONTNEED = getattr(os, "POSIX_FADV_DONTNEED", 4)
NOREUSE = getattr(os, "POSIX_FADV_NOREUSE", 5) if hasattr(os, "POSIX_FADV_NOREUSE") else None


def _block(n: int) -> bytes:
    """Deterministic pseudo-random 4 KiB payload, no external dependency."""
    seed = hashlib.blake2b(n.to_bytes(8, "little"), digest_size=64).digest()
    return seed * 64


class ExpertStore:
    """Create / open the read-only expert weight file."""

    def __init__(self, path: str | Path, records: int, record_bytes: int,
                 quant_bit: int = 2, quant_block: int = 256, seed: int = 0):
        self.path = Path(path)
        self.index_path = self.path.with_suffix(".index.json")
        self.records = records
        self.record_bytes = record_bytes
        assert record_bytes % 4096 == 0, "records must be 4 KiB aligned"
        self.quant_bit = quant_bit
        self.quant_block = quant_block
        self.seed = seed
        self.fd = None
        self._created = False

    def create(self, chunk: int = 4096) -> dict:
        blocks_per_record = self.record_bytes // 4096
        payload = _block(self.seed)
        with open(self.path, "wb", buffering=0) as f:
            for r in range(self.records):
                for b in range(blocks_per_record):
                    f.write(payload if (r + b) % 2 else _block(self.seed + r * blocks_per_record + b))
            f.flush()
            os.fsync(f.fileno())
        meta = {
            "format": "hybrid-expert-store/1",
            "records": self.records,
            "record_bytes": self.record_bytes,
            "align": 4096,
            "quant_bit": self.quant_bit,
            "quant_block": self.quant_block,
            "read_only_during_session": True,
            "total_bytes": self.records * self.record_bytes,
        }
        self.index_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        self._created = True
        return meta

    def open(self):
        if not self.index_path.exists():
            raise FileNotFoundError(self.index_path)
        meta = json.loads(self.index_path.read_text())
        self.records = meta["records"]
        self.record_bytes = meta["record_bytes"]
        self.fd = os.open(self.path, os.O_RDONLY)
        self._created = True
        return meta

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def range_of(self, e: int) -> tuple[int, int]:
        a = e * self.record_bytes
        return (a, a + self.record_bytes)

    def ranges(self, experts) -> list[tuple[int, int]]:
        return [self.range_of(e) for e in experts]


class FileReader:
    """Align -> coalesce -> split into parallel pieces -> read straight into a buffer."""

    def __init__(self, store: ExpertStore, policy: str = "uncached", workers: int = 4):
        self.store, self.policy, self.workers = store, policy, workers
        self.bytes_read = 0
        self.requests = 0
        self.syscalls = 0
        self.cache_drops = 0
        self.direct_ok = 0
        self.direct_failed = 0

    def _read(self, fd: int, off: int, size: int) -> bytes:
        self.syscalls += 1
        return os.pread(fd, size, off)

    def _drop(self, fd: int, off: int, size: int):
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, off, size, DONTNEED)
            self.cache_drops += 1

    def request(self, ranges: list[tuple[int, int]]) -> tuple[float, int]:
        """Return (milliseconds, bytes actually read)."""
        blocks = align(ranges, 4096)
        if not blocks:
            return 0.0, 0
        total = sum(b - a for a, b in blocks)
        fd = self.store.fd
        t0 = time.perf_counter()
        # Magnitude's read engine splits coalesced ranges into parallel pieces;
        # here the waves are issued sequentially but recorded explicitly.
        pieces = []
        for a, b in blocks:
            step = max(4096, (b - a + self.workers - 1) // self.workers)
            pieces += [(o, min(step, b - o)) for o in range(a, b, step)]
        for off, size in pieces:
            data = self._read(fd, off, size)
            assert len(data) == size
            if self.policy == "uncached":
                self._drop(fd, off, size)
        dt = (time.perf_counter() - t0) * 1000.0
        self.bytes_read += total
        self.requests += 1
        return dt, total


class DirectFileReader(FileReader):
    """O_DIRECT attempt; falls back to pread+DONTNEED when the kernel refuses."""

    def __init__(self, store: ExpertStore, workers: int = 4):
        super().__init__(store, "uncached", workers)
        self.direct_fd = None
        try:
            self.direct_fd = os.open(store.path, os.O_RDONLY | DIRECT)
        except OSError:
            self.direct_failed += 1

    def _read(self, fd: int, off: int, size: int) -> bytes:
        if self.direct_fd is not None:
            try:
                buf = os.pread(self.direct_fd, size, off)
                self.direct_ok += 1
                self.syscalls += 1
                return buf
            except OSError:
                os.close(self.direct_fd)
                self.direct_fd = None
                self.direct_failed += 1
        return super()._read(fd, off, size)

    def close(self):
        if self.direct_fd is not None:
            os.close(self.direct_fd)
            self.direct_fd = None


def cache_drop_effective(st: ExpertStore, span_mb: int = 1, reps: int = 3) -> dict:
    """Measure whether posix_fadvise(DONTNEED) really evicts on this filesystem."""
    fd = st.fd
    span = min(span_mb * 1024 * 1024, st.records * st.record_bytes)
    span -= span % 4096
    if span <= 0:
        return {"effective": None, "reason": "empty store"}
    wins = []
    for _ in range(reps):
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, span, DONTNEED)
        t0 = time.perf_counter(); os.pread(fd, span, 0); cold = time.perf_counter() - t0
        t0 = time.perf_counter(); os.pread(fd, span, 0); warm = time.perf_counter() - t0
        wins.append((cold, warm))
    cold_ms = min(c for c, _ in wins) * 1000
    warm_ms = min(w for _, w in wins) * 1000
    # If the "cold" read is not materially slower than the warm one, the drop
    # had no effect and the timings are memory bandwidth, not storage.
    effective = cold_ms > max(0.3, 2.0 * warm_ms)
    return {"effective": effective,
            "cold_ms": round(cold_ms, 3), "warm_ms": round(warm_ms, 3),
            "span_MB": round(span / 1024 ** 2, 1),
            "note": "" if effective else
                    "cold/warm too close => page cache was not evicted; io numbers are RAM"}


def io_benchmark(path: str, records: int = 2048, record_bytes: int = 64 * 1024,
                 rounds: int = 6, reads_per_round: int = 64,
                 seed: int = 20261213) -> dict:
    """Real disk I/O A/B: uncached vs page-cached, plus coalescing effect."""
    import random
    st = ExpertStore(path, records, record_bytes, seed=seed)
    st.create()
    st.open()
    try:
        rng = random.Random(seed)
        out = {"records": records, "record_bytes": record_bytes,
               "total_MB": round(records * record_bytes / 1024 ** 2, 1),
               "rounds": rounds, "reads_per_round": reads_per_round, "runs": []}
        for policy in ("cached", "uncached"):
            rd = FileReader(st, policy)
            for r in range(rounds):
                es = [rng.randrange(records) for _ in range(reads_per_round)]
                dt, n = rd.request(st.ranges(es))
                out["runs"].append({"policy": policy, "round": r,
                                   "ms": round(dt, 3), "bytes": n,
                                   "MBs": round(n / 1e6 / (dt / 1000), 2) if dt else 0,
                                   "syscalls": rd.syscalls, "cache_drops": rd.cache_drops})
        # Coalescing: adjacent experts as one aligned range vs fragmented ranges.
        rd = FileReader(st, "uncached")
        seq = list(range(reads_per_round))
        dt_c, n_c = rd.request(st.ranges(seq))
        c_syscalls = rd.syscalls
        fragmented = [(a + 8, a + 4104) for a, _ in st.ranges(seq)]
        rd2 = FileReader(st, "uncached")
        dt_f, n_f = rd2.request(fragmented)
        out["coalesce"] = {"contiguous_ms": round(dt_c, 3),
                           "fragmented_ms": round(dt_f, 3),
                           "contiguous_bytes": n_c, "fragmented_bytes": n_f,
                           "contiguous_syscalls": c_syscalls,
                           "fragmented_syscalls": rd2.syscalls}
        # v0.2.0: is the "uncached" claim actually true on this filesystem?
        # Read one 1 MiB range twice with a DONTNEED in between.  If the second
        # read is much faster, the drop did not take effect (overlay/virtiofs
        # and dirty pages are common causes) and every ms/MB below is a page
        # cache number, not a disk number.
        out["dontneed_check"] = cache_drop_effective(st)
        return out
    finally:
        st.close()
