"""SSD read-path model: Magnitude uncached direct reads vs MNN mmap page cache.

Evidence from source:
  magnitude .../executor/src/experts/source.rs:1-5
      "Reads run uncached on the read engine (seismic_io::Reader), which
       aligns, coalesces and splits them into pieces its workers read in
       parallel, each landing straight in its staging record."
  magnitude .../executor/src/residency.rs:3211  Reader::open(path, CachePolicy::Uncached)
  MNN .../engine/src/diskembedding.cpp:61-73  seek_read / FileLoader::offset
  MNN-LLM paper / aliyun article: mmap disk mapping to avoid OOM
  MiniMax-AI/MFlashKV README: 4 KiB NVMe blocks, GPU warp drives the queue
"""
from __future__ import annotations
from .config import HardwareCfg


def align(ranges: list[tuple[int, int]], align: int = 4096) -> list[tuple[int, int]]:
    """Align to 4 KiB blocks and coalesce overlapping/adjacent ranges."""
    out = []
    for a, b in sorted(ranges):
        a = (a // align) * align
        b = ((b + align - 1) // align) * align
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


class UncachedReader:
    """Align -> coalesce -> split into parallel pieces -> land in staging."""

    def __init__(self, hw: HardwareCfg, channels: int = 4):
        self.hw, self.channels = hw, channels
        self.bytes_read = 0
        self.requests = 0
        self.page_bytes = 0     # RAM occupied by the page cache: always 0

    def request(self, ranges: list[tuple[int, int]]) -> float:
        blocks = align(ranges, self.hw.read_align)
        if not blocks:
            return 0.0
        total = sum(b - a for a, b in blocks)
        self.bytes_read += total
        self.requests += 1
        self.page_bytes = 0
        # Workers split the coalesced stream into parallel pieces; latency is
        # paid per wave, payload time stays bounded by the device bandwidth.
        waves = (len(blocks) + self.channels - 1) // self.channels
        return waves * self.hw.ssd_lat_ms + total / (self.hw.ssd_bw_GBs * 1e9) * 1000.0


class MmapReader(UncachedReader):
    """MNN-style mmap: page-cached hits cost no disk read, but cache occupies RAM.

    v0.2.0: eviction is FIFO over insertion order.  It used to be `set.pop()`,
    i.e. arbitrary (hash-order) -- which made "how much does the 2 GiB page
    cache help" depend on Python's set iteration order.
    """

    def __init__(self, hw: HardwareCfg):
        super().__init__(hw)
        self.capacity = hw.page_cache_MB * 1024 * 1024
        from collections import OrderedDict
        self.cache: OrderedDict = OrderedDict()   # resident 4 KiB pages, FIFO

    def request(self, ranges: list[tuple[int, int]]) -> float:
        blocks = align(ranges, self.hw.read_align)
        pages = set()
        for a, b in blocks:
            pages.update(range(a // self.hw.read_align, b // self.hw.read_align))
        hits = pages & set(self.cache)
        miss = pages - hits
        self.requests += 1
        self.bytes_read += len(miss) * self.hw.read_align
        for p in miss:
            if not self.capacity:
                continue
            while self.cache and len(self.cache) >= self.capacity // self.hw.read_align:
                self.cache.popitem(last=False)
            self.cache[p] = None
        self.page_bytes = len(self.cache) * self.hw.read_align
        return self.hw.ssd_lat_ms + len(miss) * self.hw.read_align / (self.hw.ssd_bw_GBs * 1e9) * 1000.0


def make_reader(hw: HardwareCfg):
    return MmapReader(hw) if hw.ssd_policy == "mmap" else UncachedReader(hw)
