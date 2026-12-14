"""Real three-tier expert residency: SSD -> host RAM -> device arena.

This is the part that replaces the simulator's formula with actual I/O.

  SSD    : `pread` on the model file.  One (layer, expert) record is contiguous
           on disk, so a router miss is one short read, and several misses in
           the same layer are coalesced into a single read of the span.
  HOST   : the *quantised bytes* as they came off the device, LRU by byte
           budget -- this is what a host tier actually caches.
  DEVICE : a fixed-size arena of dequantised fp32 expert matrices.  There is no
           GPU on this machine, so the arena models VRAM as "N resident records
           + a measured copy cost"; the docs never call it a GPU.

Every counter reported to the user (`ssd_bytes`, `preads`, `read_ms`, tier hits)
is incremented from a real operation, never inferred.
"""
from __future__ import annotations

import time
from collections import OrderedDict

import numpy as np

from .format import File, ModelIndex
from .quant import dequant_into


class ExpertRecord:
    """Where one (layer, expert) lives on disk, and how to split its bytes."""

    __slots__ = ("layer", "expert", "offset", "end", "tensors")

    def __init__(self, layer: int, expert: int, tensors):
        self.layer, self.expert, self.tensors = layer, expert, tensors
        self.offset = min(t.offset for t in tensors)
        self.end = max((t.scales_offset + t.scales_nbytes) if t.quantised
                       else t.offset + t.nbytes for t in tensors)

    @property
    def nbytes(self) -> int:
        return self.end - self.offset

    def split(self, blob: bytes, base: int) -> dict[str, np.ndarray]:
        """Split a blob starting at absolute offset `base` into arrays."""
        out = {}
        b = memoryview(blob)
        for t in self.tensors:
            if t.quantised:
                c_off = t.offset - base
                codes = np.frombuffer(b[c_off:c_off + t.nbytes], dtype=np.int8)
                s_off = t.scales_offset - base
                n = t.numel // t.block
                scales = np.frombuffer(b[s_off:s_off + 4 * n], dtype=np.float32)
                zeros = np.frombuffer(b[s_off + 4 * n:s_off + 8 * n], dtype=np.float32)
                out[t.name.rsplit(".", 1)[-1]] = (codes.copy(), scales.copy(),
                                                  zeros.copy(), tuple(t.shape))
            else:
                a_off = t.offset - base
                out[t.name.rsplit(".", 1)[-1]] = np.frombuffer(
                    b[a_off:a_off + t.nbytes], dtype=np.float32).copy()
        return out


class TierStats:
    def __init__(self):
        self.dev_hit = 0
        self.host_hit = 0
        self.ssd_read = 0
        self.ssd_bytes = 0
        self.preads = 0
        self.read_ms = 0.0
        self.dequant_ms = 0.0
        self.evictions_dev = 0
        self.evictions_host = 0

    def as_dict(self) -> dict:
        n = self.dev_hit + self.host_hit + self.ssd_read
        return {
            "requests": n,
            "dev_hit": self.dev_hit,
            "host_hit": self.host_hit,
            "ssd_read": self.ssd_read,
            "dev_hit_rate": round(self.dev_hit / n, 4) if n else 0.0,
            "ram_hit_rate": round((self.dev_hit + self.host_hit) / n, 4) if n else 0.0,
            "ssd_bytes": self.ssd_bytes,
            "preads": self.preads,
            "read_ms": round(self.read_ms, 3),
            "dequant_ms": round(self.dequant_ms, 3),
            "evictions_dev": self.evictions_dev,
            "evictions_host": self.evictions_host,
        }


class TieredStore:
    def __init__(self, index: ModelIndex, dev_records: int = 24,
                 host_bytes: int = 12 << 20, direct: bool = False,
                 coalesce_gap: int = 4096):
        self.index = index
        self.file = File(index.path, direct=direct)
        self.records: dict[tuple[int, int], ExpertRecord] = {}
        for layer in range(index.config["n_layer"]):
            for e, ts in enumerate(index.expert_tensors(layer)):
                r = ExpertRecord(layer, e, ts)
                self.records[(layer, e)] = r
        self.dev_cap = dev_records
        self.dev: OrderedDict[tuple[int, int], dict] = OrderedDict()
        self.host_cap = host_bytes
        self.host: OrderedDict[tuple[int, int], tuple] = OrderedDict()
        self.host_bytes = 0
        self.stats = TierStats()
        self.gap = coalesce_gap
        self._f32_buf: dict[tuple[int, int], dict] = {}

    # -- residency decisions ------------------------------------------------
    def _touch_dev(self, key):
        self.dev.move_to_end(key)

    def _touch_host(self, key):
        self.host.move_to_end(key)

    def _put_dev(self, key, payload):
        if key in self.dev:
            self.dev[key] = payload
            self._touch_dev(key)
            return
        while len(self.dev) >= self.dev_cap:
            self.dev.popitem(last=False)
            self.stats.evictions_dev += 1
        self.dev[key] = payload

    def _put_host(self, key, blob):
        if key in self.host:
            self.host_bytes -= len(self.host[key])
            del self.host[key]
        while self.host and self.host_bytes + len(blob) > self.host_cap:
            _, old = self.host.popitem(last=False)
            self.host_bytes -= len(old)
            self.stats.evictions_host += 1
        if len(blob) <= self.host_cap:
            self.host[key] = blob
            self.host_bytes += len(blob)

    # -- the one public entry ----------------------------------------------
    def ensure(self, requests, chunk: int = 1 << 20) -> dict:
        """Fetch every requested (layer, expert); return {key: dequantised}.

        Multiple misses are coalesced into as few reads as possible: records are
        sorted by offset and merged while the gap to the previous one is
        <= `coalesce_gap`, then one `pread` covers the span and each record is
        split back out of it.  Bytes are counted as the span actually read.
        """
        t_deq0 = time.perf_counter()
        out = {}
        miss = []
        for key in requests:
            if key in out:
                continue
            if key in self.dev:
                self.stats.dev_hit += 1
                self._touch_dev(key)
                out[key] = self.dev[key]
                continue
            if key in self.host:
                self.stats.host_hit += 1
                self._touch_host(key)
                blob = self.host[key]
                out[key] = self._decode(key, blob)
                continue
            miss.append(key)

        if miss:
            uniq = sorted(set(miss), key=lambda k: self.records[k].offset)
            spans = []
            cur = [uniq[0]]
            for k in uniq[1:]:
                prev = self.records[cur[-1]]
                if self.records[k].offset - prev.end <= self.gap:
                    cur.append(k)
                else:
                    spans.append(cur)
                    cur = [k]
            spans.append(cur)

            for span_keys in spans:
                base = self.records[span_keys[0]].offset
                stop = self.records[span_keys[-1]].end
                blob = self.file.pread(base, stop - base)
                self.stats.preads += 1
                self.stats.ssd_bytes += len(blob)
                for k in span_keys:
                    r = self.records[k]
                    sub = blob[r.offset - base:r.end - base]
                    self._put_host(k, sub)
                    out[k] = self._decode(k, sub, base=r.offset)
                    self.stats.ssd_read += 1
            self.stats.read_ms = self.file.read_ms
        self.stats.dequant_ms += (time.perf_counter() - t_deq0) * 1e3
        return out

    def _decode(self, key, blob, base: int | None = None) -> dict:
        r = self.records[key]
        payload = r.split(bytes(blob), r.offset if base is None else base)
        mats = {}
        buf = self._f32_buf.get(key)
        for name, v in payload.items():
            if isinstance(v, tuple) and len(v) == 4 and isinstance(v[0], np.ndarray):
                codes, scales, zeros, shape = v
                shape = tuple(int(x) for x in shape)
                if buf is None or name not in buf or buf[name].shape != shape:
                    buf = buf or {}
                    buf[name] = np.empty(shape, dtype=np.float32)
                dequant_into(codes, scales, zeros, shape,
                             self.index.tensors[f"L{r.layer}.expert.{r.expert}.{name}"].block,
                             out=buf[name])
                mats[name] = buf[name]
            else:
                mats[name] = v
        if buf:
            self._f32_buf[key] = buf
        self._put_dev(key, mats)
        return mats

    @property
    def dev_used(self) -> int:
        return len(self.dev)

    def report(self) -> dict:
        d = self.stats.as_dict()
        d.update({"dev_capacity": self.dev_cap, "dev_used": len(self.dev),
                  "host_capacity_bytes": self.host_cap,
                  "host_used_bytes": self.host_bytes,
                  "file_read_ms": round(self.file.read_ms, 3),
                  "file_bytes": self.file.bytes_read})
        return d

    def close(self):
        self.file.close()