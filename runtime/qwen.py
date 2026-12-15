"""A real Qwen2 inference engine: GQA, RoPE, SwiGLU, KV cache, layer streaming.

This is not a toy.  It loads Qwen2.5-0.5B-Instruct (494 M parameters) converted to
the HBEM container, and runs the actual architecture: 24 layers, 14 query heads /
2 KV heads, head_dim 64, rope_theta 1e6.

What streams: the transformer layers.  Each layer is one contiguous span on
disk (15.4 MB of int8), so a layer miss is a single `pread`, and `dev_layers`
controls how many dequantised fp32 layers (61 MB each) stay resident.  Set it to
24 and everything is resident; set it to 2 and every token re-reads 22 layers.
That knob is the whole point -- it is the Magnitude-style tiering, applied to a
real model on a real 4 GB machine.

Embedding / lm_head stay resident as int8 (136 MB) and are dequantised on the
fly: they are touched by every token, so they are not the streaming target.
"""
from __future__ import annotations

import time
from collections import OrderedDict

import numpy as np

from .format import File, read_index
from .quant import dequant_into

DT = np.float32


def rmsnorm(x, w, eps=1e-6):
    s = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return (x / s) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope_tables(max_pos, head_dim, theta):
    half = head_dim // 2
    inv = 1.0 / (theta ** (np.arange(0, half, dtype=np.float64) / half))
    t = np.arange(max_pos, dtype=np.float64)[:, None]
    ang = t * inv[None, :]
    return np.cos(ang).astype(DT), np.sin(ang).astype(DT)


def apply_rope(x, cos, sin, pos0):
    """x: (T, H, hd) -> rotate_half layout, matching HF's Qwen2 implementation."""
    T, H, hd = x.shape
    half = hd // 2
    c = cos[pos0:pos0 + T][:, None, :]
    s = sin[pos0:pos0 + T][:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


class LayerRecord:
    __slots__ = ("layer", "offset", "end", "tensors")

    def __init__(self, layer, tensors, index):
        self.layer = layer
        self.tensors = tensors
        self.offset = min(t.offset for t in tensors)
        self.end = max((t.scales_offset + t.scales_nbytes) if t.quantised
                       else t.offset + t.nbytes for t in tensors)

    @property
    def nbytes(self):
        return self.end - self.offset


class LayerStore:
    """SSD -> RAM tiering at layer granularity, with real pread."""

    def __init__(self, path: str, dev_layers: int = 4):
        self.index = read_index(path)
        self.cfg = self.index.config
        self.file = File(path)
        self.records = []
        for i in range(self.cfg["n_layer"]):
            ts = [t for n, t in self.index.tensors.items() if n.startswith(f"L{i}.")]
            self.records.append(LayerRecord(i, ts, self.index))
        self.cap = max(1, dev_layers)
        self.dev: OrderedDict[int, dict] = OrderedDict()
        self.stats = {"layer_hit": 0, "layer_miss": 0, "preads": 0,
                      "bytes": 0, "read_ms": 0.0, "dequant_ms": 0.0,
                      "evictions": 0}

    def _decode(self, rec: LayerRecord, blob: bytes) -> dict:
        out = {}
        base = rec.offset
        for t in rec.tensors:
            key = t.name.split(".", 1)[1]
            if t.quantised:
                c_off = t.offset - base
                codes = np.frombuffer(blob[c_off:c_off + t.nbytes], dtype=np.int8)
                s_off = t.scales_offset - base
                n = t.numel // t.block
                sc = np.frombuffer(blob[s_off:s_off + 4 * n], dtype=np.float32)
                ze = np.frombuffer(blob[s_off + 4 * n:s_off + 8 * n], dtype=np.float32)
                buf = np.empty(tuple(t.shape), dtype=DT)
                dequant_into(codes, sc, ze, tuple(t.shape), t.block, out=buf)
                out[key] = buf
            else:
                a_off = t.offset - base
                out[key] = np.frombuffer(blob[a_off:a_off + t.nbytes],
                                         dtype=np.float32).copy()
        return out

    def layer(self, i: int) -> dict:
        if i in self.dev:
            self.stats["layer_hit"] += 1
            self.dev.move_to_end(i)
            return self.dev[i]
        rec = self.records[i]
        t0 = time.perf_counter()
        blob = self.file.pread(rec.offset, rec.nbytes)
        self.stats["preads"] += 1
        self.stats["bytes"] += len(blob)
        w = self._decode(rec, blob)
        self.stats["dequant_ms"] += (time.perf_counter() - t0) * 1e3
        self.stats["layer_miss"] += 1
        while len(self.dev) >= self.cap:
            self.dev.popitem(last=False)
            self.stats["evictions"] += 1
        self.dev[i] = w
        return w

    def report(self):
        s = dict(self.stats)
        s["read_ms"] = round(self.file.read_ms, 2)
        s["dev_capacity"] = self.cap
        s["dev_used"] = len(self.dev)
        return s


class Qwen2:
    def __init__(self, path: str, dev_layers: int = 4, max_pos: int = 2048,
                 embed_fp32: bool = True):
        self.index = read_index(path)
        self.cfg = self.index.config
        self.store = LayerStore(path, dev_layers)
        self.d = self.cfg["hidden_size"]
        self.H = self.cfg["n_head"]
        self.KV = self.cfg["n_kv_head"]
        self.hd = self.cfg["head_dim"]
        self.rep = self.H // self.KV
        self.vocab = self.cfg["vocab"]
        self.eps = self.cfg["rms_eps"]
        self.cos, self.sin = rope_tables(max_pos, self.hd, self.cfg["rope_theta"])
        self.max_pos = max_pos

        # embedding / lm_head: resident int8, dequantised on demand
        emb = self.index.tensors["embed"]
        f = File(path)
        # f16 table (lossless from bf16) or the older block-int8 table
        self.emb_f16 = None
        self.emb_codes = None
        if emb.dtype == "f16":
            self.emb_f16 = np.frombuffer(f.pread(emb.offset, emb.nbytes),
                                         dtype=np.float16).reshape(emb.shape)
        else:
            self.emb_codes = np.frombuffer(f.pread(emb.offset, emb.nbytes),
                                           dtype=np.int8).reshape(emb.shape)
            n = emb.numel // emb.block
            sc = np.frombuffer(f.pread(emb.scales_offset, emb.scales_nbytes),
                               dtype=np.float32)
            self.emb_scales = sc[:n].reshape(emb.shape[0], -1)
            self.emb_zeros = sc[n:].reshape(emb.shape[0], -1)
            self.emb_block = emb.block
        # lm_head == embedding (tied) and it is used by every token.  Materialise
        # it as (d, vocab) fp32 so `h @ W` is one contiguous GEMM; built in
        # chunks to keep the peak under the 4 GB the machine has.
        self.head = None
        if embed_fp32:
            head = np.empty((self.d, self.vocab), DT)
            if self.emb_f16 is not None:
                for i in range(0, self.vocab, 16384):
                    j = min(i + 16384, self.vocab)
                    head[:, i:j] = self.emb_f16[i:j].astype(np.float32).T
            else:
                nbk = self.d // emb.block
                for i in range(0, self.vocab, 16384):
                    j = min(i + 16384, self.vocab)
                    c = self.emb_codes[i:j].view(np.uint8).astype(np.float32)
                    w0 = (c.reshape(j - i, nbk, emb.block)
                          * self.emb_scales[i:j][..., None]
                          + self.emb_zeros[i:j][..., None]).reshape(j - i, self.d)
                    head[:, i:j] = w0.T
            self.head = head
        fn = self.index.tensors["final_norm"]
        self.final_norm = np.frombuffer(f.pread(fn.offset, fn.nbytes),
                                        dtype=np.float32).copy()
        f.close()
        self.tok = None

    # -- embedding lookups ------------------------------------------------
    def _deq_rows(self, ids: np.ndarray) -> np.ndarray:
        if self.emb_f16 is not None:
            return self.emb_f16[ids].astype(np.float32)
        # codes are stored as bytes reinterpreted as int8 -- read them as uint8
        c = self.emb_codes[ids].view(np.uint8).astype(np.float32)
        c = c.reshape(len(ids), -1, self.emb_block)
        s = self.emb_scales[ids][..., None]
        z = self.emb_zeros[ids][..., None]
        return (c * s + z).reshape(len(ids), self.d)

    def logits(self, h: np.ndarray, chunk: int = 16384) -> np.ndarray:
        if self.head is not None:
            return h @ self.head
        out = np.empty((h.shape[0], self.vocab), DT)
        nb = self.d // self.emb_block
        for s0 in range(0, self.vocab, chunk):
            s1 = min(s0 + chunk, self.vocab)
            c = self.emb_codes[s0:s1].view(np.uint8).astype(np.float32) \
                .reshape(s1 - s0, nb, self.emb_block)
            w = (c * self.emb_scales[s0:s1][..., None]
                 + self.emb_zeros[s0:s1][..., None]).reshape(s1 - s0, self.d)
            out[:, s0:s1] = h @ w.T
        return out

    # -- forward ----------------------------------------------------------
    def forward(self, ids, kv=None, pos0=None, last_only=False):
        """ids: list[int].  Returns (logits (T,V), kv list)."""
        tokens = np.asarray(ids, dtype=np.int64)
        T = len(tokens)
        if pos0 is None:
            pos0 = 0 if kv is None else kv[0]["k"].shape[0]
        h = self._deq_rows(tokens)                          # (T, d)
        new_kv = []
        for l in range(self.cfg["n_layer"]):
            w = self.store.layer(l)
            x = rmsnorm(h, w["ln1"], self.eps)
            q = x @ w["q_w"] + w["q_b"]
            k = x @ w["k_w"] + w["k_b"]
            v = x @ w["v_w"] + w["v_b"]
            q = q.reshape(T, self.H, self.hd)
            k = k.reshape(T, self.KV, self.hd)
            v = v.reshape(T, self.KV, self.hd)
            q = apply_rope(q, self.cos, self.sin, pos0)
            k = apply_rope(k, self.cos, self.sin, pos0)
            if kv is not None and kv[l]["k"].shape[0]:
                k = np.concatenate([kv[l]["k"], k], axis=0)
                v = np.concatenate([kv[l]["v"], v], axis=0)
            S = k.shape[0]
            ke = np.repeat(k, self.rep, axis=1)             # (S, H, hd)
            ve = np.repeat(v, self.rep, axis=1)
            qh = q.transpose(1, 0, 2)                       # (H, T, hd)
            kh = ke.transpose(1, 0, 2)                      # (H, S, hd)
            vh = ve.transpose(1, 0, 2)
            scores = (qh @ kh.transpose(0, 2, 1)) / np.sqrt(self.hd)
            neg = np.finfo(DT).min / 2
            mask = np.arange(S)[None, :] <= (pos0 + np.arange(T))[:, None]
            scores = np.where(mask[None], scores, neg)
            scores = scores - scores.max(axis=-1, keepdims=True)
            e = np.exp(scores)
            att = e / e.sum(axis=-1, keepdims=True)
            o = (att @ vh).transpose(1, 0, 2).reshape(T, self.H * self.hd)
            h = h + o @ w["o_w"]
            x = rmsnorm(h, w["ln2"], self.eps)
            g = silu(x @ w["gate_w"]) * (x @ w["up_w"])
            h = h + g @ w["down_w"]
            new_kv.append({"k": k, "v": v})
        hf = rmsnorm(h, self.final_norm, self.eps)
        if last_only:
            hf = hf[-1:]
        return self.logits(hf), new_kv

    # -- generation -------------------------------------------------------
    @staticmethod
    def _penalise(lg, seen, penalty):
        """HF's repetition penalty: positive logits are divided, negative are
        multiplied -- so a repeated token drops but a 0 logit stays 0."""
        if penalty in (None, 1.0) or not seen:
            return lg
        out = lg.copy()
        idx = np.fromiter(seen, dtype=np.int64)
        v = out[idx]
        out[idx] = np.where(v > 0, v / penalty, v * penalty)
        return out

    @staticmethod
    def _top_k_top_p(lg, top_k, top_p):
        if top_k and top_k < lg.shape[0]:
            thr = np.partition(lg, -top_k)[-top_k]
            lg = np.where(lg < thr, -np.inf, lg)
        if top_p and 0.0 < top_p < 1.0:
            order = np.argsort(-lg)
            z = lg[order]
            z = z - z.max()
            p = np.exp(z)
            p /= p.sum()
            keep = np.cumsum(p) - p < top_p          # always keep the first
            mask = np.ones_like(lg, dtype=bool)
            mask[order[~keep]] = False
            lg = np.where(mask, lg, -np.inf)
        return lg

    def generate(self, ids, max_new=64, temperature=0.0, rng=None, eos=151645,
                 on_token=None, repetition_penalty=1.0, top_k=0, top_p=0.0,
                 kv=None, seen_ids=None):
        """`kv` continues an existing conversation (the new tokens are appended to
        it at `pos0 = len(kv[0]['k'])`); `seen_ids` widens the repetition window
        to the whole history.  The returned stats carry the updated `kv`."""
        rng = rng or np.random.default_rng(0)
        t0 = time.perf_counter()
        logits, kv = self.forward(ids, kv, last_only=True)
        out = list(ids)
        seen = set(ids) if seen_ids is None else set(seen_ids) | set(ids)
        prefill_s = time.perf_counter() - t0
        for _ in range(max_new):
            lg = logits[-1]
            lg = self._penalise(lg, seen, repetition_penalty)
            if temperature <= 1e-6:
                nxt = int(np.argmax(lg))
            else:
                lg = self._top_k_top_p(lg, top_k, top_p)
                z = lg.astype(np.float64) / temperature
                z -= z.max()
                p = np.exp(z)
                p /= p.sum()
                nxt = int(rng.choice(p.shape[0], p=p))
            out.append(nxt)
            seen.add(nxt)
            if on_token:
                on_token(nxt)
            if nxt == eos:
                break
            logits, kv = self.forward([nxt], kv)
        dt = time.perf_counter() - t0
        return out, {"prefill_s": prefill_s, "wall_s": dt,
                     "new_tokens": len(out) - len(ids),
                     "tok_per_s": (len(out) - len(ids)) / max(dt - prefill_s, 1e-9),
                     "store": self.store.report(), "kv": kv,
                     "new_ids": out[len(ids):]}