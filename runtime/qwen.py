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


class ContextLengthError(RuntimeError):
    """Raised when a sequence would exceed the model's position limit."""


class KVCache:
    """Preallocated KV cache shared by all layers.

    `n` is the number of positions filled.  Storage grows by doubling (capped at
    max_pos) instead of `np.concatenate` on every token, which used to copy the
    whole history per layer per token.  `truncate(n)` rolls back to a prefix --
    that is what speculative decoding needs in order to reject drafted tokens.
    """

    __slots__ = ("k", "v", "n", "capacity", "max_pos", "n_layer", "KV", "hd")

    def __init__(self, n_layer, n_kv_head, head_dim, max_pos, init=0):
        self.n_layer, self.KV, self.hd = n_layer, n_kv_head, head_dim
        self.max_pos = max_pos
        cap = max(64, init)
        cap = min(max_pos, 1 << (cap - 1).bit_length())
        self.capacity = cap
        self.k = np.zeros((n_layer, cap, n_kv_head, head_dim), DT)
        self.v = np.zeros_like(self.k)
        self.n = 0

    def reserve(self, need: int):
        if need > self.max_pos:
            raise ContextLengthError(
                f"context length {need} exceeds max_pos {self.max_pos}; "
                f"start a new conversation or raise max_pos")
        if need <= self.capacity:
            return
        cap = self.capacity
        while cap < need:
            cap *= 2
        cap = min(cap, self.max_pos)
        k = np.zeros((self.n_layer, cap, self.KV, self.hd), DT)
        v = np.zeros_like(k)
        k[:, :self.n] = self.k[:, :self.n]
        v[:, :self.n] = self.v[:, :self.n]
        self.k, self.v, self.capacity = k, v, cap

    def truncate(self, n: int):
        self.n = n

    def clear(self):
        self.n = 0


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
        # NB: must be a python float.  `np.sqrt(hd)` is a np.float64 scalar and
        # NEP-50 promotion would silently turn scores (and everything downstream
        # of them) into float64 -- 0.45 s vs 0.016 s for the lm_head alone.
        self.scale = self.hd ** -0.5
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
        """ids: list[int].  Returns (logits (T,V), kv).

        `kv` is a KVCache (allocated when None).  Position `pos0` defaults to
        kv.n; a new prompt must come with pos0 == 0.
        """
        tokens = np.asarray(ids, dtype=np.int64)
        T = len(tokens)
        if kv is None:
            if pos0 not in (None, 0):
                raise ValueError("pos0>0 requires an explicit kv cache")
            pos0 = 0
            kv = KVCache(self.cfg["n_layer"], self.KV, self.hd, self.max_pos, init=T)
        elif pos0 is None:
            pos0 = kv.n
        kv.reserve(pos0 + T)
        S = pos0 + T
        h = self._deq_rows(tokens)                          # (T, d) float32
        assert h.dtype == DT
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
            kv.k[l, pos0:S] = k
            kv.v[l, pos0:S] = v
            # broadcast GQA instead of np.repeat: (KV, rep, T, hd) @ (KV, 1, hd, S)
            qh = q.reshape(T, self.KV, self.rep, self.hd).transpose(1, 2, 0, 3)
            kh = kv.k[l, :S].transpose(1, 0, 2)[:, None]      # (KV, 1, S, hd)
            vh = kv.v[l, :S].transpose(1, 0, 2)[:, None]
            scores = (qh @ kh.transpose(0, 1, 3, 2)) * self.scale   # (KV, rep, T, S)
            neg = np.finfo(DT).min / 2
            mask = np.arange(S)[None, :] <= (pos0 + np.arange(T))[:, None]
            scores = np.where(mask[None, None], scores, neg)
            scores = scores - scores.max(axis=-1, keepdims=True)
            e = np.exp(scores)
            att = e / e.sum(axis=-1, keepdims=True)
            o = (att @ vh).transpose(2, 0, 1, 3).reshape(T, self.H * self.hd)
            h = h + o @ w["o_w"]
            x = rmsnorm(h, w["ln2"], self.eps)
            g = silu(x @ w["gate_w"]) * (x @ w["up_w"])
            h = h + g @ w["down_w"]
        kv.n = S
        assert h.dtype == DT, f"activation upgraded to {h.dtype} -- a float64 leak"
        hf = rmsnorm(h, self.final_norm, self.eps)
        if last_only:
            hf = hf[-1:]
        return self.logits(hf), kv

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
                 kv=None, seen_ids=None, lookup=0):
        """`kv` continues an existing conversation (the new tokens are appended to
        it at `pos0 = kv.n`); `seen_ids` widens the repetition window to the whole
        history.  The returned stats carry the updated `kv`.

        `lookup>0` enables prompt-lookup speculative decoding (greedy only): the
        last few tokens are searched in the history and the tokens that followed
        that occurrence are drafted and verified in a single forward pass.
        """
        rng = rng or np.random.default_rng(0)
        t0 = time.perf_counter()
        logits, kv = self.forward(ids, kv, last_only=True)
        out = list(ids)
        seen = set(ids) if seen_ids is None else set(seen_ids) | set(ids)
        prefill_s = time.perf_counter() - t0
        stats = {"spec_rounds": 0, "spec_drafted": 0, "spec_accepted": 0}

        def choose(lg, seen_now):
            lg = self._penalise(lg, seen_now, repetition_penalty)
            if temperature <= 1e-6:
                return int(np.argmax(lg))
            lg = self._top_k_top_p(lg, top_k, top_p)
            z = lg.astype(np.float64) / temperature
            z -= z.max()
            p = np.exp(z)
            p /= p.sum()
            return int(rng.choice(p.shape[0], p=p))

        def emit(tokens):
            """append + report; returns True when decoding must stop.
            `on_token(t)` may also return True to stop (e.g. a stop string)."""
            for t in tokens:
                out.append(t)
                seen.add(t)
                if on_token and on_token(t):
                    return True
                if t == eos:
                    return True
            return False

        nxt = choose(logits[-1], seen)
        if not lookup:
            for _ in range(max_new):
                if emit([nxt]):
                    break
                if len(out) - len(ids) >= max_new:
                    break
                logits, kv = self.forward([nxt], kv, last_only=True)
                nxt = choose(logits[-1], seen)
        else:
            while len(out) - len(ids) < max_new:
                draft = lookup_draft(out + [nxt], lookup)
                if not draft:
                    if emit([nxt]):
                        break
                    if len(out) - len(ids) >= max_new:
                        break
                    logits, kv = self.forward([nxt], kv, last_only=True)
                    nxt = choose(logits[-1], seen)
                    continue
                rows, kv = self.forward([nxt] + draft, kv)
                stats["spec_rounds"] += 1
                stats["spec_drafted"] += len(draft)
                cur = set(seen)
                cur.add(nxt)
                a = 0
                while a < len(draft):
                    if choose(rows[a], cur) != draft[a]:
                        break
                    cur.add(draft[a])
                    a += 1
                stats["spec_accepted"] += a
                nxt_after = choose(rows[a], cur)
                todo = [nxt] + draft[:a]
                budget = max_new - (len(out) - len(ids))
                todo = todo[:budget]
                stopped = emit(todo)
                kv.truncate(len(out))
                if stopped or len(out) - len(ids) >= max_new:
                    break
                nxt = nxt_after
        dt = time.perf_counter() - t0
        n_gen = len(out) - len(ids)
        stats.update({
            "finish_reason": "stop" if out[-1] == eos or n_gen < max_new else "length",
            "prefill_s": prefill_s, "wall_s": dt,
            "new_tokens": len(out) - len(ids),
            "tok_per_s": (len(out) - len(ids)) / max(dt - prefill_s, 1e-9),
            "store": self.store.report(), "kv": kv,
            "new_ids": out[len(ids):]})
        return out, stats


def lookup_draft(seq, max_draft=8, max_ngram=4):
    """Prompt-lookup drafting: no draft model, no extra weights.

    Find the longest suffix of `seq` (up to `max_ngram` tokens) that occurred
    earlier in `seq`, and propose up to `max_draft` tokens that followed it.
    The target model verifies the proposal in one forward pass.
    """
    L = len(seq)
    for n in range(min(max_ngram, L - 1), 0, -1):
        pat = seq[L - n:]
        for i in range(L - n - 1, -1, -1):
            if seq[i:i + n] == pat:
                draft = seq[i + n:i + n + max_draft]
                if draft:
                    return draft
    return []
