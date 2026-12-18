"""Qwen3.5-0.8B text tower in numpy: 18 Gated-DeltaNet layers + 6 GQA layers.

Transcribed from transformers/models/qwen3_5/modeling_qwen3_5.py.  The details that
matter for numerical parity:

* RMSNorm is zero-centred: `norm(x) * (1 + weight)`, not `* weight`;
* the full-attention layers emit q *and* a gate from one projection (`q_proj` is
  2x wide, chunked into q and gate), and the gate multiplies the attention output
  through `sigmoid`;
* RoPE is partial (0.25 of the 256-wide head) and multimodal: three position
  streams (t, h, w) are interleaved with `mrope_section = [11, 11, 10]`;
* the DeltaNet layers run a depthwise causal conv (k=4) over the packed
  q|k|v channels, then the gated delta rule with L2-normalised q/k, a
  log-decay `g = -exp(A_log) * softplus(a + dt_bias)` and a gated RMSNorm.
"""
from __future__ import annotations

import numpy as np

from .container import Q35File


def rms_norm(x, w, eps=1e-6):
    """Qwen3.5 zero-centred RMSNorm (fp32)."""
    v = x.astype(np.float32, copy=False)
    v = v * (1.0 / np.sqrt((v * v).mean(-1, keepdims=True) + eps))
    return v * (1.0 + w)


def rms_norm_plain(x, eps=1e-6):
    v = x.astype(np.float32, copy=False)
    return v * (1.0 / np.sqrt((v * v).mean(-1, keepdims=True) + eps))


def silu(x):
    return x / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def l2norm(x, eps=1e-6):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class MRoPE:
    """Partial multimodal RoPE: 0.25 of head_dim, t/h/w interleaved per mrope_section."""

    def __init__(self, head_dim=256, partial=0.25, theta=1e7, sections=(11, 11, 10)):
        self.dim = int(head_dim * partial)          # 64
        self.inv = 1.0 / (theta ** (np.arange(0, self.dim, 2, dtype=np.float64) / self.dim))
        self.sections = sections

    def cos_sin(self, pos: np.ndarray):
        """pos: (3, T) int.  Returns cos/sin of shape (T, dim) for q/k's first `dim` channels."""
        freqs = pos[:, :, None].astype(np.float64) * self.inv[None, None, :]   # (3, T, dim/2)
        out = freqs[0].copy()
        for d, off in ((1, 1), (2, 2)):
            length = self.sections[d] * 3
            idx = slice(off, length, 3)
            out[:, idx] = freqs[d][:, idx]
        out = np.concatenate([out, out], axis=-1)                                # (T, dim)
        return np.cos(out).astype(np.float32), np.sin(out).astype(np.float32)


class Q35Text:
    def __init__(self, ck: Q35File, max_pos: int = 4096, fast=None, nthreads: int = 2):
        self.ck = ck
        tc = ck.config["text_config"]
        self.cfg = tc
        self.hidden = tc["hidden_size"]
        self.n_layer = tc["num_hidden_layers"]
        self.layer_types = tc["layer_types"]
        self.n_head = tc["num_attention_heads"]
        self.n_kv = tc["num_key_value_heads"]
        self.head_dim = tc["head_dim"]
        self.eps = tc["rms_norm_eps"]
        self.inter = tc["intermediate_size"]
        self.vocab = tc["vocab_size"]
        self.n_v_head = tc["linear_num_value_heads"]
        self.n_k_head = tc["linear_num_key_heads"]
        self.k_dim = tc["linear_key_head_dim"]
        self.v_dim = tc["linear_value_head_dim"]
        self.rope = MRoPE(self.head_dim, tc["rope_parameters"]["partial_rotary_factor"],
                          tc["rope_parameters"]["rope_theta"], tuple(tc["rope_parameters"]["mrope_section"]))
        self.max_pos = max_pos
        self.rope_delta = 0            # M-RoPE advance vs. token count (image blocks)
        self.fast = fast
        self.backend = "numpy"
        if fast is not None:
            try:
                fast.gemm(np.zeros((1, self.hidden), dtype=np.float32),
                          "model.language_model.layers.0.mlp.gate_proj.weight")
                self.backend = "fast"
            except Exception:                      # container has no int8 weights
                self.fast = None
        self._init_state()

    # ---------------------------------------------------------------- state
    def _init_state(self):
        self.kv = {}
        self.conv_state = {}
        self.rec_state = {}
        self.pos = 0

    def reset(self):
        self._init_state()

    def _w(self, n):
        return self.ck.get("model.language_model." + n)

    def _lin(self, x, name):
        full = "model.language_model." + name + ".weight"
        if self.fast is not None and self.ck.tensors[full].dtype in ("i8", "i4"):
            return self.fast.gemm(x, full)
        return x @ self._w(name + ".weight").T

    # ---------------------------------------------------------------- blocks
    def _fused_inproj(self, i):
        """One (6144+2048+16+16) x 1024 GEMM instead of four, built on first use."""
        key = "fused.in_proj.%d" % i
        if self.fast is None or self.fast.has(key):
            return key if self.fast is not None else None
        qs, ss = [], []
        try:
            for nm in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                q, s = self.ck.get_q(
                    "model.language_model.layers.%d.linear_attn.%s.weight" % (i, nm))
                qs.append(np.asarray(q))
                ss.append(np.asarray(s))
        except KeyError:                    # a non-quantised member: keep the slow path
            return None
        self.fast.add(key, np.concatenate(qs, axis=0), np.concatenate(ss, axis=0))
        return key

    def _linear_attn(self, x, i, first):
        p = "layers.%d.linear_attn." % i
        T = x.shape[0]
        key = self._fused_inproj(i) if self.fast is not None else None
        if key is not None:
            allp = self.fast.gemm(x, key)
            qkv, z = allp[:, :6144], allp[:, 6144:6144 + 2048]
            b, a = allp[:, 6144 + 2048:6144 + 2064], allp[:, 6144 + 2064:]
        else:
            qkv = self._lin(x, p + "in_proj_qkv")             # (T, 6144)
            z = self._lin(x, p + "in_proj_z")
            b = self._lin(x, p + "in_proj_b")
            a = self._lin(x, p + "in_proj_a")
        qkv = self._conv1d(qkv, p, i)

        kd = self.k_dim * self.n_k_head
        q, k, v = qkv[:, :kd], qkv[:, kd:2 * kd], qkv[:, 2 * kd:]
        q = q.reshape(T, self.n_k_head, self.k_dim)
        k = k.reshape(T, self.n_k_head, self.k_dim)
        v = v.reshape(T, self.n_v_head, self.v_dim)

        beta = 1.0 / (1.0 + np.exp(-b))                          # (T, 16)
        A = np.exp(self._w(p + "A_log"))
        g = -(A * softplus(a + self._w(p + "dt_bias")))           # (T, 16) <= 0

        q = l2norm(q) / np.sqrt(self.k_dim)
        k = l2norm(k)

        S = self.rec_state.get(i)
        if S is None:
            S = np.zeros((self.n_v_head, self.k_dim, self.v_dim), dtype=np.float32)
        if self.fast is not None and self.v_dim <= 256:
            out = self.fast.delta_scan(np.ascontiguousarray(q, dtype=np.float32),
                                       np.ascontiguousarray(k, dtype=np.float32),
                                       np.ascontiguousarray(v, dtype=np.float32),
                                       np.ascontiguousarray(g, dtype=np.float32),
                                       np.ascontiguousarray(beta, dtype=np.float32), S)
        else:
            out = np.empty((T, self.n_v_head, self.v_dim), dtype=np.float32)
            for t in range(T):
                S *= np.exp(g[t])[:, None, None]
                kv_mem = (S * k[t][:, :, None]).sum(-2)           # (16, 128)
                delta = (v[t] - kv_mem) * beta[t][:, None]
                S += k[t][:, :, None] * delta[:, None, :]
                out[t] = (S * q[t][:, :, None]).sum(-2)
        self.rec_state[i] = S

        out = out.reshape(-1, self.v_dim)                       # per-head gated RMSNorm
        out = rms_norm_plain(out, self.eps) * self._w(p + "norm.weight")
        out = out * silu(z.reshape(-1, self.v_dim))
        return self._lin(out.reshape(T, -1), p + "out_proj")

    def _conv1d(self, qkv, p, i):
        """Depthwise causal conv (kernel 4, left pad 3) + SiLU, with rolling state."""
        w = self._w(p + "conv1d.weight").reshape(-1, 4)          # (6144, 4)
        T = qkv.shape[0]
        prev = self.conv_state.get(i)
        if prev is None:
            prev = np.zeros((3, qkv.shape[1]), dtype=np.float32)
        buf = np.concatenate([prev, qkv], axis=0)                 # (T+3, C)
        out = (buf[0:T] * w[:, 0] + buf[1:T + 1] * w[:, 1]
               + buf[2:T + 2] * w[:, 2] + buf[3:T + 3] * w[:, 3])
        self.conv_state[i] = buf[-3:].copy()
        return silu(out)

    def _attn(self, x, i, pos):
        p = "layers.%d.self_attn." % i
        T = x.shape[0]
        H, D, KV = self.n_head, self.head_dim, self.n_kv
        qg = self._lin(x, p + "q_proj")                          # (T, H*2D)
        qg = qg.reshape(T, H, 2 * D)
        q, gate = qg[..., :D], qg[..., D:]
        k = self._lin(x, p + "k_proj").reshape(T, KV, D)
        v = self._lin(x, p + "v_proj").reshape(T, KV, D)
        q = rms_norm(q, self._w(p + "q_norm.weight"), self.eps)
        k = rms_norm(k, self._w(p + "k_norm.weight"), self.eps)

        cos, sin = self.rope.cos_sin(pos)                         # (T, 64)
        rd = cos.shape[-1]
        q = np.concatenate([q[..., :rd] * cos[:, None, :] + _rotate_half(q[..., :rd]) * sin[:, None, :],
                            q[..., rd:]], axis=-1)
        k = np.concatenate([k[..., :rd] * cos[:, None, :] + _rotate_half(k[..., :rd]) * sin[:, None, :],
                            k[..., rd:]], axis=-1)

        kc, vc = self.kv.get(i, (None, None))
        if kc is not None:
            k = np.concatenate([kc, k], axis=0)
            v = np.concatenate([vc, v], axis=0)
        self.kv[i] = (k, v)
        L = k.shape[0]
        rep = H // KV
        kk = np.repeat(k, rep, axis=1).transpose(1, 0, 2)         # (H, L, D)
        vv = np.repeat(v, rep, axis=1).transpose(1, 0, 2)
        qq = q.transpose(1, 0, 2)                                 # (H, T, D)
        scores = (qq @ kk.transpose(0, 2, 1)) / np.sqrt(D)
        mask = np.full((T, L), -np.inf, dtype=np.float32)
        for t in range(T):
            mask[t, :L - T + t + 1] = 0.0
        scores = scores + mask[None]
        scores -= scores.max(-1, keepdims=True)
        att = np.exp(scores)
        att /= att.sum(-1, keepdims=True)
        out = (att @ vv).transpose(1, 0, 2).reshape(T, H * D)
        out = out * (1.0 / (1.0 + np.exp(-gate.reshape(T, H * D))))
        return self._lin(out, p + "o_proj")

    def _mlp(self, x, i):
        p = "layers.%d.mlp." % i
        return self._lin(silu(self._lin(x, p + "gate_proj")) * self._lin(x, p + "up_proj"),
                         p + "down_proj")

    # ---------------------------------------------------------------- forward
    def embed(self, ids):
        # index the memmap first: casting the whole 248k x 1024 table to f32 would
        # allocate 1 GB on every call
        name = "model.language_model.embed_tokens.weight"
        if self.ck.tensors[name].dtype == "i8":
            q, sc = self.ck.get_q(name)           # only the rows we look up are touched
            idx = np.asarray(ids)
            rows = np.asarray(q[idx], dtype=np.float32).reshape(len(idx), -1, 32)
            s = np.asarray(sc[idx], dtype=np.float32)
            return (rows * s[:, :, None]).reshape(len(idx), -1)
        E = self.ck.get(name, dtype=None)
        return np.asarray(E[np.asarray(ids)], dtype=np.float32)

    def forward(self, ids, pos: np.ndarray | None = None, inputs_embeds=None, last_only=False,
                trace=None):
        """ids: (T,) token ids. pos: (3, T) M-RoPE positions (defaults to 1-D).

        `trace` (a list) collects the embedding output plus every layer output so a
        test can compare stage by stage against the HF reference.
        """
        T = len(ids) if ids is not None else inputs_embeds.shape[0]
        if pos is None:
            p0 = np.arange(self.pos, self.pos + T) + self.rope_delta
            pos = np.stack([p0, p0, p0])
        x = self.embed(ids) if inputs_embeds is None else np.asarray(inputs_embeds, dtype=np.float32)
        if trace is not None:
            trace.append(x.copy())
        for i in range(self.n_layer):
            h = rms_norm(x, self._w("layers.%d.input_layernorm.weight" % i), self.eps)
            if self.layer_types[i] == "linear_attention":
                x = x + self._linear_attn(h, i, x is not None)
            else:
                x = x + self._attn(h, i, pos)
            h = rms_norm(x, self._w("layers.%d.post_attention_layernorm.weight" % i), self.eps)
            x = x + self._mlp(h, i)
            if trace is not None:
                trace.append(x.copy())
        self.pos += T
        h = rms_norm(x, self._w("norm.weight"), self.eps)
        if last_only:
            return h[-1:], x
        return h, x

    def logits(self, h, chunk: int = 16384):
        if self.fast is not None:
            return self.fast.head(h, "model.language_model.embed_tokens.weight")
        name = "model.language_model.embed_tokens.weight"
        if self.ck.tensors[name].dtype == "i8":     # numpy fallback, dequant in chunks
            q, sc = self.ck.get_q(name)
            V, K = self.ck.tensors[name].shape
            out = np.empty((h.shape[0], V), dtype=np.float32)
            for v0 in range(0, V, chunk):
                v1 = min(v0 + chunk, V)
                blk = np.asarray(q[v0:v1], dtype=np.float32).reshape(v1 - v0, K // 32, 32)
                w = (blk * np.asarray(sc[v0:v1], dtype=np.float32)[:, :, None]).reshape(v1 - v0, K)
                out[:, v0:v1] = h @ w.T
            return out
        E = self.ck.get(name, dtype=None)
        V = E.shape[0]
        out = np.empty((h.shape[0], V), dtype=np.float32)
        for v0 in range(0, V, chunk):
            v1 = min(v0 + chunk, V)
            out[:, v0:v1] = h @ np.asarray(E[v0:v1], dtype=np.float32).T
        return out