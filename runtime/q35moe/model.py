"""Qwen3.5-35B-A3B (qwen3_5_moe) text runtime: 30 GatedDeltaNet + 10 GQA layers, 256-expert MoE.

Reads the official Hugging Face GPTQ-Int4 checkpoint in place:

* every non-expert weight (attention, DeltaNet, shared expert, router, embed,
  lm_head) is bf16/f32 and is used through a read-only mmap view -- no copy;
* the 40 x 256 routed experts are AutoGPTQ 4-bit (group 128, symmetric,
  desc_act=false), stored as qweight/qzeros/scales and dequantised on the fly
  inside the C++ GEMV, so only the experts a token actually routes to are
  paged in.

Architecture details mirrored from transformers 5.23
``transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py``:
zero-centred RMSNorm (x * (1 + w)); full attention emits query and sigmoid
gate from one q_proj, q/k head RMSNorm (zero-centred), partial RoPE (0.25 of
256 = 64 channels), GQA 16 q / 2 kv, head_dim 256; GatedDeltaNet with
16 key heads -> 32 value heads (repeat_interleave), depthwise causal conv k=4,
L2-normalised q/k, q scaled by 1/sqrt(128), gated RMSNorm (plain weight)
times SiLU(z); MoE top-8 of 256 renormalised, intermediate 512, plus a
sigmoid-gated shared expert; residual order norm -> mixer -> add -> norm -> mlp -> add.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .ckpt import SafetensorsDir
from .kernels import Kernels

_LANG = "model.language_model."


def rms_norm(x, w, eps=1e-6, zero_centered=True):
    v = x.astype(np.float32, copy=False)
    v = v * (1.0 / np.sqrt((v * v).mean(-1, keepdims=True) + eps))
    return v * ((1.0 + w) if zero_centered else w)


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
    """Partial multimodal RoPE (text only: all three position streams are equal)."""

    def __init__(self, head_dim=256, partial=0.25, theta=1e7, sections=(11, 11, 10)):
        self.dim = int(head_dim * partial)
        self.inv = 1.0 / (theta ** (np.arange(0, self.dim, 2, dtype=np.float64) / self.dim))
        self.sections = sections

    def cos_sin(self, pos: np.ndarray):
        """pos: (T,) token positions -> cos/sin (T, dim) f32 (text: t=h=w)."""
        freqs = pos[:, None].astype(np.float64) * self.inv[None, :]
        out = np.concatenate([freqs, freqs], axis=-1)
        return np.cos(out).astype(np.float32), np.sin(out).astype(np.float32)


class Q35MoeModel:
    def __init__(self, model_dir: str, threads: int | None = None, backend: str = "auto",
                 max_pos: int = 4096, verbose: bool = False, packed: str = "auto",
                 prefetch: bool = True):
        self.model_dir = os.fspath(model_dir)
        with open(os.path.join(self.model_dir, "config.json")) as f:
            self.config = json.load(f)
        c = self.config.get("text_config", self.config)
        self.c = c
        self.n_layer = c["num_hidden_layers"]
        self.hidden = c["hidden_size"]
        self.eps = c["rms_norm_eps"]
        self.layer_types = c["layer_types"]
        self.n_head = c["num_attention_heads"]
        self.n_kv = c["num_key_value_heads"]
        self.head_dim = c["head_dim"]
        self.vocab = c["vocab_size"]
        self.n_expert = c["num_experts"]
        self.topk = c["num_experts_per_tok"]
        self.inter = c["moe_intermediate_size"]
        self.shared = c.get("shared_expert_intermediate_size", self.inter)
        # DeltaNet / linear attention geometry
        self.n_v = c["linear_num_value_heads"]
        self.n_k = c["linear_num_key_heads"]
        self.k_dim = c["linear_key_head_dim"]
        self.v_dim = c["linear_value_head_dim"]
        self.conv_k = c["linear_conv_kernel_dim"]
        rp = c.get("rope_parameters") or {}
        self.rope = MRoPE(self.head_dim,
                          rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 0.25)),
                          rp.get("rope_theta", c.get("rope_theta", 1e7)),
                          tuple(rp.get("mrope_section", c.get("mrope_section", (11, 11, 10)))))
        qc = self.config.get("quantization_config") or {}
        self.gptq_group = qc.get("group_size", 128)
        self.ck = SafetensorsDir(self.model_dir)
        try:
            self._lang = self.ck.detect_prefix("layers.0.mlp.experts.0.gate_proj.")
        except KeyError:
            self._lang = _LANG
        self.expert_fmt = self._detect_expert_format()
        self.lib = Kernels(threads=threads, lib="auto" if backend != "numpy" else None)
        self.backend = self.lib.backend
        # optional packed dense weights (see pack.py); "none" ignores them
        self.packed = None
        self.packed_manifest = None
        pdir = os.path.join(self.model_dir, "packed")
        pman = os.path.join(pdir, "manifest.json")
        if packed != "none" and os.path.exists(pman) and os.path.exists(os.path.join(pdir, "packed.safetensors")):
            with open(pman) as f:
                self.packed_manifest = json.load(f)
            self.packed = SafetensorsDir(pdir)
        elif packed == "require":
            raise FileNotFoundError(f"packed weights requested but {pman} is missing (run runtime.q35moe.pack)")
        self.max_pos = int(max_pos)
        self.prefetch = bool(prefetch)
        self._small: dict[str, np.ndarray] = {}
        self._verify_expert_layout()
        self._init_state()
        if verbose:
            n = len(self.ck.tensors)
            pk = ("none" if self.packed is None else
                  f"q{self.packed_manifest['bits']} x{len(self.packed_manifest['weights'])}")
            print(f"[q35moe] {n} tensors, backend={self.backend} isa={self.lib.isa} "
                  f"avx512={self.lib.avx512} avx2={self.lib.avx2} neon={self.lib.neon} layers={self.n_layer} experts={self.n_expert}x{self.topk} "
                  f"packed_dense={pk} experts={self.expert_fmt} prefetch={self.prefetch and self.lib._prefetch_range is not None}")

    def _detect_expert_format(self) -> str:
        """'gptq4' (qweight/qzeros/scales int4 experts) or 'bf16' (plain weight)."""
        base = f"{self._lang}layers.0.mlp.experts.0.gate_proj."
        if base + "qweight" in self.ck:
            qc = self.config.get("quantization_config") or {}
            if qc.get("bits", 4) != 4:
                raise ValueError(f"only 4-bit GPTQ experts are supported (got bits={qc.get('bits')})")
            if qc.get("desc_act", False) or qc.get("static_groups", False):
                raise ValueError("only desc_act=false / static_groups=false GPTQ is supported")
            return "gptq4"
        if base + "weight" in self.ck:
            return "bf16"
        raise ValueError(f"cannot find routed-expert weights under {base!r}: expected "
                         "qweight/qzeros/scales (GPTQ int4) or weight (bf16)")

    def _verify_expert_layout(self):
        """g_idx must be contiguous groups (desc_act=false); checked on one tensor."""
        if self.expert_fmt != "gptq4":
            w = self.ck.get(f"{self._lang}layers.0.mlp.experts.0.gate_proj.weight")
            if w.shape != (self.inter, self.hidden):
                raise ValueError(f"unexpected expert gate_proj weight shape {w.shape}")
            return
        name = f"{self._lang}layers.0.mlp.experts.0.gate_proj.g_idx"
        if name in self.ck:
            gi = self.ck.get(name)
            want = np.arange(gi.size, dtype=gi.dtype) // self.gptq_group
            if not np.array_equal(gi, want):
                raise ValueError("expert g_idx is not contiguous; desc_act=true checkpoints unsupported")
        ref = self.ck.get(f"{self._lang}layers.0.mlp.experts.0.gate_proj.qweight")
        if ref.shape[1] != self.inter or ref.shape[0] * 8 != self.hidden:
            raise ValueError(f"unexpected expert gate_proj qweight shape {ref.shape}")

    # ------------------------------------------------------------------ state
    def _init_state(self):
        self.pos = 0
        self.rec_state: dict[int, np.ndarray] = {}
        self.conv_state: dict[int, np.ndarray] = {}
        self.kv_cache: dict[int, list] = {}
        for i, lt in enumerate(self.layer_types):
            if lt == "linear_attention":
                self.rec_state[i] = np.zeros((self.n_v, self.k_dim, self.v_dim), dtype=np.float32)
                self.conv_state[i] = np.zeros((self.conv_k - 1, 2 * self.k_dim * self.n_k + self.n_v * self.v_dim),
                                              dtype=np.float32)
            else:
                self.kv_cache[i] = [np.empty((self.max_pos, self.n_kv, self.head_dim), dtype=np.float32),
                                    np.empty((self.max_pos, self.n_kv, self.head_dim), dtype=np.float32)]

    def reset(self):
        self._init_state()

    # ------------------------------------------------------------------ weights
    def _small_f32(self, name: str) -> np.ndarray:
        """Small bf16/f32 tensors (norms, biases, A_log, gate) cached as f32."""
        v = self._small.get(name)
        if v is None:
            a = self.ck.get(name)
            if a.dtype == np.uint16:
                v = (a.astype(np.uint32) << 16).view(np.float32)
            else:
                v = np.asarray(a, dtype=np.float32)
            self._small[name] = v
        return v

    def _lin(self, x, name):
        pm = self.packed_manifest
        if pm is not None:
            meta = pm["weights"].get(name)
            if meta is not None:
                pk = self.packed
                if meta["fmt"] == "q8":
                    return self.lib.int8_gemv(x, pk.get(name + ".qweight"), pk.get(name + ".scales"))
                qw = pk.get(name + ".qweight")
                return self.lib.gptq4_gemv(x, qw, pk.get(name + ".qzeros"), pk.get(name + ".scales"),
                                           qw.shape[0] * 8, qw.shape[1], int(pm.get("group", 128)))
        w = self.ck.get(name)
        if w.dtype == np.uint16:
            return self.lib.bf16_gemv(x, w)
        if w.dtype in (np.float32, np.float16):
            return np.ascontiguousarray(x, dtype=np.float32) @ np.asarray(w, dtype=np.float32).T
        raise TypeError(f"{name}: expected bf16/f32 weight, found {self.ck.info(name)}")

    def _rms(self, x, name):
        return rms_norm(x, self._small_f32(name), self.eps)

    # ------------------------------------------------------------------ blocks
    def _conv1d(self, qkv, i, p):
        w = self._small_f32(p + "conv1d.weight").reshape(-1, self.conv_k)   # (C, k)
        T = qkv.shape[0]
        prev = self.conv_state[i]
        buf = np.concatenate([prev, qkv], axis=0)
        out = buf[0:T] * w[:, 0]
        for j in range(1, self.conv_k):
            out = out + buf[j:j + T] * w[:, j]
        self.conv_state[i] = buf[-(self.conv_k - 1):].copy()
        return silu(out)

    def _linear_attn(self, x, i):
        p = f"{self._lang}layers.{i}.linear_attn."
        T = x.shape[0]
        qkv = self._lin(x, p + "in_proj_qkv.weight")
        z = self._lin(x, p + "in_proj_z.weight")
        b = self._lin(x, p + "in_proj_b.weight")
        a = self._lin(x, p + "in_proj_a.weight")
        qkv = self._conv1d(qkv, i, p)

        kd = self.k_dim * self.n_k
        q = qkv[:, :kd].reshape(T, self.n_k, self.k_dim)
        k = qkv[:, kd:2 * kd].reshape(T, self.n_k, self.k_dim)
        v = qkv[:, 2 * kd:].reshape(T, self.n_v, self.v_dim)

        beta = 1.0 / (1.0 + np.exp(-b))                         # (T, n_v)
        A = np.exp(self._small_f32(p + "A_log"))
        g = -(A * softplus(a + self._small_f32(p + "dt_bias")))  # (T, n_v) <= 0

        q = np.ascontiguousarray(l2norm(q) / np.sqrt(self.k_dim), dtype=np.float32)
        k = np.ascontiguousarray(l2norm(k), dtype=np.float32)
        v = np.ascontiguousarray(v, dtype=np.float32)
        out = self.lib.delta_scan(q, k, v, g, beta, self.rec_state[i])

        # per-head RMSNormGated: plain weight (not zero-centred), norm before gate
        out = rms_norm(out.reshape(T, self.n_v, self.v_dim),
                       self._small_f32(p + "norm.weight"), self.eps, zero_centered=False)
        zz = z.reshape(T, self.n_v, self.v_dim).astype(np.float32)
        out = out * silu(zz)
        return self._lin(out.reshape(T, self.n_v * self.v_dim), p + "out_proj.weight")

    def _attn(self, x, i, pos):
        p = f"{self._lang}layers.{i}.self_attn."
        T = x.shape[0]
        H, KV, D = self.n_head, self.n_kv, self.head_dim
        qg = self._lin(x, p + "q_proj.weight").reshape(T, H, 2 * D)
        q, gate = qg[..., :D], qg[..., D:]
        k = self._lin(x, p + "k_proj.weight").reshape(T, KV, D)
        v = self._lin(x, p + "v_proj.weight").reshape(T, KV, D)
        q = rms_norm(q, self._small_f32(p + "q_norm.weight"), self.eps)
        k = rms_norm(k, self._small_f32(p + "k_norm.weight"), self.eps)

        cos, sin = self.rope.cos_sin(pos)                       # (T, 64)
        rd = cos.shape[-1]
        q = np.concatenate([q[..., :rd] * cos[:, None, :] + _rotate_half(q[..., :rd]) * sin[:, None, :],
                            q[..., rd:]], axis=-1)
        k = np.concatenate([k[..., :rd] * cos[:, None, :] + _rotate_half(k[..., :rd]) * sin[:, None, :],
                            k[..., rd:]], axis=-1)

        kc, vc = self.kv_cache[i]
        p0 = self.pos
        kc[p0:p0 + T] = k
        vc[p0:p0 + T] = v
        L = p0 + T
        rep = H // KV
        kk = kc[:L].transpose(1, 0, 2)                          # (KV, L, D)
        vv = vc[:L].transpose(1, 0, 2)
        # token t (absolute position p0+t) may attend keys 0..p0+t
        qg_ = q.reshape(T, KV, rep, D).transpose(1, 2, 0, 3)    # (KV, rep, T, D)
        scores = np.einsum("grkd,gld->grkl", qg_, kk) * np.float32(D ** -0.5)  # (KV, rep, T, L)
        mask = np.arange(L)[None, :] > (p0 + np.arange(T))[:, None]            # (T, L)
        scores = np.where(mask[None, None], -np.inf, scores)
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        scores /= scores.sum(-1, keepdims=True)
        out = np.einsum("grkl,gld->grkd", scores, vv)           # (KV, rep, T, D)
        out = out.transpose(2, 0, 1, 3).reshape(T, H, D)
        out = out.reshape(T, H * D).astype(np.float32)
        out = out * (1.0 / (1.0 + np.exp(-gate.reshape(T, H * D).astype(np.float32))))
        return self._lin(out, p + "o_proj.weight")

    def _expert_gemv(self, x, prefix):
        if self.expert_fmt == "bf16":
            w = self.ck.get(prefix + "weight")
            if w.dtype == np.uint16:
                return self.lib.bf16_gemv(x, w)
            return np.ascontiguousarray(x, dtype=np.float32) @ np.asarray(w, dtype=np.float32).T
        qw = self.ck.get(prefix + "qweight")
        K = qw.shape[0] * 8                    # 2048 for gate/up, 512 for down
        N = qw.shape[1]
        return self.lib.gptq4_gemv(x, qw, self.ck.get(prefix + "qzeros"),
                                   self.ck.get(prefix + "scales"), K, N, self.gptq_group)

    def _prefetch_experts(self, p, idx):
        """Async read-ahead (background worker thread, page by page) of every routed expert's weights; the
        routing is known before any expert GEMV runs so all top-k experts of this
        layer are requested at once and overlap with the shared-expert compute."""
        if not self.prefetch or self.lib._prefetch_range is None:
            return
        # one batch per layer: stale ranges from earlier layers are dropped so a
        # slow disk never accumulates a backlog
        self.lib.clear_prefetch()
        sufs = ("weight",) if self.expert_fmt == "bf16" else ("qweight", "qzeros", "scales")
        for e in np.unique(np.asarray(idx)).tolist():
            ep = p + f"experts.{int(e)}."
            for proj in ("gate_proj.", "up_proj.", "down_proj."):
                for suf in sufs:
                    name = ep + proj + suf
                    if name in self.ck:
                        self.lib.prefetch(self.ck.get(name))

    def _mlp(self, x, i, trace=None):
        p = f"{self._lang}layers.{i}.mlp."
        T = x.shape[0]
        # router: softmax -> top-k -> renormalise (first, so the expert read-ahead
        # can start before the shared expert / expert GEMVs run)
        logits = self._lin(x, p + "gate.weight")                # (T, 256)
        z = logits - logits.max(-1, keepdims=True)
        probs = np.exp(z)
        probs /= probs.sum(-1, keepdims=True)
        idx = np.argpartition(-probs, self.topk - 1, axis=-1)[:, :self.topk]
        vals = np.take_along_axis(probs, idx, -1)
        vals = vals / vals.sum(-1, keepdims=True)
        self._prefetch_experts(p, idx)
        # shared expert (always active)
        sg = self._lin(x, p + "shared_expert.gate_proj.weight")
        su = self._lin(x, p + "shared_expert.up_proj.weight")
        sh = self.lib.silu_mul(sg, su)
        sh = self._lin(sh, p + "shared_expert.down_proj.weight")
        sw = 1.0 / (1.0 + np.exp(-self._lin(x, p + "shared_expert_gate.weight")))
        out = np.ascontiguousarray(sh * sw, dtype=np.float32)

        for t in range(T):
            xt = np.ascontiguousarray(x[t:t + 1], dtype=np.float32)
            for kk in range(self.topk):
                e = int(idx[t, kk])
                w = float(vals[t, kk])
                ep = p + f"experts.{e}."
                gt = self._expert_gemv(xt, ep + "gate_proj.")
                ut = self._expert_gemv(xt, ep + "up_proj.")
                h = self.lib.silu_mul(np.ascontiguousarray(gt[0]), np.ascontiguousarray(ut[0]))
                d = self._expert_gemv(h[None, :], ep + "down_proj.")
                out[t] += np.float32(w) * d[0]
        if trace is not None:
            trace.append((i, idx, vals))
        return out

    # ------------------------------------------------------------------ forward
    def embed(self, ids):
        E = self.ck.get(self._lang + "embed_tokens.weight")
        rows = np.asarray(E[np.asarray(ids)])
        return (rows.astype(np.uint32) << 16).view(np.float32)

    def forward(self, ids, last_only: bool = False, trace: list | None = None):
        ids = np.asarray(ids, dtype=np.int64)
        T = len(ids)
        if self.pos + T > self.max_pos:
            raise ValueError(f"position {self.pos + T} exceeds max_pos {self.max_pos}")
        x = self.embed(ids)
        pos = np.arange(self.pos, self.pos + T)
        for i in range(self.n_layer):
            h = self._rms(x, f"{self._lang}layers.{i}.input_layernorm.weight")
            if self.layer_types[i] == "linear_attention":
                y = self._linear_attn(h, i)
            else:
                y = self._attn(h, i, pos)
            x = x + y
            h = self._rms(x, f"{self._lang}layers.{i}.post_attention_layernorm.weight")
            x = x + self._mlp(h, i, trace=None if trace is None else trace)
            if trace is not None:
                trace.append(("layer_out", i, x.copy()))
        self.pos += T
        h = self._rms(x, self._lang + "norm.weight")
        if trace is not None:
            trace.append(("final_norm", h.copy()))
        return h[-1:] if last_only else h

    def logits(self, h):
        # lm_head is bf16 (248320 x 2048); the C++ GEMV streams it in one pass
        return self._lin(h, "lm_head.weight")