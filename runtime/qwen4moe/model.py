"""Qwen4-MoE (Qwen4-35B-A3B) text runtime for the hybrid-engine project.

The model is read in place from the palmfuture/Qwen4-35B-A3B-GPTQ-Int4 layout
(official tensor names ``model.language_model.*``):

* routed experts: GPTQ int4, group 32, symmetric, desc_act=false, 256 experts
  per layer, dequantised on the fly inside the same C++ kernel used by Qwen3.5;
* every other weight is bf16 and is read through a read-only mmap view (or from
  the optional ``packed/`` q4/q8 dense pack -- see ``pack.py``);
* the Per-Layer-Embedding n-gram table (128 shards, ~41 GB bf16) is *never*
  loaded: a token only touches 16 rows (one per hashed n-gram head, 256 bytes
  each) straight from the shards' mmap.

Architecture (mirrors transformers 5.27.1
``transformers/models/qwen4_moe/modeling_qwen4_moe.py``):

* 40 layers = 30 GatedDeltaNet (linear attention) + 10 full attention with a
  QSA token indexer (compressed 4-token key groups, top-2048-token budget);
* HC hyper-connections: hc_count=4 residual streams of 2048 dims; every block
  reads a low-rank (256) sigmoid mix of the 4 streams and injects its output
  back into all 4 with 2*sigmoid weights;
* Per-Layer Embedding at layer index 1 (config ple_layer_ids=[2]): hashed
  n-gram (2-gram, 3-gram) embeddings -> per-stream gating -> dilated depthwise
  conv (k=4, dilation=3) -> added to the 4-stream hidden state;
* partial RoPE 0.25 of head_dim 256 (=64 channels), GQA 16/2, q/k zero-centred
  RMSNorm, sigmoid output gate fed by a second half of q_proj;
* MoE: softmax -> top-8 of 256 -> renormalise, intermediate 512, sigmoid-gated
  shared expert; zero-centred group RMSNorm (group=2048) for the HC/PLE norms,
  plain RMSNormGated for the DeltaNet output.

``forward(ids)`` is incremental: calling it with a prompt then one token at a
time reproduces the full-sequence forward (conv / delta / KV / PLE context /
QSA compressed-key states are all carried).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from ..q35moe.ckpt import SafetensorsDir
from ..q35moe.kernels import Kernels

_LANG = "model.language_model."


# --------------------------------------------------------------------------- math helpers
def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16).astype(np.uint32) << 16).view(np.float32)


def rms_norm(x, w, eps=1e-6, zero_centered=True, group=None):
    v = x.astype(np.float32, copy=False)
    if group:
        shp = v.shape
        v = v.reshape(*shp[:-1], shp[-1] // group, group)
        v = v * (1.0 / np.sqrt((v * v).mean(-1, keepdims=True) + eps))
        v = v.reshape(shp)
    else:
        v = v * (1.0 / np.sqrt((v * v).mean(-1, keepdims=True) + eps))
    return v * ((1.0 + w) if zero_centered else w)


def silu(x):
    with np.errstate(over="ignore"):
        return x / (1.0 + np.exp(-x))


def sigmoid(x):
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def l2norm(x, eps=1e-6):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class MRoPE:
    """Partial multimodal RoPE. For text all three position grids are equal, so
    the interleaved M-RoPE composition degenerates to standard RoPE on the
    first ``dim = head_dim * partial`` channels."""

    def __init__(self, head_dim=256, partial=0.25, theta=1e7):
        self.dim = int(head_dim * partial)
        self.inv = 1.0 / (theta ** (np.arange(0, self.dim, 2, dtype=np.float64) / self.dim))

    def cos_sin(self, pos: np.ndarray):
        freqs = pos[:, None].astype(np.float64) * self.inv[None, :]
        out = np.concatenate([freqs, freqs], axis=-1)
        return np.cos(out).astype(np.float32), np.sin(out).astype(np.float32)


class Qwen4MoeModel:
    def __init__(self, model_dir: str, threads: int | None = None, backend: str = "auto",
                 max_pos: int = 4096, verbose: bool = False, packed: str = "auto",
                 prefetch: bool = True, act8: bool = False):
        self.model_dir = os.fspath(model_dir)
        with open(os.path.join(self.model_dir, "config.json")) as f:
            self.config = json.load(f)
        c = self.config.get("text_config", self.config)
        self.c = c
        self.n_layer = c["num_hidden_layers"]
        self.hidden = c["hidden_size"]
        self.eps = c["rms_norm_eps"]
        self.layer_types = ["indexed_attention" if t == "full_attention" else t for t in c["layer_types"]]
        self.hc = c["hc_count"]
        self.hc_lowrank = c.get("hc_lowrank", 320)
        self.vocab = c["vocab_size"]
        # full attention
        self.n_head = c["num_attention_heads"]
        self.n_kv = c["num_key_value_heads"]
        self.head_dim = c["head_dim"]
        rp = c.get("rope_parameters") or {}
        self.rope = MRoPE(self.head_dim, rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 0.25)),
                          rp.get("rope_theta", 1e7))
        # QSA indexer
        self.idx_heads = c["indexer_n_heads"]
        self.idx_dim = c["indexer_head_dim"]
        self.idx_budget = c["indexer_budget"]
        self.idx_ratio = c["indexer_compress_ratio"]
        # linear attention
        self.n_v = c["linear_num_value_heads"]
        self.n_k = c["linear_num_key_heads"]
        self.k_dim = c["linear_key_head_dim"]
        self.v_dim = c["linear_value_head_dim"]
        self.conv_k = c["linear_conv_kernel_dim"]
        # MoE
        self.n_expert = c["num_experts"]
        self.topk = c["num_experts_per_tok"]
        self.inter = c["moe_intermediate_size"]
        self.shared = c["shared_expert_intermediate_size"]
        self.norm_topk_prob = c.get("norm_topk_prob", True)
        # PLE
        self.ple_layer_ids = c.get("ple_layer_ids") or []
        self.ple_layer = self.ple_layer_ids[0] - 1 if self.ple_layer_ids else None
        self.ple_embed_dim = c.get("ple_embed_dim") or self.hidden
        self.ple_conv_k = c.get("ple_conv_kernel_size", 4)
        self.ngram_size = c.get("ngram_size", 3)
        self.heads_per_ngram = c.get("heads_per_ngram", 8)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_dilation = self.ngram_size
        self.ple_state_len = (self.ple_conv_k - 1) * self.ple_dilation
        self.ple_ctx_len = self.ngram_size - 1
        eos = c.get("eos_token_id")
        self.eos_id = eos[0] if isinstance(eos, list) else eos
        # quantization
        qc = self.config.get("quantization_config") or {}
        if not qc:
            qfile = os.path.join(self.model_dir, "quantize_config.json")
            if os.path.exists(qfile):
                with open(qfile) as f:
                    qcfg = json.load(f)
                qc = {"bits": qcfg.get("bits", 4), "group_size": qcfg.get("group_size", 32),
                      "desc_act": qcfg.get("desc_act", False), "sym": qcfg.get("sym", True)}
        self.gptq_group = int(qc.get("group_size", 32))
        self.ck = SafetensorsDir(self.model_dir)
        # Tensor names are located instead of assumed: "model.language_model." for
        # the palmfuture release, "model." or another wrapper in re-exports.
        try:
            self._lang = self.ck.detect_prefix("layers.0.mlp.experts.0.gate_proj.")
        except KeyError:
            self._lang = _LANG
        self.expert_fmt = self._detect_expert_format()
        self.lib = Kernels(threads=threads, lib="auto" if backend != "numpy" else None)
        self.backend = self.lib.backend
        self.packed = None
        self.packed_manifest = None
        pdir = os.path.join(self.model_dir, "packed")
        pman = os.path.join(pdir, "manifest.json")
        if packed != "none" and os.path.exists(pman) and os.path.exists(os.path.join(pdir, "packed.safetensors")):
            with open(pman) as f:
                man = json.load(f)
            if man.get("format") == "hbe-qwen4moe-dense-v1":
                self.packed_manifest = man
                self.packed = SafetensorsDir(pdir)
            elif packed == "require":
                raise ValueError(f"{pman} is not a qwen4moe pack")
        elif packed == "require":
            raise FileNotFoundError(f"packed weights requested but {pman} is missing (run runtime.qwen4moe.pack)")

        self._small: dict[str, np.ndarray] = {}
        self._verify_expert_layout()
        self.gptq_zoff = self._detect_expert_zoff()
        self._ple_setup()
        self.max_pos = int(max_pos)
        self.prefetch = bool(prefetch)
        self.act8 = bool(act8) and self.lib._q8_gemv is not None
        self._init_state()
        if verbose:
            pk = "none" if self.packed is None else f"q{self.packed_manifest['bits']} x{len(self.packed_manifest['weights'])}"
            print(f"[qwen4moe] {len(self.ck.tensors)} tensors, backend={self.backend} isa={self.lib.isa} "
                  f"avx512={self.lib.avx512} avx2={self.lib.avx2} neon={self.lib.neon} layers={self.n_layer} experts={self.n_expert}x{self.topk} hc={self.hc} "
                  f"ple_layer={self.ple_layer} packed_dense={pk} experts={self.expert_fmt} zoff={self.gptq_zoff} "
                  f"prefetch={self.prefetch and self.lib._prefetch_range is not None} act8={self.act8}")

    # ------------------------------------------------------------------ layout checks
    def _detect_expert_format(self) -> str:
        """'gptq4' (qweight/qzeros/scales int4 experts) or 'bf16' (plain weight)."""
        base = f"{self._lang}layers.0.mlp.experts.0.gate_proj."
        if base + "qweight" in self.ck:
            qc = self.config.get("quantization_config") or {}
            if int(qc.get("bits", 4)) != 4 or qc.get("desc_act", False):
                raise ValueError("only 4-bit GPTQ experts with desc_act=false are supported; "
                                 f"got bits={qc.get('bits')} desc_act={qc.get('desc_act')}")
            return "gptq4"
        if base + "weight" in self.ck:
            return "bf16"
        raise ValueError(f"cannot find routed-expert weights under {base!r}: expected "
                         "qweight/qzeros/scales (GPTQ int4) or weight (bf16)")

    def _verify_expert_layout(self):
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
        qw = self.ck.get(f"{self._lang}layers.0.mlp.experts.0.gate_proj.qweight")
        if qw.shape[1] != self.inter or qw.shape[0] * 8 != self.hidden:
            raise ValueError(f"unexpected expert gate_proj qweight shape {qw.shape}")
        qw = self.ck.get(f"{self._lang}layers.0.mlp.experts.0.down_proj.qweight")
        if qw.shape[1] != self.hidden or qw.shape[0] * 8 != self.inter:
            raise ValueError(f"unexpected expert down_proj qweight shape {qw.shape}")

    def _detect_expert_zoff(self, p=None) -> int:
        """GPTQ checkpoints disagree on the zero-point convention: official Qwen files
        store the zero point directly (0x88888888 -> 8), while gptqmodel / AutoGPTQ
        files store zero-1 (0x77777777 -> 7).  Pick the offset in {0, 1} that makes
        the dequantised weights of a sample expert zero-mean."""
        if self.expert_fmt != "gptq4":
            return 0
        if p is None:
            p = f"{self._lang}layers.0.mlp.experts.0.gate_proj."
        qw = self.ck.get(p + "qweight")
        qz = self.ck.get(p + "qzeros")
        sc = self.ck.get(p + "scales").astype(np.float32)
        K = qw.shape[0] * 8
        N = qw.shape[1]
        G = self.gptq_group
        ng = K // G
        rpg = G // 8
        sh = np.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=np.uint32)
        shn = np.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=np.uint32)
        s_sum = 0.0
        tot = 0.0
        for g in range(ng):
            blk = qw[g * rpg:(g + 1) * rpg]                              # (G/8, N)
            q = ((blk[:, :, None].astype(np.uint32) >> sh) & 0xF).reshape(G, N).astype(np.float32)
            z = ((qz[g, :, None].astype(np.uint32) >> shn) & 0xF).reshape(N).astype(np.float32)
            sg = sc[g]
            tot += float(((q - z[None, :]) * sg[None, :]).sum())
            s_sum += float(sg.sum())
        mean0 = tot / (K * N)
        step = s_sum / (ng * N)                                          # mean of scale over all elements
        mean1 = mean0 - step
        return 1 if abs(mean1) < abs(mean0) else 0

    def _ple_setup(self):
        self.ple_shards = []
        self.ple_rps = 0
        self.ple_hd = 0
        if self.ple_layer is None:
            return
        p = f"{self._lang}layers.{self.ple_layer}.ple.ple_embedding."
        self.ple_mult = self.ck.get(p + "layer_multipliers").astype(np.int64)
        self.ple_vsizes = self.ck.get(p + "ngram_heads_vocab_sizes").astype(np.int64)
        self.ple_offsets = self.ck.get(p + "ngram_heads_offsets").astype(np.int64)
        names = [k for k in self.ck.tensors if k.startswith(p + "ngram_embedding.shard_")]
        names.sort(key=lambda s: int(s.rsplit("shard_", 1)[1].split(".")[0]))
        if names:
            # 8 KB rows picked at random from a 41 GB table: disable kernel read-ahead
            # (MADV_RANDOM) so a fault only reads the 2 pages actually needed
            for n in names:
                self.ck.advise(n, 1)
            self.ple_shards = [self.ck.get(n) for n in names]
        else:
            self.ple_shards = [self.ck.get(p + "ngram_embedding.weight")]
        self.ple_rps, self.ple_hd = self.ple_shards[0].shape
        if self.ple_hd * len(self.ple_vsizes) != self.ple_embed_dim:
            raise ValueError(f"PLE head dim {self.ple_hd} x {len(self.ple_vsizes)} != {self.ple_embed_dim}")
        if len(self.ple_shards) * self.ple_rps < int(self.ple_offsets[-1] + self.ple_vsizes[-1]):
            raise ValueError("PLE n-gram table is shorter than the declared head offsets")

    # ------------------------------------------------------------------ state
    def _init_state(self):
        self.pos = 0
        self.rec_state: dict[int, np.ndarray] = {}
        self.conv_state: dict[int, np.ndarray] = {}
        self.kv_cache: dict[int, list] = {}
        self.qsa_k: dict[int, np.ndarray] = {}
        self.qsa_n: dict[int, int] = {}
        self.qsa_tail: dict[int, np.ndarray] = {}
        self.qsa_tail_cs: dict[int, np.ndarray] = {}
        conv_dim = 2 * self.k_dim * self.n_k + self.v_dim * self.n_v
        for i, lt in enumerate(self.layer_types):
            if lt == "linear_attention":
                self.rec_state[i] = np.zeros((self.n_v, self.k_dim, self.v_dim), dtype=np.float32)
                self.conv_state[i] = np.zeros((self.conv_k - 1, conv_dim), dtype=np.float32)
            else:
                self.kv_cache[i] = [
                    np.empty((self.max_pos, self.n_kv, self.head_dim), dtype=np.float32),
                    np.empty((self.max_pos, self.n_kv, self.head_dim), dtype=np.float32),
                ]
                self.qsa_k[i] = np.empty((self.max_pos // self.idx_ratio + 4, self.idx_dim), dtype=np.float32)
                self.qsa_n[i] = 0
                self.qsa_tail[i] = np.zeros((0, self.idx_dim), dtype=np.float32)
                self.qsa_tail_cs[i] = np.zeros((0, 2 * self.rope.dim), dtype=np.float32)
        if self.ple_layer is not None:
            self.ple_conv_state = np.zeros((self.ple_state_len, self.hc * self.hidden), dtype=np.float32)
            self.ple_ctx = np.full(self.ple_ctx_len, self.eos_id, dtype=np.int64)

    def reset(self):
        self._init_state()

    # ------------------------------------------------------------------ weights
    def _small_f32(self, name: str) -> np.ndarray:
        v = self._small.get(name)
        if v is None:
            a = self.ck.get(name)
            if a.dtype == np.uint16:
                v = bf16_to_f32(a)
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
                                           qw.shape[0] * 8, qw.shape[1], int(pm.get("group", 128)),
                                           act8=self.act8)
        w = self.ck.get(name)
        if w.dtype == np.uint16:
            return self.lib.bf16_gemv(x, w)
        if w.dtype in (np.float32, np.float16):
            return np.ascontiguousarray(x, dtype=np.float32) @ np.asarray(w, dtype=np.float32).T
        raise TypeError(f"{name}: expected bf16/f32 weight, found {self.ck.info(name)}")

    def _rms(self, x, name, zero_centered=True, group=None):
        return rms_norm(x, self._small_f32(name), self.eps, zero_centered=zero_centered, group=group)

    # ------------------------------------------------------------------ hyper-connections
    def _gated_residual(self, x, prefix, use_combine=True):
        T = x.shape[0]
        hc, H = self.hc, self.hidden
        xn = self._rms(x, prefix + "hc_norm.weight", group=H)
        d = self._lin(xn, prefix + "input_mix_weight_down.weight")
        d = silu(d / np.float32(hc))
        u = self._lin(d, prefix + "input_mix_weight_up.weight")
        w = sigmoid(u).reshape(T, hc, H)
        mixed = (w * xn.reshape(T, hc, H)).mean(axis=1)
        if not use_combine:
            return mixed
        inj = 2.0 * sigmoid(self._lin(xn, prefix + "block_inject_weight.weight") / np.float32(hc))
        return mixed, x, inj

    # ------------------------------------------------------------------ PLE
    def _ple_ngram(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        T = ids.shape[0]
        hist = np.concatenate([self.ple_ctx, ids])
        self.ple_ctx = hist[-self.ple_ctx_len:].copy() if self.ple_ctx_len else hist[:0]
        H = hist.shape[0]
        idx = np.arange(H, dtype=np.int64)
        eos_pos = np.where(hist == self.eos_id, idx, -1)
        last_eos_incl = np.maximum.accumulate(eos_pos)
        prev_eos = np.concatenate([np.array([-1], dtype=np.int64), last_eos_incl[:-1]])
        seg_start = prev_eos + 1
        pos_in_seg = idx - seg_start
        shifted = []
        for s in range(self.ngram_size):
            src = np.clip(idx - s, 0, H - 1)
            valid = (pos_in_seg >= s) & (idx - s >= 0)
            shifted.append(np.where(valid, hist[src], self.eos_id).astype(np.int64)[-T:])
        vs, off = self.ple_vsizes, self.ple_offsets
        blocks = []
        hpn = self.heads_per_ngram
        for ngram in range(2, self.ngram_size + 1):
            mixed = (shifted[0].astype(np.uint64) * self.ple_mult[0].astype(np.uint64))
            for j in range(1, ngram):
                mixed = mixed ^ (shifted[j].astype(np.uint64) * self.ple_mult[j].astype(np.uint64))
            signed = mixed.view(np.int64)                    # two's-complement wrap like torch.long
            a = (ngram - 2) * hpn
            b = a + hpn
            ng_ids = np.remainder(signed[:, None], vs[a:b][None, :]) + off[a:b][None, :]
            blocks.append(ng_ids)
        rows = np.concatenate(blocks, axis=-1)               # (T, ngram_heads)
        flat = rows.ravel()
        shard = flat // self.ple_rps
        roff = flat % self.ple_rps
        out = np.empty((flat.size, self.ple_hd), dtype=np.float32)
        for si in range(len(self.ple_shards)):
            m = shard == si
            if m.any():
                out[m] = bf16_to_f32(self.ple_shards[si][roff[m]])
        return out.reshape(T, self.ple_embed_dim)

    def _ple(self, x, ids):
        p = f"{self._lang}layers.{self.ple_layer}.ple."
        T = x.shape[0]
        hc, H = self.hc, self.hidden
        E = self._ple_ngram(ids)
        key = self._lin(E, p + "key_proj.weight")
        key = self._rms(key, p + "norm_key.weight", group=H).reshape(T, hc, H)
        value = self._lin(E, p + "value_proj.weight")
        qn = self._rms(x, p + "norm_query.weight", group=H).reshape(T, hc, H)
        gate = (key * qn).sum(-1, keepdims=True) / np.float32(math.sqrt(H))
        gate = np.sqrt(np.abs(gate).clip(1e-6)) * np.sign(gate)
        gv = sigmoid(gate) * value[:, None, :]
        gvf = gv.reshape(T, hc * H).astype(np.float32)
        gvn = self._rms(gvf, p + "norm_conv.weight", group=H)
        w = self._small_f32(p + "conv1d.weight").reshape(hc * H, self.ple_conv_k)
        buf = np.concatenate([self.ple_conv_state, gvn], axis=0)
        out = np.zeros((T, hc * H), dtype=np.float32)
        for m in range(self.ple_conv_k):
            out += buf[m * self.ple_dilation: m * self.ple_dilation + T] * w[:, m]
        self.ple_conv_state = buf[-self.ple_state_len:].copy()
        return gvf + silu(out)

    # ------------------------------------------------------------------ DeltaNet
    def _conv1d(self, qkv, i, p, snap=None):
        w = self._small_f32(p + "conv1d.weight").reshape(-1, self.conv_k)
        T = qkv.shape[0]
        buf = np.concatenate([self.conv_state[i], qkv], axis=0)
        if snap is not None:
            for t in range(T):
                snap[t]["conv"][i] = buf[t + 1:t + self.conv_k].copy()
        out = buf[0:T] * w[:, 0]
        for j in range(1, self.conv_k):
            out = out + buf[j:j + T] * w[:, j]
        self.conv_state[i] = buf[-(self.conv_k - 1):].copy()
        return silu(out)

    def _linear_attn(self, x, i, snap=None):
        p = f"{self._lang}layers.{i}.linear_attn."
        T = x.shape[0]
        qkv = self._lin(x, p + "in_proj_qkv.weight")
        z = self._lin(x, p + "in_proj_z.weight")
        b = self._lin(x, p + "in_proj_b.weight")
        a = self._lin(x, p + "in_proj_a.weight")
        qkv = self._conv1d(qkv, i, p, snap=snap)
        kd = self.k_dim * self.n_k
        q = qkv[:, :kd].reshape(T, self.n_k, self.k_dim)
        k = qkv[:, kd:2 * kd].reshape(T, self.n_k, self.k_dim)
        v = qkv[:, 2 * kd:].reshape(T, self.n_v, self.v_dim)
        beta = sigmoid(b)
        A = np.exp(self._small_f32(p + "A_log"))
        g = -(A * softplus(a + self._small_f32(p + "dt_bias")))
        q = np.ascontiguousarray(l2norm(q) / np.float32(math.sqrt(self.k_dim)), dtype=np.float32)
        k = np.ascontiguousarray(l2norm(k), dtype=np.float32)
        v = np.ascontiguousarray(v, dtype=np.float32)
        if snap is None:
            out = self.lib.delta_scan(q, k, v, g, beta, self.rec_state[i])
        else:
            out = np.empty((T, self.n_v, self.v_dim), dtype=np.float32)
            for t in range(T):
                self.lib.delta_scan(q[t:t + 1], k[t:t + 1], v[t:t + 1], g[t:t + 1],
                                    beta[t:t + 1], self.rec_state[i], out[t:t + 1])
                snap[t]["rec"][i] = self.rec_state[i].copy()
        out = rms_norm(out.reshape(T, self.n_v, self.v_dim), self._small_f32(p + "norm.weight"),
                       self.eps, zero_centered=False)
        zz = z.reshape(T, self.n_v, self.v_dim).astype(np.float32)
        act = self.c.get("output_gate_type") or self.c.get("hidden_act", "silu")
        out = out * (silu(zz) if act == "silu" else sigmoid(zz))
        return self._lin(out.reshape(T, self.n_v * self.v_dim).astype(np.float32), p + "out_proj.weight")

    # ------------------------------------------------------------------ QSA indexer
    def _qsa_step(self, i, qk_row, cos, sin, p_abs, prefix=None, st=None):
        """Advance the compressed-key state of layer i by one position (its
        absolute position is ``p_abs``) and return the selection mask row
        (length p_abs+1) or None when every causal key is selectable."""
        if st is None:
            st = self
        if prefix is None:
            prefix = f"{self._lang}layers.{i}."
        p = prefix + "self_attn.indexer."
        qraw = qk_row[:self.idx_heads * self.idx_dim].reshape(1, self.idx_heads, self.idx_dim)
        kraw = qk_row[self.idx_heads * self.idx_dim:].reshape(1, self.idx_dim)
        q = self._rms(qraw, p + "q_layernorm.weight")
        rd = self.rope.dim
        q = np.concatenate([q[..., :rd] * cos[:, None, :] + _rotate_half(q[..., :rd]) * sin[:, None, :],
                            q[..., rd:]], axis=-1).astype(np.float32)
        cs = np.concatenate([cos, sin], axis=-1).astype(np.float32)
        tail = np.concatenate([st.qsa_tail[i], kraw.astype(np.float32)], axis=0)
        tcs = np.concatenate([st.qsa_tail_cs[i], cs], axis=0)
        r = self.idx_ratio
        nmade = tail.shape[0] // r
        if nmade:
            blk = tail[:r]                                  # T == 1, so at most one group completes
            cm = self._rms(blk.mean(axis=0), p + "k_layernorm.weight")
            c0, s0 = tcs[0, :rd], tcs[0, rd:]
            cm = np.concatenate([cm[:rd] * c0 + _rotate_half(cm[:rd]) * s0, cm[rd:]])
            st.qsa_k[i][st.qsa_n[i]] = cm.astype(np.float32)
            st.qsa_n[i] += 1
            tail = tail[r:]
            tcs = tcs[r:]
        st.qsa_tail[i] = tail
        st.qsa_tail_cs[i] = tcs

        bg = self.idx_budget // r
        if (p_abs + 1) // r <= bg:
            return None                                    # all causal tokens are selectable
        G = st.qsa_n[i]
        K = st.qsa_k[i][:G]
        sc = np.maximum(np.einsum("thd,gd->thg", q, K), 0.0).sum(axis=1) / np.float32(math.sqrt(self.idx_dim))
        cg = (p_abs + 1) // r
        row = sc[0, :cg]
        sel = np.argpartition(-row, max(bg - 1, 0))[:bg]
        m = np.zeros(p_abs + 1, dtype=bool)
        cols = (sel[:, None] * r + np.arange(r)[None, :]).ravel()
        m[cols] = True
        start = cg * r
        if start <= p_abs:
            m[start:p_abs + 1] = True
        return m

    def _qsa_update(self, i, x, cos, sin, p0=None, prefix=None, st=None, snap=None):
        """Advance the compressed-key state of layer i over T tokens and return
        the selection mask (T, L) bool, or None when every causal key is
        selectable (the common short-context case: complete groups <= budget/ratio)."""
        if st is None:
            st = self
        if prefix is None:
            prefix = f"{self._lang}layers.{i}."
        T = x.shape[0]
        qk = self._lin(x, prefix + "self_attn.indexer.index_qk_proj.weight")
        if p0 is None:
            p0 = self.pos
        masks = []
        for t in range(T):
            masks.append(self._qsa_step(i, qk[t], cos[t:t + 1], sin[t:t + 1], p0 + t, prefix, st))
            if snap is not None:
                snap[t]["qsa"][i] = (st.qsa_n[i], st.qsa_tail[i].copy(), st.qsa_tail_cs[i].copy())
        if all(m is None for m in masks):
            return None
        L = p0 + T
        mask = np.zeros((T, L), dtype=bool)
        for t, m in enumerate(masks):
            if m is None:
                mask[t, :p0 + t + 1] = True
            else:
                mask[t, :m.shape[0]] = m
        return mask

    # ------------------------------------------------------------------ full attention
    def _attn(self, x, i, cos, sin, snap=None):
        p = f"{self._lang}layers.{i}.self_attn."
        T = x.shape[0]
        H, KV, D = self.n_head, self.n_kv, self.head_dim
        qg = self._lin(x, p + "q_proj.weight").reshape(T, H, 2, D)
        q = np.ascontiguousarray(qg[:, :, 0, :])
        gate = qg[:, :, 1, :].reshape(T, H * D)
        k = self._lin(x, p + "k_proj.weight").reshape(T, KV, D)
        v = self._lin(x, p + "v_proj.weight").reshape(T, KV, D)
        q = self._rms(q, p + "q_norm.weight")
        k = self._rms(k, p + "k_norm.weight")
        rd = self.rope.dim
        q = np.concatenate([q[..., :rd] * cos[:, None, :] + _rotate_half(q[..., :rd]) * sin[:, None, :],
                            q[..., rd:]], axis=-1).astype(np.float32)
        k = np.concatenate([k[..., :rd] * cos[:, None, :] + _rotate_half(k[..., :rd]) * sin[:, None, :],
                            k[..., rd:]], axis=-1).astype(np.float32)
        p0 = self.pos
        L = p0 + T
        kc, vc = self.kv_cache[i]
        kc[p0:L] = k
        vc[p0:L] = v
        mask = self._qsa_update(i, x, cos, sin, snap=snap)
        if mask is not None and not mask.any(axis=1).all():
            raise RuntimeError("empty QSA selection")         # option 0..p is always selectable
        rep = H // KV
        out = np.empty((T, H, D), dtype=np.float32)
        scale = np.float32(D ** -0.5)
        kk = kc[:L].transpose(1, 0, 2)                        # (KV, L, D)
        vv = vc[:L].transpose(1, 0, 2)
        qq = q.reshape(T, KV, rep, D).transpose(1, 2, 0, 3)   # (KV, rep, T, D)
        qpos = p0 + np.arange(T)
        blk = 64
        for g in range(KV):
            for t0 in range(0, T, blk):
                t1 = min(T, t0 + blk)
                s = np.matmul(qq[g, :, t0:t1, :], kk[g].T) * scale   # (rep, tb, L)
                if mask is None:
                    deny = np.arange(L)[None, :] > qpos[t0:t1, None]
                    s = np.where(deny[None], -np.inf, s)
                else:
                    s = np.where(mask[None, t0:t1, :], s, -np.inf)
                s = s - s.max(-1, keepdims=True)
                e = np.exp(s)
                e = e / e.sum(-1, keepdims=True)
                out[t0:t1, g * rep:(g + 1) * rep, :] = np.matmul(e, vv[g]).transpose(1, 0, 2)
        out = out.reshape(T, H * D).astype(np.float32)
        out = out * sigmoid(gate.astype(np.float32))
        return self._lin(out, p + "o_proj.weight")

    # ------------------------------------------------------------------ MoE
    def _expert_gemv(self, x, prefix, zoff=None):
        if self.expert_fmt == "bf16":
            w = self.ck.get(prefix + "weight")
            if w.dtype == np.uint16:
                return self.lib.bf16_gemv(x, w)
            return np.ascontiguousarray(x, dtype=np.float32) @ np.asarray(w, dtype=np.float32).T
        qw = self.ck.get(prefix + "qweight")
        K = qw.shape[0] * 8
        N = qw.shape[1]
        return self.lib.gptq4_gemv(x, qw, self.ck.get(prefix + "qzeros"),
                                   self.ck.get(prefix + "scales"), K, N, self.gptq_group,
                                   zoff=self.gptq_zoff if zoff is None else zoff, act8=self.act8)

    def _prefetch_experts(self, p, idx):
        """Start async read-ahead (background worker thread, page by page) of every routed expert's weights.
        The routing decision is known before any expert GEMV runs, so the disk
        (or page-cache refill) for all top-k experts of this layer is requested at
        once and overlaps with the shared expert / earlier experts' compute."""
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

    def _mlp(self, x, i, trace=None, p=None, zoff=None):
        if p is None:
            p = f"{self._lang}layers.{i}.mlp."
        T = x.shape[0]
        # router: softmax -> top-k (-> renormalise).  Done first so the expert
        # read-ahead can start before the shared expert / expert GEMVs run.
        logits = self._lin(x, p + "gate.weight")
        z = logits - logits.max(-1, keepdims=True)
        probs = np.exp(z)
        probs /= probs.sum(-1, keepdims=True)
        idx = np.argpartition(-probs, self.topk - 1, axis=-1)[:, :self.topk]
        vals = np.take_along_axis(probs, idx, -1)
        if self.norm_topk_prob:
            vals = vals / vals.sum(-1, keepdims=True)
        self._prefetch_experts(p, idx)
        # always-on shared expert with its sigmoid gate
        sg = self._lin(x, p + "shared_expert.gate_proj.weight")
        su = self._lin(x, p + "shared_expert.up_proj.weight")
        sh = self._lin(self.lib.silu_mul(sg, su), p + "shared_expert.down_proj.weight")
        sw = sigmoid(self._lin(x, p + "shared_expert_gate.weight"))
        out = np.ascontiguousarray(sh * sw, dtype=np.float32)
        if T == 1:
            xt = x
            for kk in range(self.topk):
                e = int(idx[0, kk])
                w = np.float32(vals[0, kk])
                ep = p + f"experts.{e}."
                gt = self._expert_gemv(xt, ep + "gate_proj.", zoff)
                ut = self._expert_gemv(xt, ep + "up_proj.", zoff)
                h = self.lib.silu_mul(gt[0], ut[0])
                d = self._expert_gemv(h[None, :], ep + "down_proj.", zoff)
                out[0] += w * d[0]
        else:
            # group by expert: one GEMV call per expert for all tokens routed to it
            # (weights are read once per expert per call and reused across tokens)
            flat_e = idx.reshape(-1)
            flat_v = vals.reshape(-1)
            order = np.argsort(flat_e, kind="stable")
            se = flat_e[order]
            bounds = np.flatnonzero(np.diff(se)) + 1
            starts = np.concatenate(([0], bounds))
            ends = np.concatenate((bounds, [se.size]))
            for a, b in zip(starts.tolist(), ends.tolist()):
                e = int(se[a])
                sel = order[a:b]
                ts = sel // self.topk
                ws = flat_v[sel].astype(np.float32)
                xs = np.ascontiguousarray(x[ts], dtype=np.float32)
                ep = p + f"experts.{e}."
                gt = self._expert_gemv(xs, ep + "gate_proj.", zoff)
                ut = self._expert_gemv(xs, ep + "up_proj.", zoff)
                h = self.lib.silu_mul(gt, ut)
                d = self._expert_gemv(h, ep + "down_proj.", zoff)
                for r in range(ts.size):
                    out[ts[r]] += ws[r] * d[r]
        if trace is not None:
            trace.append((i, idx, vals))
        return out

    # ------------------------------------------------------------------ forward
    def embed(self, ids):
        E = self.ck.get(self._lang + "embed_tokens.weight")
        return bf16_to_f32(E[np.asarray(ids, dtype=np.int64)])

    def forward(self, ids, last_only: bool = False, trace: list | None = None,
                snap: bool = False):
        """Run T tokens.  With ``snap=True`` a per-token state snapshot is kept
        (see ``restore_snap``) so a speculative batch can be rolled back to any
        prefix length without recomputing it."""
        ids = np.asarray(ids, dtype=np.int64)
        T = len(ids)
        if self.pos + T > self.max_pos:
            raise ValueError(f"position {self.pos + T} exceeds max_pos {self.max_pos}")
        p0 = self.pos
        snaps = None
        if snap:
            snaps = [dict(rec={}, conv={}, qsa={}, ple_conv=None, ple_ctx=None) for _ in range(T)]
        cos, sin = self.rope.cos_sin(np.arange(p0, p0 + T))
        x = self.embed(ids)
        x = np.tile(x, (1, self.hc))
        for i in range(self.n_layer):
            if i == self.ple_layer:
                if snaps is None:
                    x = x + self._ple(x, ids)
                else:
                    for t in range(T):
                        x[t:t + 1] = x[t:t + 1] + self._ple(x[t:t + 1], ids[t:t + 1])
                        snaps[t]["ple_conv"] = self.ple_conv_state.copy()
                        snaps[t]["ple_ctx"] = self.ple_ctx.copy()
            pre = f"{self._lang}layers.{i}."
            mixed, hyper_in, inj = self._gated_residual(x, pre + "attn_hyper_connection.")
            if self.layer_types[i] == "linear_attention":
                y = self._linear_attn(mixed, i, snap=snaps)
            else:
                y = self._attn(mixed, i, cos, sin, snap=snaps)
            x = hyper_in + (y[:, None, :] * inj[:, :, None]).reshape(T, self.hc * self.hidden)
            mixed, hyper_in, inj = self._gated_residual(x, pre + "mlp_hyper_connection.")
            y = self._mlp(mixed, i, trace=None if trace is None else trace)
            x = hyper_in + (y[:, None, :] * inj[:, :, None]).reshape(T, self.hc * self.hidden)
            if trace is not None:
                trace.append(("layer", i, x.copy()))
        self.last_hidden = x                      # multi-stream state before the final mixer
        x = self._gated_residual(x, self._lang + "hyper_connection_mixer.", use_combine=False)
        self.pos += T
        if snap:
            self._snaps = snaps
            self._snap_pos0 = p0
        if trace is not None:
            trace.append(("final", x.copy()))
        return x[-1:] if last_only else x

    def restore_snap(self, k: int):
        """Roll the recurrent state back to just after the k-th token of the
        last ``forward(..., snap=True)`` call (1 <= k <= T).  KV cache rows
        beyond the restored position are stale and are overwritten by the next
        forward, which never reads past ``self.pos``."""
        if not (1 <= k <= len(self._snaps)):
            raise ValueError(f"snap index {k} out of range 1..{len(self._snaps)}")
        st = self._snaps[k - 1]
        self.pos = self._snap_pos0 + k
        for i, a in st["rec"].items():
            self.rec_state[i] = a.copy()
        for i, a in st["conv"].items():
            self.conv_state[i] = a.copy()
        for i, (n, tail, tcs) in st["qsa"].items():
            self.qsa_n[i] = n
            self.qsa_tail[i] = tail.copy()
            self.qsa_tail_cs[i] = tcs.copy()
        if st["ple_conv"] is not None:
            self.ple_conv_state = st["ple_conv"].copy()
            self.ple_ctx = st["ple_ctx"].copy()

    def logits(self, h):
        return self._lin(h, "lm_head.weight")