"""Whisper (tiny / base / small ...) encoder-decoder in numpy, reading the HBQ3 container.

Transcribed from transformers' `modeling_whisper.py` (WhisperAttention / EncoderLayer /
DecoderLayer): pre-LayerNorm blocks, q scaled by head_dim**-0.5, GELU MLP, conv1(k=3,
pad 1) -> GELU -> conv2(k=3, stride 2, pad 1) -> GELU, learned encoder positions, learned
decoder positions, tied output head.  k_proj has no bias; q/v/out do.

Matmuls go straight to OpenBLAS sgemm (float32 container: ~200 GFLOPS on 2 cores here).
"""
from __future__ import annotations

import numpy as np

from ..q35.container import Q35File
from .audio import SR, log_mel

EOS = 50257
SOT = 50258
TRANSCRIBE = 50359
NOTIMESTAMPS = 50363
LANG_EN = 50259
LANG_ZH = 50260
LANG_FIRST, LANG_LAST = 50259, 50357     # <|en|> .. <|su|>, contiguous in the tokenizer


def gelu(x: np.ndarray) -> np.ndarray:
    """Exact (erf) GELU as in transformers' ACT2GELU, via Abramowitz-Stegun 7.1.26
    polynomial for erf (|err| < 1.5e-7), vectorised, no scipy."""
    a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
    z = x.astype(np.float32) * np.float32(0.70710678)          # erf(x / sqrt(2))
    t = 1.0 / (1.0 + 0.3275911 * np.abs(z))
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-z * z)
    y = np.copysign(y, z)
    return (0.5 * x * (1.0 + y)).astype(np.float32)


def layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    v = ((x - mu) ** 2).mean(-1, keepdims=True)
    return ((x - mu) / np.sqrt(v + eps) * w + b).astype(np.float32)


def softmax(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


class Whisper:
    def __init__(self, path: str):
        self.ck = Q35File(path)
        c = self.ck.config
        self.n_mels = c["num_mel_bins"]
        self.d = c["d_model"]
        self.h = c["encoder_attention_heads"]
        self.dh = self.d // self.h
        self.scale = float(self.dh ** -0.5)
        self.n_enc = c["encoder_layers"]
        self.n_dec = c["decoder_layers"]
        self.max_src = c["max_source_positions"]
        self.max_tgt = c["max_target_positions"]
        self.vocab = c["vocab_size"]
        self.eos = c.get("eos_token_id", EOS)
        # HF applies `suppress_tokens` at every step but never suppresses EOS there;
        # `begin_suppress_tokens` (220=<space>, 50257=<|endoftext|>) apply to the first
        # generated token only.
        self.suppress = np.asarray(sorted(set(c.get("suppress_tokens", [])) - {self.eos}), dtype=np.int64)
        self.begin_suppress = np.asarray(sorted(set(c.get("begin_suppress_tokens", []))), dtype=np.int64)
        self._w = {}

    def w(self, name: str) -> np.ndarray:
        hit = self._w.get(name)
        if hit is None:
            ref = self.ck.tensors[name]
            if ref.dtype != "f32":
                raise NotImplementedError(f"{name} is {ref.dtype}; this runtime reads the f32 container")
            hit = np.asarray(self.ck.get(name), dtype=np.float32)
            self._w[name] = hit
        return hit

    def lin(self, x, b, mod):
        y = x @ self.w(b + mod + ".weight").T
        if self.ck.has(b + mod + ".bias"):
            y += self.w(b + mod + ".bias")
        return y

    # -------------------------------------------------------------- encoder
    def _conv1d(self, x, w, b, stride=1):
        """x: (T, Cin), w: (Cout, Cin, K) -> (T', Cout). K=3, pad 1."""
        T = x.shape[0]
        K = w.shape[2]
        pad = K // 2
        xp = np.pad(x, ((pad, pad), (0, 0)))
        Tp = (T + 2 * pad - K) // stride + 1
        out = np.broadcast_to(b, (Tp, w.shape[0])).astype(np.float32).copy()
        for k in range(K):
            out += xp[k:k + stride * Tp:stride] @ w[:, :, k].T
        return out

    def encode(self, mel: np.ndarray) -> np.ndarray:
        """mel: (n_mels, 3000) -> encoder output (1500, d)."""
        x = mel.T.astype(np.float32)
        x = gelu(self._conv1d(x, self.w("model.encoder.conv1.weight"),
                              self.w("model.encoder.conv1.bias")))
        x = gelu(self._conv1d(x, self.w("model.encoder.conv2.weight"),
                              self.w("model.encoder.conv2.bias"), stride=2))
        x = x + self.w("model.encoder.embed_positions.weight")[: x.shape[0]]
        T, d, h, dh = x.shape[0], self.d, self.h, self.dh
        p = "model.encoder.layers.%d."
        for i in range(self.n_enc):
            b = p % i
            hx = layer_norm(x, self.w(b + "self_attn_layer_norm.weight"),
                            self.w(b + "self_attn_layer_norm.bias"))
            q = self.lin(hx, b, "self_attn.q_proj")
            k = self.lin(hx, b, "self_attn.k_proj")
            v = self.lin(hx, b, "self_attn.v_proj")
            q = (q.reshape(T, h, dh) * self.scale).transpose(1, 0, 2)
            k = k.reshape(T, h, dh).transpose(1, 0, 2)
            v = v.reshape(T, h, dh).transpose(1, 0, 2)
            s = q @ k.transpose(0, 2, 1)
            out = (softmax(s, -1) @ v).transpose(1, 0, 2).reshape(T, d)
            x = x + self.lin(out, b, "self_attn.out_proj")
            hx = layer_norm(x, self.w(b + "final_layer_norm.weight"), self.w(b + "final_layer_norm.bias"))
            x = x + self.lin(gelu(self.lin(hx, b, "fc1")), b, "fc2")
        return layer_norm(x, self.w("model.encoder.layer_norm.weight"),
                          self.w("model.encoder.layer_norm.bias"))

    # -------------------------------------------------------------- decoder
    def reset_decoder(self):
        self.kv = [None] * self.n_dec
        self.cross = [None] * self.n_dec
        self.kv_pos = 0

    def decode_step(self, tokens: np.ndarray, enc: np.ndarray) -> np.ndarray:
        """Feed new tokens (one or more, consecutive absolute positions) -> logits (T, vocab).
        Cross-attention K/V are computed from the encoder output once and cached."""
        T, d, h, dh = len(tokens), self.d, self.h, self.dh
        pos = np.arange(self.kv_pos, self.kv_pos + T)
        self.kv_pos += T
        x = (self.w("model.decoder.embed_tokens.weight")[tokens]
             + self.w("model.decoder.embed_positions.weight")[pos]).astype(np.float32)
        p = "model.decoder.layers.%d."
        for i in range(self.n_dec):
            b = p % i
            hx = layer_norm(x, self.w(b + "self_attn_layer_norm.weight"),
                            self.w(b + "self_attn_layer_norm.bias"))
            q = self.lin(hx, b, "self_attn.q_proj")
            k = self.lin(hx, b, "self_attn.k_proj")
            v = self.lin(hx, b, "self_attn.v_proj")
            q = (q.reshape(T, h, dh) * self.scale).transpose(1, 0, 2)
            k = k.reshape(T, h, dh).transpose(1, 0, 2)
            v = v.reshape(T, h, dh).transpose(1, 0, 2)
            if self.kv[i] is not None:
                k = np.concatenate([self.kv[i][0], k], axis=1)
                v = np.concatenate([self.kv[i][1], v], axis=1)
            self.kv[i] = (k, v)
            s = q @ k.transpose(0, 2, 1)
            if T > 1:
                n = k.shape[1]
                mask = np.triu(np.ones((T, n), dtype=bool), k=n - T + 1)
                s = np.where(mask, -1e9, s)
            out = (softmax(s, -1) @ v).transpose(1, 0, 2).reshape(T, d)
            x = x + self.lin(out, b, "self_attn.out_proj")
            # cross attention
            hx = layer_norm(x, self.w(b + "encoder_attn_layer_norm.weight"),
                            self.w(b + "encoder_attn_layer_norm.bias"))
            q = (self.lin(hx, b, "encoder_attn.q_proj").reshape(T, h, dh) * self.scale).transpose(1, 0, 2)
            if self.cross[i] is None:
                ek = self.lin(enc, b, "encoder_attn.k_proj").reshape(len(enc), h, dh).transpose(1, 0, 2)
                ev = self.lin(enc, b, "encoder_attn.v_proj").reshape(len(enc), h, dh).transpose(1, 0, 2)
                self.cross[i] = (ek, ev)
            ek, ev = self.cross[i]
            out = (softmax(q @ ek.transpose(0, 2, 1), -1) @ ev).transpose(1, 0, 2).reshape(T, d)
            x = x + self.lin(out, b, "encoder_attn.out_proj")
            hx = layer_norm(x, self.w(b + "final_layer_norm.weight"), self.w(b + "final_layer_norm.bias"))
            x = x + self.lin(gelu(self.lin(hx, b, "fc1")), b, "fc2")
        x = layer_norm(x, self.w("model.decoder.layer_norm.weight"),
                       self.w("model.decoder.layer_norm.bias"))
        return (x @ self.w("model.decoder.embed_tokens.weight").T).astype(np.float32)

    # -------------------------------------------------------------- generate
    def detect_language(self, enc: np.ndarray) -> int:
        """HF's detect_language: argmax over the 99 language tokens of the logits after <|sot|>."""
        self.reset_decoder()
        lg = self.decode_step(np.asarray([SOT], np.int64), enc)[-1]
        return int(LANG_FIRST + np.argmax(lg[LANG_FIRST:LANG_LAST + 1]))

    def transcribe_ids(self, mel: np.ndarray, lang_token: int | None = None, *,
                       max_new: int = 200, no_timestamps: bool = True):
        """Greedy decoding. Prompt: <|startoftranscript|> <|lang|> <|transcribe|> <|notimestamps|>.
        lang_token=None runs language detection on the <|sot|> logits first."""
        enc = self.encode(mel)
        if lang_token is None:
            lang_token = self.detect_language(enc)
        self.reset_decoder()
        prompt = [SOT, lang_token, TRANSCRIBE]
        if no_timestamps:
            prompt.append(NOTIMESTAMPS)
        logits = self.decode_step(np.asarray(prompt, np.int64), enc)[-1]
        ts = np.arange(50364, self.vocab, dtype=np.int64)          # timestamps + task/lang tokens
        ban = np.unique(np.concatenate([self.suppress, ts]))
        out = []
        for step in range(max_new):
            logits[ban] = -np.inf
            if step == 0:
                logits[self.begin_suppress] = -np.inf
            nxt = int(logits.argmax())
            if nxt == self.eos:
                break
            out.append(nxt)
            logits = self.decode_step(np.asarray([nxt], np.int64), enc)[-1]
        return out


def load_mel(path: str, max_seconds: float | None = None) -> np.ndarray:
    from .audio import load_wav, resample
    x, sr = load_wav(path)
    if max_seconds is not None:
        x = x[: int(max_seconds * sr)]
    if sr != SR:
        x = resample(x, sr, SR)
    return log_mel(x)


def transcribe(path_model: str, mel: np.ndarray, lang_token: int | None = None, **kw):
    m = Whisper(path_model)
    return m.transcribe_ids(mel, lang_token, **kw)