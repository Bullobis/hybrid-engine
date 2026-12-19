"""Frozen CLIP text tower (ViT-L/14, 23 layers, d=1024) + CLIP BPE tokenizer.

Weights come from `text_encoder/model.fp16.safetensors` (streamed tensor by tensor).
The conditioning tensor is transformers' `last_hidden_state`: the output of the
last transformer layer after `final_layer_norm` (77 x 1024), which is what
diffusers' `StableDiffusionPipeline.encode_prompt` uses when clip_skip is None.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import numpy as np

from .nn import F32, gelu_erf, layer_norm, linear

# ------------------------------------------------------------------ byte-level BPE


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class CLIPTokenizer:
    def __init__(self, model_dir: str | Path):
        d = Path(model_dir) / "tokenizer"
        if not (d / "vocab.json").exists():
            d = Path(model_dir)
        self.encoder = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        merges = [tuple(m.split(" ")) for m in (d / "merges.txt").read_text(encoding="utf-8").splitlines()[1:] if m]
        self.bpe_ranks = {m: i for i, m in enumerate(merges)}
        self.byte_encoder = _bytes_to_unicode()
        self.bos, self.eos = 49406, 49407
        self.pad = 0
        self.max_len = 77
        self._cache: dict[str, tuple[str, ...]] = {}
        self.pat = re.compile(
            r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|[^\s\w]+""")

    def _clean(self, text: str) -> str:
        text = html.unescape(html.unescape(text))
        text = re.sub(r"\s+", " ", text).strip()
        return text.lower()

    def _bpe(self, tok: str) -> tuple[str, ...]:
        hit = self._cache.get(tok)
        if hit is not None:
            return hit
        word = tuple(list(tok[:-1]) + [tok[-1] + "</w>"])
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            pair = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if pair not in self.bpe_ranks:
                break
            a, b = pair
            nw, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    nw.append(a + b); i += 2
                else:
                    nw.append(word[i]); i += 1
            word = tuple(nw)
        self._cache[tok] = word
        return word

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        L = max_len or self.max_len
        ids = [self.bos]
        for tok in self.pat.findall(self._clean(text)):
            if tok in ("<|startoftext|>", "<|endoftext|>"):
                ids.append(self.bos if tok[2] == "s" else self.eos)
                continue
            bt = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
            ids.extend(self.encoder[p] for p in self._bpe(bt))
            if len(ids) >= L - 1:
                break
        ids = ids[: L - 1] + [self.eos]
        return ids + [self.pad] * (L - len(ids))


# ------------------------------------------------------------------ text tower

class CLIPText:
    def __init__(self, st, layers: int = 23, d: int = 1024, heads: int = 16, ff: int = 4096):
        self.st = st
        self.layers, self.d, self.heads, self.ff = layers, d, heads, ff
        self.dh = d // heads
        self.scale = self.dh ** -0.5
        self.P = "text_model."

    def encode(self, ids: np.ndarray | list[int], return_all: bool = False):
        P = self.P
        ids = np.asarray(ids, dtype=np.int64)
        L = len(ids)
        tok = self.st.get(P + "embeddings.token_embedding.weight")
        x = tok[ids] + self.st.get(P + "embeddings.position_embedding.weight")[:L]
        x = x.astype(F32)
        causal = np.triu(np.full((L, L), -1e9, dtype=F32), 1)
        outs = []
        for i in range(self.layers):
            b = f"{P}encoder.layers.{i}."
            h = layer_norm(x, self.st.get(b + "layer_norm1.weight"), self.st.get(b + "layer_norm1.bias"))
            q = linear(h, self.st.get(b + "self_attn.q_proj.weight"), self.st.get(b + "self_attn.q_proj.bias"))
            k = linear(h, self.st.get(b + "self_attn.k_proj.weight"), self.st.get(b + "self_attn.k_proj.bias"))
            v = linear(h, self.st.get(b + "self_attn.v_proj.weight"), self.st.get(b + "self_attn.v_proj.bias"))
            q = (q.reshape(L, self.heads, self.dh) * self.scale).transpose(1, 0, 2)
            k = k.reshape(L, self.heads, self.dh).transpose(1, 0, 2)
            v = v.reshape(L, self.heads, self.dh).transpose(1, 0, 2)
            s = q @ k.transpose(0, 2, 1) + causal
            s = s - s.max(-1, keepdims=True)
            e = np.exp(s); e /= e.sum(-1, keepdims=True)
            o = (e @ v).transpose(1, 0, 2).reshape(L, self.d)
            x = x + linear(o, self.st.get(b + "self_attn.out_proj.weight"), self.st.get(b + "self_attn.out_proj.bias"))
            h = layer_norm(x, self.st.get(b + "layer_norm2.weight"), self.st.get(b + "layer_norm2.bias"))
            h = gelu_erf(linear(h, self.st.get(b + "mlp.fc1.weight"), self.st.get(b + "mlp.fc1.bias")))
            x = x + linear(h, self.st.get(b + "mlp.fc2.weight"), self.st.get(b + "mlp.fc2.bias"))
            outs.append(x)
        if return_all:
            return x, outs
        # SD pipelines use `last_hidden_state` = final layer output + final layer norm
        return layer_norm(outs[-1], self.st.get(P + "final_layer_norm.weight"),
                          self.st.get(P + "final_layer_norm.bias"))