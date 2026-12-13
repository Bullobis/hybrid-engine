"""KV-state model: MiniMax full-attention vs hybrid linear attention, MNN quant.

Sources:
  MiniMax-M2 tech report: 62 layers, GQA 48Q/8KV, 192K context, full attention
      in every layer; the report explicitly rejected recurrent/compressed
      attention states because of prefix-caching and low-precision sensitivity.
  MiniMax-01 README / blog: 80 layers, 7 lightning : 1 softmax, 456B/45.9B,
      1M training / 4M inference context.
  MiniMaxText01LightningAttention: fixed (batch, heads, d, d) `kv` state,
      decode is O(1) per token (`kv = ratio*kv + k_i*v_i; out = q_i @ kv`).
  MNN-LLM paper / aliyun article: Key int4/int8 (fixed head_dim reduction),
      Value fp8 (avoid re-quantising existing values as seq_len grows).
  MNN 3.6.x: LinearAttention L=1 decode fast path, prefix disk cache fixes.
"""
from __future__ import annotations
from .config import ModelCfg

# bytes per KV scalar, split K and V
QUANT = {
    "fp16": (2.0, 2.0),
    "mnn":  (0.5, 1.0),   # K=int4, V=fp8
}
FIXED_STATE_BYTES = 4.0   # fp32 recurrent state of a linear-attention layer


def kv_bytes(m: ModelCfg, seq_len: int, mode: str = "full", quant: str = "fp16") -> float:
    """Total KV/state bytes at a given sequence length."""
    kb, vb = QUANT[quant]
    per_token_per_layer = m.kv_heads * m.head_dim * (kb + vb)
    if mode == "full":
        return m.layers * per_token_per_layer * seq_len
    if mode == "hybrid_linear":
        linear = m.linear_layers * m.q_heads * m.head_dim * m.head_dim * FIXED_STATE_BYTES
        softmax = m.softmax_layers * per_token_per_layer * seq_len
        return linear + softmax
    if mode == "linear":
        return m.layers * m.q_heads * m.head_dim * m.head_dim * FIXED_STATE_BYTES
    raise ValueError(mode)


def prefix_cacheable(mode: str) -> bool:
    """M2 report: recurrent states lack a native prefix-caching path."""
    return mode == "full"


def report(m: ModelCfg, quant: str = "fp16") -> list[dict]:
    rows = []
    for seq in (4096, 32768, 65536, 196608):
        row = {"seq": seq}
        for mode in ("full", "hybrid_linear", "linear"):
            row[mode] = kv_bytes(m, seq, mode, quant) / (1024 ** 3)
        rows.append(row)
    return rows
