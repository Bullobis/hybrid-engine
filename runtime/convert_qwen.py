"""Convert a HuggingFace Qwen2 checkpoint into the HBEM container.

Layout matters: every tensor of layer i is written back to back, so one layer is
one contiguous span on disk and can be fetched with a single `pread`.  That is
the same property the MoE path relies on for expert records.

    python3 -m runtime.convert_qwen --src /path/to/qwen_dir --out models/qwen05b
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .format import Writer
from .quant import quantize
from .st import SafeTensors

# name in our container -> suffix in the HF checkpoint, per layer
LAYER_TENSORS = [
    ("ln1", "input_layernorm.weight", "f32"),
    ("q_w", "self_attn.q_proj.weight", "i8"),
    ("q_b", "self_attn.q_proj.bias", "f32"),
    ("k_w", "self_attn.k_proj.weight", "i8"),
    ("k_b", "self_attn.k_proj.bias", "f32"),
    ("v_w", "self_attn.v_proj.weight", "i8"),
    ("v_b", "self_attn.v_proj.bias", "f32"),
    ("o_w", "self_attn.o_proj.weight", "i8"),
    ("ln2", "post_attention_layernorm.weight", "f32"),
    ("gate_w", "mlp.gate_proj.weight", "i8"),
    ("up_w", "mlp.up_proj.weight", "i8"),
    ("down_w", "mlp.down_proj.weight", "i8"),
]


def convert(src_dir: str, out_prefix: str, block: int = 64, verify: bool = True,
            n_layers: int = 0):
    cfg_hf = json.load(open(os.path.join(src_dir, "config.json")))
    st = SafeTensors(os.path.join(src_dir, "model.safetensors"))
    t0 = time.time()
    w = Writer(out_prefix + ".hbe")
    nbytes = {"quant": 0, "f32": 0}

    def put(name, arr, kind, transpose=True):
        # store layer weights transposed, i.e. as (in, out), so inference is a
        # plain `x @ W` on a C-contiguous operand -- with the HF layout numpy
        # would copy the whole matrix on every matmul.  The embedding table is
        # indexed by token id, so it stays (vocab, d).
        if kind == "i8" and arr.ndim == 2 and transpose:
            arr = np.ascontiguousarray(arr.T)
        if kind == "f16":
            w.write_f16(name, arr)
            nbytes["f32"] += arr.size * 2
        elif kind == "i8" and arr.ndim == 2 and arr.shape[1] % block == 0:
            codes, sc, ze = quantize(arr.astype(np.float32), block)
            w.write_quant(name, codes, sc, ze, arr.shape, block)
            nbytes["quant"] += codes.size
        else:
            w.write_f32(name, arr.astype(np.float32))
            nbytes["f32"] += arr.size

    emb = st.get("model.embed_tokens.weight")
    put("embed", emb, "f16", transpose=False)
    del emb
    print(f"embed written ({time.time()-t0:.1f}s)", flush=True)

    n_layer = cfg_hf["num_hidden_layers"]
    keep = n_layer if not n_layers else min(n_layers, n_layer)
    for i in range(keep):
        for key, suffix, kind in LAYER_TENSORS:
            a = st.get(f"model.layers.{i}.{suffix}")
            put(f"L{i}.{key}", a, kind)
            del a
        print(f"layer {i} written", flush=True)
    put("final_norm", st.get("model.norm.weight"), "f32")
    st.close()

    cfg = {
        "arch": "qwen2",
        "hidden_size": cfg_hf["hidden_size"],
        "n_layer": keep,
        "n_head": cfg_hf["num_attention_heads"],
        "n_kv_head": cfg_hf["num_key_value_heads"],
        "head_dim": cfg_hf["hidden_size"] // cfg_hf["num_attention_heads"],
        "intermediate": cfg_hf["intermediate_size"],
        "vocab": cfg_hf["vocab_size"],
        "rope_theta": cfg_hf["rope_theta"],
        "rms_eps": cfg_hf["rms_norm_eps"],
        "max_pos": cfg_hf["max_position_embeddings"],
        "tie_embeddings": bool(cfg_hf.get("tie_word_embeddings", False)),
        "quant": "int8",
        "block": block,
        "format": "hbe/1",
    }
    size = w.close(cfg)
    print(f"wrote {out_prefix}.hbe  {size/1e6:.1f} MB  "
          f"(int8 {nbytes['quant']/1e6:.1f} M elems, f32 {nbytes['f32']/1e3:.0f} K)  "
          f"in {time.time()-t0:.1f}s")

    if verify:
        from .format import read_index
        idx = read_index(out_prefix + ".hbe")
        need = {"embed", "final_norm"} | {f"L{i}.{k}" for i in range(keep)
                                          for k, _, _ in LAYER_TENSORS}
        missing = need - set(idx.tensors)
        print("verify:", "OK" if not missing else f"MISSING {missing}")
    return out_prefix + ".hbe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/user/hbe_work/qwen")
    ap.add_argument("--out", default="models/qwen05b")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--n-layers", type=int, default=0,
                    help="0=all layers; N=keep only the first N (a self-speculative draft)")
    a = ap.parse_args()
    convert(a.src, a.out, a.block, n_layers=a.n_layers)


if __name__ == "__main__":
    main()