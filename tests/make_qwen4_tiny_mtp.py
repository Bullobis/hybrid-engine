"""Build tests/data/qwen4_tiny_mtp: the tiny Qwen4 fixture plus randomly
initialised MTP draft-layer weights (bf16 dense + GPTQ-int4 experts) so the
speculative decoding path can be exercised without the 35B checkpoint."""
import json
import os
import shutil
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "data", "qwen4_tiny")
DST = os.path.join(HERE, "data", "qwen4_tiny_mtp")


def bf16(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return r


def _quant_fake(N, K, G, rng):
    w = rng.standard_normal((N, K)).astype(np.float32) * 0.03
    wq = bf16(w)
    from runtime.q35moe.pack import quant_q4
    qw, qz, sc, _, _ = quant_q4(wq, G=G)
    g_idx = (np.arange(K, dtype=np.int32) // G).astype(np.int32)
    return qw.astype(np.int32), qz.astype(np.int32), sc.astype(np.float16), g_idx


def build():
    sys.path.insert(0, os.path.dirname(HERE))
    os.makedirs(DST, exist_ok=True)
    for fn in ("config.json", "quantize_config.json", "model.safetensors"):
        shutil.copyfile(os.path.join(SRC, fn), os.path.join(DST, fn))
    cfg = json.load(open(os.path.join(SRC, "config.json")))
    c = cfg.get("text_config", cfg)
    H = c["hidden_size"]; hc = c["hc_count"]; lr = c["hc_lowrank"]
    nh = c["num_attention_heads"]; nkv = c["num_key_value_heads"]; hd = c["head_dim"]
    inter = c["moe_intermediate_size"]; ne = c["num_experts"]
    ih = c["indexer_n_heads"]; idim = c["indexer_head_dim"]
    G = 16
    rng = np.random.default_rng(1234)
    T = {}

    def bf(name, shape, scale=0.03, zero_norm=False):
        if zero_norm:
            a = np.zeros(shape, dtype=np.float32)
        else:
            a = rng.standard_normal(shape).astype(np.float32) * scale
        T[name] = bf16(a)

    bf("mtp.fc_embedding.weight", (H, H))
    bf("mtp.fc_hidden.weight", (H, H))
    bf("mtp.pre_fc_norm_embedding.weight", (H,), zero_norm=True)
    bf("mtp.pre_fc_norm_hidden.weight", (hc * H,), zero_norm=True)
    p = "mtp.hyper_connection_mixer."
    bf(p + "hc_norm.weight", (hc * H,), zero_norm=True)
    bf(p + "input_mix_weight_down.weight", (lr, hc * H))
    bf(p + "input_mix_weight_up.weight", (hc * H, lr))
    for part in ("attn_hyper_connection.", "mlp_hyper_connection."):
        p = "mtp.layers.0." + part
        bf(p + "hc_norm.weight", (hc * H,), zero_norm=True)
        bf(p + "input_mix_weight_down.weight", (lr, hc * H))
        bf(p + "input_mix_weight_up.weight", (hc * H, lr))
        bf(p + "block_inject_weight.weight", (hc, hc * H))
    p = "mtp.layers.0.self_attn."
    bf(p + "q_proj.weight", (nh * 2 * hd, H))
    bf(p + "k_proj.weight", (nkv * hd, H))
    bf(p + "v_proj.weight", (nkv * hd, H))
    bf(p + "o_proj.weight", (H, nh * hd))
    bf(p + "q_norm.weight", (hd,), zero_norm=True)
    bf(p + "k_norm.weight", (hd,), zero_norm=True)
    bf(p + "indexer.index_qk_proj.weight", ((ih + 1) * idim, H))
    bf(p + "indexer.q_layernorm.weight", (idim,), zero_norm=True)
    bf(p + "indexer.k_layernorm.weight", (idim,), zero_norm=True)
    p = "mtp.layers.0.mlp."
    bf(p + "gate.weight", (ne, H))
    bf(p + "shared_expert.gate_proj.weight", (inter, H))
    bf(p + "shared_expert.up_proj.weight", (inter, H))
    bf(p + "shared_expert.down_proj.weight", (H, inter))
    bf(p + "shared_expert_gate.weight", (1, H))
    for e in range(ne):
        for proj, (N, K) in (("gate_proj", (inter, H)), ("up_proj", (inter, H)), ("down_proj", (H, inter))):
            qw, qz, sc, gi = _quant_fake(N, K, G, rng)
            ep = p + f"experts.{e}.{proj}."
            T[ep + "qweight"] = qw.astype("<i4")
            T[ep + "qzeros"] = qz.astype("<i4")
            T[ep + "scales"] = sc.astype("<f2")
            T[ep + "g_idx"] = gi.astype("<i4")

    # serialise as safetensors
    def to_bytes(a):
        if a.dtype == np.uint16:
            return a.astype("<u2").tobytes(), "BF16"
        if a.dtype == np.int32:
            return a.astype("<i4").tobytes(), "I32"
        if a.dtype == np.float16:
            return a.astype("<f2").tobytes(), "F16"
        raise TypeError(a.dtype)
    hdr = {}
    chunks = []
    off = 0
    for k in sorted(T):
        b, dt = to_bytes(T[k])
        hdr[k] = {"dtype": dt, "shape": list(T[k].shape), "data_offsets": [off, off + len(b)]}
        chunks.append(b)
        off += len(b)
    js = json.dumps(hdr).encode()
    js += b" " * ((8 - len(js) % 8) % 8)
    with open(os.path.join(DST, "mtp.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for b in chunks:
            f.write(b)
    print("wrote", os.path.join(DST, "mtp.safetensors"), len(T), "tensors")


if __name__ == "__main__":
    build()
