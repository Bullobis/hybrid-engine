#!/usr/bin/env python3
"""Build the tiny Qwen4-MoE reference fixture used by tests/test_qwen4moe.py.

MUST be run with transformers >= 5.27 (which ships ``qwen4_moe``), e.g.

    PYTHONPATH=/home/user/hbe_work/tf527 python3 tools/make_qwen4_tiny.py \
        --out tests/data/qwen4_tiny

What it produces:
  tests/data/qwen4_tiny/config.json, quantize_config.json, model.safetensors
      a fake palmfuture-style GPTQ checkpoint: routed experts quantised to
      GPTQ int4 (group 16) with AutoGPTQ layout, everything else bf16-rounded,
      PLE n-gram table stored as 2 shards.
  tests/data/qwen4_tiny/reference.npz
      ids_full (20 token ids, one EOS inside), logits_full (20, V) from a
      single full forward, logits_inc (20, V) from a prefill of 12 tokens
      followed by 8 single-token cached steps.  The reference model uses the
      *dequantised* expert weights and bf16-rounded dense weights so that it
      matches what the runtime reads bit-for-bit.
"""
from __future__ import annotations

import argparse
import json
import os
import struct

import numpy as np
import torch

from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

TINY = dict(
    vocab_size=128, hidden_size=32, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
    head_dim=16, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
    shared_expert_intermediate_size=16, linear_num_key_heads=2, linear_num_value_heads=4,
    linear_key_head_dim=8, linear_value_head_dim=8, hc_count=2, hc_lowrank=8,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=8,
    indexer_compress_ratio=4, layer_types=["linear_attention", "linear_attention", "full_attention"],
    ple_layer_ids=[2], ple_embed_dim=16, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=20,
    make_ngram_vocab_size_divisible_by=8, split_ngram_parts=2, ple_conv_kernel_size=4,
    linear_conv_kernel_dim=4,
    rope_parameters={"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                     "partial_rotary_factor": 0.25, "rope_theta": 1e7, "rope_type": "default"},
    seed=1234, bos_token_id=1, eos_token_id=2, max_position_embeddings=512,
)
GROUP = 16
PREFIX = "model.language_model."


def bf16_round(a: np.ndarray) -> np.ndarray:
    """Round f32 array to bf16 (RNE) and return as f32."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
    return ((u >> 16).astype(np.uint32) << 16).view(np.float32).reshape(a.shape)


def to_bf16_u16(a: np.ndarray) -> np.ndarray:
    f = bf16_round(np.asarray(a, dtype=np.float32))
    return (f.view(np.uint32) >> 16).astype(np.uint16)


def pack_gptq4(W: np.ndarray, G: int):
    """W (N,K) f32 -> AutoGPTQ int4 (sym, zero=8, contiguous groups); returns
    (qweight I32 (K/8,N), qzeros I32 (K/G,N/8), scales F16 (K/G,N), g_idx I32 (K,), W_dequant)."""
    N, K = W.shape
    assert K % G == 0 and N % 8 == 0
    ng = K // G
    Wg = W.reshape(N, ng, G)
    s = (np.abs(Wg).max(axis=2) / 7.0).T                                         # (ng, N)
    s = np.where(s < 1e-8, 1e-8, s).astype(np.float16)
    sf = s.astype(np.float32)
    q = np.clip(np.rint(Wg / sf.T[:, :, None] + 8.0), 0, 15).astype(np.uint32)    # (N, ng, G)
    # pack qweight: qweight[k8, o] holds W[k8*8+j, o] in nibble j
    qk = np.ascontiguousarray(q.transpose(1, 2, 0)).reshape(K, N)               # (K, N)
    qw = np.zeros((K // 8, N), dtype=np.uint32)
    for j in range(8):
        qw |= qk[j::8] << (4 * j)
    # qzeros: 0x88888888 (zero point 8) packed, shape (ng, N/8)
    qz = np.full((ng, N // 8), -0x77777778, dtype=np.int32)
    Wd = ((q.astype(np.float32) - 8.0) * sf.T[:, :, None]).reshape(N, K)   # (N,K), already in W order
    return qw.view(np.int32), qz, s, np.arange(K, dtype=np.int32) // G, Wd.astype(np.float32)


def write_safetensors(path: str, tensors: dict):
    header, chunks, off = {}, [], 0
    for name, (dt, arr) in tensors.items():
        arr = np.ascontiguousarray(arr)
        raw = arr.tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hb = json.dumps(header).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    cfg = Qwen4MoeTextConfig(**TINY)
    model = Qwen4MoeForCausalLM(cfg).eval()
    sd = model.state_dict()

    tensors: dict[str, tuple] = {}

    def add(name, arr, dt):
        tensors[name] = (dt, arr)

    E = TINY["num_experts"]
    I = TINY["moe_intermediate_size"]
    for i in range(TINY["num_hidden_layers"]):
        gu = sd[f"model.layers.{i}.mlp.experts.gate_up_proj"].detach().cpu().numpy()   # (E,2I,H)
        dn = sd[f"model.layers.{i}.mlp.experts.down_proj"].detach().cpu().numpy()      # (E,H,I)
        gu_d = np.empty_like(gu)
        dn_d = np.empty_like(dn)
        for e in range(E):
            for j, mat in enumerate((gu[e, :I], gu[e, I:])):
                nm = f"{PREFIX}layers.{i}.mlp.experts.{e}.{'gate_proj' if j == 0 else 'up_proj'}."
                qw, qz, sc, gi, Wd = pack_gptq4(mat.astype(np.float32), GROUP)
                add(nm + "qweight", qw, "I32")
                add(nm + "qzeros", qz, "I32")
                add(nm + "scales", sc, "F16")
                add(nm + "g_idx", gi, "I32")
                if j == 0:
                    gu_d[e, :I] = Wd
                else:
                    gu_d[e, I:] = Wd
            qw, qz, sc, gi, Wd = pack_gptq4(dn[e].astype(np.float32), GROUP)
            nm = f"{PREFIX}layers.{i}.mlp.experts.{e}.down_proj."
            add(nm + "qweight", qw, "I32")
            add(nm + "qzeros", qz, "I32")
            add(nm + "scales", sc, "F16")
            add(nm + "g_idx", gi, "I32")
            dn_d[e] = Wd
        # feed the dequantised experts back into the reference model
        with torch.no_grad():
            model.model.layers[i].mlp.experts.gate_up_proj.copy_(torch.from_numpy(gu_d))
            model.model.layers[i].mlp.experts.down_proj.copy_(torch.from_numpy(dn_d))

    # bf16-round every remaining parameter / floating buffer so the reference matches the bf16 checkpoint
    with torch.no_grad():
        for n, p in model.named_parameters():
            if ".mlp.experts." in n:
                continue
            p.copy_(torch.from_numpy(bf16_round(p.detach().cpu().numpy())))
        for n, b in list(model.named_buffers()):
            if b.is_floating_point():
                b.copy_(torch.from_numpy(bf16_round(b.detach().cpu().numpy())))

    for n, p in model.named_parameters():
        if ".mlp.experts." in n:
            continue
        name = (PREFIX + n[len("model."):]) if n.startswith("model.") else n
        add(name, to_bf16_u16(p.detach().cpu().numpy()), "BF16")
    for n, b in model.named_buffers():
        name = PREFIX + n[len("model."):]
        arr = b.detach().cpu().numpy()
        add(name, arr.astype(np.int64), "I64")

    # PLE n-gram table -> 2 shards (like split_ngram_parts=2), from the bf16-rounded reference table
    flat_name = f"{PREFIX}layers.1.ple.ple_embedding.ngram_embedding.weight"
    W = tensors.pop(flat_name)[1]
    rows = W.shape[0]
    assert rows % 2 == 0
    Wf = bf16_round((W.astype(np.uint32) << 16).view(np.float32))
    for k in range(2):
        add(f"{PREFIX}layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight",
            (Wf[k * rows // 2:(k + 1) * rows // 2].view(np.uint32) >> 16).astype(np.uint16), "BF16")

    bf16_names = [n for n, (dt, _) in tensors.items() if dt == "BF16"]
    for n in bf16_names:   # tensors already hold bf16 bit patterns; keep as is
        pass
    # NB: add() stored bf16 tensors as uint16 bit patterns (to_bf16_u16 / >>16) -> dtype BF16
    write_safetensors(os.path.join(args.out, "model.safetensors"), tensors)

    tc = json.loads(json.dumps(cfg.to_dict()))
    cfg_out = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
               "text_config": tc, "eos_token_id": TINY["eos_token_id"],
               "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": GROUP,
                                       "desc_act": False, "sym": True}}
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg_out, f, indent=1)
    with open(os.path.join(args.out, "quantize_config.json"), "w") as f:
        json.dump({"bits": 4, "group_size": GROUP, "desc_act": False, "sym": True}, f)

    ids = np.array([5, 9, 11, 3, 17, 8, TINY["eos_token_id"], 4, 12, 6, 15, 7, 21, 2 + 1, 30, 33, 18, 25, 14, 40],
                   dtype=np.int64)
    ids[13] = 19
    ids_t = torch.from_numpy(ids)[None, :]
    with torch.no_grad():
        full = model(input_ids=ids_t, use_cache=False).logits[0].float().numpy()
        # incremental: prefill 12 then 8 single-token steps
        out = model(input_ids=ids_t[:, :12], use_cache=True)
        inc = [out.logits[0].float().numpy()]
        cache = out.past_key_values
        for t in range(12, len(ids)):
            out = model(input_ids=ids_t[:, t:t + 1], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            inc.append(out.logits[0].float().numpy())
        inc = np.concatenate(inc, axis=0)
    np.savez(os.path.join(args.out, "reference.npz"), ids=ids, logits_full=full, logits_inc=inc)
    # second reference: a large indexer budget disables QSA selection on this 20-token sequence
    cfg2d = dict(cfg.to_dict())
    cfg2d["indexer_budget"] = 64
    model2 = Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**cfg2d)).eval()
    model2.load_state_dict(model.state_dict())
    with torch.no_grad():
        nosel = model2(input_ids=ids_t, use_cache=False).logits[0].float().numpy()
    np.savez(os.path.join(args.out, "reference_nosel.npz"), ids=ids, logits_full=nosel)
    print("wrote", args.out, "tensors", len(tensors), "ids", ids.tolist())
    print("full[-1,:5]", full[-1, :5], "| inc-vs-full max|d| =", float(np.abs(full - inc).max()),
          "| qsa-vs-nosel max|d| =", float(np.abs(full - nosel).max()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())