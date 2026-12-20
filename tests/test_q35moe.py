"""Tests for the Qwen3.5-MoE (35B-A3B) runtime.

1. Kernel unit tests: C++ kernels vs the numpy reference (bf16 GEMV, GPTQ int4
   GEMV, gated delta rule with GQA head mapping, elementwise helpers).
2. Full-model parity: a tiny random qwen3_5_moe model (4 layers, 8 experts,
   GPTQ-quantised experts) is saved as a fake GPTQ checkpoint directory and the
   runtime's logits are compared with transformers' Qwen3_5MoeForCausalLM on
   exactly the dequantised weights -- for the full prompt and for an
   incremental (prefill + decode) pass that exercises both cache paths.
3. Real checkpoint smoke test (skipped unless Q35MOE_DIR points at the
   downloaded 35B GPTQ-Int4 directory).
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime.q35moe.kernels import Kernels, _gptq4_dequant  # noqa: E402
from runtime.q35moe.model import Q35MoeModel            # noqa: E402

REAL_DIR = os.environ.get("Q35MOE_DIR", "")


# --------------------------------------------------------------------------- helpers
def write_safetensors(path: str, tensors: dict):
    """Minimal safetensors writer: tensors maps name -> (dtype_str, ndarray)."""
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


def pack_gptq4(W: np.ndarray, G: int):
    """Quantise W (N,K) f32 to AutoGPTQ int4 (sym, zero=8, contiguous groups).

    Returns (qweight I32 (K/8,N), qzeros I32 (K/G,N/8), scales F16 (K/G,N),
    g_idx I32 (K,), W_dequant (N,K) f32, plus the same tensors in canonical
    (K,N) order for the dequant check)."""
    N, K = W.shape
    assert K % G == 0 and N % 8 == 0
    ng = K // G
    Wg = W.reshape(N, ng, G)
    scale = (np.abs(Wg).max(-1) / 7.0)
    scale = np.where(scale < 1e-8, 1e-8, scale).astype(np.float16).astype(np.float32)
    sc_kn = np.ascontiguousarray(scale.T.astype(np.float16))       # (ng, N) fp16, kernel layout
    q = np.clip(np.round(Wg / scale[..., None] + 8.0), 0, 15).astype(np.uint32)
    q = q.transpose(1, 2, 0).reshape(K, N)                       # (K, N)
    qw = np.zeros((K // 8, N), dtype=np.uint32)
    for j in range(8):
        qw |= q[j::8] << (4 * j)
    qz = np.zeros((ng, N // 8), dtype=np.uint32)
    for j in range(8):
        qz |= np.uint32(8) << (4 * j)
    assert np.array_equal(qz, np.full_like(qz, 0x88888888))
    qz = np.full((ng, N // 8), 0x88888888, dtype=np.uint32)
    Wd = (q.astype(np.float32) - 8.0) * np.repeat(scale.T, G, axis=0)   # (K,N)
    g_idx = (np.arange(K, dtype=np.int32) // G).astype(np.int32)
    return qw.astype(np.int32), qz.astype(np.int32), sc_kn, g_idx, Wd.T.astype(np.float32)


def quantize_matrix(W: np.ndarray, qmax: int = 127, G: int = 128, zero_center: bool = True):
    """8-bit variant used for dense layers: W (N,K) f32 -> (int8, f32 scales)."""
    N, K = W.shape
    ng = K // G
    Wg = W.reshape(N, ng, G)
    s = np.abs(Wg).max(-1).max(-1) / qmax
    s = np.where(s < 1e-12, 1e-12, s).astype(np.float32)
    q = np.clip(np.round(Wg / s[:, None, None]), -qmax, qmax).astype(np.int8).reshape(N, K)
    Wd = (q.astype(np.float32).reshape(N, ng, G) * s[:, None, None]).reshape(N, K)
    return q, s.astype(np.float32), Wd


# --------------------------------------------------------------------------- 1. kernels
def test_kernels_bf16_gemv():
    kc, kn = Kernels(), Kernels(lib=None)
    rng = np.random.default_rng(0)
    for T, K, N in [(1, 2048, 512), (1, 2048, 8192), (3, 2048, 512), (1, 64, 32), (5, 128, 1024)]:
        x = rng.standard_normal((T, K)).astype(np.float32)
        u = (rng.standard_normal((N, K)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        yc = kc.bf16_gemv(x, u.copy())
        yn = kn.bf16_gemv(x, u.copy())
        assert np.allclose(yc, yn, atol=1e-4, rtol=1e-5)


def test_kernels_gptq4_gemv():
    kc, kn = Kernels(), Kernels(lib=None)
    rng = np.random.default_rng(1)
    for K, N, G in [(2048, 512, 128), (2048, 2048, 128), (512, 2048, 128), (256, 64, 128), (128, 48, 64)]:
        W = rng.standard_normal((N, K)).astype(np.float32) * 0.02
        qw, qz, sc, g_idx, Wd = pack_gptq4(W, G)
        assert np.array_equal(g_idx, np.arange(K) // G)
        # dequantiser reference agrees with the quantiser's own reconstruction
        Wref = _gptq4_dequant(qw, qz, sc, K, N, G).T
        assert np.allclose(Wref, Wd, atol=1e-6)
        x = rng.standard_normal((2, K)).astype(np.float32)
        yc = kc.gptq4_gemv(x, qw, qz, sc, K, N, G)
        yn = kn.gptq4_gemv(x, qw, qz, sc, K, N, G)
        yr = x @ Wd.T
        assert np.abs(yc - yn).max() < 1e-4
        assert np.abs(yc - yr).max() < 1e-4


def test_kernels_delta_scan_gqa():
    kc, kn = Kernels(), Kernels(lib=None)
    rng = np.random.default_rng(2)
    for T, Hk, Hv, K, V in [(4, 3, 6, 32, 64), (1, 16, 32, 128, 128), (3, 2, 4, 16, 16)]:
        q = rng.standard_normal((T, Hk, K)).astype(np.float32)
        k = rng.standard_normal((T, Hk, K)).astype(np.float32)
        v = rng.standard_normal((T, Hv, V)).astype(np.float32)
        g = -np.abs(rng.standard_normal((T, Hv))).astype(np.float32)
        beta = rng.random((T, Hv)).astype(np.float32)
        S1 = np.zeros((Hv, K, V), np.float32)
        S2 = S1.copy()
        oc = kc.delta_scan(q, k, v, g, beta, S1)
        on = kn.delta_scan(q, k, v, g, beta, S2)
        assert np.abs(oc - on).max() < 1e-4
        assert np.abs(S1 - S2).max() < 1e-4


def test_kernels_elementwise():
    kc = Kernels()
    rng = np.random.default_rng(3)
    a = rng.standard_normal(257).astype(np.float32)
    b = rng.standard_normal(257).astype(np.float32)
    want = a / (1 + np.exp(-a)) * b
    assert np.abs(kc.silu_mul(a.copy(), b) - want).max() < 1e-5
    y = np.full(17, 1.5, np.float32)
    x = rng.standard_normal(17).astype(np.float32)
    kc.add_scaled(y, x, -0.75)
    assert np.allclose(y, 1.5 - 0.75 * x, atol=1e-6)


# --------------------------------------------------------------------------- 2. tiny model parity
def _tiny_config():
    from transformers import Qwen3_5MoeTextConfig
    return Qwen3_5MoeTextConfig(
        vocab_size=101, hidden_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=32, linear_conv_kernel_dim=4,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, moe_intermediate_size=64, shared_expert_intermediate_size=40,
        num_experts=8, num_experts_per_tok=2, max_position_embeddings=128,
        tie_word_embeddings=False, rms_norm_eps=1e-6,
        rope_parameters=dict(mrope_interleaved=True, mrope_section=[2, 1, 1],
                             rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.25),
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )


def build_tiny_checkpoint(tmpdir: str, G: int = 64):
    """Random tiny qwen3_5_moe -> fake GPTQ dir + the dequantised HF state dict."""
    import torch
    from transformers import Qwen3_5MoeForCausalLM
    torch.manual_seed(0)
    cfg = _tiny_config()
    ref = Qwen3_5MoeForCausalLM(cfg).float().eval()
    sd = {k: v.detach().numpy() for k, v in ref.state_dict().items()}
    out, ref_sd = {}, {}
    cfgd = json.loads(cfg.to_json_string())
    for k, v in sd.items():
        name = k if k == "lm_head.weight" else "model.language_model." + k[len("model."):]
        if k == "model.layers.0.mlp.experts.gate_up_proj":
            e = v.shape[0]
            inter = v.shape[1] // 2
            for ei in range(e):
                for proj, mat in (("gate_proj", v[ei, :inter]), ("up_proj", v[ei, inter:])):
                    qw, qz, sc, gi, Wd = pack_gptq4(mat, G)
                    pre = f"model.language_model.layers.0.mlp.experts.{ei}.{proj}."
                    out[pre + "qweight"] = ("I32", qw)
                    out[pre + "qzeros"] = ("I32", qz)
                    out[pre + "scales"] = ("F16", sc)
                    out[pre + "g_idx"] = ("I32", gi)
                    ref_sd[pre + "deq"] = Wd
        elif k == "model.layers.0.mlp.experts.down_proj":
            for ei in range(v.shape[0]):
                qw, qz, sc, gi, Wd = pack_gptq4(v[ei], G)
                pre = f"model.language_model.layers.0.mlp.experts.{ei}.down_proj."
                out[pre + "qweight"] = ("I32", qw)
                out[pre + "qzeros"] = ("I32", qz)
                out[pre + "scales"] = ("F16", sc)
                out[pre + "g_idx"] = ("I32", gi)
                ref_sd[pre + "deq"] = Wd
        elif k.endswith("experts.gate_up_proj") or k.endswith("experts.down_proj"):
            continue
        else:
            # bf16 storage (round to bf16 first so both sides see identical weights)
            u = (v.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
            out[name] = ("BF16", u.reshape(v.shape) if v.ndim else u)
            ref_sd[name] = (u.astype(np.uint32) << 16).view(np.float32)
    # 4 layers: quantise experts for every layer
    for li in range(1, cfg.num_hidden_layers):
        gu = sd[f"model.layers.{li}.mlp.experts.gate_up_proj"]
        dn = sd[f"model.layers.{li}.mlp.experts.down_proj"]
        inter = gu.shape[1] // 2
        for ei in range(gu.shape[0]):
            for proj, mat in (("gate_proj", gu[ei, :inter]), ("up_proj", gu[ei, inter:])):
                qw, qz, sc, gi, Wd = pack_gptq4(mat, G)
                pre = f"model.language_model.layers.{li}.mlp.experts.{ei}.{proj}."
                out[pre + "qweight"] = ("I32", qw)
                out[pre + "qzeros"] = ("I32", qz)
                out[pre + "scales"] = ("F16", sc)
                out[pre + "g_idx"] = ("I32", gi)
                ref_sd[pre + "deq"] = Wd
            qw, qz, sc, gi, Wd = pack_gptq4(dn[ei], G)
            pre = f"model.language_model.layers.{li}.mlp.experts.{ei}.down_proj."
            out[pre + "qweight"] = ("I32", qw)
            out[pre + "qzeros"] = ("I32", qz)
            out[pre + "scales"] = ("F16", sc)
            out[pre + "g_idx"] = ("I32", gi)
            ref_sd[pre + "deq"] = Wd
    cfgd["quantization_config"] = {"bits": 4, "group_size": G, "sym": True, "desc_act": False,
                                   "static_groups": False, "quant_method": "gptq"}
    with open(os.path.join(tmpdir, "config.json"), "w") as f:
        json.dump(cfgd, f)
    write_safetensors(os.path.join(tmpdir, "model.safetensors"), out)
    return cfg, ref, ref_sd


def load_ref_with_dequant(ref, ref_sd):
    import torch
    sd = ref.state_dict()
    for li in range(ref.config.num_hidden_layers):
        E = ref.config.num_experts
        gu = np.stack([np.concatenate([
            ref_sd[f"model.language_model.layers.{li}.mlp.experts.{e}.gate_proj.deq"],
            ref_sd[f"model.language_model.layers.{li}.mlp.experts.{e}.up_proj.deq"]], 0)
            for e in range(E)])
        dn = np.stack([ref_sd[f"model.language_model.layers.{li}.mlp.experts.{e}.down_proj.deq"]
                       for e in range(E)])
        sd[f"model.layers.{li}.mlp.experts.gate_up_proj"] = torch.tensor(gu)
        sd[f"model.layers.{li}.mlp.experts.down_proj"] = torch.tensor(dn)
    for k, v in ref_sd.items():
        if k.endswith(".deq"):
            continue
        kk = k if k == "lm_head.weight" else "model." + k[len("model.language_model."):]
        sd[kk] = torch.tensor(v)
    ref.load_state_dict(sd, strict=True)
    return ref.float().eval()


@pytest.mark.skipif(not os.environ.get("Q35MOE_RUN_TINY", "1") == "1", reason="tiny parity disabled")
def test_tiny_model_matches_transformers():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    with tempfile.TemporaryDirectory() as td:
        cfg, ref, ref_sd = build_tiny_checkpoint(td)
        ref = load_ref_with_dequant(ref, ref_sd)
        ids = np.array([3, 17, 42, 7, 99, 1, 50, 8, 12], dtype=np.int64)
        with torch.no_grad():
            want = ref(torch.tensor(ids)[None]).logits[0].numpy()

            m = Q35MoeModel(td, backend="cpp")
            h = m.forward(ids)
            got = m.logits(h)
        assert np.isfinite(got).all()
        err = np.abs(got - want).max()
        scale = np.abs(want).max()
        print("cpp  max|diff| %.3e (logit scale %.2f)" % (err, scale))
        assert err < 2e-3 * max(1.0, scale)

        # numpy backend follows the same math (just slower); check on the tail
        m2 = Q35MoeModel(td, backend="numpy")
        got2 = m2.logits(m2.forward(ids))
        assert np.abs(got2 - got).max() < 2e-4

        # incremental decode: prefill 5 tokens, then feed the rest one by one
        m3 = Q35MoeModel(td, backend="cpp")
        h3 = m3.forward(ids[:5], last_only=True)
        l3 = [m3.logits(h3)[0]]
        for t in ids[5:]:
            l3.append(m3.logits(m3.forward(np.array([t]), last_only=True))[0])
        got3 = np.stack(l3)
        ierr = np.abs(got3 - want[4:]).max()
        print("incremental max|diff| %.3e" % ierr)
        assert ierr < 2e-3 * max(1.0, scale)

        # reset() must make the model stateless between conversations
        m3.reset()
        got4 = m3.logits(m3.forward(ids))
        assert np.abs(got4 - got).max() < 1e-4


# --------------------------------------------------------------------------- 3. real checkpoint
@pytest.mark.skipif(not os.path.isdir(REAL_DIR), reason="Q35MOE_DIR not set")
def test_real_checkpoint_smoke():
    m = Q35MoeModel(REAL_DIR, max_pos=256)
    assert m.n_layer == 40 and m.n_expert == 256 and m.topk == 8
    assert m.layer_types.count("full_attention") == 10
    h = m.forward(np.array([9707]), last_only=True)
    lg = m.logits(h)
    assert np.isfinite(lg).all()
    top = np.argsort(-lg[0])[:5]
    print("next-token top5:", top.tolist(), lg[0][top].round(3).tolist())
    assert float(lg[0].max()) > 5.0

# --------------------------------------------------------------------------- 4. packed dense path
def test_pack_q8_q4_kernels_and_runtime(tmp_path=None):
    """quant_q8 / quant_q4 + int8 kernel, and the runtime's packed dispatch on a tiny dir."""
    import runtime.q35moe.pack as PK
    rng = np.random.default_rng(7)
    W = rng.standard_normal((256, 256)).astype(np.float32) * 0.02
    u = (W.view(np.uint32) >> 16).astype(np.uint16).reshape(256, 256)
    Wb = PK.bf16_to_f32(u)
    # q8: per-row scale, kernel vs numpy
    w8, s8, e8, t8 = PK.quant_q8(u)
    assert w8.dtype == np.int8 and w8.shape == (256, 256)
    assert (e8 / t8) ** 0.5 < 0.02
    kc = Kernels()
    x = rng.standard_normal((3, 256)).astype(np.float32)
    yc = kc.int8_gemv(x, w8, s8)
    assert np.abs(yc - (x @ (w8.astype(np.float32) * s8[:, None]).T)).max() < 1e-4
    assert np.abs(yc - x @ Wb.T).max() < 0.05 * np.abs(x @ Wb.T).max()
    # q4: AutoGPTQ pack, dequant + kernel agreement
    qw, qz, sc, e4, t4 = PK.quant_q4(u, G=128)
    assert qw.shape == (32, 256) and qz.shape == (2, 32) and sc.shape == (2, 256)
    assert (e4 / t4) ** 0.5 < 0.2
    Wd = _gptq4_dequant(qw, qz, sc, 256, 256, 128).T
    assert np.abs(Wd - Wb).max() < 0.15 * np.abs(Wb).max()
    y4 = kc.gptq4_gemv(x, qw, qz, sc, 256, 256, 128)
    assert np.abs(y4 - x @ Wd.T).max() < 1e-4
    y4n = Kernels(lib=None).gptq4_gemv(x, qw, qz, sc, 256, 256, 128)
    assert np.abs(y4 - y4n).max() < 1e-4


def _tiny_packed(tmpdir: str, bits: int):
    """Re-quantise the tiny model's dense bf16 matrices with pack.quant_q8/quant_q4."""
    import runtime.q35moe.pack as PK
    ck = PK.SafetensorsDir(tmpdir)
    nm = "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"
    N, K = ck.info(nm)[1]
    u = ck.get(nm)
    if bits == 4:                      # quant_q4 needs N % 16 == 0; tiny shared expert has N=40
        u = np.ascontiguousarray(u[:32])
    out_dir = os.path.join(tmpdir, "packed")
    meta = {}
    tens = []
    if bits == 8:
        q, s, e, t = PK.quant_q8(u)
        tens += [(nm + ".qweight", q), (nm + ".scales", s)]
        meta[nm] = {"fmt": "q8", "N": N, "K": K}
    else:
        qw, qz, sc, e, t = PK.quant_q4(u, G=64)
        tens += [(nm + ".qweight", qw), (nm + ".qzeros", qz), (nm + ".scales", sc)]
        meta[nm] = {"fmt": "q4g64", "N": N, "K": K}
    man = {"format": "hbe-q35moe-dense-v1", "bits": bits, "group": 64, "weights": meta}
    PK._write_packed(out_dir, iter(tens), man)
    return nm, u


def test_runtime_packed_dispatch():
    pytest.importorskip("torch")
    with tempfile.TemporaryDirectory() as td:
        cfg, ref, ref_sd = build_tiny_checkpoint(td)
        nm, u = _tiny_packed(td, bits=8)
        m = Q35MoeModel(td, backend="cpp")
        assert m.packed is not None
        x = np.random.default_rng(1).standard_normal((2, u.shape[1])).astype(np.float32)
        got = m._lin(x, nm)
        w8, s8, _, _ = __import__("runtime.q35moe.pack", fromlist=["x"]).quant_q8(u)
        want = x @ (w8.astype(np.float32) * s8[:, None]).T
        assert np.abs(got - want).max() < 1e-4
        m2 = Q35MoeModel(td, backend="cpp", packed="none")
        assert m2.packed is None
        got2 = m2._lin(x, nm)
        assert np.abs(got2 - x @ ((u.astype(np.uint32) << 16).view(np.float32)).T).max() < 1e-4
    with tempfile.TemporaryDirectory() as td:
        cfg, ref, ref_sd = build_tiny_checkpoint(td)
        nm, u = _tiny_packed(td, bits=4)
        m = Q35MoeModel(td, backend="cpp")
        x = np.random.default_rng(2).standard_normal((2, u.shape[1])).astype(np.float32)
        got = m._lin(x, nm)
        w8, s8, _, _ = __import__("runtime.q35moe.pack", fromlist=["x"]).quant_q8(u)  # noqa: F841
        qw, qz, sc, _, _ = __import__("runtime.q35moe.pack", fromlist=["x"]).quant_q4(u, G=64)
        Wd = _gptq4_dequant(qw, qz, sc, u.shape[1], u.shape[0], 64).T
        assert np.abs(got - x @ Wd.T).max() < 1e-4
