"""Tests for the Qwen4-MoE (Qwen4-35B-A3B) runtime.

1. Full-model parity against transformers 5.27.1 on the tiny fixture in
   ``tests/data/qwen4_tiny`` (built by ``tools/make_qwen4_tiny.py``): 3 layers
   (2 GatedDeltaNet + 1 QSA-indexed attention), hyper-connections hc=2,
   Per-Layer Embedding with a 2-shard hashed n-gram table, 4 GPTQ-int4 experts
   (group 16), 20-token prompt with an EOS in the middle.
   * full forward (numpy and C++ kernels) -> reference logits
   * incremental decode (prefill 12 + 8 single tokens) -> reference logits
   * QSA selection: the tiny config's indexer_budget=8 (2 groups of 4) makes
     selection active from position 11 on; a copy with budget=64 (selection
     never triggers) must match the second reference exactly.
2. Dense packing: int4 (group 8) / int8 pack of the tiny checkpoint, then
   runtime with packed="require" stays close to the bf16 reference.
3. Real checkpoint smoke test (skipped unless QWEN4MOE_DIR points at the
   downloaded Qwen4-35B-A3B GPTQ-Int4 directory).
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime.qwen4moe.model import Qwen4MoeModel   # noqa: E402
from runtime.qwen4moe.pack import pack              # noqa: E402

TINY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "qwen4_tiny")
REAL_DIR = os.environ.get("QWEN4MOE_DIR", "")


def _refs():
    r = np.load(os.path.join(TINY, "reference.npz"))
    n = np.load(os.path.join(TINY, "reference_nosel.npz"))
    return r["ids"], r["logits_full"], r["logits_inc"], n["logits_full"]


# --------------------------------------------------------------------------- parity
@pytest.mark.parametrize("backend", ["numpy", "cpp"])
def test_tiny_full_and_incremental(backend):
    ids, full, inc, _ = _refs()
    m = Qwen4MoeModel(TINY, backend=backend, max_pos=64, packed="none")
    if backend == "cpp":
        assert m.backend == "cpp"
    lg = m.logits(m.forward(ids))
    assert lg.shape == full.shape
    assert np.abs(lg - full).max() < 1e-4
    assert np.array_equal(lg.argmax(-1), full.argmax(-1))

    m.reset()
    outs = [m.logits(m.forward(ids[:12]))]
    for t in range(12, len(ids)):
        outs.append(m.logits(m.forward(ids[t:t + 1])))
    got = np.concatenate(outs, axis=0)
    assert np.abs(got - inc).max() < 1e-4
    assert np.array_equal(got.argmax(-1), full.argmax(-1))


@pytest.mark.parametrize("backend", ["numpy", "cpp"])
def test_qsa_selection_branch(backend, tmp_path):
    ids, full, _, nosel = _refs()
    # the fixture really exercises selection: (20)//4 = 5 complete groups > budget/ratio = 2
    cfg = json.load(open(os.path.join(TINY, "config.json")))
    tc = cfg["text_config"]
    assert (len(ids)) // tc["indexer_compress_ratio"] > tc["indexer_budget"] // tc["indexer_compress_ratio"]
    assert np.abs(full - nosel).max() > 1e-3

    dst = tmp_path / "m"
    shutil.copytree(TINY, dst)
    cfg["text_config"]["indexer_budget"] = 64          # 16 groups > 5 -> selection never triggers
    (dst / "config.json").write_text(json.dumps(cfg))
    m = Qwen4MoeModel(str(dst), backend=backend, max_pos=64, packed="none")
    lg = m.logits(m.forward(ids))
    assert np.abs(lg - nosel).max() < 1e-4
    assert np.abs(lg - full).max() > 1e-3


def test_tiny_zoff_detection_and_kernel():
    # the fixture stores zero points directly (0x88888888 -> 8): no offset needed
    ids, full, _, _ = _refs()
    m = Qwen4MoeModel(TINY, backend="numpy", max_pos=64, packed="none")
    assert m.gptq_zoff == 0

    # synthetic q4 matrix in the AutoGPTQ / gptqmodel convention (qzeros store zero-1):
    # the kernel with zoff=1 must equal the reference dequantisation with zoff=1,
    # for both an AVX-512 friendly width and the scalar-tail width N=8.
    from runtime.q35moe.kernels import Kernels, _gptq4_dequant
    from runtime.q35moe.pack import quant_q4
    rng = np.random.default_rng(7)
    kc, kn = Kernels(threads=2), Kernels(threads=2, lib=None)
    for N, K, G in ((32, 64, 16), (8, 32, 8)):
        u16 = ((rng.standard_normal((N, K)).astype(np.float32) * 0.02).view(np.uint32) >> 16).astype(np.uint16)
        qw, qz, sc, _, _ = quant_q4(u16, G=G)
        qz7 = (qz - np.int32(0x11111111)).view(np.int32)          # every zero nibble 8 -> 7
        x = rng.standard_normal((2, K)).astype(np.float32)
        ref = x @ _gptq4_dequant(qw, qz7, sc, K, N, G, zoff=1)
        yc = kc.gptq4_gemv(x, qw, qz7, sc, K, N, G, zoff=1)
        yn = kn.gptq4_gemv(x, qw, qz7, sc, K, N, G, zoff=1)
        assert np.abs(yc - ref).max() < 1e-4
        assert np.abs(yn - ref).max() < 1e-4
        # the wrong offset changes the result by O(scale * sum x) -- i.e. this test is sensitive
        y0 = kc.gptq4_gemv(x, qw, qz7, sc, K, N, G, zoff=0)
        assert np.abs(y0 - ref).max() > 1e-3


# --------------------------------------------------------------------------- packing
@pytest.mark.parametrize("bits,tol,top1_min", [(8, 0.01, 0.9), (4, 0.05, 0.75)])
def test_dense_pack(bits, tol, top1_min, tmp_path):
    ids, full, _, _ = _refs()
    dst = tmp_path / "m"
    shutil.copytree(TINY, dst)
    pack(str(dst), bits=bits, group=8, log=lambda m: None, min_numel=1)
    man = json.load(open(dst / "packed" / "manifest.json"))
    assert man["format"] == "hbe-qwen4moe-dense-v1"
    assert man["weights"]
    m = Qwen4MoeModel(str(dst), backend="cpp", max_pos=64, packed="require")
    lg = m.logits(m.forward(ids))
    assert np.abs(lg - full).max() < tol
    assert (lg.argmax(-1) == full.argmax(-1)).mean() >= top1_min
    # packed=auto must find the same manifest; packed=none must ignore it
    m2 = Qwen4MoeModel(str(dst), backend="cpp", max_pos=64, packed="auto")
    assert m2.packed_manifest is not None and m2.packed_manifest["bits"] == bits
    m3 = Qwen4MoeModel(str(dst), backend="cpp", max_pos=64, packed="none")
    assert m3.packed_manifest is None


def test_pack_manifest_format_guard(tmp_path):
    from runtime.q35moe.pack import _write_packed
    dst = tmp_path / "m"
    shutil.copytree(TINY, dst)
    _write_packed(str(dst / "packed"), iter([("x", np.zeros(4, np.float32))]),
                  {"format": "hbe-q35moe-dense-v1", "bits": 4, "weights": {}})
    with pytest.raises(ValueError):
        Qwen4MoeModel(str(dst), backend="numpy", max_pos=64, packed="require")
    m = Qwen4MoeModel(str(dst), backend="numpy", max_pos=64, packed="auto")
    assert m.packed is None


# --------------------------------------------------------------------------- real checkpoint
@pytest.mark.skipif(not REAL_DIR or not os.path.isdir(REAL_DIR), reason="QWEN4MOE_DIR not set")
def test_real_checkpoint_smoke():
    m = Qwen4MoeModel(REAL_DIR, threads=2, max_pos=128, packed="auto")
    from tokenizers import Tokenizer
    assert m.n_layer == 40 and m.n_expert == 256 and m.topk == 8 and m.hc == 4
    assert len(m.ple_shards) in (1, 128)
    assert m.gptq_zoff == 1                      # palmfuture/gptqmodel checkpoint stores zero-1
    tok = Tokenizer.from_file(os.path.join(REAL_DIR, "tokenizer-compat", "tokenizer.json"))
    ids = np.asarray(tok.encode("The capital of France is").ids, dtype=np.int64)
    lg = m.logits(m.forward(ids, last_only=True))[0]
    assert lg.shape == (m.vocab,)
    assert np.isfinite(lg).all()
    assert tok.decode([int(lg.argmax())]) == " Paris" 

# --------------------------------------------------------------------------- kernels / prefetch
def test_avx2_build_and_prefetch(tmp_path):
    """The AVX2-only build (no AVX-512F compiled in) must match the reference
    logits, and the background prefetch API must be usable on any array."""
    import shutil
    import subprocess
    from runtime.q35moe.kernels import Kernels, _SRC

    k = Kernels(threads=2)
    assert isinstance(k.avx2, bool) and isinstance(k.avx512, bool)
    buf = np.zeros(1 << 16, dtype=np.float32)
    k.prefetch(buf)
    k.clear_prefetch()
    k.prefetch(buf)
    k.flush_prefetch()                      # blocks until the worker touched every page
    if k.lib is None:
        pytest.skip("C++ kernels unavailable")
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    so = tmp_path / "k_avx2.so"
    r = subprocess.run(["g++", "-O3", "-march=x86-64-v3", "-fopenmp", "-shared", "-fPIC",
                        "-std=c++17", _SRC, "-o", str(so), "-lm", "-pthread"],
                       capture_output=True, text=True, timeout=240)
    if r.returncode != 0:
        pytest.skip("AVX2 build failed: " + r.stderr[:200])
    code = r"""
import os, sys, numpy as np
sys.path.insert(0, os.environ["HBE_ROOT"])
from runtime.qwen4moe.model import Qwen4MoeModel
tiny = os.environ["HBE_TINY"]
m = Qwen4MoeModel(tiny, threads=2, backend="cpp", max_pos=64, packed="none", prefetch=True)
assert m.backend == "cpp"
assert m.lib.avx512 is False and m.lib.avx2 is True, (m.lib.avx512, m.lib.avx2)
r = np.load(os.path.join(tiny, "reference.npz"))
lg = m.logits(m.forward(r["ids"]))
assert lg.shape == r["logits_full"].shape
d = float(np.abs(lg - r["logits_full"]).max())
assert d < 1e-4, d
assert np.array_equal(lg.argmax(-1), r["logits_full"].argmax(-1))
m.lib.flush_prefetch()
print("ok", d)
"""
    env = dict(os.environ, HBE_Q35MOE_KERNEL_SO=str(so), HBE_ROOT=ROOT, HBE_TINY=TINY)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, timeout=240)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.strip().startswith("ok")
