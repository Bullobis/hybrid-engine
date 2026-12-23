"""Cross-platform / cross-format compatibility tests (v1.10.0).

Covers:
* ARM64 NEON kernels -- verified on x86 via zig cross-compilation + qemu-aarch64
  when both tools are present (skipped otherwise);
* compiler-independent kernel build: a non-g++ driver (zig's clang driver), a
  build without OpenMP, and the pure-numpy fallback;
* checkpoint layout flexibility: tensor-name prefix auto-detection and bf16
  (non-quantised) routed-expert fallback on the Qwen4 tiny fixture;
* the OpenAI-compatible HTTP layer serving a 35B-style MoE engine through
  MoEAdapter (tiny model + toy tokenizer, real HTTP / SSE).
"""
import ctypes
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import urllib.request

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY = os.path.join(ROOT, "tests", "data", "qwen4_tiny")
TINY_MTP = os.path.join(ROOT, "tests", "data", "qwen4_tiny_mtp")
SRC = os.path.join(ROOT, "runtime", "csrc", "q35moe_kernels.cpp")

_NP_TO_ST = {np.dtype(np.int32): "I32", np.dtype(np.int64): "I64", np.dtype(np.float32): "F32",
             np.dtype(np.float16): "F16", np.dtype(np.uint16): "BF16", np.dtype(np.int8): "I8",
             np.dtype(np.uint8): "U8"}


def _write_safetensors(path, tensors: dict):
    hdr = {"__metadata__": {"format": "pt"}}
    blobs, off = [], 0
    for n, v in tensors.items():
        v = np.ascontiguousarray(v)
        b = v.tobytes()
        hdr[n] = {"dtype": _NP_TO_ST[v.dtype], "shape": list(v.shape),
                  "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def _tiny_tensors(src=TINY) -> dict:
    from runtime.q35moe.ckpt import SafetensorsDir
    ck = SafetensorsDir(src)
    return {n: ck.get(n).copy() for n in ck.tensors}


def _copy_cfg(dst, src=TINY):
    for fn in ("config.json", "quantize_config.json"):
        shutil.copyfile(os.path.join(src, fn), os.path.join(dst, fn))


def _tiny_refs():
    r = np.load(os.path.join(TINY, "reference.npz"))
    return r["ids"], r["logits_full"]


# --------------------------------------------------------------------------- model / weight formats
def test_prefix_autodetect_renamed_checkpoint(tmp_path):
    """A checkpoint whose decoder lives under `model.` instead of
    `model.language_model.` loads through prefix auto-detection."""
    _copy_cfg(tmp_path)
    ts = _tiny_tensors()
    ren = {("model." + n[len("model.language_model."):]) if n.startswith("model.language_model.") else n: v
           for n, v in ts.items()}
    assert any(k.startswith("model.layers.0.") for k in ren)
    _write_safetensors(os.path.join(tmp_path, "model.safetensors"), ren)
    from runtime.qwen4moe.model import Qwen4MoeModel
    ids, ref = _tiny_refs()
    m = Qwen4MoeModel(tmp_path, backend="numpy", max_pos=64, packed="none", prefetch=False)
    assert m._lang == "model." and m.expert_fmt == "gptq4"
    lg = m.logits(m.forward(ids))
    assert np.abs(lg - ref).max() < 1e-4 and np.array_equal(lg.argmax(-1), ref.argmax(-1))


@pytest.mark.parametrize("backend", ["numpy", "cpp"])
def test_bf16_expert_fallback(tmp_path, backend):
    """Routed experts stored as plain bf16 `weight` (no GPTQ) load and run."""
    from runtime.q35moe.kernels import _gptq4_dequant
    _copy_cfg(tmp_path)
    ts = _tiny_tensors()
    G = 16
    out, skip = {}, set()
    for n in ts:
        if ".experts." in n and n.endswith((".qweight", ".qzeros", ".scales", ".g_idx")):
            skip.add(n)
            base = n.rsplit(".", 1)[0]
            if base + ".qweight" in ts:
                qw, qz, sc = ts[base + ".qweight"], ts[base + ".qzeros"], ts[base + ".scales"]
                W = _gptq4_dequant(qw, qz, sc, qw.shape[0] * 8, qw.shape[1], G, zoff=0)   # (K, N)
                out[base + ".weight"] = (W.T.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    tensors = {n: v for n, v in ts.items() if n not in skip}
    tensors.update(out)
    assert any(k.endswith(".experts.0.gate_proj.weight") for k in tensors)
    _write_safetensors(os.path.join(tmp_path, "model.safetensors"), tensors)
    from runtime.qwen4moe.model import Qwen4MoeModel
    ids, ref = _tiny_refs()
    m = Qwen4MoeModel(tmp_path, backend=backend, max_pos=64, packed="none", prefetch=False)
    assert m.expert_fmt == "bf16" and m.gptq_zoff == 0
    lg = m.logits(m.forward(ids))
    # bf16 rounding of the dequantised q4 weights: ~1e-5 on this fixture
    assert np.abs(lg - ref).max() < 1e-4 and np.array_equal(lg.argmax(-1), ref.argmax(-1))


# --------------------------------------------------------------------------- kernel build portability
def test_build_fallback_flag_matrix(tmp_path):
    """Every flag level in _build_cmds (native+omp, native, omp, plain) builds a
    loadable library with the same single-core results; the plain one reports
    one OpenMP thread and set_threads is a no-op there."""
    gxx = shutil.which("g++")
    if not gxx:
        pytest.skip("g++ not available")
    sys.path.insert(0, ROOT)
    from runtime.q35moe.kernels import _build_cmds
    outs = []
    placeholder = str(tmp_path / "k.so")
    for i, cmd0 in enumerate(_build_cmds(gxx, placeholder)):
        out = str(tmp_path / f"k{i}.so")
        cmd = [c.replace(placeholder, out) for c in cmd0]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        assert r.returncode == 0, r.stderr[-500:]
        outs.append(out)
    assert len(outs) == 4
    for p in outs:
        lib = ctypes.CDLL(p)
        lib.q35moe_get_threads.restype = ctypes.c_int
        lib.q35moe_set_threads.argtypes = [ctypes.c_int]
        assert lib.q35moe_get_threads() >= 1
        a = np.asarray([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
        b = np.asarray([2.0, 2.0, 4.0, -1.0], dtype=np.float32)
        lib.q35moe_silu_mul.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.q35moe_silu_mul(a.ctypes.data, b.ctypes.data, 4)
        ref = np.asarray([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
        ref = ref / (1 + np.exp(-ref)) * b
        assert np.abs(a - ref).max() < 1e-6
    plain = ctypes.CDLL(outs[-1])
    plain.q35moe_get_threads.restype = ctypes.c_int
    plain.q35moe_set_threads.argtypes = [ctypes.c_int]
    plain.q35moe_set_threads(4)
    assert plain.q35moe_get_threads() == 1


def test_build_with_non_gcc_driver(tmp_path, monkeypatch):
    """The build path works with a clang-style driver too (zig c++ as a stand-in:
    it is clang and rejects GCC-only flag combinations the same way)."""
    if importlib.util.find_spec("ziglang") is None:
        pytest.skip("ziglang not installed")
    shim = tmp_path / "zigcxx"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m ziglang c++ "$@"\n')
    shim.chmod(0o755)
    from runtime.q35moe import kernels as K
    monkeypatch.setenv("HBE_CXX", str(shim))
    monkeypatch.setattr(K, "_LIB", str(tmp_path / ("_k" + K._lib_suffix())))
    os.environ.pop("HBE_Q35MOE_KERNEL_SO", None)
    p = K.build(force=True)
    assert p and os.path.exists(p), K.LAST_BUILD_ERROR
    lib = ctypes.CDLL(p)
    lib.q35moe_has_avx512.restype = ctypes.c_int
    assert lib.q35moe_has_avx512() in (0, 1)


def test_kernel_harness_x86_scalar(tmp_path):
    """x86 build compiled without AVX2/FMA takes the scalar path and still matches numpy."""
    gxx = shutil.which("g++")
    if not gxx:
        pytest.skip("g++ not available")
    from tests import kernel_ref
    harness = os.path.join(ROOT, "tests", "csrc", "kernels_harness.cpp")
    b = str(tmp_path / "h_scalar")
    r = subprocess.run([gxx, "-O3", "-mno-avx", "-mno-avx2", "-mno-fma", "-std=c++17", "-pthread",
                        harness, SRC, "-o", b], capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-800:]
    B = kernel_ref.make_inputs()
    kernel_ref.write_blobs(str(tmp_path / "in.bin"), B)
    r = subprocess.run([b, str(tmp_path / "in.bin"), str(tmp_path / "out.bin")], capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    out = kernel_ref.read_blobs(str(tmp_path / "out.bin"))
    info = np.frombuffer(out["info"], dtype=np.int32)
    assert info[0] == 0 and info[1] == 0 and info[2] == 0, info
    for name, err, tol in kernel_ref.check(B, out):
        assert err < tol, (name, err, tol)


def test_kernel_harness_native(tmp_path):
    """The same harness used for the ARM cross-check runs natively (AVX path)."""
    gxx = shutil.which("g++")
    if not gxx:
        pytest.skip("g++ not available")
    from tests import kernel_ref
    harness = os.path.join(ROOT, "tests", "csrc", "kernels_harness.cpp")
    b = str(tmp_path / "h_native")
    r = subprocess.run([gxx, "-O3", "-march=native", "-std=c++17", "-pthread", harness, SRC, "-o", b],
                       capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-800:]
    B = kernel_ref.make_inputs()
    kernel_ref.write_blobs(str(tmp_path / "in.bin"), B)
    r = subprocess.run([b, str(tmp_path / "in.bin"), str(tmp_path / "out.bin")], capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    out = kernel_ref.read_blobs(str(tmp_path / "out.bin"))
    info = np.frombuffer(out["info"], dtype=np.int32)
    assert info[3] == 1                                  # set_threads(1) honoured
    for name, err, tol in kernel_ref.check(B, out):
        assert err < tol, (name, err, tol)


def test_arm64_neon_kernels_under_qemu(tmp_path):
    """Cross-compile the kernels (NEON) and a scalar reference for aarch64 with
    zig, run both under qemu-aarch64 and check every kernel against numpy."""
    if importlib.util.find_spec("ziglang") is None:
        pytest.skip("ziglang not installed")
    qemu = shutil.which("qemu-aarch64-static") or shutil.which("qemu-aarch64")
    qemu = qemu or ("/tmp/qemu-aarch64-static" if os.path.exists("/tmp/qemu-aarch64-static") else None)
    if not qemu:
        pytest.skip("qemu-aarch64 not available")
    from tests import kernel_ref
    harness = os.path.join(ROOT, "tests", "csrc", "kernels_harness.cpp")
    B = kernel_ref.make_inputs()
    kernel_ref.write_blobs(str(tmp_path / "in.bin"), B)
    bins, res = {}, {}
    for mode, extra in (("neon", []), ("scalar", ["-DQ35MOE_NO_NEON"])):
        out = str(tmp_path / f"h_{mode}")
        r = subprocess.run([sys.executable, "-m", "ziglang", "c++", "-target", "aarch64-linux-musl",
                            "-O3", "-std=c++17", "-static", "-pthread", *extra, harness, SRC, "-o", out],
                           capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-800:]
        bins[mode] = out
        ofile = str(tmp_path / f"o_{mode}.bin")
        r = subprocess.run([qemu, bins[mode], str(tmp_path / "in.bin"), ofile], capture_output=True,
                           timeout=300)
        assert r.returncode == 0, r.stderr[-500:]
        res[mode] = kernel_ref.read_blobs(ofile)
    info = np.frombuffer(res["neon"]["info"], dtype=np.int32)
    info_s = np.frombuffer(res["scalar"]["info"], dtype=np.int32)
    assert info[2] == 1 and info[0] == 0 and info[1] == 0, info     # NEON is the active ISA
    assert info_s[2] == 0 and info_s[0] == 0 and info_s[1] == 0, info_s
    for mode in ("neon", "scalar"):
        for name, err, tol in kernel_ref.check(B, res[mode]):
            assert err < tol, (mode, name, err, tol)
    outs = {f"bf16{i}.y" for i in range(len(kernel_ref.CFG))}
    outs |= {f"i8_{i}.y" for i in range(len(kernel_ref.CFG))}
    outs |= {f"q4_{i}.{s}" for i in range(len(kernel_ref.QCFG)) for s in ("y", "y8")}
    outs |= {f"d{i}.out" for i in range(len(kernel_ref.DELTA))} | {"s.out", "e.out"}
    for k in sorted(outs):
        a = np.frombuffer(res["neon"][k], dtype=np.float32)
        b = np.frombuffer(res["scalar"][k], dtype=np.float32)
        assert np.abs(a - b).max() / (np.abs(b).max() + 1e-6) < 1e-5, k


# --------------------------------------------------------------------------- OpenAI server: MoE engines
class _ToyTok:
    """One id per character (ids 1..120); enough to exercise tokenize/decode paths."""
    def encode(self, text):
        class _E:
            ids = [min(120, max(1, ord(c) % 120 + 1)) for c in text]
        return _E()

    def decode(self, ids, skip_special_tokens=True):
        rev = {}
        for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;:'\"-\n":
            i = min(120, max(1, ord(c) % 120 + 1))
            rev.setdefault(i, c)
        return "".join(rev.get(int(i), "x") for i in ids)


class _ToyChat:
    def __init__(self, m, tok):
        self.m = m
        self.tok = tok
        self.eos = set()

    def render(self, messages):
        return "".join(str(x.get("content", "")) for x in messages)


def test_moe_adapter_generate_and_http(tmp_path):
    from runtime.qwen4moe.model import Qwen4MoeModel
    from runtime import serve
    m = Qwen4MoeModel(TINY, backend="numpy", max_pos=64, packed="none", prefetch=False)
    tok = _ToyTok()
    chat = _ToyChat(m, tok)
    eng = serve.MoEAdapter(chat, "toy-moe")
    ids = list(tok.encode("hello").ids)
    out, st = eng.generate(ids, max_new=6, temperature=0.0)
    assert out[:len(ids)] == ids and st["new_tokens"] == 6 and st["finish_reason"] == "length"
    # reference: greedy loop using the same model
    m.reset()
    lg = m.logits(m.forward(np.asarray(ids, dtype=np.int64), last_only=True))[-1]
    ref = []
    for _ in range(6):
        nxt = int(lg.argmax())
        ref.append(nxt)
        lg = m.logits(m.forward(np.asarray([nxt], dtype=np.int64), last_only=True))[-1]
    assert out[len(ids):] == ref
    # on_token returning True stops generation early
    seen = []
    out2, st2 = eng.generate(ids, max_new=6, on_token=lambda t: (seen.append(t), len(seen) >= 2)[1])
    assert len(seen) == 2 and st2["finish_reason"] == "stop" and out2[len(ids):] == ref[:2]

    # ---- HTTP layer
    from http.server import ThreadingHTTPServer
    serve.STATE.update(model=eng, tok=tok, name="toy-moe", lock=threading.Lock(),
                       max_pos=64, engine="qwen4moe")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hello"}],
                             "max_tokens": 4, "temperature": 0}).encode(),
            headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            body = json.loads(r.read())
        assert body["object"] == "chat.completion" and body["model"] == "toy-moe"
        assert body["usage"]["completion_tokens"] == 4
        assert body["choices"][0]["finish_reason"] == "length"
        assert body["_engine"]["backend"] == "numpy"
        assert body["choices"][0]["message"]["content"] == tok.decode(ref[:4])
        # SSE
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}],
                             "max_tokens": 3, "stream": True}).encode(),
            headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode()
        assert "data: [DONE]" in raw and "chat.completion.chunk" in raw
        pieces = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "")
                         for l in raw.splitlines() if l.startswith("data: {") and "choices" in l and json.loads(l[6:])["choices"])
        assert pieces and raw.count("chat.completion.chunk") >= 3
    finally:
        srv.shutdown()
        srv.server_close()
        serve.STATE.update(engine="qwen2", model=None, tok=None)
