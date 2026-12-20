"""Optional dense-weight packing for the Qwen3.5-35B-A3B runtime.

Why: the official checkpoint keeps everything except the routed experts in
bf16.  A decode step then touches ~4.4 GB of bf16 dense weights (DeltaNet +
attention projections, shared experts, lm_head) on top of ~0.5 GB of int4
experts.  On a machine whose page cache is smaller than that working set the
process re-reads 4.4 GB from disk *every token*; quantising the dense matrices
to 4 or 8 bits shrinks the per-token working set to ~1.6 GB (q4) / ~2.7 GB
(q8), so the hot set fits in RAM and decode becomes compute-bound.

Nothing here is required to run the model -- without a `packed/` directory the
runtime simply uses the original bf16 tensors.  The packed file only contains
copies of dense matrices; the 40x256 routed experts are used from the original
GPTQ shards in both cases.

    python3 -m runtime.q35moe.pack --model-dir /path/to/Qwen3.5-35B-A3B-GPTQ-Int4 --bits 4
    python3 -m runtime.q35moe.pack --model-dir ... --bits 8

Formats written to <model-dir>/packed/packed.safetensors + manifest.json:
  q8 : per-output-row symmetric int8      qweight I8 (N,K), scales F32 (N,)
  q4 : AutoGPTQ int4, group G, zero 8     qweight I32 (K/8,N), qzeros I32 (K/G,N/8),
                                          scales F16 (K/G,N)  (same layout as the
                                          checkpoint's own expert tensors, so the
                                          same C++ kernel serves both)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from .ckpt import SafetensorsDir

NEG_ZERO_NIBBLES = np.int32(-0x77777778)     # int32 bit pattern 0x88888888


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16).astype(np.uint32) << 16).view(np.float32)


def select_matrices(ck: SafetensorsDir, min_numel: int = 1_000_000):
    """Dense bf16 matrices worth packing (routed experts / embed / vision / mtp excluded)."""
    out = []
    for name, (fi, dt, shape, off, nb) in ck.tensors.items():
        if dt != "BF16" or len(shape) != 2 or shape[0] * shape[1] < min_numel:
            continue
        if "experts." in name or "embed_tokens" in name or ".visual." in name or name.startswith("mtp."):
            continue
        if not name.endswith(".weight"):
            continue
        out.append(name)
    return sorted(out)


def quant_q8(u16: np.ndarray, block: int = 4096):
    """(N,K) bf16 -> int8 (N,K) + f32 scales (N,); returns (w, s, err_sumsq)."""
    N, K = u16.shape
    w = np.empty((N, K), dtype=np.int8)
    s_all = np.empty((N,), dtype=np.float32)
    err = 0.0
    tot = 0.0
    for n0 in range(0, N, block):
        n1 = min(N, n0 + block)
        W = bf16_to_f32(u16[n0:n1])
        s = np.abs(W).max(axis=1) / 127.0
        s = np.where(s < 1e-12, 1e-12, s).astype(np.float32)
        q = np.clip(np.rint(W / s[:, None]), -127, 127).astype(np.int8)
        D = q.astype(np.float32) * s[:, None]
        err += float(((W - D) ** 2).sum()); tot += float((W * W).sum())
        w[n0:n1] = q
        s_all[n0:n1] = s
    return w, s_all, err, tot


def quant_q4(u16: np.ndarray, G: int = 128, block: int = 4096):
    """(N,K) bf16 -> AutoGPTQ int4 (qweight, qzeros, scales_f16), kernel layout."""
    N, K = u16.shape
    assert K % G == 0 and N % 16 == 0
    ng = K // G
    qw = np.zeros((K // 8, N), dtype=np.uint32)
    sc16 = np.empty((ng, N), dtype=np.float16)
    err = 0.0
    tot = 0.0
    for n0 in range(0, N, block):
        n1 = min(N, n0 + block)
        B = n1 - n0
        W = bf16_to_f32(u16[n0:n1]).reshape(B, ng, G)
        s = np.abs(W).max(axis=2) / 7.0
        s = np.where(s < 1e-8, 1e-8, s).astype(np.float16).astype(np.float32)   # fp16 scales
        q = np.clip(np.rint(W / s[:, :, None] + 8.0), 0, 15).astype(np.uint32)  # (B, ng, G)
        D = (q.astype(np.float32) - 8.0) * s[:, :, None]
        err += float(((W - D) ** 2).sum()); tot += float((W * W).sum())
        sc16[:, n0:n1] = s.T.astype(np.float16)
        qk = np.ascontiguousarray(q.transpose(1, 2, 0)).reshape(K, B)          # (K, B)
        for j in range(8):
            qw[:, n0:n1] |= qk[j::8] << (4 * j)
    qz = np.full((ng, N // 8), NEG_ZERO_NIBBLES, dtype=np.int32)
    return qw.view(np.int32), qz, sc16, err, tot


def _write_packed(out_dir: str, tensors_iter, manifest: dict):
    """tensors_iter yields (name, np.ndarray) in order; streams to disk two-pass."""
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "packed.data.tmp")
    header, off = {}, 0
    with open(tmp, "wb") as f:
        for name, arr in tensors_iter:
            arr = np.ascontiguousarray(arr)
            raw = arr.tobytes()
            dt = {np.dtype("int8"): "I8", np.dtype("int32"): "I32",
                  np.dtype("float16"): "F16", np.dtype("float32"): "F32"}[arr.dtype]
            header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
            f.write(raw)
            off += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    final = os.path.join(out_dir, "packed.safetensors")
    with open(final, "wb") as f:
        f.write(np.uint64(len(hb)).tobytes())
        f.write(hb)
        with open(tmp, "rb") as src:
            while True:
                b = src.read(64 << 20)
                if not b:
                    break
                f.write(b)
    os.remove(tmp)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


def pack(model_dir: str, bits: int = 4, group: int = 128, out: str | None = None,
         force: bool = False, log=print):
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    out_dir = out or os.path.join(model_dir, "packed")
    manifest_path = os.path.join(out_dir, "manifest.json")
    if os.path.exists(manifest_path) and not force:
        log(f"packed weights already exist in {out_dir} (use --force to rebuild)")
        return out_dir
    ck = SafetensorsDir(model_dir)
    names = select_matrices(ck)
    if not names:
        raise SystemExit("no dense bf16 matrices found to pack")
    todo = []
    for nm in names:
        dt, shape = ck.info(nm)
        N, K = shape
        if bits == 4:
            nbytes = (K // 8) * N * 4 + (K // group) * N * 2 + (K // group) * (N // 8) * 4
        else:
            nbytes = N * K + N * 4
        todo.append((nm, N, K, nbytes))
    total_mb = sum(t[3] for t in todo) / 1e6
    log(f"packing {len(todo)} dense matrices as q{bits} -> {out_dir} ({total_mb:.0f} MB)")
    weights_meta = {}
    t_start = time.time()

    def gen():
        for idx, (nm, N, K, _) in enumerate(todo):
            u = ck.get(nm)
            t0 = time.time()
            if bits == 8:
                q, s, err, tot = quant_q8(u)
                weights_meta[nm] = {"fmt": "q8", "N": N, "K": K,
                                    "rel_rms_err": (err / max(tot, 1e-30)) ** 0.5}
                yield nm + ".qweight", q
                yield nm + ".scales", s
                del q, s
            else:
                qw, qz, sc, err, tot = quant_q4(u, G=group)
                weights_meta[nm] = {"fmt": f"q4g{group}", "N": N, "K": K,
                                    "rel_rms_err": (err / max(tot, 1e-30)) ** 0.5}
                yield nm + ".qweight", qw
                yield nm + ".qzeros", qz
                yield nm + ".scales", sc
                del qw, qz, sc
            log(f"  [{idx + 1}/{len(todo)}] {nm} {N}x{K} err={weights_meta[nm]['rel_rms_err']:.4f} {time.time() - t0:.1f}s")

    manifest = {"format": "hbe-q35moe-dense-v1", "bits": bits, "group": group,
                "source": os.path.abspath(model_dir), "weights": weights_meta}
    _write_packed(out_dir, gen(), manifest)
    log(f"done in {time.time() - t_start:.1f}s")
    return out_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pack dense Qwen3.5-35B-A3B weights to int4 / int8")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--bits", type=int, default=4, choices=(4, 8))
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    def log(msg):
        print(msg, flush=True)

    pack(args.model_dir, args.bits, args.group, args.out, args.force, log=log)
    return 0


if __name__ == "__main__":
    sys.exit(main())