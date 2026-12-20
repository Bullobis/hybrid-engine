"""Optional dense-weight packing for the Qwen4-35B-A3B runtime.

The GPTQ checkpoint keeps *every* weight except the routed experts in bf16.
For Qwen4 that dense set is ~5.5 GB per token (attention/DeltaNet projections,
two hyper-connection low-rank pairs per layer, PLE projections and the 1 GB
lm_head).  Packing those dense 2-D matrices to int4 (group 32; group 64 also supported) / int8 shrinks
the per-token dense traffic to ~1.4 GB (q4) so that decode is no longer
dominated by bf16 streaming from disk.  The 40x256 routed experts are untouched
and always come from the original GPTQ shards; the 41 GB PLE n-gram table is
never packed (only 16 rows are read per token, directly from its mmap).

    python3 -m runtime.qwen4moe.pack --model-dir /path/to/Qwen4-35B-A3B-GPTQ-Int4 --bits 4
    python3 -m runtime.qwen4moe.pack --model-dir ... --bits 8

Formats written to <model-dir>/packed/packed.safetensors + manifest.json
(format "hbe-qwen4moe-dense-v1"):
  q8 : per-output-row symmetric int8      qweight I8 (N,K), scales F32 (N,)
  q4 : AutoGPTQ int4, group G, zero 8     qweight I32 (K/8,N), qzeros I32 (K/G,N/8),
                                          scales F16 (K/G,N)
"""
from __future__ import annotations

import argparse
import json
import os
import time

from ..q35moe.ckpt import SafetensorsDir
from ..q35moe.pack import quant_q4, quant_q8, _write_packed

FORMAT = "hbe-qwen4moe-dense-v1"


def select_matrices(ck: SafetensorsDir, min_numel: int = 1_000_000, include_lm_head: bool = True):
    """Dense bf16 matrices worth packing (routed experts / embed / vision / mtp /
    PLE n-gram table excluded)."""
    out = []
    for name, (fi, dt, shape, off, nb) in ck.tensors.items():
        if dt != "BF16" or len(shape) != 2 or shape[0] * shape[1] < min_numel:
            continue
        if ".experts." in name or "embed_tokens" in name or "ngram_embedding" in name:
            continue
        if ".visual." in name or "visual." in name or name.startswith("mtp."):
            continue
        if name == "lm_head.weight" and not include_lm_head:
            continue
        if not name.endswith(".weight"):
            continue
        out.append(name)
    return sorted(out)


def pack(model_dir: str, bits: int = 4, group: int = 32, out: str | None = None,
         force: bool = False, log=print, min_numel: int = 1_000_000):
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    out_dir = out or os.path.join(model_dir, "packed")
    manifest_path = os.path.join(out_dir, "manifest.json")
    if os.path.exists(manifest_path) and not force:
        try:
            with open(manifest_path) as f:
                if json.load(f).get("format") == FORMAT:
                    log(f"packed weights already exist in {out_dir} (use --force to rebuild)")
                    return out_dir
        except (OSError, ValueError):
            pass
    ck = SafetensorsDir(model_dir)
    names = select_matrices(ck, min_numel=min_numel)
    if not names:
        raise SystemExit("no dense bf16 matrices found to pack")
    todo = []
    for nm in names:
        dt, shape = ck.info(nm)
        N, K = shape
        if bits == 4:
            if K % group != 0 or N % 8 != 0:
                log(f"  skip {nm}: shape {shape} not divisible by q4 group {group} / 8 outputs")
                continue
            nbytes = (K // 8) * N * 4 + (K // group) * N * 2 + (K // group) * (N // 8) * 4
        else:
            nbytes = N * K + N * 4
        todo.append((nm, N, K, nbytes))
    total_mb = sum(t[3] for t in todo) / 1e6
    log(f"packing {len(todo)} dense matrices as q{bits} (group {group}) -> {out_dir} ({total_mb:.0f} MB)")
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

    manifest = {"format": FORMAT, "bits": bits, "group": group,
                "source": os.path.abspath(model_dir), "weights": weights_meta}
    _write_packed(out_dir, gen(), manifest)
    log(f"done in {time.time() - t_start:.1f}s")
    return out_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pack dense Qwen4-35B-A3B weights to int4 / int8")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--bits", type=int, default=4, choices=(4, 8))
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    pack(args.model_dir, args.bits, args.group, args.out, args.force, log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())