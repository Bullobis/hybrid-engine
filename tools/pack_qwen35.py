"""Pack a Qwen3.5 HF checkpoint into the compact HBQ3 container.

Why a second container: the v1.x HBEM format was built around per-(layer, expert)
MoE reads of a 0.5B text model.  Qwen3.5-0.8B is a hybrid Gated-DeltaNet model
with a 12-layer vision tower, a 3D patch-embed convolution and a 4x patch merger;
none of that maps onto HBEM's "every tensor is a 2D int8 codebook" assumption.
HBQ3 keeps the same idea (one aligned blob + a JSON directory) but is dtype
agnostic, so a vision block, a conv kernel and a 248k x 1024 tied embedding can
live in one file and be read with pread/memmap.

    python3 tools/pack_qwen35.py --src /path/to/qwen35 --out models/qwen35.hbe

Layout:  "HBQ3" | u32 version | u32 header_len | header(JSON, 8-byte padded) | payload
Every payload tensor is 4096-byte aligned; 2-D and larger tensors are stored as
float16, 1-D norm/gate vectors stay float32 (they are tiny and precision-critical).
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open

MAGIC = b"HBQ3"
VERSION = 1
ALIGN = 4096


def _align(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def plan(sl_shape, dtype_out="auto"):
    if dtype_out != "auto":
        return dtype_out
    n = int(np.prod(sl_shape)) if sl_shape else 0
    return "f16" if (len(sl_shape) >= 2 and n >= 2048) else "f32"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-mtp", action="store_true", default=True)
    ap.add_argument("--quant-embed", action="store_true",
                    help="also quantise the tied embed_tokens / lm_head table (int8 per-32-block)")
    ap.add_argument("--quant", default="none", choices=("none", "int8", "int4"),
                    help="int8 / int4: symmetric per-32-block weight-only quantisation "
                         "(same (out, in) row-major layout, scale per 32-wide block)")
    args = ap.parse_args(argv)

    cfg = json.load(open(os.path.join(args.src, "config.json")))
    sfile = os.path.join(args.src, "model.safetensors")
    f = safe_open(sfile, "pt")
    names = [k for k in f.keys() if not (args.skip_mtp and k.startswith("mtp."))]

    def layout(name):
        """Decide dtype/shape/bytes for one tensor without keeping its payload."""
        sl = f.get_slice(name)
        shape = list(sl.get_shape())
        n = int(np.prod(shape)) if shape else 0
        if (args.quant in ("int8", "int4") and len(shape) == 2 and n >= 16384
                and shape[1] % 32 == 0
                and ("embed_tokens" not in name or args.quant_embed)):
            if args.quant == "int4" and "embed_tokens" not in name:
                return "i4", shape, n, n // 2
            return "i8", shape, n, n
        dt = plan(shape)
        return dt, shape, n, n * (2 if dt == "f16" else 4)

    plans, off, entries = {}, 0, []
    for name in sorted(names):
        dt, shape, n, nb = layout(name)
        extra = 0
        if dt in ("i8", "i4"):                          # one f32 scale per 32-wide block
            extra = shape[0] * (shape[1] // 32) * 4
        off = _align(off)
        e = {"name": name, "dtype": dt, "shape": shape, "offset": off, "nbytes": nb}
        if dt in ("i8", "i4"):
            e["scales_offset"] = off + nb
            e["scales_nbytes"] = extra
        entries.append(e)
        plans[name] = dt
        off += nb + extra

    header = {
        "format": "HBQ3", "version": VERSION, "source": "Qwen/Qwen3.5-0.8B",
        "config": cfg, "tensors": entries,
    }
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    head = MAGIC + struct.pack("<II", VERSION, len(hb)) + hb
    head += b"\0" * (_align(len(head)) - len(head))

    tmp = args.out + ".tmp"
    with open(tmp, "wb") as fo:
        fo.write(head)
        for name in sorted(names):
            e = next(x for x in entries if x["name"] == name)
            want = len(head) + e["offset"]
            fo.seek(want)
            sl = f.get_slice(name)
            if plans[name] in ("i8", "i4"):
                rows, K = sl.get_shape()[0], sl.get_shape()[1]
                nblk = K // 32
                qmax = 127.0 if plans[name] == "i8" else 7.0
                scales = np.empty((rows, nblk), dtype=np.float32)
                step = 2048
                for r0 in range(0, rows, step):
                    r1 = min(r0 + step, rows)
                    blk = sl[r0:r1].to(torch.float32).numpy()
                    g = blk.reshape(r1 - r0, nblk, 32)
                    amax = np.abs(g).max(axis=2)
                    amax[amax == 0] = 1e-8
                    sc = (amax / qmax).astype(np.float32)
                    scales[r0:r1] = sc
                    q = np.rint(g / sc[:, :, None])
                    if plans[name] == "i8":
                        q = np.clip(q, -127, 127).astype(np.int8)
                        fo.write(np.ascontiguousarray(q.reshape(r1 - r0, K)).tobytes())
                    else:
                        # Two 16-weight halves per 32-block: low nibble = w[k], high = w[k+16],
                        # so the AVX-512 kernel consumes 16 bytes straight into two zmm halves.
                        q = np.clip(q, -8, 7).astype(np.int16).reshape(r1 - r0, nblk, 2, 16)
                        u = (q + 8).astype(np.uint8)
                        packed = u[:, :, 0, :] | (u[:, :, 1, :] << 4)
                        fo.write(np.ascontiguousarray(packed.reshape(r1 - r0, K // 2)).tobytes())
                    del blk, q, g
                fo.write(scales.tobytes())
            else:
                t = sl[:]
                arr = t.to(torch.float32).numpy() if t.dtype != torch.float32 else t.numpy()
                dt = plans[name]
                buf = np.ascontiguousarray(arr.astype(np.float16 if dt == "f16" else np.float32))
                fo.write(buf.tobytes())
                del buf, arr, t
        fo.truncate()
    os.replace(tmp, args.out)
    n = sum(e["nbytes"] for e in entries)
    print("wrote %s: %d tensors, %.1f MB payload, %.1f MB file"
          % (args.out, len(entries), n / 1e6, os.path.getsize(args.out) / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())