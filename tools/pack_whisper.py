"""Pack a Whisper checkpoint into the HBQ3 container (f32, or int8 per-32-block).

    python3 tools/pack_whisper.py --src /path/to/whisper-tiny --out models/whisper-tiny.hbe

Same HBQ3 layout as tools/pack_qwen35.py (magic | version | header_len | JSON | aligned
payload), so runtime/whisper reuses runtime/q35/container.py as its reader.

Why f32 by default: whisper-tiny is only 39 M params (151 MB f32) and OpenBLAS
sgemm on this box reaches ~230 GFLOPS, so a float32 matmul is both simpler and
faster than dequantising int8 inside the kernel.  `--quant int8` stores every 2-D
weight >= 16 K elements as int8 with one f32 scale per 32-element block (about 41 MB,
for a box where the 151 MB matters); both paths run the same math.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MAGIC = b"HBQ3"
ALIGN = 4096
VERSION = 1


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default="none", choices=("none", "int8"))
    args = ap.parse_args(argv)

    from safetensors import safe_open

    cfg = json.load(open(os.path.join(args.src, "config.json")))
    f = safe_open(os.path.join(args.src, "model.safetensors"), "pt")
    names = sorted(f.keys())

    entries, off = [], 0
    for name in names:
        sl = f.get_slice(name)
        shape = list(sl.get_shape())
        n = int(np.prod(shape)) if shape else 0
        # 2-D matrices quantise; embeddings, conv kernels, LayerNorm vectors and biases stay f32
        quant = (args.quant == "int8" and len(shape) == 2 and n >= 16384
                 and "embed" not in name and shape[1] % 32 == 0)
        nb = n if quant else n * 4
        off = _align(off)
        e = {"name": name, "dtype": "i8" if quant else "f32", "shape": shape,
             "offset": off, "nbytes": nb}
        if quant:
            e["scales_offset"] = off + nb
            e["scales_nbytes"] = shape[0] * (shape[1] // 32) * 4
        entries.append(e)
        off += nb + e.get("scales_nbytes", 0)

    header = {"format": "HBQ3", "version": VERSION, "source": "openai/whisper-tiny",
              "config": cfg, "tensors": entries}
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    head = MAGIC + struct.pack("<II", VERSION, len(hb)) + hb
    head += b"\0" * (_align(len(head)) - len(head))

    tmp = args.out + ".tmp"
    with open(tmp, "wb") as fo:
        fo.write(head)
        for name, e in zip(names, entries):
            fo.seek(len(head) + e["offset"])
            t = f.get_tensor(name).to("cpu").float().numpy()
            if e["dtype"] == "i8":
                n, k = e["shape"]
                g = t.reshape(n, k // 32, 32)
                amax = np.abs(g).max(axis=2)
                amax[amax == 0] = 1e-8
                sc = (amax / 127.0).astype(np.float32)
                q = np.clip(np.rint(g / sc[:, :, None]), -127, 127).astype(np.int8)
                fo.write(np.ascontiguousarray(q.reshape(n, k)).tobytes())
                fo.write(sc.tobytes())
            else:
                fo.write(np.ascontiguousarray(t.astype(np.float32)).tobytes())
            del t
        fo.truncate()
    os.replace(tmp, args.out)
    print("wrote %s: %d tensors, %.1f MB" % (args.out, len(entries),
                                              os.path.getsize(args.out) / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())