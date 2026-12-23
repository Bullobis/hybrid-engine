"""Input generator + numpy reference for tests/csrc/kernels_harness.cpp.

The harness runs every exported kernel on the blobs produced here; this module
then checks its outputs against straightforward numpy implementations.  Shared by
the x86 and the qemu-aarch64 (NEON / scalar) runs so the three builds are held
to the same reference."""
import struct
import numpy as np

CFG = [(2, 37, 5), (3, 64, 8)]                                  # bf16 / int8 gemv (T, K, N)
QCFG = [(1, 64, 24, 32), (2, 32, 8, 16), (1, 128, 128, 32), (3, 64, 40, 32)]   # (T, K, N, G)
DELTA = [(3, 2, 4, 8, 17), (2, 2, 4, 16, 32)]                   # (T, Hk, Hv, K, V)


def write_blobs(path, blobs):
    with open(path, "wb") as f:
        for k, v in blobs.items():
            k = k.encode()
            f.write(struct.pack("<I", len(k)))
            f.write(k)
            f.write(struct.pack("<Q", len(v)))
            f.write(v)


def read_blobs(path):
    out = {}
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if len(h) < 4:
                break
            k = f.read(struct.unpack("<I", h)[0]).decode()
            nb = struct.unpack("<Q", f.read(8))[0]
            out[k] = f.read(nb)
    return out


def _af32(a):
    return np.ascontiguousarray(a, dtype=np.float32).tobytes()


def make_inputs(seed=123):
    rng = np.random.default_rng(seed)
    B = {}
    for c, (T, K, N) in enumerate(CFG):
        p = f"bf16{c}."
        B[p + "x"] = _af32(rng.standard_normal((T, K)))
        w = (rng.standard_normal((N, K)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        B[p + "w"] = w.tobytes()
        p = f"i8_{c}."
        B[p + "x"] = _af32(rng.standard_normal((T, K)))
        B[p + "w"] = rng.integers(-127, 128, (N, K), dtype=np.int8).tobytes()
        B[p + "s"] = _af32(rng.uniform(0.01, 0.1, N))

    def _q4(K, N, G):
        q = rng.integers(0, 16, (K, N)).astype(np.uint32)
        qr = q.reshape(K // 8, 8, N) << (4 * np.arange(8, dtype=np.uint32))[:, None]
        qw = qr.sum(1).astype(np.uint32).astype(np.int32)          # (K/8, N)
        z = rng.integers(0, 16, (K // G, N)).astype(np.uint32)
        qz = (z.reshape(K // G, N // 8, 8) << (4 * np.arange(8, dtype=np.uint32))).sum(-1)
        qz = qz.astype(np.uint32).astype(np.int32)                 # (K/G, N/8)
        sc = rng.uniform(-0.05, 0.05, (K // G, N)).astype(np.float16)
        return qw, qz, sc

    for c, (T, K, N, G) in enumerate(QCFG):
        p = f"q4_{c}."
        B[p + "x"] = _af32(rng.standard_normal((T, K)))
        qw, qz, sc = _q4(K, N, G)
        B[p + "qw"] = qw.tobytes()
        B[p + "qz"] = qz.tobytes()
        B[p + "sc"] = sc.tobytes()
    for cid, (T, Hk, Hv, K, V) in enumerate(DELTA):
        p = f"d{cid}."
        B[p + "dims"] = np.asarray([T, Hk, Hv, K, V], dtype=np.int32).tobytes()
        B[p + "q"] = _af32(rng.standard_normal((T, Hk, K)))
        B[p + "k"] = _af32(rng.standard_normal((T, Hk, K)))
        B[p + "v"] = _af32(rng.standard_normal((T, Hv, V)))
        B[p + "g"] = _af32(-np.abs(rng.standard_normal((T, Hv))))
        B[p + "beta"] = _af32(1 / (1 + np.exp(-rng.standard_normal((T, Hv)))))
        B[p + "S"] = _af32(rng.standard_normal((Hv, K, V)) * 0.1)
    B["s.a"] = _af32(rng.standard_normal(37))
    B["s.b"] = _af32(rng.standard_normal(37))
    B["e.x"] = _af32(rng.standard_normal(41))
    B["e.y"] = _af32(rng.standard_normal(41))
    B["cfg"] = np.asarray(sum([list(c) for c in CFG], []), dtype=np.int32).tobytes()
    B["qcfg"] = np.asarray([x for c in QCFG for x in c], dtype=np.int64).tobytes()
    return B


def _deq4(qw, qz, sc, K, N, G, zoff):
    ng = K // G
    sh = np.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=np.uint32)
    q = (qw[:, :, None].astype(np.uint32) >> sh) & 0xF
    q = q.transpose(0, 2, 1).reshape(-1, N)[:K].astype(np.float32)
    z = (qz[:, :, None].astype(np.uint32) >> sh) & 0xF
    z = z.reshape(ng, N).astype(np.float32) + np.float32(zoff)
    return (q - np.repeat(z, G, 0)) * np.repeat(sc.astype(np.float32), G, 0)


def _np_delta(q, k, v, g, beta, S0):
    T, Hk, K = q.shape
    Hv, V = v.shape[1], v.shape[2]
    rep = Hv // Hk
    S = S0.copy()
    out = np.zeros((T, Hv, V), dtype=np.float32)
    for h in range(Hv):
        hk = h // rep
        Sh = S[h]
        for t in range(T):
            Sh *= np.exp(g[t, h])
            kk = k[t, hk]
            kv = kk @ Sh
            delta = (v[t, h] - kv) * beta[t, h]
            Sh += np.outer(kk, delta)
            out[t, h] = q[t, hk] @ Sh
    return out, S


def check(B, out, q8_tol=2e-2):
    """Compare harness outputs ``out`` against numpy; returns list of (name, rel_err)."""
    res = []

    def arr(k):
        return np.frombuffer(out[k], dtype=np.float32)

    for c, (T, K, N) in enumerate(CFG):
        p = f"bf16{c}."
        W = (np.frombuffer(B[p + "w"], dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(N, K)
        ref = np.frombuffer(B[p + "x"], dtype=np.float32).reshape(T, K) @ W.T
        r = np.abs(arr(p + "y").reshape(T, N) - ref).max() / (np.abs(ref).max() + 1e-6)
        res.append((p + "y", float(r), 1e-5))
        p = f"i8_{c}."
        ref = (np.frombuffer(B[p + "x"], dtype=np.float32).reshape(T, K)
               @ np.frombuffer(B[p + "w"], dtype=np.int8).astype(np.float32).reshape(N, K).T) \
            * np.frombuffer(B[p + "s"], dtype=np.float32)
        r = np.abs(arr(p + "y").reshape(T, N) - ref).max() / (np.abs(ref).max() + 1e-6)
        res.append((p + "y", float(r), 1e-5))
    for c, (T, K, N, G) in enumerate(QCFG):
        p = f"q4_{c}."
        qw = np.frombuffer(B[p + "qw"], dtype=np.int32).reshape(K // 8, N)
        qz = np.frombuffer(B[p + "qz"], dtype=np.int32).reshape(K // G, N // 8)
        sc = np.frombuffer(B[p + "sc"], dtype=np.float16).reshape(K // G, N)
        x = np.frombuffer(B[p + "x"], dtype=np.float32).reshape(T, K)
        ref = x @ _deq4(qw, qz, sc, K, N, G, 1)
        r = np.abs(arr(p + "y").reshape(T, N) - ref).max() / (np.abs(ref).max() + 1e-6)
        res.append((p + "y", float(r), 1e-5))
        ref8 = x @ _deq4(qw, qz, sc, K, N, G, 0)
        r = np.abs(arr(p + "y8").reshape(T, N) - ref8).max() / (np.abs(ref8).max() + 1e-6)
        res.append((p + "y8", float(r), q8_tol))            # int8 activation quantisation noise
    for cid, (T, Hk, Hv, K, V) in enumerate(DELTA):
        p = f"d{cid}."
        q = np.frombuffer(B[p + "q"], dtype=np.float32).reshape(T, Hk, K)
        k = np.frombuffer(B[p + "k"], dtype=np.float32).reshape(T, Hk, K)
        v = np.frombuffer(B[p + "v"], dtype=np.float32).reshape(T, Hv, V)
        g = np.frombuffer(B[p + "g"], dtype=np.float32).reshape(T, Hv)
        beta = np.frombuffer(B[p + "beta"], dtype=np.float32).reshape(T, Hv)
        S0 = np.frombuffer(B[p + "S"], dtype=np.float32).reshape(Hv, K, V)
        ref, Sref = _np_delta(q, k, v, g, beta, S0)
        d = max(np.abs(arr(p + "out").reshape(T, Hv, V) - ref).max(),
                np.abs(arr(p + "S1").reshape(Hv, K, V) - Sref).max()) / (np.abs(ref).max() + 1e-6)
        res.append((p + "out", float(d), 1e-5))
    a = np.frombuffer(B["s.a"], dtype=np.float32)
    b = np.frombuffer(B["s.b"], dtype=np.float32)
    ref = a / (1 + np.exp(-a)) * b
    res.append(("s.out", float(np.abs(arr("s.out") - ref).max() / (np.abs(ref).max() + 1e-6)), 1e-5))
    ref = np.frombuffer(B["e.y"], dtype=np.float32) + 0.375 * np.frombuffer(B["e.x"], dtype=np.float32)
    res.append(("e.out", float(np.abs(arr("e.out") - ref).max()), 1e-5))
    return res
