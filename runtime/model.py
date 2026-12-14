"""A real (small) MoE transformer: forward, KV-cached decode, and gradients.

Shape conventions: every weight is stored as (out, in) so a matmul is `x @ W.T`,
which is also exactly how the on-disk quantised tensors are oriented.

Architecture: pre-RMSNorm, RoPE, causal attention, SwiGLU experts, top-k router,
tied embedding / lm_head.  Nothing exotic -- the point is that the same code runs
under training (weights in RAM) and under inference (weights streamed from SSD
through `TieredStore`), so the streaming path is provably the same arithmetic.
"""
from __future__ import annotations

import numpy as np

DT = np.float32


def rmsnorm(x, w, eps=1e-6):
    s = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return (x / s) * w


def rmsnorm_backward(x, w, dy, eps=1e-6):
    s = np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    xn = x / s
    dw = (dy * xn).sum(axis=tuple(range(dy.ndim - 1)))
    dxn = dy * w
    dx = (dxn - xn * (dxn * xn).mean(axis=-1, keepdims=True)) / s
    return dx, dw


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope_tables(max_pos: int, head_dim: int, base: float = 10000.0):
    half = head_dim // 2
    inv = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) / half))
    t = np.arange(max_pos, dtype=np.float64)[:, None]
    ang = t * inv[None, :]
    return np.cos(ang).astype(DT), np.sin(ang).astype(DT)


def apply_rope(x, cos, sin, pos0: int):
    """x: (B, T, H, hd).  Rotate pairs (i, i+half) -- half-split layout."""
    T = x.shape[1]
    hd = x.shape[-1]
    half = hd // 2
    c = cos[pos0:pos0 + T][None, :, None, :]
    s = sin[pos0:pos0 + T][None, :, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def softmax(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(T, pos0=0):
    total = pos0 + T
    i = np.arange(pos0, total)[:, None]
    j = np.arange(total)[None, :]
    return (j <= i)


class Weights:
    """Access layer over a dict of arrays; `provider` may be a store."""

    def __init__(self, arrays: dict):
        self.a = arrays

    def __getitem__(self, k):
        return self.a[k]


def expert_view(provider, layer: int, e: int) -> dict:
    """Fetch one expert's three matrices through whatever provider is active."""
    if hasattr(provider, "ensure"):
        got = provider.ensure([(layer, e)])
        return got[(layer, e)]
    p = provider
    return {"w1": p[f"L{layer}.expert.{e}.w1"],
            "w3": p[f"L{layer}.expert.{e}.w3"],
            "w2": p[f"L{layer}.expert.{e}.w2"]}


def moe_forward(x, params, layer, cfg, provider, cache=None):
    """x: (..., d).  Top-k router + SwiGLU experts.  Returns (y, aux)."""
    d = x.shape[-1]
    flat = x.reshape(-1, d)
    gate = flat @ params[f"L{layer}.gate.w"].T           # (N, E)
    k = cfg["top_k"]
    idx = np.argpartition(-gate, k - 1, axis=-1)[:, :k]   # (N, k)
    sel = np.take_along_axis(gate, idx, axis=1)
    p = softmax(sel, axis=-1).astype(DT)                  # (N, k)
    y = np.zeros_like(flat)
    plan = []                                             # (slot, expert, rows)
    # One residency decision per layer, not per expert: this is what lets the
    # store coalesce a whole layer's misses into a single read.
    uniq = [int(e) for e in np.unique(idx)]
    if hasattr(provider, "ensure"):
        held = provider.ensure([(layer, e) for e in uniq])
        get = lambda e: held[(layer, e)]
    else:
        get = lambda e: expert_view(provider, layer, e)
    for j in range(k):
        for e in np.unique(idx[:, j]):
            rows = np.nonzero(idx[:, j] == e)[0]
            w = get(int(e))
            xe = flat[rows]
            a = xe @ w["w1"].T
            g = silu(a) * (xe @ w["w3"].T)
            ye = g @ w["w2"].T
            y[rows] += p[rows, j][:, None] * ye
            plan.append((j, int(e), rows))
    if cache is not None:
        cache.update({"x": flat, "gate": gate, "idx": idx, "p": p, "plan": plan})
    return y.reshape(x.shape), {"idx": idx, "p": p}


def moe_backward(dy, params, layer, cfg, provider, cache, grads):
    d = dy.shape[-1]
    dy_in = dy.reshape(-1, d).copy()          # upstream gradient (kept for router)
    # No identity passthrough here: the residual add happens one level up, in
    # backward_seq.  This function returns only d(moe_out)/d(input).
    dyf = np.zeros_like(dy_in)
    c = cache
    flat, idx, p, plan = c["x"], c["idx"], c["p"], c["plan"]
    N = flat.shape[0]
    dot = np.zeros((N, cfg["top_k"]), dtype=DT)
    for j, e, rows in plan:
        w = expert_view(provider, layer, e)
        xe = flat[rows]
        a = xe @ w["w1"].T
        u = xe @ w["w3"].T
        g = silu(a)
        h = g * u
        ye = h @ w["w2"].T
        dy_e = dy_in[rows] * p[rows, j][:, None]
        dot[rows, j] = (dy_in[rows] * ye).sum(axis=1)
        grads[f"L{layer}.expert.{e}.w2"] = grads.get(f"L{layer}.expert.{e}.w2", 0) + dy_e.T @ h
        dh = dy_e @ w["w2"]
        du = dh * g
        dg = dh * u
        sig = 1.0 / (1.0 + np.exp(-a))
        dsilu = sig * (1.0 + a * (1.0 - sig))
        da = dg * dsilu
        grads[f"L{layer}.expert.{e}.w1"] = grads.get(f"L{layer}.expert.{e}.w1", 0) + da.T @ xe
        grads[f"L{layer}.expert.{e}.w3"] = grads.get(f"L{layer}.expert.{e}.w3", 0) + du.T @ xe
        dxe = da @ w["w1"] + du @ w["w3"]
        np.add.at(dyf, rows, dxe)
    pe = (dot * p).sum(axis=1, keepdims=True)
    gate_grad = np.zeros_like(c["gate"])
    for j in range(cfg["top_k"]):
        gate_grad[np.arange(N), idx[:, j]] += p[:, j] * (dot[:, j] - pe[:, 0])
    grads[f"L{layer}.gate.w"] = grads.get(f"L{layer}.gate.w", 0) + gate_grad.T @ flat
    # the router also moves its input: dL/dx += dlogits @ W_gate
    dyf += gate_grad @ params[f"L{layer}.gate.w"]
    return dyf.reshape(dy.shape)


def attn_forward(x, params, layer, cfg, cos, sin, pos0, kv=None):
    """x: (B,T,d).  kv: {"k": (B,S,H,hd), "v": ...} or None.  Returns y, new_kv."""
    B, T, d = x.shape
    H = cfg["n_head"]
    hd = d // H
    qkv = x @ params[f"L{layer}.qkv.w"].T                # (B,T,3d)
    q, k, v = np.split(qkv, 3, axis=-1)
    q = q.reshape(B, T, H, hd)
    k = k.reshape(B, T, H, hd)
    v = v.reshape(B, T, H, hd)
    q = apply_rope(q, cos, sin, pos0)
    k = apply_rope(k, cos, sin, pos0)
    if kv is not None and kv["k"].shape[1] > 0:
        k = np.concatenate([kv["k"], k], axis=1)
        v = np.concatenate([kv["v"], v], axis=1)
    qh = q.transpose(0, 2, 1, 3)                          # (B,H,T,hd)
    kh = k.transpose(0, 2, 1, 3)
    vh = v.transpose(0, 2, 1, 3)
    scores = (qh @ kh.transpose(0, 1, 3, 2)) / np.sqrt(hd)
    mask = causal_mask(T, pos0)
    scores = np.where(mask[None, None], scores, -1e30).astype(DT)
    att = softmax(scores, axis=-1)
    o = (att @ vh).transpose(0, 2, 1, 3).reshape(B, T, d)
    y = o @ params[f"L{layer}.out.w"].T
    return y, {"k": k, "v": v}


def forward_seq(params, tokens, cfg, provider, cos, sin, pos0=0, kv=None,
                cache=None, keep_kv=True):
    """Full forward over T tokens.  Returns logits (B,T,V) and the new KV."""
    x = params["emb.weight"][tokens]                      # (B,T,d)
    kvs = []
    for layer in range(cfg["n_layer"]):
        h = rmsnorm(x, params[f"L{layer}.attn_norm.w"])
        a, new_kv = attn_forward(h, params, layer, cfg, cos, sin, pos0, kv=kv[layer] if kv else None)
        x = x + a
        h2 = rmsnorm(x, params[f"L{layer}.moe_norm.w"])
        mc = {} if cache is not None else None
        m, aux = moe_forward(h2, params, layer, cfg, provider, cache=mc)
        x = x + m
        if cache is not None:
            cache[f"L{layer}"] = {"h1": h, "h2": h2, "attn_out": a, "moe": mc,
                                  "aux": aux, "x_in": None}
        kvs.append(new_kv if keep_kv else None)
    xf = rmsnorm(x, params["final_norm.w"])
    logits = xf @ params["emb.weight"].T
    return logits, kvs

def attn_backward(dout, params, layer, cfg, cache, grads, cos, sin, pos0):
    """dout: (B,T,d).  Returns dx (B,T,d) and fills grads for qkv/out."""
    h, att, q, T, B = (cache["h"], cache["att"], cache["q"],
                       cache["T"], cache["B"])
    H = cfg["n_head"]
    hd = q.shape[-1]
    qh = cache["qh"]
    kh = cache["kh"]
    vh = cache["vh"]
    d = dout.shape[-1]
    o = cache["o"]
    grads[f"L{layer}.out.w"] = grads.get(f"L{layer}.out.w", 0) + \
        dout.reshape(-1, d).T @ o.reshape(-1, d)
    do = (dout @ params[f"L{layer}.out.w"]).reshape(B, T, H, hd)
    doh = do.transpose(0, 2, 1, 3)                      # (B,H,T,hd)
    datt = doh @ vh.transpose(0, 1, 3, 2)               # (B,H,T,S)
    dvh = att.transpose(0, 1, 3, 2) @ doh               # (B,H,S,hd)
    mask = cache["mask"]
    datt = np.where(mask[None, None], datt, 0.0)
    ds = att * (datt - (datt * att).sum(axis=-1, keepdims=True))
    dqh = ds @ kh / np.sqrt(hd)
    dkh = ds.transpose(0, 1, 3, 2) @ qh / np.sqrt(hd)
    dq = dqh.transpose(0, 2, 1, 3)                      # (B,T,H,hd)
    dk_full = dkh.transpose(0, 2, 1, 3)
    dv_full = dvh.transpose(0, 2, 1, 3)
    dk_new = dk_full[:, pos0:pos0 + T]
    dv_new = dv_full[:, pos0:pos0 + T]
    dq = apply_rope(dq, cos, -sin, pos0)
    dk_new = apply_rope(dk_new, cos, -sin, pos0)
    dqkv = np.concatenate([dq.reshape(B, T, d),
                           dk_new.reshape(B, T, d),
                           dv_new.reshape(B, T, d)], axis=-1)
    grads[f"L{layer}.qkv.w"] = grads.get(f"L{layer}.qkv.w", 0) + \
        dqkv.reshape(-1, 3 * d).T @ h.reshape(-1, d)
    dx = dqkv.reshape(-1, 3 * d) @ params[f"L{layer}.qkv.w"]
    return dx.reshape(B, T, d)


def attention_ctx(x, params, layer, cfg, cos, sin, pos0, kv=None):
    """Same math as attn_forward but keeps everything needed for backward."""
    B, T, d = x.shape
    H = cfg["n_head"]
    hd = d // H
    qkv = x @ params[f"L{layer}.qkv.w"].T
    q, k, v = np.split(qkv, 3, axis=-1)
    q = apply_rope(q.reshape(B, T, H, hd), cos, sin, pos0)
    k = apply_rope(k.reshape(B, T, H, hd), cos, sin, pos0)
    v = v.reshape(B, T, H, hd)
    if kv is not None and kv["k"].shape[1] > 0:
        k = np.concatenate([kv["k"], k], axis=1)
        v = np.concatenate([kv["v"], v], axis=1)
    qh = q.transpose(0, 2, 1, 3)
    kh = k.transpose(0, 2, 1, 3)
    vh = v.transpose(0, 2, 1, 3)
    scores = (qh @ kh.transpose(0, 1, 3, 2)) / np.sqrt(hd)
    mask = causal_mask(T, pos0)
    scores = np.where(mask[None, None], scores, -1e30).astype(DT)
    att = softmax(scores, axis=-1)
    o = (att @ vh).transpose(0, 2, 1, 3).reshape(B, T, d)
    y = o @ params[f"L{layer}.out.w"].T
    return y, {"h": x, "kv": kv, "att": att, "q": q, "k": k, "v": v,
               "qh": qh, "kh": kh, "vh": vh, "o": o, "T": T, "B": B, "mask": mask}


def forward_train(params, tokens, cfg, provider, cos, sin, pos0=0):
    """Training forward: keeps everything backward needs.  No KV cache reuse."""
    B, T = tokens.shape
    x = params["emb.weight"][tokens]
    cache = {}
    for layer in range(cfg["n_layer"]):
        pre_attn = x
        h1 = rmsnorm(x, params[f"L{layer}.attn_norm.w"])
        a, ac = attention_ctx(h1, params, layer, cfg, cos, sin, pos0)
        x = x + a
        pre_moe = x
        h2 = rmsnorm(x, params[f"L{layer}.moe_norm.w"])
        mc = {}
        m, _ = moe_forward(h2, params, layer, cfg, provider, cache=mc)
        x = x + m
        cache[layer] = {"pre_attn": pre_attn, "pre_moe": pre_moe,
                        "h1": h1, "h2": h2, "attn": ac, "moe": mc}
    cache["pre_final"] = x
    xf = rmsnorm(x, params["final_norm.w"])
    cache["final_x"] = xf
    logits = xf @ params["emb.weight"].T
    return logits, cache


def backward_seq(params, tokens, cfg, provider, cos, sin, dlogits, cache, grads,
                 pos0=0):
    """Backprop through the whole stack.  `dlogits` is dL/dlogits (B,T,V)."""
    B, T = tokens.shape
    d = cfg["n_layer"]
    xf = cache["final_x"]
    logits_grad = dlogits
    dxf = logits_grad.reshape(-1, logits_grad.shape[-1]) @ params["emb.weight"]
    dxf = dxf.reshape(B, T, params["emb.weight"].shape[1])
    grads["emb.weight"] = grads.get("emb.weight", 0) + \
        logits_grad.reshape(-1, logits_grad.shape[-1]).T @ xf.reshape(-1, xf.shape[-1])
    dx, dwn = rmsnorm_backward(cache["pre_final"], params["final_norm.w"], dxf)
    grads["final_norm.w"] = grads.get("final_norm.w", 0) + dwn
    for layer in reversed(range(d)):
        lc = cache[layer]
        # MoE branch
        dmoe = dx
        moe_cache = lc["moe"]
        dx_moe = moe_backward(dmoe, params, layer, cfg, provider, moe_cache, grads)
        dxnorm2, dwn2 = rmsnorm_backward(lc["pre_moe"], params[f"L{layer}.moe_norm.w"], dx_moe)
        grads[f"L{layer}.moe_norm.w"] = grads.get(f"L{layer}.moe_norm.w", 0) + dwn2
        dx = dx + dxnorm2
        # Attention branch
        ac = lc["attn"]
        datt = attn_backward(dx, params, layer, cfg, ac, grads, cos, sin, pos0)
        dxnorm1, dwn1 = rmsnorm_backward(lc["pre_attn"], params[f"L{layer}.attn_norm.w"], datt)
        grads[f"L{layer}.attn_norm.w"] = grads.get(f"L{layer}.attn_norm.w", 0) + dwn1
        dx = dx + dxnorm1
    np.add.at(grads["emb.weight"], tokens.reshape(-1), dx.reshape(-1, dx.shape[-1]))
    return dx
