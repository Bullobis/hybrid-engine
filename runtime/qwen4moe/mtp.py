"""Multi-token-prediction (MTP) draft layer for Qwen4-MoE + speculative decoding.

Mirrors the vLLM ``vllm/models/qwen4_exp`` MTP module (weights under the
``mtp.*`` prefix of the same checkpoint):

    emb_n   = GemmaRMSNorm(embed(token))          (pre_fc_norm_embedding, zero-centred)
    hid_n   = GemmaRMSNorm(multi_hidden)          (pre_fc_norm_hidden, zero-centred, full width)
    emb_h   = fc_embedding(emb_n)                 (T, H)
    hid_proj= fc_hidden(hid_n per stream)         (T, hc*H)
    combined = hid_proj + emb_h (broadcast on every stream; injection = unit)
    block_in, inj = attn_hc mix(combined)
    attn_out = QSA full attention layer (own KV / indexer state)
    combined2 = combined + attn_out * inj; block_in2, inj2 = mlp_hc mix(combined2)
    mlp_out  = MoE (router top-8 + shared)        (experts are GPTQ int4)
    combined3 = combined2 + mlp_out * inj2
    sample   = final mixer(combined3)  -> logits = lm_head(sample)

Row q of the draft layer (vLLM target-dependent AR convention) consumes the
hidden state at position q (main model's multi-stream hidden for committed
positions, the draft's own multi-stream output for speculative rows) together
with the embedding of token q+1, at RoPE / indexer position q, and predicts
token q+2.  In the verify loop the draft layer is (re)synchronised with the
main model's actual hidden states once tokens are committed, and speculative
draft-layer state is rolled back by restoring (pos, indexer counters / tails).
"""
from __future__ import annotations

import numpy as np

from .model import _rotate_half, rms_norm, sigmoid, silu


class Qwen4MoeMTP:
    def __init__(self, model):
        self.m = m = model
        self.ck = m.ck
        self.lib = m.lib
        self.hc = m.hc
        self.H = m.hidden
        self.eps = m.eps
        self.max_pos = m.max_pos
        self.lp = "mtp.layers.0."
        self.zoff = m._detect_expert_zoff(p=self.lp + "mlp.experts.0.gate_proj.")
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        m = self.m
        self.pos = 0                       # next row position (row q consumes hidden[q] + token[q+1])
        self.kv_k = np.empty((self.max_pos, m.n_kv, m.head_dim), dtype=np.float32)
        self.kv_v = np.empty((self.max_pos, m.n_kv, m.head_dim), dtype=np.float32)
        self.qsa_k = {0: np.empty((self.max_pos // m.idx_ratio + 4, m.idx_dim), dtype=np.float32)}
        self.qsa_n = {0: 0}
        self.qsa_tail = {0: np.zeros((0, m.idx_dim), dtype=np.float32)}
        self.qsa_tail_cs = {0: np.zeros((0, 2 * m.rope.dim), dtype=np.float32)}

    def snapshot(self):
        return (self.pos, self.qsa_n[0], self.qsa_tail[0].copy(), self.qsa_tail_cs[0].copy())

    def restore(self, snap):
        self.pos, n, tail, tcs = snap
        self.qsa_n[0] = n
        self.qsa_tail[0] = tail.copy()
        self.qsa_tail_cs[0] = tcs.copy()

    # ------------------------------------------------------------------ layer pieces
    def _small(self, name):
        return self.m._small_f32(name)

    def _mix(self, xn, prefix, want_inj):
        m, hc, H = self.m, self.hc, self.H
        n = xn.shape[0]
        d = m._lin(xn, prefix + "input_mix_weight_down.weight")
        d = silu(d / np.float32(hc))
        u = m._lin(d, prefix + "input_mix_weight_up.weight")
        w = sigmoid(u).reshape(n, hc, H)
        block_input = (w * xn.reshape(n, hc, H)).mean(axis=1)
        if not want_inj:
            return block_input, None
        inj = 2.0 * sigmoid(m._lin(xn, prefix + "block_inject_weight.weight") / np.float32(hc))
        return block_input, inj

    def _attn(self, x, cos, sin, p0):
        m = self.m
        p = self.lp + "self_attn."
        T = x.shape[0]
        H, KV, D = m.n_head, m.n_kv, m.head_dim
        qg = m._lin(x, p + "q_proj.weight").reshape(T, H, 2, D)
        q = np.ascontiguousarray(qg[:, :, 0, :])
        gate = qg[:, :, 1, :].reshape(T, H * D)
        k = m._lin(x, p + "k_proj.weight").reshape(T, KV, D)
        v = m._lin(x, p + "v_proj.weight").reshape(T, KV, D)
        q = m._rms(q, p + "q_norm.weight")
        k = m._rms(k, p + "k_norm.weight")
        rd = m.rope.dim
        q = np.concatenate([q[..., :rd] * cos[:, None, :] + _rotate_half(q[..., :rd]) * sin[:, None, :],
                            q[..., rd:]], axis=-1).astype(np.float32)
        k = np.concatenate([k[..., :rd] * cos[:, None, :] + _rotate_half(k[..., :rd]) * sin[:, None, :],
                            k[..., rd:]], axis=-1).astype(np.float32)
        L = p0 + T
        self.kv_k[p0:L] = k
        self.kv_v[p0:L] = v
        mask = m._qsa_update(0, x, cos, sin, p0=p0, prefix=self.lp, st=self)
        rep = H // KV
        out = np.empty((T, H, D), dtype=np.float32)
        scale = np.float32(D ** -0.5)
        kk = self.kv_k[:L].transpose(1, 0, 2)
        vv = self.kv_v[:L].transpose(1, 0, 2)
        qq = q.reshape(T, KV, rep, D).transpose(1, 2, 0, 3)
        qpos = p0 + np.arange(T)
        blk = 64
        for g in range(KV):
            for t0 in range(0, T, blk):
                t1 = min(T, t0 + blk)
                s = np.matmul(qq[g, :, t0:t1, :], kk[g].T) * scale
                if mask is None:
                    deny = np.arange(L)[None, :] > qpos[t0:t1, None]
                    s = np.where(deny[None], -np.inf, s)
                else:
                    s = np.where(mask[None, t0:t1, :], s, -np.inf)
                s = s - s.max(-1, keepdims=True)
                e = np.exp(s)
                e = e / e.sum(-1, keepdims=True)
                out[t0:t1, g * rep:(g + 1) * rep, :] = np.matmul(e, vv[g]).transpose(1, 0, 2)
        out = out.reshape(T, H * D).astype(np.float32)
        out = out * sigmoid(gate.astype(np.float32))
        return m._lin(out, p + "o_proj.weight")

    # ------------------------------------------------------------------ full step
    def step(self, ids, multi_h, p0):
        """Process ``len(ids)`` rows at positions p0..p0+n-1.  ``ids`` are the
        tokens at positions p0+1..p0+n and ``multi_h`` (n, hc*H) the hidden
        states at positions p0..p0+n-1.  Returns (sample_hidden (n,H),
        multi_hidden (n,hc*H)); the sample hidden at row q feeds lm_head to
        predict the token at q+2."""
        m, hc, H = self.m, self.hc, self.H
        ids = np.asarray(ids, dtype=np.int64)
        n = ids.shape[0]
        if n == 0:
            raise ValueError("empty MTP step")
        if p0 != self.pos:
            raise ValueError(f"MTP position mismatch: state at {self.pos}, step at {p0}")
        if p0 + n > self.max_pos:
            raise ValueError("MTP position exceeds max_pos")
        cos, sin = m.rope.cos_sin(np.arange(p0, p0 + n))
        emb = m.embed(ids)
        emb_n = rms_norm(emb, self._small("mtp.pre_fc_norm_embedding.weight"), self.eps,
                         zero_centered=True, group=None)
        emb_h = m._lin(emb_n, "mtp.fc_embedding.weight")
        hid = np.ascontiguousarray(multi_h, dtype=np.float32).reshape(n, hc * H)
        hid_n = rms_norm(hid, self._small("mtp.pre_fc_norm_hidden.weight"), self.eps,
                         zero_centered=True, group=None)
        hid_proj = m._lin(hid_n.reshape(n * hc, H), "mtp.fc_hidden.weight").reshape(n, hc * H)
        combined = hid_proj + np.tile(emb_h, (1, hc))

        pk = "mtp.layers.0.attn_hyper_connection."
        xn = m._rms(combined, pk + "hc_norm.weight", group=H)
        block_in, inj = self._mix(xn, pk, True)
        attn_out = self._attn(block_in, cos, sin, p0)

        combined2 = combined + (attn_out[:, None, :] * inj[:, :, None]).reshape(n, hc * H)
        pk = "mtp.layers.0.mlp_hyper_connection."
        xn2 = m._rms(combined2, pk + "hc_norm.weight", group=H)
        block_in2, inj2 = self._mix(xn2, pk, True)
        mlp_out = m._mlp(block_in2, 0, p=self.lp + "mlp.", zoff=self.zoff)

        combined3 = combined2 + (mlp_out[:, None, :] * inj2[:, :, None]).reshape(n, hc * H)
        pk = "mtp.hyper_connection_mixer."
        xn3 = m._rms(combined3, pk + "hc_norm.weight", group=H)
        sample, _ = self._mix(xn3, pk, False)
        self.pos = p0 + n
        return sample.astype(np.float32), combined3.astype(np.float32)

# ---------------------------------------------------------------------- speculative loop
def generate_spec(m, mtp, ids, max_new, drafts=3, eos=None, stop_at_eos=True, callback=None):
    """Greedy speculative decoding with the MTP draft layer (row convention:
    row q = hidden[q] + token[q+1] at position q, predicts token q+2).

    Exactness: drafts are only emitted after the main model's own argmax
    agrees with them, so the produced sequence is identical to greedy decoding
    without speculation.  Returns (token_ids, stats)."""
    ids = np.asarray(ids, dtype=np.int64)
    eos = set() if eos is None else set(eos)
    m.reset()
    mtp.reset()
    gen = []
    stats = {"cycles": 0, "accept": 0, "drafted": 0, "plain_steps": 0}
    h = m.forward(ids, last_only=True)             # prefill prompt (positions 0..P-1)
    multi = m.last_hidden.copy()
    P = m.pos
    if P > 1:
        # draft rows 0..P-2: (hidden[q], token[q+1]) for q < P-1
        mtp.step(ids[1:], multi[:-1], 0)
    r = int(m.logits(h)[-1].argmax())              # first real token, token[P]
    multi_last = multi[-1].copy()                  # hidden[P-1]
    h_last = h[-1:].copy()
    while len(gen) < max_new:
        if stop_at_eos and r in eos:
            break
        gen.append(r)
        if callback is not None:
            callback(r)
        if len(gen) >= max_new:
            break
        if mtp.pos != P - 1 or P + drafts + 1 > m.max_pos:
            # draft layer out of sync (or no room for a verify batch): plain step
            h_last = m.forward(np.array([r], dtype=np.int64), last_only=True)
            multi_last = m.last_hidden[-1].copy()
            P = m.pos
            r = int(m.logits(h_last)[-1].argmax())
            stats["plain_steps"] += 1
            continue
        # ---- draft: row P-1 uses (hidden[P-1], r); rows P.. are autoregressive
        snap = mtp.snapshot()
        sh, dm = mtp.step(np.array([r], dtype=np.int64), multi_last[None, :], P - 1)
        cur = int(m.logits(sh[-1:])[-1].argmax())
        dtoks = [cur]
        for _ in range(drafts - 1):
            sh, dm = mtp.step(np.array([cur], dtype=np.int64), dm[-1:], mtp.pos)
            cur = int(m.logits(sh[-1:])[-1].argmax())
            dtoks.append(cur)
        # ---- verify D drafts by feeding [r, d0..d_{D-1}] to the main model
        vh = m.forward(np.array([r] + dtoks, dtype=np.int64), snap=True)
        multi_v = m.last_hidden.copy()             # hidden[P..P+D]
        pred = m.logits(vh).argmax(-1)
        k = 0
        while k < drafts and int(pred[k]) == dtoks[k]:
            k += 1
        c = int(pred[k])                           # correction (k<D) or bonus (k==D)
        stats["cycles"] += 1
        stats["accept"] += k
        stats["drafted"] += drafts
        if k < drafts:
            m.restore_snap(k + 1)                  # keep [r, d0..d_{k-1}]
            h_c = m.forward(np.array([c], dtype=np.int64), last_only=True)
            multi_c = m.last_hidden.copy()         # hidden[P+k+1]
        else:
            h_c = m.forward(np.array([c], dtype=np.int64), last_only=True)
            multi_c = m.last_hidden.copy()         # hidden[P+D+1]
        # ---- draft rows P-1..P+k: (hidden[q], token[q+1])
        ids_new = np.array([r] + dtoks[:k] + [c], dtype=np.int64)
        hid_new = np.concatenate([multi_last[None, :], multi_v[:len(ids_new) - 1]], axis=0)
        mtp.restore(snap)
        mtp.step(ids_new, hid_new, P - 1)
        P = m.pos
        multi_last = multi_c[-1].copy()
        h_last = h_c[-1:].copy()
        for t in dtoks[:k] + [c]:
            if stop_at_eos and t in eos:
                return gen, stats
            if len(gen) >= max_new:
                return gen, stats
            gen.append(t)
            if callback is not None:
                callback(t)
        if len(gen) >= max_new:
            break
        r = int(m.logits(h_last)[-1].argmax())
    return gen, stats
