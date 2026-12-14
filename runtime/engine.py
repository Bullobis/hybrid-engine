"""The inference engine: real token loop, real KV cache, real speculative MTP.

Three execution modes, all running the *same* arithmetic:

  resident  -- every weight in RAM (fp32).  Used as the reference.
  stream    -- expert weights live in the .hbe file; `TieredStore` pulls them
               through DEVICE / HOST / SSD tiers with real pread.
  spec      -- same as `stream`, plus a small draft model proposes k tokens,
               the big model verifies them in one pass, rejects from the first
               mismatch and rolls the KV cache back to the accepted prefix.

Nothing here fakes a GPU or a kernel: `DEVICE` is a fixed-size numpy arena, so
"does it fit" is a real decision about real bytes on this machine.

KV invariant maintained throughout: `kv` covers exactly the tokens already in
the output; `pending` is the next token, not yet fed in.
"""
from __future__ import annotations

import time

import numpy as np

from . import model as M
from .format import File, read_index
from .quant import dequant
from .store import TieredStore
from .tokenizer import CharTokenizer


def load_dense(path: str, skip_experts: bool = False):
    """Read tensors of an .hbe file into RAM, dequantising as needed.

    With `skip_experts` the expert tensors are never touched -- they stay on disk
    for the tiered store, so start-up cost is the dense part only.
    """
    idx = read_index(path)
    f = File(path)
    out = {}
    for name, t in idx.tensors.items():
        if skip_experts and ".expert." in name:
            continue
        if t.dtype == "f32":
            buf = f.pread(t.offset, t.nbytes)
            out[name] = np.frombuffer(buf, dtype=np.float32).reshape(t.shape).copy()
        else:
            codes = np.frombuffer(f.pread(t.offset, t.nbytes), dtype=np.int8)
            sc = np.frombuffer(f.pread(t.scales_offset, t.scales_nbytes), dtype=np.float32)
            half = sc.shape[0] // 2
            out[name] = dequant(codes, sc[:half], sc[half:], t.shape, t.block)
    f.close()
    return out, idx.config


def kv_truncate(kv, n: int):
    for d in kv:
        d["k"] = d["k"][:, :n].copy()
        d["v"] = d["v"][:, :n].copy()


def kv_len(kv) -> int:
    return 0 if not kv else kv[0]["k"].shape[1]


def sample(logits: np.ndarray, temperature: float, rng) -> int:
    if temperature <= 1e-6:
        return int(np.argmax(logits))
    z = logits / temperature
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    return int(rng.choice(p.shape[0], p=p))


def probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Sampling distribution.  At temperature 0 this is the one-hot argmax, which
    makes the speculative acceptance test below collapse to exact equality."""
    if temperature <= 1e-6:
        p = np.zeros(logits.shape[0], dtype=np.float64)
        p[int(np.argmax(logits))] = 1.0
        return p
    z = logits.astype(np.float64) / temperature
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


class Engine:
    def __init__(self, model_path: str, tok_path: str, draft_path: str | None = None,
                 stream: bool = True, dev_records: int = 24, host_mb: int = 12,
                 direct: bool = False, pos_max: int = 2048):
        self.idx = read_index(model_path)
        self.cfg = dict(self.idx.config)
        self.path = model_path
        self.stream = stream
        self.tok = CharTokenizer.load(tok_path)
        if int(self.cfg.get("vocab", 0)) != len(self.tok):
            raise ValueError(f"vocab mismatch: model {self.cfg.get('vocab')} != tok {len(self.tok)}")
        hd = self.cfg["d_model"] // self.cfg["n_head"]
        self.cos, self.sin = M.rope_tables(pos_max, hd)
        self.pos_max = pos_max
        self.params, _ = load_dense(model_path, skip_experts=stream)
        self.dense_bytes = int(sum(v.nbytes for v in self.params.values()))
        if stream:
            self.store = TieredStore(self.idx, dev_records=dev_records,
                                     host_bytes=host_mb << 20, direct=direct)
            self.provider = self.store
        else:
            self.store = None
            self.provider = self.params
        self.tok_path = tok_path
        self.draft = None
        if draft_path:
            self.draft = Engine(draft_path, tok_path, None, stream=False,
                                pos_max=pos_max)

    # ---- forward -------------------------------------------------------
    def forward(self, ids, kv=None):
        tokens = np.array([list(ids)], dtype=np.int64)
        pos0 = kv_len(kv)
        logits, new_kv = M.forward_seq(self.params, tokens, self.cfg, self.provider,
                                       self.cos, self.sin, pos0=pos0, kv=kv)
        return logits[0], new_kv

    def continue_ids(self, ids) -> np.ndarray:
        """Logits for the next token given a full prompt, no cache retained."""
        lg, _ = self.forward(ids)
        return lg[-1]

    # ---- generation ----------------------------------------------------
    def generate(self, prompt: str, max_new: int = 64, temperature: float = 0.0,
                 seed: int = 0, spec_k: int = 0):
        rng = np.random.default_rng(seed)
        ids = self.tok.encode(prompt) or [0]
        n0 = len(ids)
        t0 = time.perf_counter()
        logits, kv = self.forward(ids)
        out = list(ids)
        pending = sample(logits[-1], temperature, rng)
        use_spec = spec_k > 0 and self.draft is not None
        dkv = self.draft.forward(out, None)[1] if use_spec else None
        st = {"mode": "spec" if use_spec else "plain", "prefill_tokens": n0,
              "target_tokens": n0, "target_forwards": 1, "drafted": 0,
              "accepted": 0, "rejected": 0, "bonus": 0, "rollbacks": 0}
        while len(out) - n0 < max_new:
            if use_spec:
                k = min(spec_k, max_new - (len(out) - n0))
                # draft: feed `pending` first, so qs[j] is the distribution that
                # proposed cand[j] -- the acceptance ratio needs exactly that pair
                cand, qs, dkv2 = [], [], dkv
                t = pending
                for _ in range(k):
                    lg, dkv2 = self.draft.forward([t], dkv2)
                    q = probs(lg[-1], temperature)
                    qs.append(q)
                    t = int(rng.choice(q.shape[0], p=q / q.sum()))
                    cand.append(t)
                st["drafted"] += k
                # verify k+1 positions at once: rows[j] predicts cand[j], rows[k] is the bonus
                rows, kv2 = self.forward([pending] + cand, kv)
                st["target_tokens"] += k + 1
                st["target_forwards"] += 1
                # standard speculative acceptance: keep x with prob min(1, p(x)/q(x))
                acc = 0
                while acc < k:
                    p = probs(rows[acc], temperature)
                    x = cand[acc]
                    ratio = p[x] / max(qs[acc][x], 1e-12)
                    if rng.random() < min(1.0, ratio):
                        acc += 1
                    else:
                        break
                out.append(pending)          # pending was already settled, it just had no KV slot
                out.extend(cand[:acc])
                st["accepted"] += acc
                st["rejected"] += k - acc
                if acc < k:
                    st["rollbacks"] += 1
                    # the token that was rejected is replaced by a draw from the
                    # residual distribution max(0, p - q); it is a target sample,
                    # so it goes into the output (and keeps the loop progressing)
                    p = probs(rows[acc], temperature)
                    resid = np.maximum(0.0, p - qs[acc])
                    tot = float(resid.sum())
                    if tot <= 0.0:          # numerical corner: fall back to p itself
                        resid, tot = p, float(p.sum())
                    p_new = int(rng.choice(resid.shape[0], p=resid / tot))
                    keep = len(out)         # p_new becomes next round's pending
                else:
                    # everything accepted: take the verifier's own next token as a bonus
                    p_new = sample(rows[k], temperature, rng)
                    st["bonus"] += 1
                    keep = len(out)
                kv, dkv = kv2, dkv2
                kv_truncate(kv, keep)
                if dkv is not None:
                    kv_truncate(dkv, keep)
                pending = p_new
            else:
                out.append(pending)
                if len(out) - n0 >= max_new:
                    break
                lg, kv = self.forward([pending], kv)
                st["target_tokens"] += 1
                st["target_forwards"] += 1
                pending = sample(lg[-1], temperature, rng)
        dt = time.perf_counter() - t0
        text = self.tok.decode(out)
        st["new_tokens"] = len(out) - n0
        st["wall_s"] = dt
        st["tok_per_s"] = st["new_tokens"] / dt if dt else 0.0
        st["target_tokens_per_s"] = st["target_tokens"] / dt if dt else 0.0
        if st["drafted"]:
            st["accept_rate"] = st["accepted"] / st["drafted"]
        if self.store is not None:
            st["store"] = self.store.report()
        return text, st

    # ---- measurement helpers -------------------------------------------
    def parity(self, prompt: str, steps: int = 8) -> dict:
        """Compare this engine's logits against a fully resident one, token by token."""
        other = Engine(self.path, self.tok_path, None, stream=False, pos_max=self.pos_max)
        ids = self.tok.encode(prompt) or [0]
        a, kv1 = self.forward(ids)
        b, kv2 = other.forward(ids)
        worst = float(np.abs(a - b).max())
        same = 0
        t1, t2 = int(np.argmax(a[-1])), int(np.argmax(b[-1]))
        for _ in range(steps):
            if t1 != t2:
                break
            same += 1
            a, kv1 = self.forward([t1], kv1)
            b, kv2 = other.forward([t2], kv2)
            worst = max(worst, float(np.abs(a - b).max()))
            t1, t2 = int(np.argmax(a[-1])), int(np.argmax(b[-1]))
        return {"max_abs_logit_diff": worst, "steps_compared": same + 1,
                "diverged": t1 != t2}
