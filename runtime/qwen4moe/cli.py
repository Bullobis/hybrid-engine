"""Command line chat / benchmark for Qwen4-35B-A3B (GPTQ-Int4) on the hbe engine.

    python3 -m runtime.qwen4moe.cli --model-dir /path/to/qwen4moe \
        --prompt "你好，介绍一下你自己" -n 64

The checkpoint is read in place: dense weights are mmap'ed bf16 (or the q4/q8
pack in ``packed/``), routed experts are dequantised on the fly by the C++
GPTQ kernel, and the 41 GB PLE n-gram table is faulted in 256 bytes at a time.
``--report`` prints load time, peak RSS split (anon vs file-backed), prefill and
decode speed.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time

import numpy as np

from .model import Qwen4MoeModel

STOP_DEFAULT = {248044, 248046}


def _rss_mb():
    out = {"RssAnon": 0, "RssFile": 0, "VmHWM": 0}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                k = line.split(":", 1)[0]
                if k in out:
                    out[k] = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return out["RssAnon"], out["RssFile"], out["VmHWM"]


class Qwen4MoeChat:
    def __init__(self, model_dir: str, backend: str = "auto", threads: int = 2,
                 max_pos: int = 4096, verbose: bool = False, packed: str = "auto",
                 prefetch: bool = True, act8: bool = False, mtp_drafts: int = 0):
        from tokenizers import Tokenizer
        self.model_dir = model_dir
        tok_dir = os.path.join(model_dir, "tokenizer-compat")
        tok_json = os.path.join(tok_dir, "tokenizer.json")
        if not os.path.exists(tok_json):
            tok_json = os.path.join(model_dir, "tokenizer.json")
        self.tok = Tokenizer.from_file(tok_json)
        tpl = os.path.join(tok_dir, "chat_template.jinja")
        self.template = tpl if os.path.exists(tpl) else os.path.join(model_dir, "chat_template.jinja")
        self.m = Qwen4MoeModel(model_dir, threads=threads, backend=backend,
                               max_pos=max_pos, verbose=verbose, packed=packed, prefetch=prefetch,
                               act8=act8)
        self.mtp_drafts = int(mtp_drafts)
        self._mtp = None
        eos = self.m.config.get("eos_token_id", 248044)
        self.eos = set(STOP_DEFAULT)
        self.eos.update(eos if isinstance(eos, list) else [eos])

    def render(self, messages) -> str:
        import jinja2
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)

        def _raise(msg=""):
            raise ValueError(msg)

        env.globals["raise_exception"] = _raise
        src = open(self.template, encoding="utf-8").read()
        # the Qwen4 template marks assistant spans with HF's {% generation %} extension;
        # token ids are unaffected when those span markers are dropped
        src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", src)
        tpl = env.from_string(src)
        return tpl.render(messages=messages, add_generation_prompt=True, add_vision_id=False,
                          tools=None)

    def encode(self, prompt: str) -> np.ndarray:
        text = self.render([{"role": "user", "content": prompt}])
        return np.asarray(self.tok.encode(text).ids, dtype=np.int64)

    def _step_logits(self, ids: np.ndarray) -> np.ndarray:
        h = self.m.forward(ids, last_only=True)
        return self.m.logits(h)[-1]

    def generate(self, prompt: str, max_new: int = 64, temperature: float = 0.0,
                 seed: int = 0, raw: bool = False, callback=None):
        ids = (np.asarray(self.tok.encode(prompt).ids, dtype=np.int64) if raw
               else self.encode(prompt))
        self.m.reset()
        if self.mtp_drafts > 0 and temperature <= 1e-6 and "mtp.fc_embedding.weight" in self.m.ck:
            return self._generate_spec(ids, max_new, raw, callback)
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        lg = self._step_logits(ids)
        prefill = time.perf_counter() - t0
        gen = []
        t1 = time.perf_counter()
        nxt = self._sample(lg, temperature, rng)
        t_first = None
        for step in range(max_new):
            if nxt in self.eos and not raw:
                break
            gen.append(nxt)
            if t_first is None:
                t_first = time.perf_counter() - t1
            if callback is not None:
                callback(self.tok.decode(gen, skip_special_tokens=True))
            if step + 1 >= max_new:
                break
            lg = self._step_logits(np.asarray([nxt], dtype=np.int64))
            nxt = self._sample(lg, temperature, rng)
        decode = time.perf_counter() - t1
        text = self.tok.decode(gen, skip_special_tokens=True)
        stats = {"prompt_tokens": int(len(ids)), "new_tokens": len(gen),
                 "prefill_s": prefill, "decode_s": decode,
                 "ttft_s": prefill + (t_first or 0.0),
                 "tok_per_s": len(gen) / max(decode, 1e-9),
                 "backend": self.m.backend}
        return text, stats

    def _generate_spec(self, ids, max_new, raw, callback):
        from .mtp import Qwen4MoeMTP, generate_spec
        if self._mtp is None:
            self._mtp = Qwen4MoeMTP(self.m)
        t0 = time.perf_counter()
        gen = []
        t_first = None
        t_start = time.perf_counter()

        def _cb(tok):
            nonlocal t_first
            gen.append(tok)
            if t_first is None:
                t_first = time.perf_counter() - t_start
            if callback is not None:
                callback(self.tok.decode(gen, skip_special_tokens=True))

        # prefill is timed separately: run the prompt once through generate_spec's
        # first forward by measuring inside — simpler: total minus decode is not
        # measurable separately here, so report combined stats.
        toks, st = generate_spec(self.m, self._mtp, ids, max_new, drafts=self.mtp_drafts,
                                 eos=set() if raw else self.eos, stop_at_eos=not raw,
                                 callback=lambda t: _cb(t))
        total = time.perf_counter() - t0
        text = self.tok.decode(toks, skip_special_tokens=True)
        # one draft cycle is measured as the unit of work: report tokens/sec over
        # the whole post-load call and the acceptance statistics
        stats = {"prompt_tokens": int(len(ids)), "new_tokens": len(toks),
                 "prefill_s": st.get("prefill_s", 0.0), "decode_s": total,
                 "ttft_s": total if t_first is None else t_first,
                 "tok_per_s": len(toks) / max(total, 1e-9), "backend": self.m.backend,
                 "mtp_drafts": self.mtp_drafts, "cycles": st["cycles"],
                 "accept": st["accept"], "drafted": st["drafted"],
                 "accept_rate": st["accept"] / max(st["drafted"], 1),
                 "total_s": total}
        return text, stats

    @staticmethod
    def _sample(lg, temperature, rng):
        if temperature <= 1e-6:
            return int(lg.argmax())
        z = lg / temperature
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        return int(rng.choice(p.shape[0], p=p))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B (GPTQ-Int4) on the hbe engine")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompt", default="1+1=? Answer with the number only.")
    ap.add_argument("-n", "--max-new", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="auto", choices=("auto", "cpp", "numpy"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-pos", type=int, default=4096)
    ap.add_argument("--packed", default="auto", choices=("auto", "require", "none"),
                    help="use dense weights packed by runtime.qwen4moe.pack when present")
    ap.add_argument("--no-prefetch", dest="prefetch", action="store_false",
                    help="disable the mmap read-ahead of routed experts")
    ap.add_argument("--act8", action="store_true",
                    help="int8-quantise activations for packed int4 GEMVs (AVX-VNNI / AVX2 maddubs)")
    ap.add_argument("--mtp", type=int, default=0, metavar="D",
                    help="greedy speculative decoding with the MTP draft layer (D draft tokens, e.g. 3)")
    ap.add_argument("--raw", action="store_true", help="no chat template")
    ap.add_argument("--report", action="store_true", help="print memory / speed report")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    chat = Qwen4MoeChat(args.model_dir, args.backend, args.threads, args.max_pos, args.verbose,
                        packed=args.packed, prefetch=args.prefetch, act8=args.act8,
                        mtp_drafts=args.mtp)
    load_s = time.perf_counter() - t0
    if args.backend == "cpp" and chat.m.backend != "cpp":
        raise SystemExit("--backend cpp requested but the C++ kernels are unavailable")
    a0, f0, _ = _rss_mb()
    text, st = chat.generate(args.prompt, args.max_new, args.temperature, args.seed, args.raw)
    a1, f1, hwm = _rss_mb()
    print(text)
    print("-" * 60)
    print("backend=%s load %.2fs | prompt %d tok prefill %.2fs | %d new tok in %.2fs = %.2f tok/s (ttft %.2fs)"
          % (st["backend"], load_s, st["prompt_tokens"], st["prefill_s"], st["new_tokens"],
             st["decode_s"], st["tok_per_s"], st["ttft_s"]))
    if st.get("mtp_drafts"):
        print("mtp: drafts=%d cycles=%d accepted=%d/%d (%.1f%%)"
              % (st["mtp_drafts"], st["cycles"], st["accept"], st["drafted"], 100 * st["accept_rate"]))
    if args.report:
        print("memory: RssAnon %.0f -> %.0f MB | RssFile %.0f -> %.0f MB | VmHWM %.0f MB"
              % (a0, a1, f0, f1, hwm))
    return 0


if __name__ == "__main__":
    sys.exit(main())