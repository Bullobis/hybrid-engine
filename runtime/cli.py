"""Command line entry points for the runtime.

  python3 -m runtime.cli inspect  models/tiny_moe.hbe
  python3 -m runtime.cli generate --prompt "static int" --n 200 --spec 4
  python3 -m runtime.cli bench    --runs 3
  python3 -m runtime.cli parity
"""
from __future__ import annotations

import argparse
import json
import os
import time

from .engine import Engine
from .format import read_index


def _paths(model: str):
    tok = model.replace(".hbe", "") + ".tok.json"
    return model, tok


def cmd_inspect(a):
    idx = read_index(a.model)
    cfg = idx.config
    print(f"file      {idx.path}  ({idx.file_size/1e6:.2f} MB)")
    print("config    " + json.dumps(cfg, ensure_ascii=False))
    by_kind = {}
    for name, t in idx.tensors.items():
        kind = "expert" if ".expert." in name else "dense"
        by_kind[kind] = by_kind.get(kind, 0) + t.nbytes
    for k, v in by_kind.items():
        print(f"{k:9s} {v/1e6:7.3f} MB")
    print(f"tensors   {len(idx.tensors)}")


def cmd_generate(a):
    model, tok = _paths(a.model)
    draft = a.draft or None
    if draft:
        draft, _ = _paths(draft)
    t0 = time.perf_counter()
    eng = Engine(model, tok, draft, stream=not a.resident,
                 dev_records=a.dev_records, host_mb=a.host_mb)
    load_s = time.perf_counter() - t0
    text, st = eng.generate(a.prompt, max_new=a.n, temperature=a.temp,
                            seed=a.seed, spec_k=a.spec)
    print(f"# load {load_s*1000:.1f} ms, dense resident {eng.dense_bytes/1e6:.2f} MB")
    print(text)
    print("\n--- stats ---")
    print(json.dumps(st, indent=2, ensure_ascii=False))


def _bench_one(kw, prompt, n, spec, seed=0):
    model, tok = kw["model"], kw["tok"]
    t0 = time.perf_counter()
    eng = Engine(model, tok, kw["draft"], stream=kw["stream"],
                 dev_records=kw["dev_records"], host_mb=kw["host_mb"])
    load_s = time.perf_counter() - t0
    text, st = eng.generate(prompt, max_new=n, seed=seed, spec_k=spec)
    st["load_s"] = load_s
    st["label"] = kw["label"] + (f"+spec{spec}" if spec else "")
    st["text"] = text[len(prompt):][:120]
    if eng.store is not None:
        st["store"] = eng.store.report()
    return st


def cmd_bench(a):
    model, tok = _paths(a.model)
    draft = None
    if a.draft:
        draft, _ = _paths(a.draft)
    base = dict(model=model, tok=tok, draft=draft, dev_records=a.dev_records,
                host_mb=a.host_mb)
    rows = []
    for r in range(a.runs):
        rows.append(_bench_one(dict(base, stream=False, label="resident"),
                               a.prompt, a.n, 0, seed=r))
        rows.append(_bench_one(dict(base, stream=True, label="stream"),
                               a.prompt, a.n, 0, seed=r))
        if draft:
            for k in a.spec:
                rows.append(_bench_one(dict(base, stream=True, label="stream"),
                                       a.prompt, a.n, k, seed=r))
    # aggregate
    agg = {}
    for st in rows:
        key = st["label"]
        d = agg.setdefault(key, {"n": 0, "tok_per_s": 0.0, "target_tokens": 0,
                                 "wall_s": 0.0, "accept": 0.0, "acc_n": 0,
                                 "ssd_bytes": 0, "preads": 0})
        d["n"] += 1
        d["tok_per_s"] += st["tok_per_s"]
        d["target_tokens"] += st["target_tokens"]
        d["wall_s"] += st["wall_s"]
        if "accept_rate" in st:
            d["accept"] += st["accept_rate"]
            d["acc_n"] += 1
        s = st.get("store")
        if s:
            d["ssd_bytes"] += s["ssd_bytes"]
            d["preads"] += s["preads"]
    out = []
    for k, d in agg.items():
        n = d["n"]
        row = {"label": k, "runs": n,
               "tok_per_s": round(d["tok_per_s"] / n, 2),
               "target_tokens_per_s": round(d["target_tokens"] / d["wall_s"], 2),
               "accept_rate": round(d["accept"] / d["acc_n"], 3) if d["acc_n"] else None,
               "ssd_MB_per_run": round(d["ssd_bytes"] / n / 1e6, 2),
               "preads_per_run": round(d["preads"] / n, 1)}
        out.append(row)
        print(json.dumps(row, ensure_ascii=False))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"aggregate": out, "raw": rows}, f, indent=2, ensure_ascii=False)
        print("wrote", a.json)


def cmd_parity(a):
    model, tok = _paths(a.model)
    eng = Engine(model, tok, None, stream=True, dev_records=a.dev_records,
                 host_mb=a.host_mb)
    res = eng.parity(a.prompt, steps=a.steps)
    print(json.dumps(res, indent=2))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)


def main():
    ap = argparse.ArgumentParser(prog="runtime.cli")
    ap.add_argument("--model", default="models/tiny_moe.hbe")
    ap.add_argument("--draft", default="models/draft.hbe")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inspect")
    p.add_argument("--model", default=ap.get_default("model"))
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("generate")
    p.add_argument("--model", default=ap.get_default("model"))
    p.add_argument("--draft", default=ap.get_default("draft"))
    p.add_argument("--prompt", default="static int ")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--spec", type=int, default=0)
    p.add_argument("--resident", action="store_true")
    p.add_argument("--dev-records", type=int, default=24)
    p.add_argument("--host-mb", type=int, default=12)
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("bench")
    p.add_argument("--model", default=ap.get_default("model"))
    p.add_argument("--draft", default=ap.get_default("draft"))
    p.add_argument("--prompt", default="static int ")
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--spec", type=int, nargs="*", default=[2, 4, 6])
    p.add_argument("--dev-records", type=int, default=24)
    p.add_argument("--host-mb", type=int, default=12)
    p.add_argument("--json", default="")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("parity")
    p.add_argument("--model", default=ap.get_default("model"))
    p.add_argument("--prompt", default="static int ")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--dev-records", type=int, default=24)
    p.add_argument("--host-mb", type=int, default=12)
    p.add_argument("--json", default="")
    p.set_defaults(fn=cmd_parity)

    a = ap.parse_args()
    if getattr(a, "draft", None) and not os.path.exists(a.draft):
        a.draft = None
    a.fn(a)


if __name__ == "__main__":
    main()