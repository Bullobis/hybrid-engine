"""OpenAI-compatible HTTP endpoint in front of the hand-written engine.

    python3 -m runtime.serve --port 8080
    curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \\
      -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":32}'

Only stdlib (`http.server`) and the engine.  Implemented endpoints:

    GET  /v1/models
    GET  /health
    POST /v1/chat/completions     supports "stream": true (SSE, one token per event),
                                  "stop" (string or list), "temperature", "top_p",
                                  "top_k" (extension), "repetition_penalty",
                                  "max_tokens" / "max_completion_tokens"

What is deliberately *not* implemented: concurrent requests (one lock: the engine
holds one KV cache and 2.3 GB of weights), n>1, tools, logprobs, logit_bias.
Anything the engine does not do is rejected with a 400 saying so, rather than
silently ignored.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from tokenizers import Tokenizer

from .qwen import ContextLengthError, Qwen2

SYS = "You are a helpful assistant."
IM_START, IM_END = 151644, 151645

STATE = {"model": None, "tok": None, "name": "qwen2.5-0.5b-hbe", "lock": None}


def chatml(messages) -> str:
    out = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):        # OpenAI allows [{type:text,text:...}]
            content = "".join(p.get("text", "") for p in content
                              if isinstance(p, dict))
        out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if not messages or messages[-1].get("role") != "assistant":
        out.append("<|im_start|>assistant\n")
    return "".join(out)


class SseWriter:
    """Minimal writer for `text/event-stream` over HTTP/1.1 chunked encoding."""

    def __init__(self, wfile):
        self.wfile = wfile

    def event(self, obj):
        data = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def done(self):
        data = b"data: [DONE]\n\n"
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):          # quieter than the default
        print("[serve]", fmt % a, flush=True)

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg):
        self._json(code, {"error": {"message": msg, "type": "invalid_request_error"}})

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": STATE["name"], "object": "model", "owned_by": "local"}]})
        elif path in ("/health", ""):
            self._json(200, {"status": "ok", "model": STATE["name"]})
        else:
            self._err(404, f"no such path: {self.path}")

    def do_POST(self):
        if self.path.split("?")[0].rstrip("/") != "/v1/chat/completions":
            return self._err(404, f"no such path: {self.path}")
        try:
            n = int(self.headers.get("content-length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError) as e:
            return self._err(400, f"bad json: {e}")
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            return self._err(400, "messages must be a non-empty list")
        for bad in ("tools", "tool_choice", "functions", "logprobs", "logit_bias"):
            if req.get(bad):
                return self._err(400, f"{bad} is not supported by this engine")
        if req.get("n", 1) != 1:
            return self._err(400, "n>1 is not supported: the engine holds one KV cache")

        max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 64)
        temperature = float(req.get("temperature", 0.0))
        top_p = float(req.get("top_p", 0.0))
        top_k = int(req.get("top_k", 0))
        # Qwen ships repetition_penalty=1.1 in generation_config; keep that default
        rp = float(req.get("repetition_penalty", 1.1))
        stop = req.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        stop = [x for x in stop if x]
        stream = bool(req.get("stream"))
        include_usage = bool((req.get("stream_options") or {}).get("include_usage"))

        tok = STATE["tok"]
        ids = tok.encode(chatml(messages)).ids

        t0 = time.perf_counter()
        cid = f"chatcmpl-hbe-{int(t0 * 1000)}"
        created = int(t0)
        base = {"id": cid, "object": "chat.completion.chunk", "created": created,
                "model": STATE["name"]}
        sse = None

        if stream:
            self.send_response(200)
            self.send_header("content-type", "text/event-stream; charset=utf-8")
            self.send_header("cache-control", "no-cache")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            sse = SseWriter(self.wfile)
            sse.event({**base, "choices": [{"index": 0, "delta": {"role": "assistant"},
                                            "finish_reason": None}]})

        buf = list(ids)
        state = {"emitted": tok.decode(buf, skip_special_tokens=True),
                 "text": "", "stop_hit": False}

        def on_token(nxt):
            buf.append(nxt)
            text = tok.decode(buf, skip_special_tokens=True)
            if text.endswith("\ufffd"):          # half a CJK character: wait
                return False
            new = text[len(state["emitted"]):] if text.startswith(state["emitted"]) else text
            state["emitted"] = text
            window = state["text"] + new
            cut = min((window.find(s) for s in stop if s in window), default=-1)
            if cut >= 0:
                piece = window[len(state["text"]):cut]
                state["text"] = window[:cut]
                state["stop_hit"] = True
                if stream and piece:
                    sse.event({**base, "choices": [{"index": 0,
                                                    "delta": {"content": piece},
                                                    "finish_reason": None}]})
                return True
            state["text"] = window
            if stream and new:
                sse.event({**base, "choices": [{"index": 0,
                                                "delta": {"content": new},
                                                "finish_reason": None}]})
            return False

        STATE["lock"].acquire()
        try:
            _, st = STATE["model"].generate(
                ids, max_new=max_tokens, temperature=temperature,
                rng=np.random.default_rng(0), repetition_penalty=rp,
                top_k=top_k, top_p=top_p, eos=IM_END, on_token=on_token)
            elapsed = time.perf_counter() - t0
        except ContextLengthError as e:
            if stream:
                sse.event({**base, "choices": [{"index": 0, "delta": {},
                                                "finish_reason": "length"}]})
                sse.done()
                return
            return self._err(400, str(e))
        finally:
            STATE["lock"].release()

        finish = "stop" if (st["finish_reason"] == "stop" or state["stop_hit"]) else "length"
        usage = {"prompt_tokens": len(ids), "completion_tokens": st["new_tokens"],
                 "total_tokens": len(ids) + st["new_tokens"]}
        engine = {"tok_per_s": round(st["tok_per_s"], 2),
                  "prefill_s": round(st["prefill_s"], 2), "wall_s": round(elapsed, 2)}

        if stream:
            sse.event({**base, "choices": [{"index": 0, "delta": {},
                                            "finish_reason": finish}],
                       "usage": usage, "_engine": engine})
            if include_usage:
                sse.event({**base, "choices": [], "usage": usage})
            sse.done()
            return

        self._json(200, {
            "id": cid, "object": "chat.completion", "created": created,
            "model": STATE["name"],
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": state["text"]}}],
            "usage": usage, "_engine": engine})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen05b.hbe")
    ap.add_argument("--tok", default="models/qwen05b.tokenizer.json")
    ap.add_argument("--dev-layers", type=int, default=24)
    ap.add_argument("--backend", choices=["auto", "numpy", "fast"], default="auto",
                    help="auto: C AVX-512 kernels when gcc is available, else numpy")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-pos", type=int, default=2048)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()

    STATE["lock"] = threading.Lock()
    STATE["tok"] = Tokenizer.from_file(a.tok)
    t0 = time.perf_counter()
    m = None
    if a.backend == "fast" or (a.backend == "auto" and a.dev_layers >= 24):
        try:
            from .fastgemv import FastQwen2
            m = FastQwen2(a.model, max_pos=a.max_pos, nthreads=a.threads)
            print("[serve] backend=fast(avx512 c)", flush=True)
        except Exception as e:
            if a.backend == "fast":
                raise
            print(f"[serve] fast backend unavailable ({e}); using numpy", flush=True)
    if m is None:
        m = Qwen2(a.model, dev_layers=a.dev_layers, max_pos=a.max_pos)
    STATE["model"] = m
    STATE["backend"] = "fast" if type(m).__name__ == "FastQwen2" else "numpy"
    print(f"[serve] loaded in {time.perf_counter()-t0:.1f}s, "
          f"http://{a.host}:{a.port}/v1  model={STATE['name']}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()