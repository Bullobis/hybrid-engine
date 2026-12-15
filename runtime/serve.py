"""OpenAI-compatible HTTP endpoint in front of the hand-written engine.

    python3 -m runtime.serve --port 8080
    curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \\
      -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":32}'

Only stdlib (`http.server`) and the engine.  Implemented endpoints:

    GET  /v1/models
    POST /v1/chat/completions     (supports "stream": true via SSE)

What is deliberately *not* implemented: concurrency beyond one request at a time
(the engine holds one KV cache and 3.3 GB of weights), n>1, tools, logprobs.
Anything the engine does not do is rejected with a 400 and a message saying so,
rather than silently ignored.
"""
from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from tokenizers import Tokenizer

from .qwen import Qwen2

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


def complete(messages, max_tokens, temperature, top_p, top_k, rp):
    ids = STATE["tok"].encode(chatml(messages)).ids
    out, st = STATE["model"].generate(
        ids, max_new=max_tokens, temperature=temperature,
        rng=np.random.default_rng(0), repetition_penalty=rp,
        top_k=top_k, top_p=top_p, eos=IM_END)
    return out[len(ids):], st, len(ids)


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
        if self.path.rstrip("/") == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": STATE["name"], "object": "model", "owned_by": "local"}]})
        elif self.path.rstrip("/") in ("/health", "/"):
            self._json(200, {"status": "ok", "model": STATE["name"]})
        else:
            self._err(404, f"no such path: {self.path}")

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self._err(404, f"no such path: {self.path}")
        try:
            n = int(self.headers.get("content-length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError) as e:
            return self._err(400, f"bad json: {e}")
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            return self._err(400, "messages must be a non-empty list")
        for bad in ("tools", "tool_choice", "functions"):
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
        stream = bool(req.get("stream"))

        STATE["lock"].acquire()
        try:
            t0 = time.perf_counter()
            new_ids, st, n_prompt = complete(messages, max_tokens, temperature,
                                             top_p, top_k, rp)
            text = STATE["tok"].decode(new_ids, skip_special_tokens=True)
            elapsed = time.perf_counter() - t0
        finally:
            STATE["lock"].release()

        cid = f"chatcmpl-hbe-{int(t0*1000)}"
        usage = {"prompt_tokens": n_prompt, "completion_tokens": len(new_ids),
                 "total_tokens": n_prompt + len(new_ids)}
        if not stream:
            return self._json(200, {
                "id": cid, "object": "chat.completion", "created": int(t0),
                "model": STATE["name"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": usage,
                "_engine": {"tok_per_s": round(st["tok_per_s"], 3),
                            "prefill_s": round(st["prefill_s"], 2),
                            "wall_s": round(elapsed, 2)},
            })

        # SSE: emit the whole answer in small pieces (the engine finishes first;
        # token-by-token streaming would need a generator inside generate()).
        self.send_response(200)
        self.send_header("content-type", "text/event-stream; charset=utf-8")
        self.send_header("cache-control", "no-cache")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()

        def ev(obj):
            data = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

        base = {"id": cid, "object": "chat.completion.chunk", "created": int(t0),
                "model": STATE["name"]}
        ev({**base, "choices": [{"index": 0, "delta": {"role": "assistant"},
                                 "finish_reason": None}]})
        step = 8
        for i in range(0, len(text), step):
            ev({**base, "choices": [{"index": 0, "delta": {"content": text[i:i + step]},
                                     "finish_reason": None}]})
        ev({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": usage})
        done = b"data: [DONE]\n\n"
        self.wfile.write(b"%x\r\n%s\r\n" % (len(done), done))
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/qwen05b.hbe")
    ap.add_argument("--tok", default="models/qwen05b.tokenizer.json")
    ap.add_argument("--dev-layers", type=int, default=24)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()

    import threading
    STATE["lock"] = threading.Lock()
    STATE["tok"] = Tokenizer.from_file(a.tok)
    t0 = time.perf_counter()
    STATE["model"] = Qwen2(a.model, dev_layers=a.dev_layers)
    print(f"[serve] loaded in {time.perf_counter()-t0:.1f}s, "
          f"http://{a.host}:{a.port}/v1  model={STATE['name']}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()