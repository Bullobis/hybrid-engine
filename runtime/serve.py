"""OpenAI-compatible HTTP endpoint in front of the hand-written engine.

    python3 -m runtime.serve --port 8080                       # qwen2.5-0.5b (text)
    python3 -m runtime.serve --engine q35                      # Qwen3.5-0.8B (text + image)
    python3 -m runtime.serve --engine qwen4moe --model /path/to/Qwen4-35B-A3B-GPTQ-Int4
    python3 -m runtime.serve --engine q35moe   --model /path/to/Qwen3.5-35B-A3B-GPTQ-Int4
    curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \\
      -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":32}'

With `--engine q35` a user message may carry one image as an OpenAI
`image_url` data URI: {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}.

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

STATE = {"model": None, "tok": None, "name": "qwen2.5-0.5b-hbe", "lock": None,
         "engine": "qwen2", "q35": None, "preprocess": None, "max_pos": 2048}

Q35_EOS = {248044, 248045}          # <|endoftext|>, <|im_end|>
IM_END = 151645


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
        if STATE["engine"] == "q35":
            return self._chat_q35(req, messages)
        if STATE["engine"] in ("qwen4moe", "q35moe"):
            return self._chat_moe(req, messages)
        return self._chat_qwen2(req, messages)

    # ================================================================ qwen2.5 path
    def _chat_qwen2(self, req, messages):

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


def _sample_logits(lg, temperature, top_k, top_p, rp, seen, rng):
    """Repetition penalty -> temperature -> top_k -> top_p -> categorical (greedy if T=0)."""
    lg = np.array(lg, dtype=np.float32, copy=True)
    if rp and rp != 1.0 and seen:
        idx = np.unique(np.asarray(seen, dtype=np.int64))
        v = lg[idx]
        lg[idx] = np.where(v > 0, v / rp, v * rp)
    if temperature <= 1e-6:
        return int(lg.argmax())
    z = lg / temperature
    if 0 < top_k < z.shape[0]:
        kth = np.partition(z, -top_k)[-top_k]
        z[z < kth] = -np.inf
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    if 0.0 < top_p < 1.0:
        order = np.argsort(-p)
        csum = np.cumsum(p[order])
        cut = int(np.searchsorted(csum, top_p)) + 1
        mask = np.zeros(p.shape[0], dtype=bool)
        mask[order[:cut]] = True
        p = np.where(mask, p, 0.0)
        p /= p.sum()
    return int(rng.choice(p.shape[0], p=p))


def _q35_messages(messages):
    """OpenAI messages -> (template messages, [image data-URI strings])."""
    tmsgs, images = [], []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, str):
            tmsgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise ValueError("message content must be a string or a list")
        parts = []
        for it in content:
            if not isinstance(it, dict):
                raise ValueError("content parts must be objects")
            typ = it.get("type", "")
            if typ in ("image_url", "input_image", "image"):
                url = it.get("image_url", it.get("image"))
                if isinstance(url, dict):
                    url = url.get("url")
                if not isinstance(url, str) or not url:
                    raise ValueError("image_url part needs image_url.url (data URI)")
                parts.append({"type": "image"})
                images.append(url)
            elif typ in ("text", "input_text") or "text" in it:
                parts.append({"type": "text", "text": it.get("text", "")})
            else:
                raise ValueError(f"unsupported content part type: {typ!r}")
        tmsgs.append({"role": role, "content": parts})
    return tmsgs, images


def _decode_data_uri(url: str):
    """data:image/...;base64,<b64> or bare base64 -> PIL RGB image."""
    import base64
    import io
    from PIL import Image
    s = url
    if s.startswith("data:"):
        head, sep, s = s.partition(",")
        if not sep:
            raise ValueError("malformed data URI")
    try:
        raw = base64.b64decode(s, validate=False)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise ValueError(f"cannot decode image: {e}")




class MoEAdapter:
    """Expose a 35B MoE chat object (``runtime.qwen4moe.cli.Qwen4MoeChat`` or
    ``runtime.q35moe.cli.Q35MoeChat``) through the same ``generate(ids, ...)``
    interface the qwen2.5 engine uses, so the OpenAI-compatible HTTP layer can
    serve it unchanged.  Prompt rendering stays with the chat object (its
    model's chat template); decoding is greedy or top-k/top-p sampling with
    optional repetition penalty and stop-token / callback support."""

    def __init__(self, chat, name: str):
        self.chat = chat
        self.m = chat.m
        self.tok = chat.tok
        self.eos = set(getattr(chat, "eos", ()))
        self.name = name

    def render(self, messages) -> str:
        return self.chat.render(messages)

    def generate(self, ids, max_new=64, temperature=0.0, rng=None, eos=None,
                 on_token=None, repetition_penalty=1.0, top_k=0, top_p=0.0):
        rng = rng or np.random.default_rng(0)
        m = self.m
        eos = self.eos if eos is None else ({eos} if isinstance(eos, (int, np.integer)) else set(eos))
        ids = [int(t) for t in ids]
        gen = []
        m.reset()
        t0 = time.perf_counter()
        lg = m.logits(m.forward(np.asarray(ids, dtype=np.int64), last_only=True))[-1]
        prefill = time.perf_counter() - t0
        t1 = time.perf_counter()
        stopped = False
        for step in range(int(max_new)):
            nxt = _sample_logits(lg, temperature, top_k, top_p, repetition_penalty,
                                 ids + gen, rng)
            if nxt in eos:
                stopped = True
                break
            gen.append(nxt)
            if on_token is not None and on_token(nxt):
                stopped = True
                break
            if step + 1 >= int(max_new):
                break
            lg = m.logits(m.forward(np.asarray([nxt], dtype=np.int64), last_only=True))[-1]
        decode = time.perf_counter() - t1
        st = {"finish_reason": "stop" if stopped else "length", "new_tokens": len(gen),
              "prefill_s": prefill, "decode_s": decode,
              "tok_per_s": len(gen) / max(decode, 1e-9)}
        return ids + gen, st


def _make_chat_moe(self, req, messages):
    """Qwen4-35B-A3B / Qwen3.5-35B-A3B path: chat-template prompt + greedy/sampled decode."""
    eng = STATE["model"]
    tok = STATE["tok"]
    try:
        text = eng.render(messages)
    except Exception as e:
        return self._err(400, f"bad messages: {e}")
    ids = list(tok.encode(text).ids)
    max_pos = STATE["max_pos"]
    if len(ids) >= max_pos:
        return self._err(400, f"prompt has {len(ids)} tokens, max_pos is {max_pos}")
    max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 64)
    max_tokens = min(max_tokens, max_pos - len(ids))
    temperature = float(req.get("temperature", 0.0))
    top_p = float(req.get("top_p", 0.0))
    top_k = int(req.get("top_k", 0))
    rp = float(req.get("repetition_penalty", 1.0))
    stop = req.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    stop = [x for x in stop if x]
    stream = bool(req.get("stream"))
    include_usage = bool((req.get("stream_options") or {}).get("include_usage"))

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

    state = {"emitted": "", "text": "", "stop_hit": False}
    gen = []

    def emit(new):
        window = state["text"] + new
        cut = min((window.find(x) for x in stop if x in window), default=-1)
        if cut >= 0:
            piece = window[len(state["text"]):cut]
            state["text"] = window[:cut]
            state["stop_hit"] = True
            if stream and piece:
                sse.event({**base, "choices": [{"index": 0, "delta": {"content": piece},
                                                "finish_reason": None}]})
            return True
        state["text"] = window
        if stream and new:
            sse.event({**base, "choices": [{"index": 0, "delta": {"content": new},
                                            "finish_reason": None}]})
        return False

    def on_token(nxt):
        gen.append(int(nxt))
        full = tok.decode(gen, skip_special_tokens=True)
        if full.endswith("\ufffd"):             # half a UTF-8 / CJK char: wait
            return False
        new = full[len(state["emitted"]):] if full.startswith(state["emitted"]) else full
        state["emitted"] = full
        return emit(new)

    rng = np.random.default_rng(int(req.get("seed", 0) or 0))
    STATE["lock"].acquire()
    try:
        _, st = eng.generate(ids, max_new=max_tokens, temperature=temperature,
                             rng=rng, eos=eng.eos, on_token=on_token,
                             repetition_penalty=rp, top_k=top_k, top_p=top_p)
        elapsed = time.perf_counter() - t0
    finally:
        STATE["lock"].release()

    full = tok.decode(gen, skip_special_tokens=True)
    if full.startswith(state["emitted"]) and len(full) > len(state["emitted"]) and not state["stop_hit"]:
        emit(full[len(state["emitted"]):])
    finish = "stop" if (st["finish_reason"] == "stop" or state["stop_hit"]) else "length"
    usage = {"prompt_tokens": len(ids), "completion_tokens": st["new_tokens"],
             "total_tokens": len(ids) + st["new_tokens"]}
    engine = {"tok_per_s": round(st["tok_per_s"], 2),
              "prefill_s": round(st["prefill_s"], 2), "wall_s": round(elapsed, 2),
              "backend": STATE["model"].m.backend}
    if stream:
        sse.event({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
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


Handler._chat_moe = _make_chat_moe


def _make_chat_q35(self, req, messages):
    """Qwen3.5 path: chat template (jinja) + one optional image + greedy/sampled decode."""
    import jinja2
    chat = STATE["q35"]
    m = chat.m
    tok = STATE["tok"]
    try:
        tmsgs, images = _q35_messages(messages)
        if len(images) > 1:
            return self._err(400, "only one image per request is supported by this server")
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        tpl = env.from_string(open(STATE["template"], encoding="utf-8").read())
        text = tpl.render(messages=tmsgs, add_generation_prompt=True, add_vision_id=False)
    except Exception as e:
        return self._err(400, f"bad messages: {e}")
    ids = tok.encode(text).ids
    pix = grid = None
    if images:
        try:
            img = _decode_data_uri(images[0])
            pix, grid = STATE["preprocess"](img)
        except Exception as e:
            return self._err(400, f"bad image: {e}")
        n_vis = pix.shape[0] // (m.merge ** 2)
        out, seen = [], False
        for t in ids:
            if t == chat.image_id and not seen:
                out.extend([t] * n_vis)
                seen = True
            else:
                out.append(t)
        if not seen:
            return self._err(400, "image given but the rendered prompt has no image slot")
        ids = out

    max_pos = STATE["max_pos"]
    if len(ids) >= max_pos:
        return self._err(400, f"prompt has {len(ids)} tokens, max_pos is {max_pos}")
    max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 64)
    max_tokens = min(max_tokens, max_pos - len(ids))
    temperature = float(req.get("temperature", 0.0))
    top_p = float(req.get("top_p", 0.0))
    top_k = int(req.get("top_k", 0))
    rp = float(req.get("repetition_penalty", 1.0))
    stop = req.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    stop = [x for x in stop if x]
    stream = bool(req.get("stream"))
    include_usage = bool((req.get("stream_options") or {}).get("include_usage"))

    t0 = time.perf_counter()
    cid = f"chatcmpl-hbe-{int(t0 * 1000)}"
    created = int(t0)
    base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": STATE["name"]}
    sse = None
    if stream:
        self.send_response(200)
        self.send_header("content-type", "text/event-stream; charset=utf-8")
        self.send_header("cache-control", "no-cache")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        sse = SseWriter(self.wfile)
        sse.event({**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})

    state = {"emitted": "", "text": "", "stop_hit": False, "finish": "length"}
    gen = []

    def emit(new):
        window = state["text"] + new
        cut = min((window.find(x) for x in stop if x in window), default=-1)
        if cut >= 0:
            piece = window[len(state["text"]):cut]
            state["text"] = window[:cut]
            state["stop_hit"] = True
            if stream and piece:
                sse.event({**base, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
            return True
        state["text"] = window
        if stream and new:
            sse.event({**base, "choices": [{"index": 0, "delta": {"content": new}, "finish_reason": None}]})
        return False

    rng = np.random.default_rng(int(req.get("seed", 0) or 0))
    STATE["lock"].acquire()
    try:
        m.reset()
        tp = time.perf_counter()
        h, _ = m.forward(np.asarray(ids, dtype=np.int64), pix, grid)
        prefill = time.perf_counter() - tp
        td = time.perf_counter()
        stopped = False
        for _ in range(max_tokens):
            lg = m.text.logits(h[-1:])[0]
            nxt = _sample_logits(lg, temperature, top_k, top_p, rp, ids + gen, rng)
            if nxt in Q35_EOS:
                stopped = True
                break
            gen.append(nxt)
            full = tok.decode(gen, skip_special_tokens=True)
            if full.endswith("\ufffd"):          # half a UTF-8 / CJK char: wait for the next token
                pass
            else:
                new = full[len(state["emitted"]):] if full.startswith(state["emitted"]) else full
                state["emitted"] = full
                if emit(new):
                    break
            if len(ids) + len(gen) >= max_pos:
                break
            h, _ = m.forward(np.asarray([nxt], dtype=np.int64))
        decode = time.perf_counter() - td
    finally:
        STATE["lock"].release()

    # flush any trailing text withheld because it ended in a replacement char
    full = tok.decode(gen, skip_special_tokens=True)
    if full.startswith(state["emitted"]) and len(full) > len(state["emitted"]) and not state["stop_hit"]:
        emit(full[len(state["emitted"]):])
    elapsed = time.perf_counter() - t0
    finish = "stop" if (state["stop_hit"] or stopped) else "length"
    n_new = len(gen)
    usage = {"prompt_tokens": len(ids), "completion_tokens": n_new, "total_tokens": len(ids) + n_new}
    engine = {"tok_per_s": round(n_new / max(decode, 1e-9), 2), "prefill_s": round(prefill, 2),
              "wall_s": round(elapsed, 2), "backend": m.backend}
    if stream:
        sse.event({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                   "usage": usage, "_engine": engine})
        if include_usage:
            sse.event({**base, "choices": [], "usage": usage})
        sse.done()
        return
    self._json(200, {
        "id": cid, "object": "chat.completion", "created": created, "model": STATE["name"],
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": state["text"]}}],
        "usage": usage, "_engine": engine})


Handler._chat_q35 = _make_chat_q35


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["auto", "qwen2", "q35", "q35moe", "qwen4moe"], default="auto",
                    help="auto: qwen4moe / q35moe / q35 / qwen2 from --model's name; "
                         "for the 35B engines --model is the HF checkpoint directory")
    ap.add_argument("--model", default=None, help="default: models/qwen05b.hbe or models/qwen35-q8.hbe")
    ap.add_argument("--act8", action="store_true", help="qwen4moe: int8-quantised activations for packed q4 GEMVs")
    ap.add_argument("--mtp", type=int, default=0, metavar="D", help="qwen4moe: MTP speculative decoding depth")
    ap.add_argument("--packed", choices=["auto", "require", "none"], default="auto",
                    help="35B engines: use the dense pack in <model>/packed when present")
    ap.add_argument("--no-prefetch", dest="prefetch", action="store_false",
                    help="35B engines: disable background read-ahead of routed experts")
    ap.add_argument("--tok", default=None, help="tokenizer.json")
    ap.add_argument("--template", default=None, help="chat_template.jinja (q35 only)")
    ap.add_argument("--dev-layers", type=int, default=24)
    ap.add_argument("--backend", choices=["auto", "numpy", "fast"], default="auto",
                    help="auto: C AVX-512 kernels when gcc is available, else numpy")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-pos", type=int, default=None, help="default 2048 (qwen2) / 4096 (q35)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()

    eng = a.engine
    if eng == "auto":
        low = (a.model or "").lower()
        if "qwen4" in low:
            eng = "qwen4moe"
        elif "35b" in low and ("qwen3.5" in low or "qwen3_5" in low or "q35moe" in low):
            eng = "q35moe"
        elif a.model and ("q35" in a.model or "qwen35" in a.model):
            eng = "q35"
        else:
            eng = "qwen2"
    if a.model is None and eng in ("qwen2", "q35"):
        a.model = "models/qwen35-q8.hbe" if eng == "q35" else "models/qwen05b.hbe"
    if a.tok is None and eng in ("qwen2", "q35"):
        a.tok = "models/qwen35.tokenizer.json" if eng == "q35" else "models/qwen05b.tokenizer.json"
    if a.max_pos is None:
        a.max_pos = 2048 if eng == "qwen2" else 4096

    STATE["lock"] = threading.Lock()
    t0 = time.perf_counter()
    if eng == "qwen4moe":
        from .qwen4moe.cli import Qwen4MoeChat
        chat = Qwen4MoeChat(a.model, backend=("numpy" if a.backend == "numpy" else "auto"),
                            threads=a.threads, max_pos=a.max_pos, verbose=False, packed=a.packed,
                            prefetch=a.prefetch, act8=a.act8, mtp_drafts=a.mtp)
        STATE.update(engine="qwen4moe", model=MoEAdapter(chat, "qwen4-35b-a3b-hbe"), tok=chat.tok,
                     name="qwen4-35b-a3b-hbe", max_pos=a.max_pos)
        print(f"[serve] engine=qwen4moe backend={chat.m.backend} isa={chat.m.lib.isa} "
              f"max_pos={a.max_pos}", flush=True)
    elif eng == "q35moe":
        from .q35moe.cli import Q35MoeChat
        chat = Q35MoeChat(a.model, backend=("numpy" if a.backend == "numpy" else "auto"),
                          threads=a.threads, max_pos=a.max_pos, verbose=False, packed=a.packed,
                          prefetch=a.prefetch)
        STATE.update(engine="q35moe", model=MoEAdapter(chat, "qwen3.5-35b-a3b-hbe"), tok=chat.tok,
                     name="qwen3.5-35b-a3b-hbe", max_pos=a.max_pos)
        print(f"[serve] engine=q35moe backend={chat.m.backend} isa={chat.m.lib.isa} "
              f"max_pos={a.max_pos}", flush=True)
    elif eng == "q35":
        from .q35.cli import Q35Chat
        from .q35.image import preprocess
        tpl = a.template or "models/qwen35.chat_template.jinja"
        chat = Q35Chat(a.model, a.tok, tpl, backend=a.backend, nthreads=a.threads, max_pos=a.max_pos)
        STATE.update(engine="q35", q35=chat, tok=chat.tok, name="qwen3.5-0.8b-hbe",
                     template=tpl, preprocess=preprocess, max_pos=a.max_pos, model=chat.m)
        print(f"[serve] engine=q35 backend={chat.m.backend} max_pos={a.max_pos}", flush=True)
    else:
        STATE["tok"] = Tokenizer.from_file(a.tok)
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
        STATE.update(engine="qwen2", model=m, name="qwen2.5-0.5b-hbe", max_pos=a.max_pos)
        STATE["backend"] = "fast" if type(m).__name__ == "FastQwen2" else "numpy"
    print(f"[serve] loaded in {time.perf_counter()-t0:.1f}s, "
          f"http://{a.host}:{a.port}/v1  model={STATE['name']}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
