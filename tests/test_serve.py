"""HTTP smoke tests for runtime.serve with the Qwen3.5 engine (text + image data URI + SSE).

Skipped when models/qwen35-q8.hbe or the tokenizer/template are missing (they are
gitignored big files).  One server subprocess is started on a free local port.
"""
import base64
import io
import json
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HAVE_Q35 = (ROOT / "models/qwen35-q8.hbe").exists() and (ROOT / "models/qwen35.tokenizer.json").exists()


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _png_data_uri():
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (256, 256), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((24, 24, 120, 120), fill="red")
    d.rectangle((150, 150, 230, 230), fill="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@unittest.skipUnless(HAVE_Q35, "qwen35 weights not present")
class TestServeQ35(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "runtime.serve", "--engine", "q35", "--port", str(cls.port)],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        t0 = time.time()
        while time.time() - t0 < 90:
            if cls.proc.poll() is not None:
                raise RuntimeError("server exited:\n" + cls.proc.stdout.read())
            try:
                with urllib.request.urlopen(cls.base + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.3)
        else:
            cls.proc.terminate()
            raise RuntimeError("server did not become healthy")

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            cls.proc.kill()

    def _post(self, body, timeout=180):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def test_models_and_health(self):
        with urllib.request.urlopen(self.base + "/v1/models", timeout=10) as r:
            d = json.loads(r.read())
        self.assertEqual(d["object"], "list")
        self.assertIn("qwen3.5", d["data"][0]["id"])
        with urllib.request.urlopen(self.base + "/health", timeout=10) as r:
            self.assertEqual(json.loads(r.read())["status"], "ok")

    def test_text_nonstream(self):
        code, body = self._post({"messages": [{"role": "user", "content": "1+1=?只回答一个数字"}], "max_tokens": 4})
        self.assertEqual(code, 200, body)
        d = json.loads(body)
        c = d["choices"][0]
        self.assertEqual(c["message"]["role"], "assistant")
        self.assertTrue(c["message"]["content"].strip())
        self.assertEqual(d["usage"]["completion_tokens"] + d["usage"]["prompt_tokens"], d["usage"]["total_tokens"])
        self.assertIn("tok_per_s", d["_engine"])

    def test_stream_matches_nonstream(self):
        msgs = [{"role": "user", "content": "用一句话介绍杭州。"}]
        code, body = self._post({"messages": msgs, "max_tokens": 24, "temperature": 0.0})
        self.assertEqual(code, 200, body)
        full = json.loads(body)["choices"][0]["message"]["content"]
        code, raw = self._post({"messages": msgs, "max_tokens": 24, "temperature": 0.0, "stream": True,
                                "stream_options": {"include_usage": True}})
        self.assertEqual(code, 200)
        pieces, done, usage = [], False, None
        for line in raw.splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                done = True
                continue
            obj = json.loads(payload)
            if obj.get("choices"):
                pieces.append(obj["choices"][0]["delta"].get("content", ""))
            if obj.get("usage") and not obj.get("choices"):
                usage = obj["usage"]
        self.assertTrue(done)
        self.assertEqual("".join(pieces), full)
        self.assertIsNotNone(usage)

    def test_image_data_uri(self):
        body = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _png_data_uri()}},
            {"type": "text", "text": "图里有什么形状和颜色？"}]}], "max_tokens": 48}
        code, raw = self._post(body)
        self.assertEqual(code, 200, raw)
        d = json.loads(raw)
        text = d["choices"][0]["message"]["content"]
        self.assertTrue(any(k in text for k in ("红", "圆", "red", "circle")), text)
        self.assertGreater(d["usage"]["prompt_tokens"], 30)     # 256x256 -> 8x8 patches -> 16 image tokens

    def test_two_images_rejected(self):
        uri = _png_data_uri()
        body = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": uri}},
            {"type": "image_url", "image_url": {"url": uri}},
            {"type": "text", "text": "compare"}]}], "max_tokens": 4}
        code, raw = self._post(body)
        self.assertEqual(code, 400)
        self.assertIn("one image", raw)

    def test_bad_image_rejected(self):
        body = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!notbase64"}},
            {"type": "text", "text": "what"}]}], "max_tokens": 4}
        code, raw = self._post(body)
        self.assertTrue(code == 400 or code == 500, raw)


if __name__ == "__main__":
    unittest.main()