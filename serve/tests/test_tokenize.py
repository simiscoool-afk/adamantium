"""llama.cpp's /tokenize and /detokenize: the model's tokenizer over HTTP, without running the model."""
import json
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class Tokenize(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "Hello.", max_context=4096)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body, headers=None):
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers=h)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def test_round_trip_of_plain_text(self):
        code, out = self.post("/tokenize", {"content": "hello world"})
        self.assertEqual(code, 200, out)
        ids = out["tokens"]
        self.assertEqual(bytes(ids), b"hello world")                    # the byte tokenizer's 0..255 range
        code, back = self.post("/detokenize", {"tokens": ids})
        self.assertEqual((code, back["content"]), (200, "hello world"))

    def test_special_token_text_is_read_as_its_token_by_default(self):
        code, out = self.post("/tokenize", {"content": "<|im_start|>"})
        self.assertEqual((code, out["tokens"]), (200, [256]))           # SPECIALS[0], one token
        code, literal = self.post("/tokenize", {"content": "<|im_start|>", "parse_special": False})
        self.assertEqual(code, 200, literal)
        self.assertGreater(len(literal["tokens"]), 1)                   # the same text as its bytes
        self.assertNotEqual(literal["tokens"], out["tokens"])

    def test_detokenize_gives_a_special_token_back_as_its_text(self):
        code, out = self.post("/detokenize", {"tokens": [256]})
        self.assertEqual((code, out["content"]), (200, "<|im_start|>"))

    def test_a_token_outside_the_vocabulary_is_refused(self):
        code, out = self.post("/detokenize", {"tokens": [100000]})
        self.assertEqual(code, 400, out)
        self.assertIn("vocabulary", out["error"]["message"])

    def test_the_body_is_checked_before_any_tokenizing(self):
        for body, want in (({}, "content"), ({"content": 5}, "content"), ({"content": "x", "parse_special": "yes"},
                           "parse_special")):
            code, out = self.post("/tokenize", body)
            self.assertEqual((code, want), (400, want), out)
            self.assertIn(want, out["error"]["message"], out)
        for body in ({"tokens": "abc"}, {"tokens": [1, -2]}, {"tokens": [True]}, {}):
            code, out = self.post("/detokenize", body)
            self.assertEqual(code, 400, (body, out))
            self.assertIn("tokens", out["error"]["message"])

    def test_a_model_this_server_does_not_have_is_named_not_loaded(self):
        code, out = self.post("/tokenize", {"content": "x", "model": "not-here"})
        self.assertEqual(code, 404, out)

    def test_a_foreign_page_may_not_drive_it(self):
        code, out = self.post("/tokenize", {"content": "x"}, {"Origin": "https://evil.example"})
        self.assertEqual(code, 403, out)
        self.assertEqual(out["error"].get("type"), "forbidden")


if __name__ == "__main__":
    unittest.main()
