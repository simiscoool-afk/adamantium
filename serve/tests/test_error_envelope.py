"""Every error answer arrives in the envelope the called API documents.

Three dialects, one server: OpenAI's chat, Anthropic's messages and the responses API. Anthropic's error body is
`{"type": "error", "error": {"type": ..., "message": ...}}` and a **stream** has always sent it (`_stream_error`),
while the same failure answered without a stream sent `{"error": {...}}` — one client, two shapes to parse, and the
second is not the shape its SDK looks for. Beside that, several answers named no error `type` at all (the 404s, the
415, the not-running 503), which is a required field in both dialects.

The rule now has one home (`_envelope`), and it only ever adds: an answer that names its own type or already carries
its envelope comes back exactly as it did.
"""
from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.request

from serve.engine.errors import EngineStarting, ModelBusy
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEY = "test-key"


class Refusing(MockEngine):
    err = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        yield None
        raise self.err


class Envelope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.template = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")

    def setUp(self):
        Refusing.err = None
        self.svc = Service(Refusing(self.tok, "hello there", max_context=4096), self.tok, self.template)
        self.svc.api_key = KEY
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)

    # ---------------------------------------------------------------- the three calls, the same three bodies
    def body(self, path, payload=None, *, method="POST", ctype="application/json", key=KEY, raw=None):
        data = raw if raw is not None else (json.dumps(payload).encode() if payload is not None else None)
        headers = {}
        if ctype:
            headers["Content-Type"] = ctype
        if key:
            headers["Authorization"] = f"Bearer {key}"
            headers["x-api-key"] = key
        if path.startswith("/v1/messages"):
            headers["anthropic-version"] = "2023-06-01"
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def dialects(self, payload_for):
        """(path, status, body) for the same failure on all three APIs."""
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            yield path, *self.body(path, payload_for(path))

    # ------------------------------------------------------------------------------------------- what the fix is
    def test_an_anthropic_error_carries_the_envelope_its_api_documents(self):
        for path, status, body in self.dialects(lambda p: {"model": "basalt", "messages": 5, "max_tokens": 8}):
            with self.subTest(path=path):
                self.assertEqual(status, 400)
                if path == "/v1/messages":
                    self.assertEqual(body.get("type"), "error",
                                     f"a stream sends this; the answer must too: {body}")

    def test_no_answer_names_no_type(self):
        """`error.type` is required in both dialects, and the 404s and the 415 used to omit it entirely."""
        cases = [("/v1/chat/completions", {"model": "basalt", "messages": 5}),
                 ("/v1/messages", {"model": "basalt", "messages": 5, "anthropic_version": "2023-06-01"}),
                 ("/v1/responses", {"model": "basalt", "input": 5})]
        for path, payload in cases:
            with self.subTest(path=path, case="400"):
                _, body = self.body(path, payload)
                self.assertTrue(body["error"].get("type"), body)
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            with self.subTest(path=path, case="401"):
                _, body = self.body(path, {"model": "basalt", "messages": [{"role": "user", "content": "x"}]}, key=None)
                self.assertEqual(body["error"]["type"], "authentication_error", body)
            with self.subTest(path=path, case="415"):
                _, body = self.body(path, {"model": "basalt", "messages": []}, ctype="text/plain")
                self.assertTrue(body["error"].get("type"), body)
        with self.subTest(case="404 unknown path"):
            for path in ("/nope", "/v1/nope", "/api/nope"):
                _, body = self.body(path, method="GET")
                self.assertEqual(body["error"]["type"], "not_found_error", f"{path}: {body}")

    def test_a_refusal_and_a_real_error_use_the_same_shape(self):
        """A client must not need two parsers: the body of a 401 (answered before the body was read) and of a 503
        from the engine are shaped the same way on a given API."""
        Refusing.err = EngineStarting("the model is loading")
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
            with self.subTest(path=path):
                _, late = self.body(path, {"model": "basalt", "messages": [{"role": "user", "content": "x"}], "max_tokens": 8})
                _, early = self.body(path, {"model": "basalt", "messages": []}, key=None)
                self.assertEqual(late.get("type"), early.get("type"), "one API, one envelope")
                self.assertIn("message", late["error"])
                self.assertIn("message", early["error"])

    def test_the_responses_api_keeps_its_documented_fields(self):
        for path, status, body in self.dialects(lambda p: {"model": "basalt", "messages": 5, "input": "x"}):
            with self.subTest(path=path):
                if path != "/v1/responses":
                    continue
                self.assertEqual(status, 400)
                self.assertEqual({"message", "type", "param", "code"} - set(body["error"]), set(), body["error"])

    # --------------------------------------------------------------------------------- nothing is lost or doubled
    def test_an_answer_that_already_carries_its_envelope_is_untouched(self):
        """The 404 for an unserved model was built in Anthropic's shape already; it must not be wrapped twice and
        must keep the type it chose."""
        _, body = self.body("/v1/messages", {"messages": [{"role": "user", "content": "x"}], "model": "nope",
                             "max_tokens": 8})
        self.assertEqual(body.get("type"), "error", body)
        self.assertEqual(body["error"]["type"], "not_found_error", body)
        self.assertEqual(list(body), ["type", "error"], f"a doubled envelope: {list(body)}")

    def test_a_type_the_server_named_by_hand_wins(self):
        """`model_busy` is this server's own name for a refused control; the envelope fills gaps, it does not rename."""
        Refusing.err = ModelBusy("requests are active")
        _, body = self.body("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": "x"}],
                             "max_tokens": 8})
        self.assertIn(body["error"].get("type"), ("model_busy", "server_error"), body)   # 409 or its 503 twin

    def test_a_success_body_is_not_touched_at_all(self):
        for path in ("/health", "/props", "/metrics", "/v1/models"):
            with self.subTest(path=path):
                status, body = self.body(path, method="GET")
                self.assertEqual(status, 200)
                self.assertNotIn("type", body if isinstance(body, dict) else {})


if __name__ == "__main__":
    unittest.main()
