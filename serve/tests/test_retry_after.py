"""A transient refusal says when to come back; an error that will not change by waiting says nothing.

`Retry-After` only rides answers that mean "ask again later": a model still loading, a card held by another program,
a control refused because requests are active, and the start guard's own refusal - which knows exactly how long it
will hold. A 400 gets no header, because the request has to change first, and an engine that died mid-request gets
none either: the next request restarts it, so telling the client to wait would only add delay."""
from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.engine.errors import EngineDied, EngineStartError, EngineStarting, GpuBusy, ModelBusy
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
PATHS = [("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}),
         ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20,
                           "anthropic_version": "2023-06-01"}),
         ("/v1/responses", {"input": "hi", "max_output_tokens": 20})]


class RefusingEngine(MockEngine):
    err = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        yield None
        raise self.err


class RetryAfter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.template = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")

    def setUp(self):
        self.engine = RefusingEngine(self.tok, "hello there", max_context=4096)
        self.svc = Service(self.engine, self.tok, self.template)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)

    def post(self, path, extra):
        req = urllib.request.Request(self.base + path, data=json.dumps(dict(extra, model="basalt")).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status, r.headers
        except urllib.error.HTTPError as e:
            return e.code, e.headers

    def check(self, err, status, seconds):
        RefusingEngine.err = err
        for path, extra in PATHS:
            with self.subTest(path=path):
                code, headers = self.post(path, extra)
                self.assertEqual(code, status)
                self.assertEqual(headers.get("Retry-After"), seconds, f"{path} said nothing about when to come back")

    def test_a_model_still_loading_says_when(self):
        self.check(EngineStarting("the model is loading"), 503, "5")

    def test_a_card_held_by_another_program_says_when(self):
        self.check(GpuBusy("free VRAM is below the reserve"), 503, "10")

    def test_a_control_refused_for_active_requests_says_when(self):
        self.check(ModelBusy("requests are active"), 409, "2")

    def test_an_engine_that_died_says_nothing(self):
        """The server's own line is "the engine ended (the next request restarts it)" - so a wait for the client
        would only make it later, not more likely to work."""
        RefusingEngine.err = EngineDied("the engine ended")
        for path, extra in PATHS:
            with self.subTest(path=path):
                code, headers = self.post(path, extra)
                self.assertEqual(code, 503)
                self.assertIsNone(headers.get("Retry-After"))

    def test_a_request_error_says_nothing(self):
        RefusingEngine.err = None
        code, headers = self.post("/v1/chat/completions", {"messages": 5})
        self.assertEqual(code, 400)
        self.assertIsNone(headers.get("Retry-After"))

    def test_the_start_guard_publishes_the_lockout_it_is_applying(self):
        """#22 knows the remaining seconds; the header carries exactly that rather than a guess."""
        err = EngineStartError("the engine ended 3 times in the last 600 s before it was ready")
        err.retry_after = 217
        RefusingEngine.err = err
        code, headers = self.post(*PATHS[0])
        self.assertEqual(code, 503)
        self.assertEqual(headers.get("Retry-After"), "217")


if __name__ == "__main__":
    unittest.main()
