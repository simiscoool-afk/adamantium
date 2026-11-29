"""Every reply says `Connection: close`. HTTP/1.0 means it already, but a client that pools the socket has to be
told: the close arriving after its next request is queued on that connection reads as a truncated answer."""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[2]


class ConnectionClose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "hello there", max_context=4096), tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def get(self, path, payload=None):
        req = urllib.request.Request(self.base + path, data=None if payload is None else json.dumps(payload).encode(),
                                     headers={} if payload is None else {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=20)

    def test_a_plain_reply_says_close(self):
        with self.get("/v1/models") as r:
            self.assertEqual(r.headers["Connection"], "close")

    def test_an_error_says_close(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.get("/no-such-page")
        self.assertEqual(cm.exception.headers["Connection"], "close")

    def test_a_stream_says_close(self):
        with self.get("/v1/chat/completions", {"model": "basalt", "stream": True,
                                               "messages": [{"role": "user", "content": "hi"}]}) as r:
            self.assertEqual(r.headers["Connection"], "close")
            self.assertTrue(r.read().startswith(b"data: "))


if __name__ == "__main__":
    unittest.main()
