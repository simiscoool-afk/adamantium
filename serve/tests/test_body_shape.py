"""A request body whose shape is wrong is answered: a 400 with the reason, never a socket closed mid-air.

The reader walks the client's JSON. Anything it does not expect has to be reported as the request's fault — a
traceback on the server's stderr and a dropped connection is undebuggable from the client side and reads as a
crash to every SDK."""
from __future__ import annotations

import json
import socket
import unittest
from pathlib import Path

from serve import handler as handler_module
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CRLF = b"\r\n"


class BodyShape(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "hello there", max_context=4096), tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, body, path="/v1/chat/completions"):
        """-> (status, JSON body) of one raw request; ("", None) when the server closed without answering."""
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        with socket.create_connection(("127.0.0.1", self.port), timeout=20) as s:
            s.sendall(b"POST " + path.encode() + b" HTTP/1.1" + CRLF + b"Host: 127.0.0.1:%d" % self.port + CRLF
                      + b"Content-Type: application/json" + CRLF + b"Content-Length: %d" % len(raw) + CRLF
                      + b"Connection: close" + CRLF + CRLF + raw)
            s.shutdown(socket.SHUT_WR)
            data = b"".join(iter(lambda: s.recv(65536), b""))
        if not data:
            return "", None
        status = int(data.split(b" ", 2)[1])
        payload = data.split(CRLF + CRLF, 1)[1] if CRLF + CRLF in data else b""
        return status, (json.loads(payload) if payload.strip().startswith(b"{") else payload)

    def assert_bad_request(self, body, path="/v1/chat/completions"):
        status, out = self.post(body, path)
        self.assertNotEqual(status, "", "the server closed the connection without answering")
        self.assertEqual(status, 400, out)
        self.assertEqual(out["error"]["type"], "invalid_request_error", out)
        return out["error"]["message"]

    def test_content_that_is_neither_text_nor_parts_is_a_400(self):
        # a number where a message's content belongs was joined as if it were a list of parts: TypeError, no answer
        for bad in (5, 5.5, True):
            with self.subTest(content=bad):
                message = self.assert_bad_request({"model": "basalt", "messages": [{"role": "user", "content": bad}]})
                self.assertIn("content", message)

    def test_a_tool_result_numbered_away_is_a_400(self):
        self.assert_bad_request({"model": "basalt", "messages": [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": 7}]})

    def test_an_anthropic_text_block_of_the_wrong_type_is_a_400(self):
        self.assert_bad_request({"model": "basalt", "max_tokens": 16,
                                 "messages": [{"role": "user", "content": [{"type": "text", "text": 5}]}]},
                                path="/v1/messages")

    def test_something_nobody_expected_is_still_an_answer(self):
        """The catch-all: when the reader raises a type no caller listed, the client is told, not dropped."""
        real = handler_module.openai_to_messages
        try:
            handler_module.openai_to_messages = lambda req: (_ for _ in ()).throw(TypeError("a shape no one listed"))
            message = self.assert_bad_request({"model": "basalt", "messages": [{"role": "user", "content": "hi"}]})
        finally:
            handler_module.openai_to_messages = real
        self.assertIn("TypeError", message)

    def test_a_body_that_is_not_json_at_all_is_a_400(self):
        self.assertEqual(self.post(b"this is not json")[0], 400)


if __name__ == "__main__":
    unittest.main()
