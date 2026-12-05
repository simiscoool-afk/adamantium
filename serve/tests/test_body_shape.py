"""A request body whose shape is wrong is answered: a 400 with the reason, never a socket closed mid-air.

The reader walks the client's JSON. Anything it does not expect has to be reported as the request's fault — a
traceback on the server's stderr and a dropped connection is undebuggable from the client side and reads as a
crash to every SDK. A field whose value the server cannot honour is answered the same way: several choices of one
prompt are refused, not quietly answered with one."""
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

    def test_more_choices_than_the_engine_makes_is_a_400(self):
        """`n` asks for several completions of one prompt. This engine generates one sequence, so the two possible
        answers are a refusal and a lie: a 200 holding fewer choices than were asked for reads as success."""
        for bad in (0, 2, 5, "1", 1.0, True):
            with self.subTest(n=bad):
                message = self.assert_bad_request({"model": "basalt", "messages": [{"role": "user", "content": "hi"}],
                                                   "n": bad})
                self.assertIn("n:", message, "the client has to learn which field to change")

    def test_one_choice_is_what_every_request_already_gets(self):
        """1, null and absent are the same request, and all three are answered — a check that refuses the bad values
        by also refusing the good ones would be a way to break the endpoint."""
        for n in (1, None):
            with self.subTest(n=n):
                status, out = self.post({"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "n": n})
                self.assertEqual(status, 200, out)
                self.assertEqual(len(out["choices"]), 1)
        status, out = self.post({"model": "basalt", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, out)

    def test_a_stream_asking_for_more_than_one_choice_is_refused_before_it_opens(self):
        """The position of the check is the whole fix: once a stream is open the status is already a 200, so the only
        answer left would be a short one."""
        status, out = self.post({"model": "basalt", "stream": True, "n": 3,
                                 "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 400, out)


if __name__ == "__main__":
    unittest.main()
