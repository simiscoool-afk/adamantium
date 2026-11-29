"""An early answer (wrong key, a refused Host) arrives as that answer, not as a broken pipe.

A client that is still sending its body when the reply goes out hits a socket that is closing: Linux answers the
remaining bytes with a reset, and the client reports a connection error instead of the 401 it was given. The bigger
the body the more certain it is, which is exactly an agent posting images - so the tests send a body far larger
than any socket buffer, the way requests/urllib3 do: all of it first, then read."""
from __future__ import annotations

import json
import socket
import time
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CRLF = b"\r\n"
BODY = 8 << 20        # well past a socket pair's buffers, so a server that will not read makes the send fail


class EarlyAnswer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "hello there", max_context=4096), tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        cls.svc.api_key = "good-key"
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body: bytes, key="wrong-key", host=None, announce=None, send=None):
        """Send the body (all of it unless `send` says otherwise), then read - one client, no threads, so nothing
        races. -> (status, JSON body, send error)."""
        size = announce if announce is not None else len(body)
        limit = size if send is None else send
        error, sent = None, 0
        with socket.create_connection(("127.0.0.1", self.port), timeout=60) as s:
            head = (b"POST " + path.encode() + b" HTTP/1.1" + CRLF +
                    b"Host: " + (host or f"127.0.0.1:{self.port}").encode() + CRLF +
                    b"Authorization: Bearer " + key.encode() + CRLF +
                    b"Content-Type: application/json" + CRLF + b"Content-Length: %d" % size + CRLF + CRLF)
            s.sendall(head)
            try:
                while sent < limit:
                    piece = body[sent:sent + 65536] or body[:65536]
                    s.sendall(piece)
                    sent += len(piece)
            except OSError as e:
                error = type(e).__name__ + ": " + str(e)
            data = b""
            try:
                while True:                                 # every reply ends the connection: read to EOF, or a
                    piece = s.recv(65536)                   # body that arrives a packet after the headers would
                    if not piece:                           # be read as an empty one (which it is not)
                        break
                    data += piece
            except OSError as e:
                error = error or type(e).__name__
        status = data.split(b" ", 2)[1].decode() if data and b" " in data else ""
        payload = data.split(CRLF + CRLF, 1)[1] if CRLF + CRLF in data else b""
        return status, (json.loads(payload) if payload.strip().startswith(b"{") else payload), error, sent

    def test_a_wrong_key_with_a_body_the_server_will_not_read_says_so(self):
        big = json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "x" * BODY}]}).encode()
        status, out, error, _ = self.post("/v1/chat/completions", big)
        self.assertIsNone(error, f"the send failed ({error}), so no client can read the 401 it was given")
        self.assertEqual(status, "401", out)
        self.assertEqual(out["error"]["type"], "authentication_error", out)

    def test_a_refused_host_says_so(self):
        """No API key means the Host check is what protects the server, and that answer comes before the body."""
        real, self.svc.api_key = self.svc.api_key, None
        try:
            big = json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "x" * BODY}]}).encode()
            status, out, error, _ = self.post("/v1/chat/completions", big, key="", host="somewhere.else")
            self.assertIsNone(error, f"the send failed ({error}), so no client can read the 403 it was given")
            self.assertEqual(status, "403", out)
        finally:
            self.svc.api_key = real

    def test_a_client_that_never_finishes_sending_is_still_answered(self):
        """A client that announces 256 MiB and stops after 64 KiB: the wait for its bytes is bounded, so the
        refusal is late by DRAIN_SECONDS at most, never missing - and the server did not read a whole window."""
        t0 = time.monotonic()
        status, out, _, sent = self.post("/v1/chat/completions", b"z" * 65536, announce=256 << 20, send=65536)
        self.assertEqual(status, "401", out)
        self.assertLess(time.monotonic() - t0, 30.0, "it kept waiting on a client that stopped sending")
        self.assertLess(sent, 256 << 20, "there was nothing more to read")


if __name__ == "__main__":
    unittest.main()
