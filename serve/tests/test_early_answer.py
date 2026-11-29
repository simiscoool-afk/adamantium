"""An early answer (wrong key, a body the server will not read) arrives as that answer, not as a broken pipe.

A client that is still sending its body when the reply goes out hits a socket that is closing: Linux answers the
bytes with a reset, the client's write fails, and the 401 it was already given is never read. Every SDK reports
that as a connection error, so "your API key is wrong" becomes "could not reach the server" - and the more images
a request carries, the more certain it is."""
from __future__ import annotations

import json
import socket
import threading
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

    def send_while_reading(self, path, body: bytes, key="wrong-key", ctype="application/json", announce=None):
        """-> (status, JSON body, write error). The client keeps writing while it waits for the answer, which is
        what a real SDK does with a body bigger than the socket buffer."""
        size = announce if announce is not None else len(body)
        sent, error = [0], [None]

        def writer(s):
            try:
                while sent[0] < size:
                    s.sendall(body[sent[0]:sent[0] + 65536])
                    sent[0] = min(size, sent[0] + 65536)
            except OSError as e:
                error[0] = type(e).__name__

        with socket.create_connection(("127.0.0.1", self.port), timeout=30) as s:
            head = (b"POST " + path.encode() + b" HTTP/1.1" + CRLF + b"Host: 127.0.0.1:%d" % self.port + CRLF +
                    b"Authorization: Bearer " + key.encode() + CRLF + b"Content-Type: " + ctype.encode() + CRLF +
                    b"Content-Length: %d" % size + CRLF + CRLF)
            s.sendall(head)
            t = threading.Thread(target=writer, args=(s,), daemon=True)
            t.start()
            data = b""
            while CRLF + CRLF not in data:
                piece = s.recv(65536)
                if not piece:
                    break
                data += piece
            t.join(15)
        status = data.split(b" ", 2)[1].decode() if data and b" " in data else ""
        payload = data.split(CRLF + CRLF, 1)[1] if CRLF + CRLF in data else b""
        return status, (json.loads(payload) if payload.strip().startswith(b"{") else payload), error[0]

    def test_a_wrong_key_with_a_body_in_flight_says_so(self):
        big = json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "x" * (3 << 20)}]}).encode()
        status, out, err = self.send_while_reading("/v1/chat/completions", big)
        self.assertIsNone(err, f"the client's write failed ({err}) and it never read the answer")
        self.assertEqual(status, "401", out)
        self.assertEqual(out["error"]["type"], "authentication_error", out)

    def test_a_refused_host_with_a_body_in_flight_says_so(self):
        """No API key means the Host check is what protects the server, and that answer comes before the body."""
        real, self.svc.api_key = self.svc.api_key, None
        try:
            big = json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "x" * (3 << 20)}]}).encode()
            with socket.create_connection(("127.0.0.1", self.port), timeout=30) as s:
                head = (b"POST /v1/chat/completions HTTP/1.1" + CRLF + b"Host: somewhere.else" + CRLF +
                        b"Content-Type: application/json" + CRLF + b"Content-Length: %d" % len(big) + CRLF + CRLF)
                sent, error = [0], [None]

                def writer():
                    try:
                        while sent[0] < len(big):
                            s.sendall(big[sent[0]:sent[0] + 65536])
                            sent[0] += 65536
                    except OSError as e:
                        error[0] = type(e).__name__
                s.sendall(head)
                t = threading.Thread(target=writer, daemon=True)
                t.start()
                data = b""
                while CRLF + CRLF not in data:
                    piece = s.recv(65536)
                    if not piece:
                        break
                    data += piece
                t.join(15)
            status = data.split(b" ", 2)[1].decode() if data and b" " in data else ""
            self.assertIsNone(error[0], f"the client's write failed ({error[0]}) and it never read the answer")
            self.assertEqual(status, "403", data[:120])
        finally:
            self.svc.api_key = real

    def test_a_client_that_never_finishes_sending_is_still_answered(self):
        """The wait for its bytes is bounded, so the refusal is late by DRAIN_SECONDS at most, never missing."""
        body = b"z" * 65536                       # 64 KiB of a 32 MiB announcement, then nothing
        t0 = time.monotonic()
        status, out, _ = self.send_while_reading("/v1/chat/completions", body, announce=32 << 20)
        self.assertEqual(status, "401", out)
        self.assertLess(time.monotonic() - t0, 30, "it waited on a client that stopped sending")


if __name__ == "__main__":
    unittest.main()
