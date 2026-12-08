"""HEAD answers like GET, with the body left out.

`http.server` only answers a method it has a `do_<METHOD>` for, and this handler had `do_GET` and `do_POST` - so every
HEAD returned 501 from the base class. That is not just pedantry: a load balancer or uptime probe pointed at `/health`
with `curl -I` (or `head -1` in a shell script, or the HTTP probe of most supervisors) gets "Not Implemented" from a
server that is perfectly healthy, and RFC 9110 says a resource that supports GET supports HEAD.

The responses here are the GET ones with `Content-Length` intact and the body not written - so a client that asks "how
big is it" and a client that asks "what is it" agree, which is the whole contract.
"""
from __future__ import annotations

import http.client
import socket
import unittest

from serve.tests.test_router import Base

STREAMS = ("/api/logs/stream", "/api/state/stream")


class HeadMethod(Base):
    def head(self, path, headers=None):
        c = self.conn()
        try:
            c.request("HEAD", path, headers=headers or {})
            r = c.getresponse()
            body = r.read()
            return r.status, dict(r.headers), body
        finally:
            c.close()

    def get(self, path, headers=None):
        c = self.conn()
        try:
            c.request("GET", path, headers=headers or {})
            r = c.getresponse()
            body = r.read()
            return r.status, dict(r.headers), body
        finally:
            c.close()

    def test_head_health_answers_and_probes_can_use_it(self):
        status, headers, body = self.head("/health")
        self.assertEqual(200, status, "an uptime probe with HEAD got a non-2xx from a healthy server")
        self.assertEqual(b"", body, "HEAD must not carry a body")
        self.assertIn("Content-Length", headers)
        self.assertEqual(len(self.get("/health")[2]), int(headers["Content-Length"]),
                         "HEAD promised a size that GET does not deliver")

    def test_head_agrees_with_get_exactly_where_the_payload_is_static(self):
        """The model list and the console page do not move between calls, so HEAD can be held to GET's exact numbers."""
        for path in ("/v1/models", "/"):
            gs, gh, gb = self.get(path)
            hs, hh, hb = self.head(path)
            with self.subTest(path=path):
                self.assertEqual(gs, hs, "HEAD and GET disagree about the status")
                self.assertEqual(b"", hb, "HEAD answered with a body")
                self.assertEqual(gh.get("Content-Type"), hh.get("Content-Type"))
                self.assertEqual(len(gb), int(hh.get("Content-Length", -1)),
                                 "HEAD promised a size GET does not deliver")

    def test_head_and_get_agree_where_the_payload_is_live(self):
        """`/health`, `/metrics` and `/api/logs` carry counters and timestamps, so two calls differ **by design** -
        the first draft of this test asserted they were equal and failed about 3 runs in 10, which is exactly the
        trap issue #87 is about. What must hold instead: same status, same content type, HEAD with no body, each
        response's own Content-Length true for its own body, and HEAD promising a real size."""
        for path, headers in (("/health", {}), ("/metrics", {}), ("/api/logs", {}),
                              ("/metrics", {"Accept": "text/plain"})):
            gs, gh, gb = self.get(path, headers)
            hs, hh, hb = self.head(path, headers)
            with self.subTest(path=path, accept=headers.get("Accept", "-")):
                self.assertEqual(200, gs)
                self.assertEqual(gs, hs)
                self.assertEqual(b"", hb)
                self.assertEqual(gh.get("Content-Type"), hh.get("Content-Type"))
                self.assertEqual(len(gb), int(gh["Content-Length"]), "GET's own length is not the truth")
                self.assertGreater(int(hh["Content-Length"]), 0, "HEAD said this payload is empty")

    def test_a_missing_path_is_still_404_over_head(self):
        status, _, body = self.head("/v1/nothing-here")
        self.assertEqual(404, status)
        self.assertEqual(b"", body)

    def test_an_endless_stream_is_refused_rather_than_hanging(self):
        """/api/logs/stream never ends on its own, so HEAD has nothing honest to report a length for: 405, and
        `Allow` says what does work. Answering HEAD there with GET's stream would hang the client and lie about
        Content-Length."""
        for path in STREAMS:
            status, headers, body = self.head(path)
            with self.subTest(path=path):
                self.assertEqual(405, status)
                self.assertIn("GET", headers.get("Allow", ""), "the refusal does not say what to do instead")
                self.assertEqual(b"", body)
                self.assertGreater(int(headers.get("Content-Length", 0)), 0,
                                   "a 405 with no body length gives the client nothing to parse when it retries with GET")

    def test_no_bytes_follow_the_headers_on_the_wire(self):
        """The raw check, because a friendly client cannot make this one.

        `http.client` knows a HEAD has no body and refuses to read one however the server answers, and `curl -I`
        counts its own header dump as output - so both agree with a server that is quietly writing a body nobody
        asked for. The only witness is the socket: read to end-of-response and count what came after the blank line.
        """
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        self.addCleanup(s.close)
        s.sendall(f"HEAD /v1/models HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n".encode())
        raw = b""
        while True:
            try:
                chunk = s.recv(65536)
            except OSError:
                break
            if not chunk:
                break
            raw += chunk
        head, _, rest = raw.partition(b"\r\n\r\n")
        self.assertIn(b"200", head.split(b"\r\n", 1)[0], raw[:80])
        self.assertEqual(b"", rest, f"a HEAD response carried {len(rest)} body bytes: {rest[:60]!r}")
        length = [ln for ln in head.split(b"\r\n") if ln.lower().startswith(b"content-length")]
        self.assertTrue(length, "no Content-Length, so the headers tell a prober nothing about the size")
        self.assertGreater(int(length[0].split(b":", 1)[1].strip()), 0, "HEAD promised an empty model list")

    def test_get_still_sends_its_body(self):
        """The regression that matters: the change is at the write, so prove GET was not changed by it."""
        status, headers, body = self.get("/v1/models")
        self.assertEqual(200, status)
        self.assertGreater(len(body), 20)
        self.assertEqual(len(body), int(headers["Content-Length"]))

if __name__ == "__main__":
    unittest.main()
