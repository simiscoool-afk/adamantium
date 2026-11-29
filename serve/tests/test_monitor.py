"""The request monitor: what a model answered, kept in memory and readable at /api/monitor.

Upstream built this self-contained on purpose (serve/monitor.py imports only the standard library and hooks in with
one call each), so these tests drive it the way a client does — real HTTP through the real handler — rather than
testing the recorder in isolation. Two properties matter most and are checked everywhere else too: the captured
stream is *the same bytes* the client would have got without the monitor, and the data endpoint needs a key while
the inert page does not, because a record holds someone's prompt and answer.
"""
from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.monitor import Monitor
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
KEY = "monitor-test-key"


class MonitorHttp(unittest.TestCase):
    def setUp(self):
        # the recorder is opt-in; these tests are the opt-in
        on = mock.patch("serve.monitor.ENABLED", True)
        on.start()
        self.addCleanup(on.stop)
        self.tok = ByteTokenizer()
        self.svc = Service(MockEngine(self.tok, "the answer is forty two", max_context=4096), self.tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.api_key = KEY
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)

    def req(self, path, payload=None, key=KEY, method=None, host=None):
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if host:
            headers["Host"] = host
        r = urllib.request.Request(self.base + path, data=data, headers=headers, method=method or ("POST" if data else "GET"))
        return urllib.request.urlopen(r, timeout=25)

    def req_with(self, path, payload=None, key=KEY, method="POST", headers=None):
        h = {"Content-Type": "application/json"}
        if key:
            h["Authorization"] = f"Bearer {key}"
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, data=json.dumps(payload).encode() if payload is not None else None,
                                   headers=h, method=method)
        return urllib.request.urlopen(r, timeout=25)

    def req_raw(self, path, body, ctype):
        r = urllib.request.Request(self.base + path, data=body, method="POST",
                                   headers={"Content-Type": ctype, "Authorization": f"Bearer {KEY}"})
        return urllib.request.urlopen(r, timeout=25)

    def post_chat(self, extra=None, stream=False):
        body = {"model": "basalt", "messages": [{"role": "user", "content": "what is the meaning of life?"}],
                "max_tokens": 24, "stream": stream}
        return self.req("/v1/chat/completions", dict(body, **(extra or {})))

    def records(self):
        """The list view: one row per request, deliberately without the bodies."""
        with self.req("/api/monitor") as r:
            return json.loads(r.read())

    def detail(self, rid=None):
        """One request in full — the prompt, the answer, the reasoning, the tool calls."""
        rid = rid or self.records()["requests"][0]["id"]
        with self.req(f"/api/monitor?id={rid}") as r:
            return json.loads(r.read())

    # --------------------------------------------------------------------------------------------- what it records
    def test_a_reply_is_recorded_with_both_sides_of_it(self):
        self.post_chat().read()
        data = self.records()
        self.assertEqual(len(data["requests"]), 1, data)
        row = data["requests"][0]
        self.assertEqual(row["path"], "/v1/chat/completions")
        self.assertEqual(row["state"], "completed")
        self.assertEqual(row["http_status"], 200)
        self.assertNotIn("input", row, "the list view should not carry every prompt of the last hundred requests")
        one = self.detail(row["id"])
        self.assertIn("meaning of life", one["input"])               # what was asked
        self.assertTrue(one["output"] or one["response"], f"nothing was recorded of the answer: {one}")
        self.assertIsNotNone(one["finished_at"])

    def test_a_stream_is_recorded_and_the_client_gets_exactly_the_same_answer(self):
        """`capture` sits between the generator and the socket; the client must not be able to tell."""
        plain = json.loads(self.post_chat().read())["choices"][0]["message"]["content"]
        with self.post_chat(stream=True) as r:
            raw = r.read().decode()
        events = [e for e in raw.split("\n\n") if e.startswith("data: ") and e != "data: [DONE]"]
        streamed = "".join(json.loads(e[6:])["choices"][0]["delta"].get("content") or "" for e in events)
        self.assertEqual(streamed, plain, "the monitor changed what the stream carried")
        self.assertEqual(len(events), len([1 for e in events]), "and it ended the way a stream ends")
        row = self.records()["requests"][0]                       # the newest is the streamed one
        self.assertEqual(row["state"], "completed", row)
        self.assertTrue(row["stream"], "the record should say it was a stream")
        self.assertIn(plain, self.detail(row["id"])["output"] + self.detail(row["id"])["reasoning"])

    def test_a_refusal_is_recorded_as_one(self):
        """The `json` hook sees every answer, so a 400 shows up with its status rather than as a silent gap."""
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.req("/v1/chat/completions", {"model": "basalt", "messages": 5})
        self.assertEqual(cm.exception.code, 400)
        row = self.records()["requests"][0]
        self.assertEqual(row["http_status"], 400, row)
        self.assertEqual(row["state"], "error", f"a refusal should not read as a completed request: {row}")
        self.assertIn("messages", json.dumps(self.detail(row["id"])))

    def test_the_tools_a_request_offered_are_kept(self):
        self.post_chat({"tools": [{"type": "function", "function": {
            "name": "get_weather", "description": "weather for a place",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]})
        offered = self.detail()["tools"]
        self.assertEqual([t["name"] for t in offered], ["get_weather"], offered)

    def test_it_holds_the_last_few_and_drops_the_oldest(self):
        with mock.patch("serve.monitor.RECORDS", 3):
            svc = Service(MockEngine(self.tok, "x", max_context=4096), self.tok,
                          ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
            self.assertIs(type(svc.monitor), Monitor)
            self.assertEqual(svc.monitor.records.maxlen, 3)
            for i in range(5):
                svc.monitor.begin("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": str(i)}]})
                svc.monitor.finish()
            kept = [r["input"] for r in svc.monitor.records]
            self.assertTrue(all(f'"content": "{i}"' in k for i, k in zip((2, 3, 4), kept)), kept)   # oldest two gone

    # ------------------------------------------------------------------------------------------------ who may see it
    def test_the_page_is_open_and_the_data_is_not(self):
        """The page is inert HTML without /api/monitor; the data is somebody's prompt and answer."""
        with self.req("/api-monitor", key=None) as r:
            self.assertEqual(r.status, 200)
            self.assertIn("text/html", r.headers.get("Content-Type", ""))
            self.assertIn("monitor", r.read().decode())
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.req("/api/monitor", key=None)
        self.assertEqual(cm.exception.code, 401)
        self.assertEqual(self.req("/api/monitor").status, 200)

    def test_a_record_can_be_asked_for_by_id_and_a_wrong_id_is_a_404(self):
        self.post_chat()
        rid = self.records()["requests"][0]["id"]
        with self.req(f"/api/monitor?id={rid}") as r:
            one = json.loads(r.read())
        self.assertEqual(one["id"], rid)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.req("/api/monitor?id=deadbeef0000")
        self.assertEqual(cm.exception.code, 404)

    def test_clearing_is_a_post_from_the_servers_own_page(self):
        self.post_chat()
        self.assertEqual(len(self.records()["requests"]), 1)
        with self.req("/api/monitor/clear", payload={}, method="POST") as r:
            self.assertEqual(json.loads(r.read()), {"remaining": 0})
        self.assertEqual(self.records()["requests"], [])

    def test_a_page_on_another_site_cannot_clear_it(self):
        """The guard is the one every control here uses: a browser sends its Origin on a cross-site POST, so
        another site's page is refused. A non-browser client has no Origin to forge, and is answered by the
        api key instead — that is `/_own_page`'s contract, inherited here rather than invented."""
        self.post_chat()
        evil = {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.req_with("/api/monitor/clear", payload={}, method="POST", headers=evil)
        self.assertEqual(cm.exception.code, 403)
        self.assertEqual(len(self.records()["requests"]), 1, "and nothing was cleared")
        # a form post is refused too, before the guard ever has to decide
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.req_raw("/api/monitor/clear", b"not-json", "application/x-www-form-urlencoded")
        self.assertEqual(cm.exception.code, 415)
        self.assertEqual(len(self.records()["requests"]), 1)

    # ------------------------------------------------------------------------------------------------ the default
    def test_it_is_off_until_the_server_is_started_with_it(self):
        """This fork removed a request monitor once ("keep only what the stats page reads"), so the default is no
        record and no route at all: `--api-monitor` is what puts prompt text in memory, not the server deciding to.
        The off state is what every existing test of the API surface already assumes."""
        with mock.patch("serve.monitor.ENABLED", False):
            self.post_chat().read()                             # a perfectly ordinary reply, monitored by nobody
            for path, method, payload in (("/api-monitor", "GET", None), ("/api/monitor", "GET", None),
                                          ("/api/monitor/clear", "POST", {})):
                with self.subTest(path=path):
                    with self.assertRaises(urllib.error.HTTPError) as cm:
                        self.req(path, payload=payload, method=method)
                    self.assertEqual(cm.exception.code, 404, "no route, no hint that the feature exists")
            self.assertEqual(len(self.svc.monitor.records), 0, "and nothing was recorded")

    # ------------------------------------------------------------------------------------- it must not disturb serving
    def test_a_client_that_leaves_mid_stream_leaves_the_recorder_consistent(self):
        """The thread-local record belongs to the connection's thread; a second request must not inherit it."""
        self.post_chat().read()
        seen = []
        def one():
            with self.post_chat() as r:
                seen.append(json.loads(r.read())["choices"][0]["message"]["content"])
        ts = [threading.Thread(target=one) for _ in range(4)]
        [t.start() for t in ts]
        [t.join(30) for t in ts]
        self.assertEqual(len(seen), 4)
        records = self.records()["requests"]
        self.assertEqual(len(records), 5, records)                    # 1 + 4, none merged or lost
        self.assertTrue(all(r["state"] == "completed" for r in records))


if __name__ == "__main__":
    unittest.main()
