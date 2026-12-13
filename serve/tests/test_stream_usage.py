"""`stream_options.include_usage` decides the shape of a stream's token counts.

Measured on main `ce21747a4`, before this file existed. `grep -rn stream_options serve/` matched only inside request
dicts in other tests - nothing validated it and nothing read it. Every request answered the same way:

    {"stream": true}                                  -> finish chunk: usage set
    {"stream": true, "stream_options": {"include_usage": true}}   -> finish chunk: usage set   (identical)
    {"stream": true, "stream_options": {"include_usage": false}}  -> finish chunk: usage set   (identical)
    {"stream": true, "stream_options": [1, 2]}                    -> HTTP 200, accepted        (identical)
    {"stream": true, "stream_options": {"include_usage": "yes"}}  -> HTTP 200, accepted        (identical)

Three separate problems in that table. OpenAI's documented streaming usage is **one extra final chunk** with
`"choices": []` and `usage` set, after the chunk that carries `finish_reason`; clients that iterate chunks read the
counts from that chunk and this server never sent it. A malformed `stream_options` was accepted as though it said
nothing, so a client that sends `"include_usage": "true"` (a string, a very easy mistake) gets no error and no usage
chunk - the failure is silent in both directions. And `include_usage: false` still receives counts.

What this fork deliberately keeps: **a request that does not ask still gets `usage` on its finish chunk**, where OpenAI
sends none. The console page and the request monitor read counts off the stream, so removing them for a plain request
would cost the server its own instrumentation for the sake of matching a document nobody asked to match. That
deviation is now visible in `serve/api/openai.py`'s module docstring and pinned by
`test_a_stream_that_does_not_ask_still_carries_the_counts` instead of being an undocumented accident. Upstream made the
same call in `bf5bee09`, whose shape this follows.
"""
from __future__ import annotations

import json
import unittest

from serve.tests.test_router import Base

REPLY = {"model": "A", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 6}


class StreamUsage(Base):
    # ------------------------------------------------------------------ helpers
    def stream(self, extra=None, stream=True):
        """POST and read the whole answer. Returns (status, content-type, parsed chunks, raw text)."""
        body = dict(REPLY)
        body["stream"] = stream
        if extra is not None:
            body.update(extra)
        c = self.conn()
        try:
            c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                      headers={"content-type": "application/json"})
            r = c.getresponse()
            raw = r.read().decode()
            ctype = r.headers.get("Content-Type", "")
        finally:
            c.close()
        chunks = []
        for line in raw.splitlines():
            if line.startswith("data: ") and line[6:] != "[DONE]":
                chunks.append(json.loads(line[6:]))
        return r.status, ctype, chunks, raw

    @staticmethod
    def counts(obj):
        return set(obj or ()) >= {"prompt_tokens", "completion_tokens", "total_tokens"}

    # ------------------------------------------------------------------ the two shapes
    def test_a_stream_that_does_not_ask_still_carries_the_counts(self):
        """The fork's own behaviour, pinned so it is a decision and not a leftover: no extra chunk, counts on finish."""
        status, ctype, chunks, raw = self.stream()
        self.assertEqual(200, status, raw[:80])
        self.assertTrue(ctype.startswith("text/event-stream"), ctype)
        self.assertTrue(chunks[-1]["choices"][0]["finish_reason"], "the last chunk should be the finish chunk")
        self.assertTrue(self.counts(chunks[-1]["usage"]), f"no counts on the finish chunk: {chunks[-1]}")
        self.assertEqual(0, sum(1 for ch in chunks if not ch.get("choices")),
                         "a request that did not ask for include_usage must not grow an extra chunk")

    def test_include_usage_moves_the_counts_into_a_final_usage_only_chunk(self):
        status, _, chunks, raw = self.stream({"stream_options": {"include_usage": True}})
        self.assertEqual(200, status, raw[:80])
        finish = chunks[-2]
        self.assertTrue(finish["choices"][0]["finish_reason"], f"expected the finish chunk, got {finish}")
        self.assertEqual(self.stream()[2][-1]["choices"][0]["finish_reason"], finish["choices"][0]["finish_reason"],
                         "asking for OpenAI's shape must not change why the reply ended")
        self.assertIsNone(finish.get("usage"), f"OpenAI leaves the finish chunk's usage null: {finish}")
        last = chunks[-1]
        self.assertEqual([], last.get("choices"), f"the usage chunk carries no choice: {last}")
        self.assertTrue(self.counts(last.get("usage")), f"the usage chunk holds the counts: {last}")
        self.assertEqual(last["id"], finish["id"], "the extra chunk is part of the same completion")
        self.assertTrue(raw.rstrip().endswith("data: [DONE]"), "[DONE] must still end the stream")

    def test_the_counts_are_the_same_numbers_in_either_shape(self):
        _, _, plain, _ = self.stream()
        _, _, asked, _ = self.stream({"stream_options": {"include_usage": True}})
        self.assertEqual(plain[-1]["usage"], asked[-1]["usage"],
                         "asking for OpenAI's shape may change where the counts ride, not what they say")

    def test_include_usage_false_is_the_plain_request(self):
        """`false` means "no extra chunk"; it does not strip the counts this server's own monitor reads."""
        _, _, off, _ = self.stream({"stream_options": {"include_usage": False}})
        self.assertTrue(self.counts(off[-1]["usage"]), "the counts vanished: the monitor and page read them")
        self.assertEqual(0, sum(1 for ch in off if not ch.get("choices")))

    # ------------------------------------------------------------------ the refusals
    def test_a_malformed_stream_options_is_refused_before_the_stream_starts(self):
        for bad in ([1, 2], "include_usage", 42, {"include_usage": "yes"}, {"include_usage": 1},
                    {"include_usage": [True]}):
            with self.subTest(stream_options=bad):
                status, ctype, _, raw = self.stream({"stream_options": bad})
                self.assertEqual(400, status, f"accepted a malformed stream_options: {status} {raw[:70]!r}")
                self.assertNotIn("event-stream", ctype, "a 400 must not arrive as an opened SSE stream")
                self.assertIn("stream_options", json.loads(raw)["error"]["message"], raw[:90])

    def test_a_non_boolean_include_usage_names_the_field_it_dislikes(self):
        status, _, _, raw = self.stream({"stream_options": {"include_usage": "true"}})
        self.assertEqual(400, status, raw[:70])
        self.assertIn("include_usage", json.loads(raw)["error"]["message"],
                      "the refusal should name the key, not the object that contains it")

    def test_an_accepted_stream_options_shape_still_streams(self):
        """The other keys OpenAI documents are ignored, not refused - only a bad type is a 400."""
        status, ctype, chunks, raw = self.stream({"stream_options": {"include_usage": True,
                                                                    "future_key": "whatever"}})
        self.assertEqual(200, status, raw[:80])
        self.assertTrue(ctype.startswith("text/event-stream"), ctype)
        self.assertEqual([], chunks[-1].get("choices"))

    # ------------------------------------------------------------------ what must not break
    def test_a_non_streaming_request_with_include_usage_returns_one_object(self):
        """The collector reads the same generator: an empty-`choices` chunk used to have nowhere to go."""
        status, _, _, raw = self.stream({"stream_options": {"include_usage": True}}, stream=False)
        self.assertEqual(200, status, raw[:90])
        out = json.loads(raw)
        self.assertEqual("chat.completion", out["object"])
        self.assertEqual(1, len(out["choices"]), "one choice, whatever the streaming flag says")
        self.assertTrue(self.counts(out["usage"]), f"the counts must survive the collector: {out.get('usage')}")

    def test_a_plain_non_streaming_request_is_unchanged(self):
        status, _, _, raw = self.stream(stream=False)
        self.assertEqual(200, status, raw[:80])
        self.assertTrue(self.counts(json.loads(raw)["usage"]))

    def test_the_monitor_records_the_counts_in_either_shape(self):
        """The counts moved chunk, and the monitor reads them per chunk - so it must see them either way."""
        from serve import monitor as monitor_mod
        was = monitor_mod.ENABLED
        monitor_mod.ENABLED = True
        self.addCleanup(setattr, monitor_mod, "ENABLED", was)
        for extra in (None, {"include_usage": True}):
            with self.subTest(stream_options=extra):
                self.svcs["A"].monitor.records.clear()
                self.stream({"stream_options": extra} if extra else None)
                rec = [r for r in self.svcs["A"].monitor.records if r["path"] == "/v1/chat/completions"][-1]
                self.assertTrue(self.counts(rec["usage"]),
                                f"the monitor lost the counts for {extra}: {rec['usage']}")


if __name__ == "__main__":
    unittest.main()
