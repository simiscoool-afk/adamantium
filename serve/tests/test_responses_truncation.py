"""`truncation` on `/v1/responses`: a value that cannot mean anything is refused, not swallowed.

The Responses API defines this field as `Literal["auto", "disabled"]`, and the two are not styles of the same thing:

- `disabled` (the spec default): "If the input size will exceed the context window size for a model, the request will
  fail with a 400 error."
- `auto`: "the model will truncate the response to fit the context window by dropping items from the beginning of the
  conversation."

This server's own documentation says the first of those and only the first — `serve/server.py:10`, "requests outside
context are rejected with a 400, never truncated" — so `auto` is something it cannot do. That half is a decision for a
maintainer and it is filed as an issue.

What is not a decision is the rest of the field's contract. Measured on `main`, every value below was accepted with a
200:

    "sideways"   "disable"   "AUTO"   "Disabled"   5   0   True   false   {}   []

None of them is `auto` or `disabled`, and the answer does not mention any of them: `truncation` is a hard-coded
`"disabled"` in the response skeleton (`serve/api/responses.py:381`), while every field beside it echoes the request.
So a typo'd strategy disappears and the client is told a policy it never asked for was used. The rest of this same file
already refuses a bad value in place — `reasoning.effort` ("unknown reasoning effort"), `text.format.type` ("must be
text, json_object or json_schema"), `max_output_tokens`, `top_logprobs` — which is why this is worth three lines rather
than an argument.

The change is enum validation only. `auto`, `disabled`, `null` and an absent field all still answer exactly as they did
(the tests here pin that), because nothing about what the server *does* with the value changes.
"""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import unittest
from pathlib import Path

from serve.api.responses import ResponsesError, check_request
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")

BAD = ["sideways", "disable", "AUTO", "Disabled", "truncated", "5", 5, 0, -1, 1.5, True, False, {}, {"a": 1}, []]
GOOD = [None, "auto", "disabled"]


class CheckRequest(unittest.TestCase):
    """The refusal itself, with no socket in the way."""

    def test_a_value_outside_the_two_the_api_defines_is_refused(self):
        for value in BAD:
            with self.subTest(value=value):
                with self.assertRaises(ResponsesError) as got:
                    check_request({"model": "m", "input": "hi", "truncation": value})
                self.assertEqual("truncation", got.exception.param,
                                 f"{value!r} was refused for something else: {got.exception}")
                self.assertEqual(400, got.exception.status)

    def test_the_two_values_the_api_defines_still_pass(self):
        for value in GOOD:
            with self.subTest(value=value):
                check_request({"model": "m", "input": "hi", "truncation": value})   # must not raise

    def test_the_message_names_both_values_and_the_one_that_was_sent(self):
        with self.assertRaises(ResponsesError) as got:
            check_request({"model": "m", "input": "hi", "truncation": "disable"})
        message = str(got.exception)
        self.assertIn("auto", message, f"the refusal does not say what is allowed: {message!r}")
        self.assertIn("disabled", message, f"the refusal does not say what is allowed: {message!r}")
        # the typo is the case that will actually happen, and 'disable' is one character from working: the refusal has
        # to show what arrived, or the reader compares two strings they cannot both see
        self.assertIn("'disable'", message, f"the refusal does not name the value that was sent: {message!r}")


class OverHttp(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.svc = Service(MockEngine(self.tok, "ok, done.", max_context=4096), self.tok, TEMPLATE)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)

    def post(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                c.request("POST", "/v1/responses", body=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
                r = c.getresponse()
                raw = r.read().decode()
            try:
                return r.status, json.loads(raw)
            except json.JSONDecodeError:      # a stream: the first event is enough here
                return r.status, raw
        finally:
            c.close()

    def base(self, **extra):
        return {"model": "basalt", "input": "hi", "max_output_tokens": 64, "reasoning": {"effort": "none"}, **extra}

    def test_a_bad_strategy_is_a_400_that_names_the_field(self):
        for value in ("sideways", "disable", "AUTO", 5, True, {}):
            with self.subTest(value=value):
                status, body = self.post(self.base(truncation=value))
                self.assertEqual(400, status, f"{value!r} -> {status}: {str(body)[:120]}")
                err = body["error"]
                self.assertEqual("truncation", err["param"], f"the refusal blames {err['param']}: {err}")
                self.assertEqual("invalid_request_error", err["type"])
                for word in ("auto", "disabled"):
                    self.assertIn(word, err["message"], f"the refusal does not name {word}: {err['message']}")

    def test_a_bad_strategy_is_refused_on_a_stream_before_any_event_goes_out(self):
        """A stream that 200s and then errors has already promised a response; a bad value must be caught first."""
        status, body = self.post(self.base(stream=True, truncation="sideways"))
        self.assertEqual(400, status, f"a bad truncation started a stream: {str(body)[:140]}")
        self.assertNotIn("response.created", str(body), "events went out for a request that was refused")

    def test_the_values_that_mean_something_still_answer_200_exactly_as_before(self):
        for value in (None, "auto", "disabled"):
            with self.subTest(value=value):
                body = {} if value is None else {"truncation": value}
                status, answer = self.post(self.base(**body))
                self.assertEqual(200, status, f"{value!r} stopped working: {str(answer)[:120]}")
                self.assertEqual("completed", answer["status"], f"{value!r} no longer completes: {answer['status']}")
                self.assertEqual("ok, done.", answer["output"][-1]["content"][0]["text"])

    def test_the_answer_still_reports_the_policy_that_was_applied(self):
        """The response's own `truncation` stays the constant "disabled" - this server never truncates.

        Whether `truncation: "auto"` should instead be *refused* (the way `background`, `conversation` and `prompt`
        are) is the question the issue files; this test pins today's behaviour so a change there is a decision, not a
        drift.
        """
        status, answer = self.post(self.base(truncation="auto"))
        self.assertEqual(200, status)
        self.assertEqual("disabled", answer["truncation"])

    def test_an_input_over_the_window_is_still_refused_however_the_field_is_spelled(self):
        """The behaviour the constant reports: a too-long input fails, whatever was asked. Unchanged by this PR."""
        for value in (None, "auto", "disabled"):
            with self.subTest(value=value):
                body = {"model": "basalt", "input": "the tide " * 6000, "max_output_tokens": 16}
                if value is not None:
                    body["truncation"] = value
                status, answer = self.post(body)
                self.assertEqual(400, status, f"{value!r} -> {status}; a 200 here would mean silent truncation")
                self.assertEqual("context_length_exceeded", answer["error"]["code"], answer["error"])


if __name__ == "__main__":
    unittest.main()
