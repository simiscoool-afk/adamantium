"""`max_tokens` answers a wrong type with the field's name, and never with a dropped connection.

Measured on `9f5aa053` before this change, against `/v1/chat/completions`: `{"a": 1}` and `[16]` came back
`"the request body could not be read (TypeError)"` - the body had read fine - and left a traceback in the server log;
`NaN` answered `"cannot convert float NaN to integer"`; `Infinity` closed the connection **with no HTTP response at
all**; `null`, `false`, `{}` and `[]` were all silently read as `0`, which the fork documents as "the rest of the
context"; and `true` and `1.5` both became a cap of one token.

`/v1/responses` already refused all of this properly (`max_output_tokens must be a positive whole number`), so this
brings the other two routes up to the standard the newest one set.
"""
from __future__ import annotations

import http.client
import json
import unittest

from serve.tests.test_router import Base
from serve.util.text import cap_of, cap_tokens

BAD = [{}, {"a": 1}, [], [16], True, False, 1.5, float("nan"), float("inf"), "abc", "", "16.5"]


class CapTokens(unittest.TestCase):
    def test_a_whole_number_is_taken_as_it_stands(self):
        for value, want in [(16, 16), (0, 0), (-1, -1), ("16", 16), (" 16 ", 16), ("-5", -5),
                            (1e3, 1000), (None, 0)]:
            self.assertEqual(want, cap_tokens(value), repr(value))

    def test_every_other_json_type_is_refused_with_the_field_named(self):
        for value in BAD:
            with self.assertRaises(ValueError, msg=repr(value)) as cm:
                cap_tokens(value)
            text = str(cm.exception)
            self.assertTrue(text.startswith("max_tokens:"), f"{value!r} -> {text!r}")
            self.assertIn("0 or -1", text, "the refusal does not teach the rule the docs state")

    def test_the_field_name_follows_whichever_field_was_sent(self):
        with self.assertRaises(ValueError) as cm:
            cap_tokens({"a": 1}, "max_completion_tokens")
        self.assertTrue(str(cm.exception).startswith("max_completion_tokens:"))

    def test_the_newest_field_wins_when_it_is_set_even_to_zero(self):
        """One deliberate behaviour change, pinned here: `0` means "the rest of the context", so a request that sets
        `max_completion_tokens: 0` now gets that instead of quietly falling through to the older field. The docs
        (`docs/configuration/sampling.md`) define 0 as a value, not as absence."""
        self.assertEqual(0, cap_of({"max_completion_tokens": 0, "max_tokens": 16}))
        self.assertEqual(16, cap_of({"max_completion_tokens": None, "max_tokens": 16}))
        self.assertEqual(16, cap_of({"max_tokens": 16}))
        self.assertEqual(0, cap_of({}))


class CapOverHttp(Base):
    """The client's view: an answer, naming the field, on every shape - including the one that used to hang up."""

    def post_cap(self, value, path="/v1/chat/completions", key="max_tokens"):
        body = json.dumps({"model": "A", "messages": [{"role": "user", "content": "hi"}], key: value})
        c = self.conn()
        try:
            c.request("POST", path, body=body.encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            c.close()

    def test_infinity_is_answered_rather_than_the_connection_dropped(self):
        status, body = self.post_cap(float("inf"))          # was: RemoteDisconnected, no HTTP response at all
        self.assertEqual(400, status, body)
        self.assertIn("max_tokens", body, "the refusal does not name the field the user has to fix")

    def test_an_object_is_refused_without_blaming_the_body(self):
        status, body = self.post_cap({})
        self.assertEqual(400, status, body)
        self.assertIn("max_tokens", body)
        self.assertNotIn("could not be read", body,
                         "the body read fine; saying it did not is a dead end for whoever is debugging")

    def test_a_boolean_is_no_longer_a_cap_of_one_token(self):
        self.assertEqual(400, self.post_cap(True)[0])
        self.assertEqual(400, self.post_cap(1.5)[0])

    def test_zero_and_minus_one_still_mean_the_rest_of_the_context(self):
        for value in (0, -1):
            status, body = self.post_cap(value)
            self.assertEqual(200, status, body)
            self.assertNotIn("error", json.loads(body), f"max_tokens={value} is documented, not an error")

    def test_a_numeric_string_still_works(self):
        status, body = self.post_cap("12")
        self.assertEqual(200, status, body)
        self.assertEqual(12, json.loads(body)["usage"]["completion_tokens"])

    def test_the_anthropic_route_says_the_same_thing(self):
        status, body = self.post_cap(float("inf"), path="/v1/messages")
        self.assertEqual(400, status, body)
        self.assertIn("max_tokens", body)


if __name__ == "__main__":
    unittest.main()
