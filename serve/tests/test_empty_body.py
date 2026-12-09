"""A request that sent no body is told its body is missing, not that it skipped a field.

`do_POST` parsed the body as `json.loads(self._body() or b"{}")`: when nothing arrived, the server invented an empty
object and carried on. The first thing that object fails on is the model, so the answer to "you sent nothing" was

    POST /v1/chat/completions   Content-Length: 0
      -> 404 {"error": {"message": "model is required", "param": "model", "code": "model_not_found"}}

which is wrong twice over. It blames `param: model` on a request that named no field of any kind, and `404` /
`model_not_found` says "no model of that name exists" when no name was given - the same spending of that code that
#82 is about, and the reason `POST /metrics` was fixed the same way in fd52e002c. A client that forgot the body and a
client that asked for a model that is not served are told the same sentence, and only one of them has a model to fix.

An absent body is the client error the server already knows how to report: a body of `null` answers 400 "send a JSON
object". This makes "nothing at all" and "spaces" join that answer, in the same envelope, from the same handler.

What is deliberately NOT changed: a body that IS an object and names no model still gets 404 "model is required". That
is a real omitted field, its status and wording are pinned by test_model_name.py, and whether an omitted required
field should be a 400 instead is an API decision above this file. Control routes keep accepting an empty body too -
`POST /v1/load` with no body means the model this server shows, and `/tokenize` likewise.
"""
from __future__ import annotations

import json
import unittest

from serve.tests.test_router import Base

# Routes whose whole job is generating for one named model, so a body is not optional on them.
GENERATION = ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses")
# Routes that read a body when there is one and use the served model when there is not.
CONTROL_TAKING_EMPTY = ("/v1/load", "/load", "/unload", "/tokenize", "/detokenize")


class EmptyBody(Base):
    # ------------------------------------------------------------------ helpers
    def post(self, path, raw: bytes):
        """POST exactly these bytes. Returns status, headers, parsed-json-or-None, raw."""
        c = self.conn()
        try:
            c.request("POST", path, body=raw,
                      headers={"content-type": "application/json", "content-length": str(len(raw))})
            r = c.getresponse()
            body = r.read()
            try:
                return r.status, dict(r.headers), json.loads(body.decode()), body
            except Exception:
                return r.status, dict(r.headers), None, body
        finally:
            c.close()

    def assert_body_refusal(self, path, raw: bytes):
        status, headers, parsed, body = self.post(path, raw)
        self.assertEqual(400, status, f"{path} with no body -> {status}, body {body[:90]!r}")
        self.assertIsNotNone(parsed, f"{path} did not answer JSON: {body[:90]!r}")
        err = parsed["error"]
        self.assertNotEqual("model_not_found", err.get("code"),
                            f"{path} still spends model_not_found on a request that named no model: {err}")
        self.assertNotEqual("model", err.get("param"),
                            f"{path} still blames the model field for a missing body: {err}")
        self.assertIn("body", err["message"].lower(),
                      f"the refusal does not say the body is what is missing: {err['message']!r}")
        self.assertEqual("invalid_request_error", err["type"], "a missing body is the request's problem")
        return err

    # ------------------------------------------------------------------ the refusal
    def test_a_generation_route_with_no_body_says_the_body_is_missing(self):
        for path in GENERATION:
            with self.subTest(path=path):
                self.assert_body_refusal(path, b"")

    def test_a_body_of_only_spaces_is_the_same_request(self):
        """Nothing a parser could read arrived either way; the difference is only in how the client sent it."""
        for path in GENERATION:
            with self.subTest(path=path):
                self.assert_body_refusal(path, b"   \n")

    def test_anthropic_routes_answer_their_own_envelope(self):
        """/v1/messages wraps its errors, so the refusal has to arrive in that shape and not OpenAI's."""
        _, _, parsed, raw = self.post("/v1/messages", b"")
        self.assertEqual("error", parsed.get("type"), f"not an Anthropic error envelope: {raw[:90]!r}")
        self.assertEqual("invalid_request_error", parsed["error"]["type"])
        self.assertIn("body", parsed["error"]["message"].lower())

    def test_the_response_is_not_a_retry(self):
        """The same request fails the same way in a moment; Retry-After would promise a change that will not come."""
        _, headers, _, _ = self.post("/v1/chat/completions", b"")
        self.assertNotIn("Retry-After", headers)

    # ------------------------------------------------------------------ the two things this must not touch
    def test_a_body_that_names_no_model_is_still_answered_about_the_model(self):
        """A real omitted field, and unchanged on purpose: pinned by test_model_name.py, argued about in #82.

        The distinction this file draws is between a request that said nothing and one that said something without a
        model in it. Collapsing the two here would decide an API question nobody asked it to decide.
        """
        for path, body in (("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}),
                           ("/v1/chat/completions", {}),
                           ("/v1/chat/completions", {"model": None})):
            with self.subTest(path=path, body=sorted(body)):
                status, _, parsed, raw = self.post(path, json.dumps(body).encode())
                self.assertEqual(404, status, f"{body} -> {status} {raw[:70]!r}")
                self.assertEqual("model is required", parsed["error"]["message"])
                self.assertEqual("model", parsed["error"]["param"])
                self.assertEqual("model_not_found", parsed["error"]["code"])

    def test_a_route_that_takes_an_empty_body_still_takes_it(self):
        """`POST /v1/load` with nothing means the served model. A body complaint here would break a documented call."""
        for path in CONTROL_TAKING_EMPTY:
            with self.subTest(path=path):
                status, _, parsed, raw = self.post(path, b"")
                if parsed and isinstance(parsed.get("error"), dict):
                    self.assertNotIn("body", parsed["error"].get("message", "").lower(),
                                     f"{path} with no body was refused for its body: {raw[:80]!r}")
                self.assertNotEqual(405, status, f"{path} stopped accepting a POST: {raw[:60]!r}")


if __name__ == "__main__":
    unittest.main()
