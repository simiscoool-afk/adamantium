"""A wrong method on a route that exists says which method it wants.

`http.server` dispatches by method name, so this handler's two entry points, `do_GET` and `do_POST`, each fall through
to their own idea of "I don't know this path". A client that used the right URL and the wrong verb was told about
something else entirely, in a way that sent it looking in the wrong place:

    GET  /v1/chat/completions -> 404 {"error": {"message": "not found"}}
    POST /metrics             -> 404 {"error": {"code": "model_not_found", "param": "model",
                                                "message": "model is required"}}

The first reads as a typo in the URL when the URL is right; the second blames `model`, a field `/metrics` has never
read. RFC 9110 has the answer for both: **405 Method Not Allowed**, with an `Allow` header naming what does work.
Upstream made the same change for the GET side (`28f09695`, "a GET on a POST-only route answers 405 with Allow, not a
bare 404"); this covers both directions, because the POST side was lying about a field name.

The two route tables are module-level constants and they are the whole mechanism: nothing here guesses from the path
prefix, and a path that is not a route stays a 404, which is the honest answer for it.
"""
from __future__ import annotations

import http.client
import json
import socket
import unittest

from serve.tests.test_router import ROUTES, Base

# Verbatim from serve/handler.py: every route that dispatches only under one verb. The monitor pair is left out because
# those routes exist only with --api-monitor, where a 405 would claim a route the server does not have.
POST_ONLY = ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses",
             "/v1/answer_now", "/v1/load", "/v1/unload", "/v1/vram",
             "/models/load", "/models/unload", "/load", "/unload",
             "/tokenize", "/detokenize", "/api/pricing", "/api/totals-reset")
GET_ONLY = ("/", "/health", "/api/health", "/metrics", "/props", "/slots", "/status",
            "/v1/status", "/v1/models", "/models", "/api/logs", "/api/logs/stream", "/api/state/stream")
ASSETS = ("/fonts/app.woff2", "/web/app.js")


class WrongMethod(Base):
    # ------------------------------------------------------------------ helpers
    def call(self, method, path, payload=None):
        """status, headers, parsed-json-body-or-raw-text. Parsed through json so an HTML page cannot pass for it."""
        body = json.dumps(payload).encode() if payload is not None else None
        c = self.conn()
        try:
            c.request(method, path, body=body,
                      headers={"content-type": "application/json"} if body else {})
            r = c.getresponse()
            raw = r.read()
            try:
                return r.status, dict(r.headers), json.loads(raw.decode()), raw
            except Exception:
                return r.status, dict(r.headers), None, raw
        finally:
            c.close()

    def assert_method_refusal(self, method, path, wanted):
        status, headers, parsed, raw = self.call(method, path, {})
        self.assertEqual(405, status, f"{method} {path} -> {status}, body {raw[:80]!r}")
        self.assertIsNotNone(parsed, f"{method} {path} did not answer JSON: {raw[:80]!r}")
        self.assertIn(wanted, headers.get("Allow", ""),
                      f"{method} {path} refused the method without saying what to use: {headers}")
        self.assertIn("OPTIONS", headers.get("Allow", ""),
                      "the server answers OPTIONS for every path (do_OPTIONS), so Allow that omits it is incomplete")
        msg = parsed["error"]["message"]
        self.assertIn(path, msg, f"the refusal does not name the path the client asked about: {msg!r}")
        self.assertIn(wanted, msg, f"the refusal does not name the method that works: {msg!r}")
        self.assertEqual("invalid_request_error", parsed["error"]["type"],
                         "a wrong method is the request's problem, not the server's")
        self.assertNotIn("Retry-After", headers,
                         "a method mistake will not read differently in a moment, so a delay would be a lie")
        return parsed

    # ------------------------------------------------------------------ the two directions
    def test_a_get_on_a_post_only_route_names_the_method(self):
        for path in POST_ONLY:
            with self.subTest(path=path):
                self.assert_method_refusal("GET", path, "POST")

    def test_a_post_on_a_read_only_route_names_the_method(self):
        for path in GET_ONLY:
            with self.subTest(path=path):
                self.assert_method_refusal("POST", path, "GET")

    def test_a_post_to_an_asset_path_is_not_answered_as_a_missing_model(self):
        """/fonts/ and /web/ are served by prefix, so they are not single paths to list; the same refusal by prefix."""
        for path in ASSETS:
            with self.subTest(path=path):
                status, headers, parsed, raw = self.call("POST", path, {})
                self.assertEqual(405, status, f"{path} -> {status} {raw[:60]!r}")
                self.assertIn("GET", headers.get("Allow", ""))

    # ------------------------------------------------------------------ the specific lie that started this
    def test_the_refusal_blames_the_method_and_not_a_field_the_route_never_reads(self):
        """`POST /metrics` used to answer "model is required" with code model_not_found.

        `/metrics` reads no `model` field, so a client told this goes looking for a bug it does not have. And
        `model_not_found` is the code for "no model of that name": spending it on "you used the wrong verb" makes the
        two permanent synonyms (see #82, which is about that same code).
        """
        for path in ("/metrics", "/health", "/props", "/v1/models", "/", "/api/logs"):
            with self.subTest(path=path):
                parsed = self.assert_method_refusal("POST", path, "GET")
                err = parsed["error"]
                self.assertNotEqual("model_not_found", err.get("code"),
                                    f"{path} spent the model code on a method mistake: {err}")
                self.assertNotEqual("model", err.get("param"),
                                    f"{path} still blames a field it does not read: {err}")

    # ------------------------------------------------------------------ what must NOT change
    def test_an_unknown_path_is_still_404_under_both_methods(self):
        """405 is only for a route that exists. A typo in the URL stays a 404, or every 404 becomes a guess.

        The status was never the interesting half. A POST to `/not-a-route` answered 404 with
        `{"param": "model", "code": "model_not_found", "message": "model is required"}` - the right number from the
        wrong reason, which a status-only assertion accepts. A client that typo'd its base URL is told to go look for
        a model, so the body is what this checks.
        """
        for method in ("GET", "POST"):
            for path in ("/v1/not-a-route", "/not-a-route", "/v1/models/a/model/path", "/metrics/extra"):
                with self.subTest(method=method, path=path):
                    status, _, parsed, raw = self.call(method, path, {} if method == "POST" else None)
                    self.assertEqual(404, status, f"{method} {path} -> {status} {raw[:60]!r}")
                    self.assertIsNotNone(parsed, f"{method} {path} answered a body json.loads cannot read: {raw[:60]!r}")
                    msg = parsed["error"]["message"]
                    self.assertEqual("not found", msg,
                                     f"{method} {path} is not a route; the answer should say so, not: {msg!r}")
                    self.assertNotIn("model", json.dumps(parsed["error"]).lower(),
                                     f"{method} {path} talks about a model although the path is what is missing")

    def test_every_route_that_generates_is_not_answered_as_a_missing_path(self):
        """The pin for the set the path check uses: a route that generates must not fall into the 404.

        The list is written out here rather than imported from `serve/handler.py` on purpose - if it were derived from
        the same constant the server consults, dropping a route from that constant would move the goalposts and this
        test would follow it. Each route is probed and may refuse the body, but may not say the address is unknown.

        What it cannot catch is a route added to the dispatch and to neither list. Nothing derived from the handler
        could either; the value is that a new route has to appear here to be tested at all, which makes the omission
        visible in review instead of silent at runtime.
        """
        probes = (("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}),
                  ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}),
                  ("/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "hi"}]}),
                  ("/v1/responses", {"input": "hi"}),
                  ("/tokenize", {"text": "hi"}),
                  ("/detokenize", {"tokens": [1, 2]}))
        for path, body in probes:
            with self.subTest(path=path):
                _, _, parsed, raw = self.call("POST", path, body)
                self.assertIsNotNone(parsed, f"{path} answered a body json.loads cannot read: {raw[:60]!r}")
                msg = (parsed.get("error") or {}).get("message", "")
                # These probes name no model, so a refusal is expected - about the model or a field. What may never
                # come back is the sentence reserved for an address this server does not have.
                self.assertNotEqual("not found", msg, f"{path} is a route; refused as a missing path: {raw[:70]!r}")

    def test_a_wrong_verb_on_a_generation_route_is_answered_before_any_body_complaint(self):
        """`GET /v1/chat/completions` with no body is a method mistake, not a body mistake: 405 wins over 400."""
        status, headers, parsed, raw = self.call("GET", "/v1/chat/completions", None)
        self.assertEqual(405, status, f"{raw[:60]!r}")
        self.assertIn("POST", headers.get("Allow", ""))

    def test_each_route_still_answers_the_method_it_wants(self):
        """The tables sit in front of real traffic; prove they did not start refusing the call that works."""
        status, headers, parsed, raw = self.call("POST", "/v1/chat/completions",
                                                 {"model": "A", **ROUTES["/v1/chat/completions"]})
        self.assertEqual(200, status, f"a working completion stopped answering: {raw[:120]!r}")
        self.assertNotIn("Allow", headers, "a successful request should not carry a 405's header")
        self.assertEqual("A", parsed["model"])
        for path in ("/health", "/metrics", "/props", "/v1/models", "/status", "/api/logs"):
            with self.subTest(path=path):
                status, _, parsed, raw = self.call("GET", path)
                self.assertEqual(200, status, f"{path} -> {status} {raw[:80]!r}")
                self.assertIsNotNone(parsed, f"{path} stopped answering JSON on GET: {raw[:60]!r}")

    def test_the_console_page_and_the_model_list_are_still_reachable_by_get(self):
        status, headers, _, raw = self.call("GET", "/")
        self.assertEqual(200, status)
        self.assertTrue(raw.lstrip().startswith(b"<"), "the console page is HTML and should stay that way")
        status, _, parsed, _ = self.call("GET", "/v1/models")
        self.assertEqual(200, status)
        self.assertEqual("list", parsed["object"])

    def test_options_still_answers_for_a_route_and_a_non_route_alike(self):
        """do_OPTIONS preflights any path without a key check; the new 405s must not swallow it."""
        for path in ("/v1/chat/completions", "/metrics", "/no-such-path"):
            c = self.conn()
            try:
                c.request("OPTIONS", path, headers={"origin": "http://app.example",
                                                    "access-control-request-method": "POST"})
                r = c.getresponse()
                r.read()
                with self.subTest(path=path):
                    self.assertEqual(204, r.status, "a browser preflight stopped working")
            finally:
                c.close()



    # ------------------------------------------------------------------ the methods nobody implements
    # RFC 9110's other registered methods are real methods this handler does not implement. http.server dispatches on
    # the method name, so an undefined do_<METHOD> reaches its fallback of 501 with an HTML page; a JSON client cannot
    # read that, and 501 blames the server for a request that used a method the path never answered. The path decides
    # the honest reply, not the verb: a route says which verb it takes (405 + Allow), and an address that is not a
    # route stays a 404 rather than claiming to be one. A method outside the registry keeps http.server's 501, which
    # is true - no path here implements it.
    # CONNECT is absent: http.client treats it as tunnel establishment and will not carry a check for it, so it
    # has its own test over a raw socket below.
    OTHER_METHODS = ("PUT", "DELETE", "PATCH", "TRACE")
    POST_ROUTES = ("/v1/chat/completions", "/v1/messages", "/v1/responses", "/tokenize", "/load")
    GET_ROUTES = ("/health", "/metrics", "/props", "/v1/models")

    def test_a_post_route_says_which_method_it_answers(self):
        for verb in self.OTHER_METHODS:
            for path in self.POST_ROUTES:
                with self.subTest(verb=verb, path=path):
                    self.assert_method_refusal(verb, path, "POST")

    def raw(self, method, path):
        """One request line over a socket, and the bytes that came back.

        `http.client` cannot drive a CONNECT check: it treats the method as tunnel establishment, so a real 405 comes
        back as an empty response - which is what failed on Windows while Linux passed. The server's answer is fine;
        the client refuses to read it, so the test reads the socket itself.
        """
        with socket.create_connection(("127.0.0.1", self.port), timeout=20) as s:
            s.sendall(f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      f"Content-Length: 0\r\nConnection: close\r\n\r\n".encode())
            data = b""
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        lines = head.split(b"\r\n")
        status = int(lines[0].split(b" ")[1]) if lines and b" " in lines[0] else 0
        return status, head.decode(errors="replace"), body

    def assert_raw_refusal(self, verb, path, wanted):
        status, head, body = self.raw(verb, path)
        self.assertEqual(405, status, f"{verb} {path} -> {status} {body[:60]!r}")
        self.assertIn(f"Allow: {wanted}, OPTIONS", head.replace("\r\n", "\n"),
                      f"{verb} {path} refused the method without saying what to use: {head!r}")
        self.assertIn("application/json", head, f"{verb} {path} did not answer JSON")
        self.assertIn(wanted, json.loads(body.decode())["error"]["message"])

    def test_connect_is_refused_as_a_method_a_proxy_only_route_would_take(self):
        """CONNECT is the one registered method `http.client` will not carry a check for, so it gets its own."""
        for path in self.POST_ROUTES:
            with self.subTest(path=path):
                self.assert_raw_refusal("CONNECT", path, "POST")
        for path in self.GET_ROUTES:
            with self.subTest(path=path):
                self.assert_raw_refusal("CONNECT", path, "GET")
        status, head, body = self.raw("CONNECT", "/no/such/path")
        self.assertEqual(404, status, f"CONNECT on a non-route -> {status} {body[:60]!r}")
        self.assertNotIn("Allow:", head, "a path that is not a route has no method to offer")

    def test_a_model_id_route_is_answered_as_a_read_only_route(self):
        """`/v1/models/<id>` became a route in #106, so a third verb there names GET instead of calling it missing."""
        for verb in self.OTHER_METHODS:
            for path in ("/v1/models/A", "/models/A", "/models/B"):
                with self.subTest(verb=verb, path=path):
                    self.assert_method_refusal(verb, path, "GET")

    def test_a_method_on_an_asset_prefix_names_get(self):
        """The console's files are routes too: served by prefix, so a PUT is the same mistake as a POST."""
        for verb in self.OTHER_METHODS:
            for path in ASSETS:
                with self.subTest(verb=verb, path=path):
                    status, headers, parsed, raw = self.call(verb, path, {})
                    self.assertEqual(405, status, f"{verb} {path} -> {status} {raw[:60]!r}")
                    self.assertIn("GET", headers.get("Allow", ""), f"{verb} {path}: {headers}")

    def test_the_control_routes_under_models_are_not_read_only(self):
        """`/models/load` and `/models/unload` share that prefix and take a POST: a 405 here would break a control."""
        for verb in self.OTHER_METHODS:
            for path in ("/models/load", "/models/unload"):
                with self.subTest(verb=verb, path=path):
                    status, headers, parsed, raw = self.call(verb, path, {})
                    self.assertEqual(405, status, f"{verb} {path} -> {status} {raw[:60]!r}")
                    self.assertIn("POST", headers.get("Allow", ""),
                                  f"{verb} {path} was told to use GET, but this route answers a POST: {headers}")

    def test_a_read_only_route_says_get(self):
        for verb in self.OTHER_METHODS:
            for path in self.GET_ROUTES:
                with self.subTest(verb=verb, path=path):
                    self.assert_method_refusal(verb, path, "GET")

    def test_the_refusal_names_the_method_the_client_actually_sent(self):
        """"answers a POST, not a GET" would be a sentence about some other request.

        The client sent a PUT; a log line that says the route wants POST but names GET as the mistake leaves the
        reader to work out which of the two the server was actually asked for.
        """
        for verb in self.OTHER_METHODS:
            with self.subTest(verb=verb):
                parsed = self.assert_method_refusal(verb, "/v1/chat/completions", "POST")
                self.assertIn(verb, parsed["error"]["message"],
                              f"the refusal does not name {verb}, the method that was sent")

    def test_the_answer_is_json_and_never_an_html_page(self):
        for verb in self.OTHER_METHODS:
            for path in ("/v1/chat/completions", "/metrics", "/no/such/path"):
                with self.subTest(verb=verb, path=path):
                    status, headers, parsed, raw = self.call(verb, path, {})
                    self.assertIsNotNone(parsed, f"{verb} {path} sent a body json.loads cannot read: {raw[:80]!r}")
                    self.assertEqual("application/json", headers.get("Content-Type"),
                                     f"{verb} {path} answered {headers.get('Content-Type')!r}")
                    self.assertNotIn(b"<html", raw.lower(), "an HTML error page is not an API answer")

    def test_a_method_on_an_address_that_is_not_a_route_stays_a_404(self):
        """405 would assert the path is a route. For one that is not, 404 is the honest answer and it offers no verb."""
        for verb in self.OTHER_METHODS:
            with self.subTest(verb=verb):
                status, headers, parsed, raw = self.call(verb, "/no/such/path", {})
                self.assertEqual(404, status, f"{verb} -> {status} {raw[:60]!r}")
                self.assertNotIn("Allow", headers, "a path that is not a route has no method to offer")
                self.assertEqual("not found", parsed["error"]["message"])




class WrongMethodBehindAKey(unittest.TestCase):
    """The key is asked for before the method is discussed, on routes that want one."""

    def setUp(self):
        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        from pathlib import Path

        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "hello there"), tok,
                           ChatTemplate.from_file(Path(__file__).resolve().parents[2] / "serve/chat_template.jinja"))
        self.svc.api_key = "test-key"
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)

    def status(self, method, path, key=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            hdrs = {"content-type": "application/json"} if key else {}
            if key:
                hdrs["Authorization"] = f"Bearer {key}"
            c.request(method, path, body=b"{}" if method == "POST" else None, headers=hdrs)
            r = c.getresponse()
            r.read()
            return r.status
        finally:
            c.close()

    def test_a_missing_key_is_still_the_first_answer(self):
        """No key must never turn into a lesson about methods: 401 is the only thing worth saying."""
        for method, path in (("POST", "/v1/chat/completions"), ("POST", "/metrics"),
                             ("POST", "/v1/models"), ("GET", "/metrics")):
            with self.subTest(method=method, path=path):
                self.assertEqual(401, self.status(method, path),
                                 f"{method} {path} answered without a key, or answered the wrong thing")

    def test_the_wrong_method_is_refused_once_the_key_is_right(self):
        self.assertEqual(405, self.status("POST", "/metrics", key="test-key"))
        self.assertEqual(200, self.status("GET", "/metrics", key="test-key"))

    def test_health_is_free_to_probe_by_get_and_still_wants_a_key_to_post(self):
        """/health answers a GET with no key by design; a POST is refused for the key before the method.

        `do_POST` opens with the key check for every path, so with a key configured an anonymous POST to a route whose
        GET side is public gets 401, and only then 405. That ordering is left exactly as it was: the key is the
        more important answer, and changing which of the two comes first is a security decision, not a wording fix.
        """
        self.assertEqual(200, self.status("GET", "/health"))
        self.assertEqual(401, self.status("POST", "/health"))
        self.assertEqual(405, self.status("POST", "/health", key="test-key"))

    def test_a_post_only_route_talks_about_the_method_even_without_a_key(self):
        """Chosen, and true of the GET side because do_GET checks the key per route and this route is not a GET route.

        A 405 is correct whatever the key situation - the method is not allowed at all - and it reveals nothing an
        anonymous prober does not already have: `/health` answers with no key, and the path list is this server's own
        published documentation. 401 for `POST /tokenize` is the answer that matters and it still comes first.
        """
        self.assertEqual(405, self.status("GET", "/tokenize"))
        self.assertEqual(401, self.status("POST", "/tokenize"))


    def test_a_method_that_is_not_implemented_is_answered_by_key_first(self):
        """The same order as `do_POST`: a request this server will not serve at all does not start by being told
        which routes exist, and with a key the answer is the method refusal rather than a 501."""
        self.assertEqual(401, self.status("PUT", "/v1/chat/completions"))
        self.assertEqual(405, self.status("PUT", "/v1/chat/completions", key="test-key"))


if __name__ == "__main__":
    unittest.main()
