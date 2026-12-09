"""`GET /v1/models/{id}` retrieves one model, the way every OpenAI SDK asks for it.

Measured on main before this file existed:

    GET /v1/models      -> 200  {"object":"list","data":[{"id":"A", ...}]}
    GET /v1/models/A    -> 404  {"error": {"message": "not found"}}     <- A is the loaded, listed model
    GET /v1/models/nope -> 404  {"error": {"message": "not found"}}     <- byte-identical to the line above

So `client.models.retrieve("A")` - what Langchain's OpenAI client, LiteLLM's probe and various web UIs call before
their first completion - was told the model does not exist by the very route that had just listed it. And because an
existing id and a missing one answered identically, a client could not tell "wrong name" from "this server does not
have this route", which is worse than either answer alone.

The shape follows upstream (`bf5bee09`), with one deliberate difference: upstream matches the listed `id` only, while
this server also accepts a model file's own name as `{"model": ...}` in a completion. A name a request may use has to
be a name a retrieve resolves, or the two routes disagree about what the server serves - which is the complaint this
issue is about. `Service.served_names()` is the single source of both, so it is what the lookup uses.

A path deeper than one id stays the ordinary missing-path 404: a model name never contains a slash, so
`/v1/models/a/model/path` is a wrong URL rather than an unknown model.
"""
from __future__ import annotations

import json
import unittest

from serve.tests.test_router import Base


class ModelRetrieve(Base):
    # ------------------------------------------------------------------ helpers
    def get(self, path):
        c = self.conn()
        try:
            c.request("GET", path)
            r = c.getresponse()
            raw = r.read()
            try:
                return r.status, json.loads(raw.decode()), raw
            except Exception:
                return r.status, None, raw
            finally:
                c.close()
        except Exception:
            c.close()
            raise

    def listed(self):
        _, body, raw = self.get("/v1/models")
        self.assertEqual(200, _, f"/v1/models -> {body}")
        return body["data"], raw

    # ------------------------------------------------------------------ the retrieve
    def test_the_id_the_collection_lists_retrieves_that_model(self):
        rows, _ = self.listed()
        for row in rows:
            with self.subTest(id=row["id"]):
                status, body, raw = self.get(f"/v1/models/{row['id']}")
                self.assertEqual(200, status, f"GET /v1/models/{row['id']} -> {status} {raw[:80]!r}")
                self.assertEqual(row, body, "retrieve and the collection disagree about the same model")

    def test_the_answer_is_the_openai_model_object(self):
        rows, _ = self.listed()
        _, body, raw = self.get(f"/v1/models/{rows[0]['id']}")
        self.assertEqual("model", body.get("object"), f"not a model object: {raw[:90]!r}")
        self.assertEqual(rows[0]["id"], body.get("id"))
        self.assertIn("status", body, "the status the list carries has to be here too - it says loaded or unloaded")

    def test_a_name_a_completion_accepts_also_retrieves(self):
        """The file's own name is a second name requests may use, so retrieve has to resolve it too."""
        rows, _ = self.listed()
        served = self.svcs["A"].served_names()
        self.assertGreater(len(served), 1, "this fixture is expected to carry a second served name")
        for name in served:
            with self.subTest(name=name):
                status, _, raw = self.get(f"/v1/models/{name}")
                self.assertEqual(200, status, f"{name} is accepted by a completion but retrieve says: {raw[:70]!r}")
                self.assertEqual(rows[0]["id"], json.loads(raw)["id"])

    def test_both_prefixes_answer_it(self):
        rows, _ = self.listed()
        for prefix in ("/v1/models", "/models"):
            with self.subTest(prefix=prefix):
                status, _, raw = self.get(f"{prefix}/{rows[0]['id']}")
                self.assertEqual(200, status, f"{prefix}/{rows[0]['id']} -> {status} {raw[:70]!r}")

    # ------------------------------------------------------------------ the refusal, and its specifics
    def test_an_unknown_id_is_a_404_that_names_the_id_and_says_model_not_found(self):
        _, body, raw = self.get("/v1/models/nope")
        self.assertEqual(404, _, f"{raw[:70]!r}")
        err = body["error"]
        self.assertEqual("model_not_found", err.get("code"),
                         f"OpenAI's documented code for this answer is missing: {err}")
        self.assertEqual("invalid_request_error", err.get("type"), "the request named a model, the server has it not")
        self.assertIn("nope", err["message"], f"the refusal does not name what it could not find: {err}")

    def test_an_existing_id_and_a_missing_one_answer_differently(self):
        """The point of the route as seen from a client: 404-for-name and 404-for-route must not look alike."""
        rows, _ = self.listed()
        hit, _, hit_raw = self.get(f"/v1/models/{rows[0]['id']}")
        miss, miss_body, miss_raw = self.get("/v1/models/definitely-not-here")
        self.assertNotEqual(hit, miss, "the loaded model and a name nobody configured answered the same")
        self.assertNotEqual(hit_raw, miss_raw, "the two bodies are byte-identical, which is the defect")
        self.assertEqual("model_not_found", miss_body["error"]["code"])

    def test_a_path_deeper_than_one_id_is_a_wrong_url_not_an_unknown_model(self):
        """A model name never contains a slash: this is a bad URL, and the honest answer is the plain missing-path one."""
        for path in ("/v1/models/a/model/path", "/models/a/b"):
            with self.subTest(path=path):
                status, body, raw = self.get(path)
                self.assertEqual(404, status, f"{path} -> {status} {raw[:60]!r}")
                self.assertEqual("not found", body["error"]["message"], f"{path}: {raw[:80]!r}")
                self.assertNotIn("model", json.dumps(body["error"]).lower(),
                                 f"{path} is not a retrieve; it should not talk about models")

    # ------------------------------------------------------------------ the verb, and what must not move
    def test_a_post_to_a_retrieve_route_names_get(self):
        rows, _ = self.listed()
        c = self.conn()
        try:
            c.request("POST", f"/v1/models/{rows[0]['id']}", body=b"{}", headers={"content-type": "application/json"})
            r = c.getresponse()
            raw = r.read()
            self.assertEqual(405, r.status, f"POST a retrieve route -> {r.status} {raw[:60]!r}")
            self.assertIn("GET", r.headers.get("Allow", ""), f"no Allow in the refusal: {dict(r.headers)}")
        finally:
            c.close()

    def test_the_collection_route_still_answers_both_prefixes(self):
        for path in ("/v1/models", "/models"):
            with self.subTest(path=path):
                status, body, raw = self.get(path)
                self.assertEqual(200, status, f"{path} -> {status} {raw[:60]!r}")
                self.assertEqual("list", body.get("object"))
                self.assertIn("data", body)
                self.assertIn("models", body, "newer Codex builds decode this key; the list shape must not move")

    def test_the_post_control_routes_under_models_stay_post_routes(self):
        """`/models/load` and `/models/unload` live under the retrieve prefix; reading their segment as an id 405s them.

        This is the mistake the helper's `MODELS_CONTROL` exclusion exists for, so it is checked from the outside too
        rather than only in the helper.
        """
        for path in ("/models/load", "/models/unload"):
            with self.subTest(path=path):
                c = self.conn()
                try:
                    c.request("POST", path, body=json.dumps({"model": "B"}).encode(),
                              headers={"content-type": "application/json"})
                    r = c.getresponse()
                    raw = r.read()
                    self.assertNotEqual(405, r.status, f"{path} was refused as a method mistake: {r.status} {raw[:60]!r}")
                    self.assertNotIn("Allow", dict(r.headers), f"{path} answered a method refusal: {dict(r.headers)}")
                finally:
                    c.close()

    def test_the_console_and_health_still_answer(self):
        """The retrieve branch sits in the same chain: these are here to show it did not disturb the neighbours."""
        for path in ("/health", "/props", "/slots", "/metrics"):
            with self.subTest(path=path):
                status, _, raw = self.get(path)
                self.assertEqual(200, status, f"{path} -> {status} {raw[:60]!r}")


class ModelIdOf(unittest.TestCase):
    """The path rule on its own, because everything else about the route depends on where it draws the line."""

    def test_a_single_segment_under_either_prefix_is_an_id(self):
        from serve.handler import model_id_of
        self.assertEqual("A", model_id_of("/v1/models/A"))
        self.assertEqual("A", model_id_of("/models/A"))
        self.assertEqual("gpt-4o", model_id_of("/v1/models/gpt-4o"))

    def test_a_percent_encoded_id_is_decoded(self):
        from serve.handler import model_id_of
        self.assertEqual("a b", model_id_of("/v1/models/a%20b"))

    def test_nothing_else_is_an_id(self):
        from serve.handler import model_id_of
        for path in ("/v1/models", "/models", "/models/load", "/models/unload", "/v1/models/a/b", "/models/a/b",
                     "/v1/models/", "/model/A", "/props", "/"):
            with self.subTest(path=path):
                self.assertIsNone(model_id_of(path), f"{path} was read as a model retrieve")


if __name__ == "__main__":
    unittest.main()
