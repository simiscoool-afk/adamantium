"""Lifetime counters and what they would have cost: `--totals-file`, `--cost-*`, and the two controls.

Three things are worth pinning here, because each one is a way this feature could quietly lie:

* the cost is computed from a prompt that **splits** — new tokens at the cache-write rate, reused tokens at the
  cache-hit rate — and a rate left unset means "same as input", not "free";
* a restart adds to the counters rather than starting at zero, while a price given on the command line beats the
  restored one, since the person typing it is the one looking at the answer now;
* the file is written with the same numbers `/metrics` just returned, not a snapshot from before the request.

The counters live in RAM (`Service.totals`) and the file is a mirror; the tests watch both.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer
from serve.totals import totals_load_file

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve" / "chat_template.jinja"


class TotalsFile(unittest.TestCase):
    """The file itself: what a restart remembers, and what it refuses to remember."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "basalt.totals.json")

    def service(self, **cost):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "Hi.", max_context=4096), tok, ChatTemplate.from_file(TEMPLATE))
        svc.totals_path = self.path
        for k, v in cost.items():
            setattr(svc, f"cost_{k}", v)
        return svc

    def test_a_first_start_has_nothing_to_read(self):
        self.assertEqual(totals_load_file(self.path), {})
        self.service(input_per_million=0)                      # no file, no crash

    def test_a_broken_or_foreign_file_is_a_first_start_too(self):
        for body in ("", "not json", "[]", "3", "null"):
            with self.subTest(body=body):
                Path(self.path).write_text(body, encoding="utf-8")
                self.assertEqual(totals_load_file(self.path), {})

    def test_counts_add_and_the_window_moves_back_to_the_earlier_start(self):
        Path(self.path).write_text(json.dumps({"since": 1000, "requests": 4, "prompt": 900, "reused": 300,
                                               "written": 120, "prompt_ms": 5.0, "decode_ms": 6.0,
                                               "cost_input_per_million": 1.25}), encoding="utf-8")
        svc = self.service(input_per_million=0)
        svc.totals = {"prompt": 10, "reused": 0, "written": 1, "prompt_ms": 0.0, "decode_ms": 0.0}
        svc.started_at, svc.requests_done = 2000, 1
        svc.load_totals()
        self.assertEqual((svc.requests_done, svc.totals["prompt"], svc.totals["reused"]), (5, 910, 300))
        self.assertEqual(svc.started_at, 1000, "the 'counting since' date must cover what the file remembers")
        self.assertEqual(svc.cost_input_per_million, 1.25, "a price set earlier survives a restart")

    def test_a_price_named_on_the_command_line_beats_the_file(self):
        Path(self.path).write_text(json.dumps({"requests": 1, "cost_input_per_million": 1.25}), encoding="utf-8")
        svc = self.service(input_per_million=0)
        svc.load_totals(pricing_cli={"cost_in"})
        self.assertEqual(svc.cost_input_per_million, 0, "--cost-in 0 was typed; the file does not overrule it")

    def test_a_file_full_of_junk_cannot_spoil_a_start(self):
        Path(self.path).write_text(json.dumps({"requests": "many", "prompt": None, "reused": float("nan"),
                                               "written": True, "since": "yesterday"}), encoding="utf-8")
        svc = self.service(input_per_million=0)
        svc.totals = {"prompt": 10, "reused": 1, "written": 2, "prompt_ms": 0.0, "decode_ms": 0.0}
        svc.started_at, svc.requests_done = 2000, 1
        svc.load_totals()
        self.assertEqual((svc.requests_done, svc.totals["prompt"], svc.totals["reused"], svc.totals["written"]),
                         (1, 10, 1, 2), "none of those are numbers, so none of them are added")
        self.assertEqual(svc.started_at, 2000)

    def test_the_file_written_after_a_request_matches_what_the_server_reported(self):
        svc = self.service(input_per_million=1.0, output_per_million=2.0)
        svc.totals = {"prompt": 1000, "reused": 400, "written": 500, "prompt_ms": 1.0, "decode_ms": 2.0}
        svc.requests_done, svc.started_at = 3, 1000
        with svc.status_lock:
            svc._save_totals()
        saved = totals_load_file(self.path)
        self.assertEqual((saved["requests"], saved["prompt"], saved["reused"]), (3, 1000, 400))
        self.assertEqual(saved["cost_usd"], round((600 * 1.0 + 400 * 1.0 + 500 * 2.0) / 1e6, 4))
        self.assertEqual(list(x for x in os.listdir(self.dir.name) if x.endswith(".tmp")), [],
                         "the write is atomic: no temp file is left behind")

    def test_one_failed_write_warns_once(self):
        svc = self.service(input_per_million=1.0)
        svc.totals_path = os.path.join(self.dir.name, "no-such-directory", "t.json")
        for _ in range(3):
            with svc.status_lock:
                svc._save_totals()
        self.assertTrue(svc._totals_broken, "a directory that will not take the file is not going to change its mind")


class Cost(unittest.TestCase):
    """The arithmetic, which is the part a reader cannot check from the /metrics figure alone."""

    def counts(self, prompt=1000, reused=400, written=500):
        return {"prompt": prompt, "reused": reused, "written": written}

    def test_unset_cache_rates_are_the_input_rate_not_zero(self):
        from serve.totals import totals_with_cost
        t = totals_with_cost(self.counts(), 1.0, 2.0)
        self.assertEqual(t["cost_cache_write_per_million"], 1.0)
        self.assertEqual(t["cost_cache_hit_per_million"], 1.0)
        self.assertEqual(t["cost_usd"], round((600 + 400 + 1000) / 1e6, 4))

    def test_a_prompt_is_billed_twice_at_two_different_rates(self):
        from serve.totals import totals_with_cost
        t = totals_with_cost(self.counts(), 1.0, 2.0, cache_write_per_million=3.0, cache_hit_per_million=0.5)
        self.assertEqual(t["cost_usd"], round((600 * 3.0 + 400 * 0.5 + 500 * 2.0) / 1e6, 4))

    def test_no_prices_no_cost_but_the_fields_are_still_there(self):
        from serve.totals import totals_with_cost
        t = totals_with_cost(self.counts(), 0, 0)
        self.assertEqual(t["cost_usd"], 0.0)
        self.assertEqual({k for k in t if k.startswith("cost")},
                         {"cost_usd", "cost_input_per_million", "cost_output_per_million",
                          "cost_cache_write_per_million", "cost_cache_hit_per_million"},
                         "the page reads these unconditionally; they must exist at zero, not be absent")

    def test_a_saved_prompt_is_never_billed_more_than_the_prompt(self):
        """`reused` counts lookups across a multi-pass request and can exceed one pass's prompt."""
        from serve.totals import totals_cost
        self.assertEqual(totals_cost(self.counts(prompt=100, reused=900), 1.0, 0.0), 100 / 1e6)


class ThroughHttp(unittest.TestCase):
    """The two controls, over the real handler: the guards every other control uses, and what they answer."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "basalt.totals.json")
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "Hello.", max_context=4096), tok, ChatTemplate.from_file(TEMPLATE))
        self.svc.totals_path = self.path
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, payload, **headers):
        h = {"Content-Type": "application/json", **headers}
        r = urllib.request.Request(self.base + path, data=json.dumps(payload).encode(), headers=h, method="POST")
        try:
            with urllib.request.urlopen(r, timeout=20) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def metrics(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=20) as r:
            return json.loads(r.read())

    # ------------------------------------------------------------------ what /metrics says
    def test_the_counters_are_reported_with_their_price(self):
        t = self.metrics()["totals"]
        self.assertEqual(t["cost_usd"], 0.0)
        self.assertEqual((t["cost_input_per_million"], t["cost_output_per_million"]), (0, 0))

    def test_one_request_moves_the_counters_and_the_file_together(self):
        body = {"model": "basalt", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}
        r = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        urllib.request.urlopen(r, timeout=30).read()
        t = self.metrics()["totals"]
        self.assertEqual(t["requests"], 1)
        self.assertGreater(t["prompt"], 0)
        saved = totals_load_file(self.path)
        self.assertEqual(saved["requests"], 1, "the file kept up with what the endpoint reported")
        self.assertEqual(saved["prompt"], t["prompt"])

    # -------------------------------------------------------------------------------- /api/pricing
    def test_pricing_changes_the_figure_the_page_shows(self):
        code, body = self.post("/api/pricing", {"cost_input_per_million": 1.0, "cost_output_per_million": 2.0})
        self.assertEqual((code, body["status"], sorted(body["changed"])),
                         (200, "ok", ["cost_input_per_million", "cost_output_per_million"]))
        self.assertEqual(self.metrics()["totals"]["cost_input_per_million"], 1.0)
        code, body = self.post("/api/pricing", {"cost_input_per_million": None})
        self.assertEqual(code, 200, "null clears a rate; a model that costs nothing should be free to say so")
        self.assertEqual(self.metrics()["totals"]["cost_input_per_million"], 0)

    def test_a_price_is_a_number_or_null(self):
        for bad in ("a", -1, True, [1], {"a": 1}, float("nan"), float("inf")):
            with self.subTest(bad=str(bad)):
                code, body = self.post("/api/pricing", {"cost_input_per_million": bad})
                self.assertEqual(code, 400, f"{bad!r} was accepted as a price")
                self.assertIn("cost_input_per_million", body["error"]["message"])

    def test_pricing_is_a_control_so_a_form_and_a_foreign_page_are_both_refused(self):
        r = urllib.request.Request(self.base + "/api/pricing", data=b"cost_input_per_million=1",
                                   headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
        try:
            code = urllib.request.urlopen(r, timeout=20).status
        except urllib.error.HTTPError as e:
            code = e.code
        self.assertEqual(code, 415, "every control here wants application/json")
        self.assertEqual(self.post("/api/pricing", {"cost_input_per_million": 1},
                                   Origin="https://evil.example", **{"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.metrics()["totals"]["cost_input_per_million"], 0, "and nothing was changed")

    # --------------------------------------------------------------------------- /api/totals-reset
    def test_reset_needs_a_file_it_can_close(self):
        self.svc.totals_path = None
        code, body = self.post("/api/totals-reset", {})
        self.assertEqual(code, 400)
        self.assertIn("no totals file", body["error"]["message"])

    def test_reset_closes_the_window_and_keeps_the_previous_one(self):
        Path(self.path).write_text(json.dumps({"requests": 7, "prompt": 100}), encoding="utf-8")
        self.svc.totals = {"prompt": 100, "reused": 10, "written": 20, "prompt_ms": 1.0, "decode_ms": 2.0}
        self.svc.requests_done = 7
        code, body = self.post("/api/totals-reset", {})
        self.assertEqual(code, 200)
        # basalt.totals.json -> basalt.totals.prev.json: the old window keeps a name next to the new one
        self.assertEqual(body["previous"], self.path[: -len(".json")] + ".prev.json", body)
        self.assertTrue(os.path.isfile(body["previous"]), "a costing window is closed, not thrown away")
        t = self.metrics()["totals"]
        self.assertEqual((t["requests"], t["prompt"], t["reused"], t["written"]), (0, 0, 0, 0))
        self.assertAlmostEqual(t["cost_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
