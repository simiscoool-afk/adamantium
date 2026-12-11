"""A stop lets the replies that are already running finish, and refuses everything after that point.

`shutdown()` used to go straight to the closers: the engine got `QUIT` while it was mid-answer, and the client read
a truncated reply - which looks like the engine failing on that prompt, not like an operator stopping the server.
The drain separates the two halves of a stop: nothing new starts and queued requests are told, while the ones
holding a slot get a bounded window to end."""
from __future__ import annotations

import json
import io
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.engine import modelfile  # noqa: F401  (importing it puts tools/ on sys.path)
from model_file import ModelWriter  # noqa: E402
from tokenizer import BYTE_TO_UNICODE  # noqa: E402
from serve.engine.errors import EngineDied
from serve.router import FAILED, GRANTED, Router, Turn
from serve import server as server_module

ROOT = Path(__file__).resolve().parents[2]
CRLF = b"\r\n"

# An engine that is up and answers, slowly: the answer is 4 s old when a stop arrives a second after the request.
FAKE = """
import json, os, sys, time
if "--gpu-plan" in sys.argv:
    print(json.dumps({"devices": "0", "cards": [{"smi": 0}]}))
    raise SystemExit(0)
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith(("GEN", "BGEN")):
        for _ in range(3):                     # a reply that takes ~3 s: id 65 is "A"
            time.sleep(1.0)
            print("T 65", flush=True)
        print("DONE 3 3 20 40 stop", flush=True)
"""


TOKENIZER = {"vocab.json": json.dumps({**{BYTE_TO_UNICODE[b]: b for b in range(256)},
                                       BYTE_TO_UNICODE[97] + BYTE_TO_UNICODE[98]: 256}).encode(),
             "merges.txt": (BYTE_TO_UNICODE[97] + " " + BYTE_TO_UNICODE[98]).encode(),
             "token_type.json": b"[1]", "chat_template.jinja": b"{{ messages }}"}


class FakeService:
    """Enough of a Service for the queue: it is named by turns, and stopped once."""

    def __init__(self, name):
        self.name, self.stops, self.refusals = name, 0, 0

    def no_new_engine(self):
        self.refusals += 1        # what the drain asks of every service when the stop begins

    def stop(self):
        self.stops += 1


class Drain(unittest.TestCase):
    def setUp(self):
        self.svc = FakeService("one")
        self.router = Router([self.svc])

    def grant(self, holds=True):
        """A turn that has been granted a slot, which is what `running` counts."""
        turn = Turn(self.svc, holds=holds)
        with self.router.cv:
            turn.state = GRANTED
            if holds:
                self.router.running += 1
        return turn

    def test_an_idle_server_drains_at_once(self):
        t0 = time.monotonic()
        self.assertEqual(self.router.wait_for_drain(5.0), 0)
        self.assertLess(time.monotonic() - t0, 1.0, "nothing was running: there was nothing to wait for")

    def test_the_drain_waits_for_a_running_reply_and_notifies_when_it_leaves(self):
        turn = self.grant()
        self.assertEqual(self.router.wait_for_drain(0.3), 1, "the bound expired with the reply still running")
        self.assertEqual(self.svc.stops, 0, "draining is not stopping")
        threading.Timer(0.2, lambda: self.router.leave(turn)).start()
        t0 = time.monotonic()
        self.assertEqual(self.router.wait_for_drain(5.0), 0, "it woke when the reply left, not when the bound ran out")
        self.assertLess(time.monotonic() - t0, 1.0)

    def test_a_second_press_cuts_the_drain_short(self):
        """`abort` is the flag a second press sets: the drain stops waiting and reports -1, which is what makes the
        stop say `forced`. Read rather than thrown, so the press cannot land where the stop has no handler."""
        self.grant()
        forced = threading.Event()
        self.addCleanup(forced.set)
        threading.Timer(0.2, forced.set).start()
        t0 = time.monotonic()
        self.assertEqual(self.router.wait_for_drain(10.0, abort=forced), -1, "the second press went unnoticed")
        self.assertLess(time.monotonic() - t0, 2.0, "the wait ran on after the press")

    def test_a_running_reply_survives_the_drain_that_refuses_the_queued(self):
        """The invariant the whole change rests on: a stop turns new work away, it never cancels the running one."""
        running, queued = self.grant(), [Turn(self.svc, holds=False), Turn(self.svc, holds=False)]
        with self.router.cv:
            self.router.queue.extend(queued)
        self.router.begin_drain()
        self.assertEqual(self.router.running, 1, "the reply that holds a slot keeps it")
        self.assertEqual(list(self.router.queue), [], "the queue is emptied")
        for turn in queued:
            self.assertEqual(turn.state, FAILED)
            self.assertIsInstance(turn.error, EngineDied)
        self.router.leave(running)                       # and it can still finish normally afterwards
        self.assertEqual(self.router.running, 0)

    def test_stop_stops_the_services(self):
        self.router.stop()
        self.assertEqual(self.svc.stops, 1)
        self.assertTrue(self.router.stopping)

    def test_the_drain_refuses_a_new_engine_before_it_stops_anything(self):
        """The refusal travels with the first act, not the last: the drain then waits, and a load that hears only at
        the end of it has all that time to spawn an engine the closers have already passed."""
        self.router.begin_drain()
        self.assertEqual(self.svc.refusals, 1, "the drain refuses a new engine where it refuses new work")
        self.assertEqual(self.svc.stops, 0, "the replies it is waiting for are not stopped by asking this")

    def test_the_bound_is_a_constant_an_operator_can_reason_about(self):
        self.assertGreater(server_module.DRAIN_S, 0)
        self.assertLessEqual(server_module.DRAIN_S, 300, "a stop that takes minutes is a hang, not a drain")
        self.assertLessEqual(server_module.LOAD_END_S, 30,
                             "a load the stop ended has noticed by now or it is not coming back")

    def test_a_forced_stop_does_not_start_waiting_now(self):
        """A second Ctrl+C prints "forced: ending the replies that are running" - the load's wait has to believe it."""
        self.assertEqual(server_module.load_end_wait(0), server_module.LOAD_END_S)
        self.assertLess(server_module.load_end_wait(-1), server_module.LOAD_END_S,
                        "the operator said do not wait; the stop then waited anyway")
        self.assertGreater(server_module.load_end_wait(-1), 0.0, "a thread on its way out still gets its moment")


class LoadService:
    """A model whose load is in progress when the stop arrives.

    It ends only when the test says so and then fails the way a real load fails once shutdown's closers have ended
    its engine, so the swap is the one under test rather than an engine that is merely slow."""

    def __init__(self, name):
        self.name = self.model = name
        self.engine = None
        self.loading, self.load_kind, self.stops = False, "", 0
        self.refusals = 0
        self.entered, self.release = threading.Event(), threading.Event()

    def no_new_engine(self):
        self.refusals += 1        # recorded: this double has no engine to mark, the ask is what is under test

    def load(self):
        self.entered.set()
        self.release.wait(30)
        raise EngineDied("the engine's stream closed while its start waited for READY")

    def stop(self):
        self.stops += 1


class StopMidLoad(unittest.TestCase):
    """The other half of a stop: a load that has already started is not work the drain waits for.

    `running` counts replies, so the drain returns at once and the closers end an engine that a load on the router's
    thread is still reading. The stop now takes that thread with it: `join_worker` is the last step, so the load's
    own line lands before "[server] stopped" and no thread is left printing when the interpreter finalises."""

    def setUp(self):
        self.svc = LoadService("one")
        # Two models: with one, that model is always `current` and the router never swaps, so the load a stop races
        # only exists in a multi-model server - which is what the config the integration test starts has.
        self.router = Router([LoadService("two"), self.svc])
        self.out = io.StringIO()
        patch = mock.patch("sys.stdout", self.out)
        patch.start()
        self.addCleanup(patch.stop)

    def swapping(self):
        """The worker is inside this load: what a stop arriving now finds."""
        self.router.preload(self.svc)
        self.assertTrue(self.svc.entered.wait(10), "the swap never began")

    def said(self, fragment: str, within: float = 10.0) -> str:
        """The server's output once it has said `fragment`: a swap reports on its own thread."""
        deadline = time.monotonic() + within
        while time.monotonic() < deadline:
            out = self.out.getvalue()
            if fragment in out:
                return out
            time.sleep(0.05)
        self.fail(f"the swap never said {fragment!r}; it said: {self.out.getvalue()!r}")

    def test_the_stop_waits_for_the_load_it_cut_short(self):
        self.swapping()
        self.router.stop()
        self.assertFalse(self.router.join_worker(0.3), "the load is still running, and the stop knows it")
        self.svc.release.set()
        self.assertTrue(self.router.join_worker(10), "the worker outlived the load it was inside")
        self.assertFalse(self.router.worker.is_alive())

    def test_a_second_press_stops_waiting_for_the_load_it_cut_short(self):
        """`join_worker` reads the same flag the drain does, so the second press cuts this wait too - and it is
        read rather than thrown, because an interrupt landing here would skip everything after it, the engine's
        goodbye among them. `test_the_stop_waits_for_the_load_it_cut_short` is the case where nobody pressed twice."""
        self.swapping()
        self.router.stop()
        forced = threading.Event()
        self.addCleanup(forced.set)
        threading.Timer(0.2, forced.set).start()
        t0 = time.monotonic()
        self.assertTrue(self.router.join_worker(10, abort=forced), "the second press went unnoticed")
        self.assertLess(time.monotonic() - t0, 2.0, "the wait ran on after the press")
        self.svc.release.set()

    def test_a_load_the_stop_ends_is_not_reported_as_a_model_that_failed_to_load(self):
        self.swapping()
        self.router.stop()
        self.svc.release.set()
        self.assertTrue(self.router.join_worker(10))
        said = self.out.getvalue()
        self.assertIn("its load ended with the server", said)
        self.assertNotIn("did not load", said, "a stop that ends a load logs a stop, not a broken model")

    def test_a_failed_load_while_the_server_runs_still_says_it_did_not_load(self):
        """The old wording is right for every load that fails on its own; only a stopping server changes its mind.

        It waits for the line rather than joining the worker: the worker stays alive to take the next turn, and only
        `stopping` ends it - which is why a stop has to ask for that thread by name."""
        self.swapping()
        self.svc.release.set()
        self.assertIn("one did not load", self.said("did not load"))
        self.assertTrue(self.router.worker.is_alive(), "nothing stopped it: it is waiting for the next turn")

    def test_a_stop_with_no_load_running_waits_for_nobody(self):
        self.router.begin_drain()
        self.assertTrue(self.router.join_worker(0.2), "no load had begun: there is no thread to wait for")
        self.router.stop()

    def test_a_second_ctrl_c_ends_the_wait_instead_of_the_stop(self):
        """Ctrl+C is SIGINT and the handlers do not ignore it, so it can raise inside `thread.join()`.

        Measured: `join(timeout=10)` on a live daemon came back with KeyboardInterrupt in 0.40 s. Landing that in the
        stop's last wait would end the process there - no "[server] stopped", no goodbye to the engine - which is the
        failure the wait was added to prevent, so the interrupt ends the wait instead.
        """
        class Interrupted:
            @staticmethod
            def join(timeout=None):
                raise KeyboardInterrupt

        self.router.worker = Interrupted()
        self.assertTrue(self.router.join_worker(5),
                        "a forced stop stops waiting; it does not stop dying quietly")


class StopMidReply(unittest.TestCase):
    """A real server, a real engine subprocess, a reply in flight, and a SIGTERM between the two."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name)
        src, self.fake = d / "engine_src.py", d / "fake-engine.py"
        if os.name == "nt":
            src.write_text(FAKE)
            self.fake = d / "fake-engine.cmd"
            self.fake.write_text(f'@"{sys.executable}" "{src}" %*\r\n')
        else:
            self.fake.write_text("#!" + sys.executable + "\n" + FAKE)
            self.fake.chmod(0o700)
        model = d / "m.basalt"
        w = ModelWriter(str(model))
        w.add_bytes("meta", json.dumps({"name": "drain-test", "gguf_kv": {}}).encode())
        for n, b in TOKENIZER.items():
            w.add_bytes("tokenizer/" + n, b)
        w.close()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        (d / "config.json").write_text(json.dumps(
            {"version": 2, "server": {"host": "127.0.0.1", "port": self.port}, "engine": {},
             "models": [{"model": str(model), "alias": "one"}]}))
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "serve.server", "--engine-bin", str(self.fake), "--config", str(d / "config.json"),
             "--api-key", "test-key"],
            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env={**os.environ, "PYTHONPATH": str(ROOT), "HOME": str(d)})

    def wait_loaded(self):
        deadline = time.time() + 90
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.fail(f"the server exited before it loaded: {self.proc.stdout.read()[-400:]}")
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/health",
                                         headers={"Authorization": "Bearer test-key"})
            try:
                with urllib.request.urlopen(req, timeout=3) as r:
                    if json.load(r).get("loaded"):
                        return
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(0.2)
        self.fail("the model never loaded")

    def test_a_reply_in_flight_is_not_cut_short_by_a_stop(self):
        self.wait_loaded()
        got = {}

        def ask():
            body = json.dumps({"model": "one", "messages": [{"role": "user", "content": "hi"}],
                               "max_tokens": 16}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=body,
                                         headers={"Authorization": "Bearer test-key",
                                                  "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    got["code"], got["body"] = r.status, json.load(r)
            except Exception as e:                              # noqa: BLE001 - the point is what the client sees
                got["error"] = repr(e)

        th = threading.Thread(target=ask, daemon=True)
        th.start()
        time.sleep(1.5)                                         # the reply is being generated (it takes ~4 s)
        os.kill(self.proc.pid, signal.SIGTERM)
        th.join(120)
        out = self.proc.communicate(timeout=120)[0]
        self.assertIn("stopped", out, out[-400:])
        self.assertEqual(self.proc.returncode, 0, out[-400:])
        self.assertNotIn("error", got, f"the client never got its reply: {got.get('error')} :: {out[-300:]}")
        self.assertEqual(got["code"], 200, got)
        # The reply's tokens may be split between the answer and its thinking by the dialect, so count them rather
        # than compare a string: what matters is that all three arrived after the stop began.
        m = got["body"]["choices"][0]["message"]
        said = (m.get("content") or "") + (m.get("reasoning_content") or "")
        self.assertEqual(said.count("A"), 3, f"the stop cut the reply: {said!r} :: {out[-300:]}")
        # (finish_reason is not asserted: this fake never sends the end-of-turn token, so "length" is honest.)


if __name__ == "__main__":
    unittest.main()
