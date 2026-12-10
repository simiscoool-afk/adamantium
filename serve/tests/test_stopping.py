"""Once shutdown has begun, a request still in flight does not start the engine again."""
import json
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

from serve.engine.errors import EngineDied
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_lifecycle import ResidentEngine
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


class Stopping(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ResidentEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_a_stopped_server_does_not_restart_the_engine(self):
        self.svc.load()
        self.assertEqual(self.engine.starts, 1)
        self.svc.stop()
        self.engine.close()                              # what shutdown does next
        with self.assertRaises(EngineDied):
            self.svc.load()
        with self.assertRaises(EngineDied):
            self.svc.ensure_loaded()
        self.assertEqual(self.engine.starts, 1)

    def test_a_request_after_stop_is_a_503(self):
        self.svc.load()
        self.svc.stop()
        self.engine.close()
        req = urllib.request.Request(self.base + "/v1/chat/completions", method="POST",
                                     data=json.dumps({"model": "basalt", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(req, timeout=10)
        with caught.exception:
            self.assertEqual(caught.exception.code, 503)
        self.assertEqual(self.engine.starts, 1)

    @unittest.skipIf(os.name == "nt", "signals between processes")
    def test_a_second_term_does_not_cut_the_stop_short(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        p = subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine", "--port", str(port)], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in p.stdout:
                if "[server] ready" in line:
                    break
            time.sleep(1)                               # the handler goes in just after this line
            p.send_signal(signal.SIGTERM)
            p.send_signal(signal.SIGTERM)
            out, _ = p.communicate(timeout=30)
        finally:
            p.kill()
        self.assertEqual(p.returncode, 0, out)
        self.assertIn("[server] stopped", out)
        self.assertNotIn("Traceback", out)

    @unittest.skipIf(os.name == "nt", "signals between processes")
    def test_a_term_while_starting_up_finishes_the_stop(self):
        """A stop asked for before the wait loop still runs `shutdown()` rather than dying where it stands.

        The handlers went in tens of lines above the block that catches their `KeyboardInterrupt`, so a *first*
        `SIGTERM` landing in that stretch - after `[server] ready`, while the addresses are being printed - meets
        nothing: the process leaves by signal, `shutdown()` never runs, and the engine keeps the cards.

        The window is timed by the child, not by luck. `lan_addresses()` is the call that runs between that line and
        the block, so the child's copy holds there for a moment: the press lands in the window on a loaded machine and
        on an idle one alike, instead of only where the address lookup happens to be slow. `--host 0.0.0.0` is what
        makes the server call it at all.
        """
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as td:
            # sitecustomize is imported at interpreter start, so it is in place before main() reaches the call
            with open(os.path.join(td, "sitecustomize.py"), "w", encoding="utf-8") as f:
                f.write("import time\n"
                        "import serve.server as _s\n"
                        "_addresses = _s.lan_addresses\n"
                        "def _hold_there():\n"
                        "    time.sleep(0.5)                     # the stop's window, held open on purpose\n"
                        "    return _addresses()\n"
                        "_s.lan_addresses = _hold_there\n")
            env = dict(os.environ, PYTHONPATH=td + os.pathsep + str(ROOT))
            p = subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine", "--host", "0.0.0.0",
                                  "--port", str(port)], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
            try:
                for line in p.stdout:
                    if "[server] ready" in line:
                        break
                p.send_signal(signal.SIGTERM)           # one press: a 0.5 s window cannot be missed
                out, _ = p.communicate(timeout=30)
            finally:
                p.kill()
        self.assertEqual(p.returncode, 0, out[-700:])
        self.assertIn("[server] stopping", out,
                      "the press never reached the block that runs the stop, so nothing began to close")
        self.assertIn("[server] stopped", out, "the stop was abandoned, so the engine never got its goodbye")
        self.assertNotIn("Traceback", out)

    def stop_under_ctrl_c(self, first, repeats: int = 25) -> tuple[int, str]:
        """Start the mock server, ask for a stop with `first`, then press Ctrl+C `repeats` times while it works.

        A reply or a load is not needed: the burst starts the instant the stop is asked for, so it covers
        whatever the stop does first, and 25 signals every 2 ms outlast a stop that takes milliseconds.
        """
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        p = subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine", "--port", str(port)], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in p.stdout:
                if "[server] ready" in line:
                    break
            time.sleep(1)                               # the handler goes in just after this line
            p.send_signal(first)
            for _ in range(repeats):                    # the operator, invited to force it, presses again
                try:
                    p.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    break
                time.sleep(0.002)
            out, _ = p.communicate(timeout=30)
        finally:
            p.kill()
        return p.returncode, out

    @unittest.skipIf(os.name == "nt", "signals between processes")
    def test_a_ctrl_c_during_a_stop_does_not_abandon_it(self):
        """A stop already begun has to finish, whatever arrives while it runs.

        Ctrl+C shares the handler and the claim with a service stop, so a press after the first cannot raise: it
        sets `forced` and returns. What the burst must not do is abandon the stop - every wait and every closer in
        it has to run, and the process has to leave 0 with its goodbye printed rather than by a signal. The escape
        this test used to blame on a second press is a start-up one, and it has its own test below.
        """
        rc, out = self.stop_under_ctrl_c(signal.SIGTERM)
        self.assertEqual(rc, 0, out[-500:])
        self.assertIn("[server] stopped", out, "the stop was abandoned, so the engine never got its goodbye")
        self.assertNotIn("Traceback", out)

    @unittest.skipIf(os.name == "nt", "signals between processes")
    def test_repeated_ctrl_c_leaves_the_way_the_stop_asked(self):
        """The same, entered by Ctrl+C rather than a service stop.

        The first press takes the claim in the handler, exactly as a service stop does, so the presses after it
        shorten the stop rather than raising. Read with the test above, the shape of a stop does not depend on
        which of the signals asked for it.
        """
        rc, out = self.stop_under_ctrl_c(signal.SIGINT)
        self.assertEqual(rc, 0, out[-500:])
        self.assertIn("[server] stopped", out)
        self.assertNotIn("Traceback", out)

    def test_shutdown_stops_the_service_first(self):
        source = (ROOT / "serve/server.py").read_text()
        closers = source[source.index("closers = ["):]
        self.assertLess(closers.index("router.stop"), closers.index("s.engine"))

    def test_the_server_starts_a_tailer_it_can_stop(self):
        """`build_model` must start the log tail through `start_tail` and hand the pair to the Service: the plain
        `Thread(target=tail_file, ...).start()` it replaced left the stop flag with nowhere to go, which is the half of
        #73's parameter that a test on `tail_file` itself cannot see. A source check because the stop path needs a real
        `main()` run - `run_main` aborts at the port probe, long before `build_model`."""
        source = (ROOT / "serve/server.py").read_text()
        body = source[source.index("def build_model("):source.index("def check_models(")]
        self.assertIn('start_tail(logs, cfg["log"])', body)
        self.assertIn("svc.log_tail = log_tail", body, "the pair never reaches the Service shutdown() walks")
        self.assertLess(body.index("start_tail(logs"), body.index("svc.log_tail = log_tail"),
                        "the Service is handed the tail before it exists")

    def test_stop_tails_ends_every_tail_and_keeps_its_last_lines(self):
        """The stop path's behaviour, tested rather than inspected: two tailers end, each having delivered the last
        line its engine wrote."""
        from serve.server import stop_tails
        from serve.util.logbuf import LogBuffer, start_tail

        class Held:                       # anything with the one attribute stop_tails reads
            def __init__(self, tail):
                self.log_tail = tail

        with tempfile.TemporaryDirectory() as d:
            files, bufs, tails = [], [], []
            for n in ("a", "b"):
                f = Path(d) / f"{n}.log"
                f.write_text("", encoding="utf-8")
                files.append(f)
                bufs.append(LogBuffer())
                tails.append(start_tail(bufs[-1], str(f), poll_s=0.02))
            for f, msg in zip(files, ("first engine ended", "second engine ended")):
                with open(f, "a", encoding="utf-8") as fh:
                    fh.write(msg + "\n")                      # the line a closing engine leaves in its log
            stuck = stop_tails([Held(t) for t in tails])
            self.assertEqual(stuck, 0, "a tailer outlived the stop")
            self.assertEqual([x["msg"] for x in bufs[0].since(0)[0]], ["first engine ended"])
            self.assertEqual([x["msg"] for x in bufs[1].since(0)[0]], ["second engine ended"])

    def test_stop_tails_counts_a_tailer_that_will_not_end(self):
        """The return value is what lets the stop report instead of hang, and a model with no log file must not count
        as a stuck tail: --mock-engine and the no-log path build no tail at all."""
        from serve.server import stop_tails

        class Held:
            def __init__(self, tail):
                self.log_tail = tail

        said = []
        def refusing(stop, th, timeout=2.0):
            said.append(stop)
            return False

        woke = threading.Event()
        self.addCleanup(woke.set)
        busy = threading.Thread(target=woke.wait, daemon=True)
        busy.start()
        stop = threading.Event()
        stuck = stop_tails([Held((stop, busy)), Held(None), Held((stop, busy))], stop=refusing)
        self.assertEqual(stuck, 2)
        self.assertEqual(said, [stop, stop], "the service without a tail was asked to stop one, or the pair was not passed through")

    def test_shutdown_stops_the_tails_after_the_closers(self):
        """Order is the substance and the stop path is a closure inside `main()`, so this one is a source check:
        the tails must go after the closers, because the engines write their goodbye as they close."""
        source = (ROOT / "serve/server.py").read_text()
        body = source[source.index("    def shutdown():"):]
        cut = body.find("\n    def announcer(")                 # the next nested def is not part of the stop path
        if cut != -1:
            body = body[:cut]
        self.assertIn("stop_tails(services)", body, "shutdown() never stops the log tails")
        self.assertGreater(body.index("stop_tails(services)"), body.index("for close in filter(None, closers)"),
                           "the tails are stopped before the engines close, so their last lines are lost")


if __name__ == "__main__":
    unittest.main()
