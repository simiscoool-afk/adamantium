"""A stop that ends the engine under its own start says so; it does not die on a None.

Shutdown closes every engine on the main thread, while a start that is still waiting for READY runs on the router's
worker thread. `close()` ends that very process and then clears `self.proc`, and the start path reads `self.proc`
again on its way to naming the failure - `.kill()`, `.wait()`, `.returncode` - so the load raises
`'NoneType' object has no attribute ...` instead of the truth. The router prints that as `<model> did not load`,
after the server has already printed `stopped`, and the thread that printed it can be killed inside that print by
the interpreter that is shutting down: that is main's red `test_stop_during_load` (exit -6, `Fatal Python error:
_enter_buffered_busy ... possibly due to daemon threads`). Neither test here needs signal timing or a model.
"""
from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import process
from serve.engine.errors import EngineStartError
from serve.engine.process import ProcessEngine

# Answers nothing and never comes up: it prints one INFO line, holds stdout open and stays alive until it is ended,
# which is exactly where a stop that lands during a load finds the engine.
HANGING = """
import time
print("INFO engine=fake", flush=True)
time.sleep(120)
"""


class CloseDuringAStart(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        fake = Path(self.tmp.name) / "fake_engine.py"
        fake.write_text(HANGING, encoding="utf-8")
        fake.chmod(0o700)
        self.procs: list[subprocess.Popen] = []
        real = subprocess.Popen

        def popen(cmd, **kw):
            self.procs.append(real([sys.executable, str(fake), *cmd[1:]], **kw))
            return self.procs[-1]

        patch = mock.patch.object(process.subprocess, "Popen", popen)
        patch.start()
        self.addCleanup(patch.stop)

    def started(self, engine: ProcessEngine) -> None:
        """The process exists: its start is now waiting for READY, the window a stop arrives in."""
        deadline = time.time() + 30
        while time.time() < deadline:
            if engine.proc is not None:
                return
            time.sleep(0.02)
        self.fail("the fake engine never started")

    def test_a_stop_under_a_start_that_never_reached_ready_is_a_load_error_not_a_none(self):
        engine = ProcessEngine("basalt", [], lazy=True)
        box: dict = {}

        def start():
            try:
                engine.restart(tries=1)         # what Service.load() does, on the router's thread
            except BaseException as e:          # noqa: BLE001 - what the load raises is the thing under test
                box["error"] = e

        t = threading.Thread(target=start, name="router")
        t.start()
        self.started(engine)
        # shutdown()'s close() ends the process and clears `self.proc`, and the start races those two steps; this is
        # the order it loses in - the attribute is gone, and the end of the process is what wakes the READY wait.
        proc = engine.proc
        engine.proc = None
        proc.terminate()
        t.join(60)
        self.assertFalse(t.is_alive(), "the start outlived the engine it was waiting for")
        self.assertIsInstance(box.get("error"), EngineStartError,
                              f"the load said {box.get('error')!r}; the stop's close turned it into "
                              f"a read of a process that is already gone")

    def test_a_close_does_not_read_self_proc_after_another_close_cleared_it(self):
        """Two closes on one engine: the one still waiting for the process to exit must not read `self.proc` again.

        The second close's last act is `self.proc = None` - a concurrent one is all it takes, and shutdown has
        several threads that can close (an idle unload, a restart, the drain). So the first close's remaining work
        - the QUIT wait, the terminate, the `finally` that closes its pipes - has to be on the process it was
        given, not on the attribute another thread can clear mid-flight.
        """
        engine = ProcessEngine("basalt", [], lazy=True)
        engine.quit_s = 5.0
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.return_value = None           # it never exits on its own: both closes are still in it
        first, cleared = threading.Event(), threading.Event()
        box: dict = {}

        def wait(timeout=None, **kw):
            if threading.current_thread() is closer:      # the first close parks in its QUIT wait
                first.set()
                self.assertTrue(cleared.wait(10), "the second close never ran")
            return 0

        proc.wait.side_effect = wait
        engine.proc = proc

        def close():
            try:
                engine.close()
            except BaseException as e:          # noqa: BLE001
                box["error"] = e

        closer = threading.Thread(target=close, name="idle-unload")
        closer.start()
        self.assertTrue(first.wait(10), "close() never waited for the engine to exit")
        engine.proc = None                      # the other close's finally, at process.py:1629
        cleared.set()
        closer.join(30)
        self.assertFalse(closer.is_alive(), "close() is stuck")
        self.assertNotIsInstance(box.get("error"), AttributeError,
                                 f"the first close ended on {box.get('error')!r}: it read self.proc after "
                                 f"another close cleared it")
        self.assertIsNone(box.get("error"), f"close() raised {box.get('error')!r}")


    def test_a_close_ends_the_log_and_the_pump_it_was_given(self):
        """The same race, on the two things that belong to a process rather than to an engine.

        A restart replaces `proc`, `pump` and `log` together (the file's own words at `_pump`: "a restart replaces
        all three"). A close of the OLD process that finishes after that joins the new engine's pump thread and
        closes the log handle its lines are being written to - after which the pump dies on a closed file and the new
        engine stops being read, which reads as an engine that said nothing."""
        engine = ProcessEngine("basalt", [], lazy=True)
        engine.quit_s = 5.0
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        first, cleared = threading.Event(), threading.Event()
        closer_log, newer_log = io.StringIO(), io.StringIO()
        box: dict = {}

        proc.poll.side_effect = lambda: 0 if cleared.is_set() else None      # it exits while the close is parked
        proc.wait.side_effect = lambda timeout=None, **kw: (
            (first.set(), cleared.wait(10), 0) if threading.current_thread() is closer else 0)
        engine.proc, engine.log, engine.pump = proc, closer_log, None

        def close():
            try:
                engine.close()
            except BaseException as e:          # noqa: BLE001
                box["error"] = e

        closer = threading.Thread(target=close, name="idle-unload")
        closer.start()
        self.assertTrue(first.wait(10), "close() never waited for the engine to exit")
        engine.proc, engine.log, engine.pump = mock.Mock(), newer_log, None     # restart(): a new engine, all three
        cleared.set()
        closer.join(30)
        self.assertFalse(closer.is_alive(), "close() is stuck")
        self.assertIsNone(box.get("error"), f"close() raised {box.get('error')!r}")
        self.assertFalse(newer_log.closed, "close() closed the log handle of the engine that had already replaced "
                                           "the one it was asked to end")
        self.assertTrue(closer_log.closed, "its own log handle was left open: the cleanup did not finish")


if __name__ == "__main__":
    unittest.main()
