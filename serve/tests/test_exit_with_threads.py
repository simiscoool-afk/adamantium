"""`serve.util.threads.leave()`: an exit that keeps what the threads a stop left running had still to say.

An orderly stop returns while daemons of its own process are alive - the engine's log pump, a load the closers just
ended, the parked-model guard. Two things can happen then, and which one happens is a scheduling accident: the
interpreter finalises and the thread's last lines are never written, or the thread holds stdout's lock at the
instant of the shutdown flush and CPython aborts (`Fatal Python error: _enter_buffered_busy`), which turns a clean
stop into exit -6. `leave()` waits for the threads, and only skips finalisation for the one that will not come.
"""
from __future__ import annotations

import json
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# A daemon that writes after the main thread has finished - what the engine's pump looks like at a stop - and an
# atexit handler that says whether the interpreter got to shut down the way it normally does.
LATE = """
import atexit, sys, threading, time
from serve.util.threads import leave
atexit.register(lambda: print("[atexit] finalised", flush=True))
def tail():
    time.sleep(0.05)
    print("[eng] the engine's reason for ending", flush=True)
threading.Thread(target=tail, daemon=True, name="pump").start()
print("[server] stopped", flush=True)
leave(%s)
"""

# One that is never going to finish: a thread waiting on a pipe nobody reads.
STUCK = """
import atexit, sys, threading, time
from serve.util.threads import leave
atexit.register(lambda: print("[atexit] finalised", flush=True))
def chatter():
    while True:
        print("[eng] still here", flush=True)
        time.sleep(0.01)
threading.Thread(target=chatter, daemon=True, name="tail").start()
leave(%s, limit=0.5)
"""

# The server's own process, asked what finalisation would have to do for it.
LOGGING = """
import atexit, json, logging, sys
from serve import server  # noqa: F401  (the production import graph is the thing under test)
named = sorted(n for n, x in logging.Logger.manager.loggerDict.items()
               if isinstance(x, logging.Logger) and x.handlers)
print(json.dumps({"root": [type(h).__name__ for h in logging.getLogger().handlers],
                  "named": named, "atexit": atexit._ncallbacks()}), flush=True)
sys.exit(%s)
"""

# The stop already asked for, interrupted on its way out: a SIGINT timed to land inside `leave()`'s wait.
INTERRUPTED = """
import os, signal, sys, threading, time
from serve.util.threads import leave
def chatter():
    time.sleep(30)
threading.Thread(target=chatter, daemon=True, name="tail").start()
signal.signal(signal.SIGALRM, lambda *a: os.kill(os.getpid(), signal.SIGINT))
signal.setitimer(signal.ITIMER_REAL, 0.1)         # it arrives while leave() waits for `chatter`
print("[server] stopped", flush=True)
leave(%s, limit=5.0)
"""


class LeaveWithThreads(unittest.TestCase):
    def run_script(self, body: str, rc: int = 0, within: float = 30.0) -> tuple[str, int]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "leave_me.py"
        script.write_text(body % rc, encoding="utf-8")
        proc = subprocess.Popen([sys.executable, str(script)], cwd=str(ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})
        try:
            return proc.communicate(timeout=within)[0], proc.returncode
        except subprocess.TimeoutExpired:
            proc.kill()
            self.fail(f"the process did not leave within {within:g} s")

    def test_a_thread_that_is_only_a_moment_behind_is_heard(self):
        out, rc = self.run_script(LATE)
        self.assertEqual(rc, 0, out[-300:])
        self.assertIn("[eng] the engine's reason for ending", out,
                      "the exit left while the pump still had a line in it")
        self.assertIn("[atexit] finalised", out, "nothing was left running: this is an ordinary exit")

    def test_the_exit_code_reaches_the_parent(self):
        _, rc = self.run_script(LATE, rc=3)
        self.assertEqual(rc, 3)

    def test_a_thread_that_never_ends_does_not_hold_the_door(self):
        t0 = time.monotonic()
        out, rc = self.run_script(STUCK, rc=0)
        self.assertLess(time.monotonic() - t0, 20, "one stuck thread turned the stop into a hang")
        self.assertEqual(rc, 0, out[-300:])                       # not -6: it left, it did not abort
        self.assertNotIn("[atexit] finalised", out,
                         "a thread was still talking; finalising is what aborts, so it is skipped")

    def test_the_bound_is_short_enough_to_be_part_of_a_stop(self):
        from serve.util.threads import JOIN_S
        self.assertLessEqual(JOIN_S, 1.0,
                             "a real server always has threads that outlive the stop on purpose, and this bound is "
                             "the seconds a stop takes because of them")

    @unittest.skipUnless(hasattr(signal, "SIGALRM"), "no SIGALRM on this platform")
    def test_the_exit_survives_a_ctrl_c_that_lands_during_its_wait(self):
        """A second Ctrl+C during `leave()`'s wait must end the wait, not print a traceback over the stop.

        Self-inflicted SIGINT, timed to land inside the join: measured to interrupt `thread.join(timeout)` in 0.40 s.
        Without a guard the script dies with a traceback and the interpreter's own exit code; with one the process
        leaves the way the stop asked it to."""
        out, rc = self.run_script(INTERRUPTED)
        self.assertNotIn("Traceback", out, out[-300:])
        self.assertEqual(rc, 0, out[-300:])
        self.assertIn("[server] stopped", out)

    def test_the_server_process_keeps_nothing_for_finalisation_to_flush(self):
        """The premise under leaving without finalisation, measured in the process it is about.

        `logging.shutdown` is the one atexit callback the server's process registers - the stdlib adds it when
        `logging` is first imported - and what it does is flush the logging handlers. The server creates none, so the
        only handler is the stdlib's last-resort one on stderr, the stream `leave()` flushes itself. It has to be
        measured in a subprocess: pytest puts its own handlers on the root logger of the process that runs tests.
        The day serve grows a FileHandler or a socket handler this fails, and the answer is to flush the handlers in
        `leave()` rather than to delete the test - those bytes would otherwise die with the skipped finalisation."""
        out, rc = self.run_script(LOGGING)
        self.assertEqual(rc, 0, out[-200:])
        seen = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(seen["root"], [], "the root logger gained a handler: leave() has to flush it")
        self.assertEqual(seen["named"], [], f"loggers with their own handlers: {seen['named']}")
        self.assertEqual(seen["atexit"], 1, "the server's process gained another atexit callback, and leave() "
                                            "skips them all whenever a thread is stuck")


if __name__ == "__main__":
    unittest.main()
