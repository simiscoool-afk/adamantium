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
from serve.engine.errors import EngineDied, EngineStartError
from serve.engine.process import ProcessEngine
from serve.router import Router
from serve.service import Service
from serve.util.text import ByteTokenizer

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
        self.fake = fake                           # a test may replace what it does (see dying_engine)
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

    # An engine that exits by itself before READY. Exit code 1 is not a crash (`engine_crashed` looks for the signals
    # the system uses), so `restart()` is allowed to try again - which is the behaviour these tests are about.
    DYING = 'import sys; print("INFO engine=fake", flush=True); sys.exit(1)\n'

    # The same failure, but the child does not die until a gate file appears: the parent decides when the start fails.
    # Without that handshake the window this test is about - a stop landing while the try is still inside __init__ -
    # depends on the parent being scheduled before a 60-line python child exits, and under `-n 4` that loses about a
    # run in four: the load reaches its retry wait, and the load-top check ends it 5 s later instead.
    DYING_AT_GATE = (
        "import pathlib, sys, time\n"
        "print(\"INFO engine=fake\", flush=True)\n"
        "gate = pathlib.Path({gate!r})\n"
        "while not gate.exists():\n"
        "    time.sleep(0.02)\n"
        "sys.exit(1)\n")

    def dying_engine(self, gate: bool = False) -> list:
        """Make the recorded fake exit by itself before READY, and hand back the list every spawn is appended to.

        `setUp` already patches `subprocess.Popen` - patches on that attribute are global, because `process.subprocess`
        *is* the module - so a second patch would wrap the first and run the hanging engine instead. Counting spawns
        rather than reading messages is the point: the claim is that no engine exists after the stop.
        """
        self.gate = Path(self.tmp.name) / "die-now"
        text = self.DYING_AT_GATE.format(gate=str(self.gate)) if gate else self.DYING
        self.fake.write_text(text, encoding="utf-8")
        return self.procs

    @staticmethod
    def load_and_report(engine: ProcessEngine, box: dict, tries: int = 3) -> None:
        """The load on the router's thread: what it raised is the thing under test, not how it was reported."""
        try:
            engine.restart(tries=tries)
        except BaseException as e:              # noqa: BLE001 - a load ends in the exception it raises
            box["error"] = e

    def test_a_stop_under_a_retrying_load_starts_no_second_engine_and_ends_it_now(self):
        """The gap #68 left, and the reason `RESTART_RETRY_S` (15 s) matters: it is longer than the 10 s a stop waits
        for a load, so a load between tries is still alive when shutdown() gives up on it. Its next act was
        `self.__init__(*self.spawn)` - a brand new engine, started after the server printed `stopped`, that nothing
        will ever close. On a box with one model per card that is a process holding the memory through the next start.

        The stop arrives while the first try is still waiting for a process that is about to exit, so the check on the
        way into the wait is the one that has to fire - and the load has to end now, not when the wait expires.
        """
        procs = self.dying_engine(gate=True)    # the child waits for this test to say "fail now"
        engine = ProcessEngine("basalt", [], lazy=True)
        engine.RESTART_RETRY_S = 5.0            # the class value is 15.0: same shape, quicker to observe
        box: dict = {}
        t = threading.Thread(target=lambda: self.load_and_report(engine, box), name="router")
        t.start()
        self.started(engine)                    # the process exists, so the try is waiting inside __init__
        svc = Service(engine, ByteTokenizer(), None, model_name="a.basalt")
        svc.stop()                              # what router.stop() does for every service...
        first = len(procs)
        self.gate.touch()                       # ...the start fails now, with the stop already set: the order the
        engine.close()                          # stop path actually produces
        t.join(2.0)                             # well before the 5.0 s wait would have ended
        self.assertFalse(t.is_alive(),
                         "the load sat out its retry wait instead of ending with the stop: with the real 15 s and a "
                         "10 s join bound, every such stop prints `a load is still running` and leaves it behind")
        self.assertEqual(len(procs), first, f"{len(procs) - first} engine(s) started after the stop closed the one it had")
        self.assertIsInstance(box.get("error"), EngineDied,
                              f"the load said {box.get('error')!r}: it should end as a stop, not as a model that "
                              f"failed to load")
        self.assertIn("the server is stopping", str(box.get("error")))

    def test_the_stop_reaches_the_engine_when_it_begins_not_after_its_drain(self):
        """A load between retry tries has to hear about the stop at its first act, not at its last.

        `Service.stop()` marks the engine, and it is right to; the order shutdown runs is what makes that too
        late. It is `router.begin_drain()` that says the stop has begun - it fails the queued turns and stops any
        new swap - and only after `wait_for_drain` has let the running replies finish does the first closer reach
        `router.stop()`, which is what calls `Service.stop()`. The drain bound and `RESTART_RETRY_S` are what turn
        that gap into a process: a load whose start died before READY sleeps out its retry wait (longer than the
        bound the stop gives a load), wakes to nothing having marked it, and spawns an engine into a server that
        has already printed `stopped`. Nothing is left to close that one.

        So the engines are marked by the same act that tells the queue, while the replies keep their drain:
        marking the service's own event here would end them mid-sentence instead.
        """
        procs = self.dying_engine(gate=True)        # the child waits for this test to say "fail now"
        engine = ProcessEngine("basalt", [], lazy=True)
        engine.RESTART_RETRY_S = 5.0                # the class value: same shape, and longer than the load bound
        box: dict = {}
        t = threading.Thread(target=lambda: self.load_and_report(engine, box), name="router")
        t.start()
        self.addCleanup(self.release, engine, t, self.gate)   # a run that fails here must not leave the retry to spawn
        self.started(engine)                        # the process exists, so the try is waiting inside __init__
        router = Router([Service(engine, ByteTokenizer(), None, model_name="a.basalt")])
        router.begin_drain()                        # the stop's first act, the one that answers queued turns 503
        first = len(procs)
        self.assertTrue(engine.stopping,
                        "the stop had begun - its queue was failed and its swaps refused - but nothing had told "
                        "the engine, which is the only reason a retried start asks")
        self.gate.touch()                           # the start fails now, with the stop already begun
        t.join(2.0)                                 # well before the 5 s retry wait would have ended
        self.assertFalse(t.is_alive(),
                         "the load sat out its retry wait through a stop that had already begun: every such stop "
                         "pays its whole bound for a load that gave up on the first try")
        self.assertEqual(len(procs), first, f"{len(procs) - first} engine(s) started after the stop began")
        self.assertIsInstance(box.get("error"), EngineDied,
                              f"the load said {box.get('error')!r}: it should end as the stop that ended it, not "
                              f"as a model that failed to load")
        self.assertIn("the server is stopping", str(box.get("error")))

    @staticmethod
    def release(engine: ProcessEngine, t: threading.Thread, gate: Path) -> None:
        """End a thread this test failed on, without letting it spawn.

        The retry loop asks the engine's own flag before every try, and the fake child waits for this gate before it
        exits - so an assertion that fails mid-test leaves a start that would otherwise wait for a READY that never
        comes. Mark first, then release the child, then join: that order ends the load as a stop rather than as a
        retry, which is the same thing the product does and the reason no engine process is left behind.
        """
        engine.stopping = True
        if not gate.exists():
            gate.touch()
        t.join(30)

    def test_a_stop_that_ends_a_live_engine_under_a_retrying_load_says_it_was_the_stop(self):
        """`setUp`'s hanging fake - it never comes up and never exits by itself - is the shape a real stop produces:
        `close()` ends a live process and clears `self.proc` on its way out. So the failed try reads a cleared
        attribute, and the branch that handles #68's None-crash re-raises the start error: a stopping server reporting
        `the engine exited before it was ready`, which is a story about a model file rather than about the stop. The
        stop check has to come before that branch, not merely somewhere in the handler.
        """
        engine = ProcessEngine("basalt", [], lazy=True)          # the hanging fake: alive, silent, never READY
        engine.RESTART_RETRY_S = 5.0                    # the class value is 15.0: time compression only
        box: dict = {}
        t = threading.Thread(target=lambda: self.load_and_report(engine, box), name="router")
        t.start()
        self.started(engine)
        # After the spawn, and on the instance: `__init__` assigns quit_s, so anything set earlier - on the object or
        # on the class - is shadowed by the value the spawn wrote. The fake never reads QUIT, so this is the wait
        # before terminate: 20 s of it would be the whole cost of the test and nothing to do with the fix.
        engine.quit_s = 0.5
        first = len(self.procs)
        Service(engine, ByteTokenizer(), None, model_name="a.basalt").stop()
        engine.close()                              # ends the live process and clears self.proc, as shutdown() does
        t.join(5)
        self.assertFalse(t.is_alive(), "the load never ended after the stop's own close()")
        self.assertIsInstance(box.get("error"), EngineDied,
                              f"the load said {box.get('error')!r}: a stop that ends the engine is not a model that "
                              f"failed to load")
        self.assertIn("the server is stopping", str(box.get("error")))
        self.assertEqual(len(self.procs), first, "the stop's own close() was followed by a fresh engine")

    def test_a_stop_arriving_during_the_retry_wait_starts_no_engine(self):
        """The other half of the window: the failed try is already asleep when the stop comes. Only the check at the top
        of the next try stands between that sleep and a new engine, so that check is what this test needs to exercise -
        the stop lands 0.3 s into a 2 s wait, far from either boundary."""
        procs = self.dying_engine()
        engine = ProcessEngine("basalt", [], lazy=True)
        engine.RESTART_RETRY_S = 2.0
        box: dict = {}
        t = threading.Thread(target=lambda: self.load_and_report(engine, box), name="router")
        t.start()
        deadline = time.time() + 30
        while not engine.failed_starts and time.time() < deadline:    # the except has run; the wait is next
            time.sleep(0.02)
        self.assertTrue(engine.failed_starts, "the load never reached its retry wait")
        time.sleep(0.3)
        first = len(procs)
        Service(engine, ByteTokenizer(), None, model_name="a.basalt").stop()
        t.join(15)
        self.assertFalse(t.is_alive(), "the load never ended")
        self.assertEqual(len(procs), first,
                         f"{len(procs) - first} engine(s) started after the stop: the next try began from its own top")
        self.assertIsInstance(box.get("error"), EngineDied, f"the load said {box.get('error')!r}")

    def test_a_stop_that_already_cleared_the_process_still_says_it_was_the_stop(self):
        """The two branches that can fire on one failure, and why their order is the substance.

        #68's None-guard (`proc is None: raise`) re-raises the *start* error - "the engine exited before it was ready",
        a story about a model file - while the reason the engine is gone is the stop. Which branch wins is a race
        between shutdown clearing `self.proc` and the load thread reading it, so this is #68's own deterministic
        version of that race - clear the attribute, then end the process - with the stop flag set. Without the stop
        check ahead of that branch, this is the case the operator reads as a broken model.
        """
        engine = ProcessEngine("basalt", [], lazy=True)          # the hanging fake: alive, silent, never READY
        engine.RESTART_RETRY_S = 5.0
        box: dict = {}
        t = threading.Thread(target=lambda: self.load_and_report(engine, box), name="router")
        t.start()
        self.started(engine)
        first = len(self.procs)
        Service(engine, ByteTokenizer(), None, model_name="a.basalt").stop()
        proc, engine.proc = engine.proc, None               # the state close() is on its way to leaving behind
        proc.terminate()
        t.join(10)
        self.assertFalse(t.is_alive(), "the load never ended")
        self.assertIsInstance(box.get("error"), EngineDied,
                              f"the load said {box.get('error')!r}: with the process already cleared, #68's branch "
                              f"reported a model that failed to load instead of the stop that ended it")
        self.assertIn("the server is stopping", str(box.get("error")))
        self.assertEqual(len(self.procs), first, "a new engine followed the stop")

    def test_the_stop_flag_is_one_engines_own_and_survives_its_re_init(self):
        """Two properties the fix rests on, both easy to lose in a later refactor.

        `Service.stop()` marks the engine its service owns: a class-level switch would leave the next engine in the
        same process - a test, a reload - already 'stopping'. And `restart()` spawns by re-running `__init__` on the
        SAME object, so the flag has to survive that call; if `__init__` set it, the very spawn it exists to prevent
        would clear it for the next retry."""
        first, second = ProcessEngine("basalt", [], lazy=True), ProcessEngine("basalt", [], lazy=True)
        Service(first, ByteTokenizer(), None, model_name="a.basalt").stop()
        self.assertTrue(first.stopping)
        self.assertFalse(second.stopping, "the stop reached an engine this service does not own")

        procs = self.dying_engine()
        second.stopping = True
        try:                                    # exactly what restart() does to spawn, with the flag already set
            second.__init__(*second.spawn)
        except EngineStartError:
            pass                                # the fake exits before READY: the start failing is not the subject
        self.assertTrue(second.stopping, "__init__ cleared the stop flag, so the next retry would spawn anyway")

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
