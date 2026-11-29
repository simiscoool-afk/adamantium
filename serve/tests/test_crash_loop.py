"""An engine that will not come up is not started again by every request that arrives.

A model that dies before READY is retried: three tries inside one restart(), and then again for the next request,
and the next. Each try reads the pack in - minutes of work on a big model - while every other request waits behind
it. After three dead starts inside the window, restart() refuses and says what to look at, until the oldest of them
ages out; a start that does come up clears the memory of the ones that did not."""
from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import process
from serve.engine.errors import EngineStartError
from serve.engine.process import ProcessEngine

# Counts its own starts, and dies before READY while the marker file exists - so the test decides, start by start,
# whether the engine comes up.
FAKE = r"""
import sys
from pathlib import Path
count = Path(sys.argv[sys.argv.index("--count") + 1])
count.write_text(str((int(count.read_text()) if count.exists() else 0) + 1))
if Path(sys.argv[sys.argv.index("--die") + 1]).exists():
    raise SystemExit(1)
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
"""


class CrashLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        fake = root / "fake_engine.py"
        fake.write_text(FAKE, encoding="utf-8")
        fake.chmod(0o700)
        self.count = root / "starts"
        self.count.write_text("0")
        self.die = root / "die"
        real = process.subprocess.Popen
        self.procs = []

        def popen(cmd, **kw):
            self.procs.append(real([sys.executable, str(fake), *cmd[1:]], **kw))
            return self.procs[-1]

        self.patches = [mock.patch.object(process.subprocess, "Popen", popen),
                        mock.patch.object(ProcessEngine, "RESTART_RETRY_S", 0.0),      # the guard, not the backoff
                        mock.patch.object(ProcessEngine, "CRASH_LOOP_S", 60.0)]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in self.patches])
        self.engine = ProcessEngine("basalt", ["--count", str(self.count), "--die", str(self.die)])
        self.addCleanup(self.engine.close)

    def starts(self) -> int:
        return int(self.count.read_text())

    def dead_restart(self):
        with self.assertRaises(EngineStartError):
            self.engine.restart(tries=1)

    def arm(self, deaths=3):
        self.die.touch()
        for _ in range(deaths):
            self.dead_restart()

    def test_three_dead_starts_lock_the_engine_out(self):
        self.assertEqual(self.starts(), 1)                      # setUp's start came up
        self.arm()
        self.assertEqual(self.starts(), 4)                      # each death was a real attempt
        self.dead_restart()
        self.assertEqual(self.starts(), 4, "a refused restart must not launch anything")

    def test_the_refusal_says_what_it_refused_and_why(self):
        self.arm()
        with self.assertRaises(EngineStartError) as cm:
            self.engine.restart(tries=1)
        self.assertIn("3 times in the last 60 s", str(cm.exception))
        self.assertIn("not started again", str(cm.exception))
        self.assertIn("free the card", str(cm.exception))       # names what the operator can still do

    def test_the_lockout_ages_out(self):
        self.arm()
        self.die.unlink()                                       # whatever held the card has let go
        with mock.patch.object(ProcessEngine, "CRASH_LOOP_S", 0.05):
            time.sleep(0.2)                                     # the dead starts leave the window
            self.engine.restart(tries=1)                        # so this one is tried, and it comes up
        self.assertEqual(self.starts(), 5)

    def test_a_start_that_comes_up_forgets_the_deaths(self):
        self.arm(2)                                             # two deaths: short of the guard
        self.assertEqual(self.starts(), 3)
        self.die.unlink()
        self.engine.restart(tries=1)                            # comes up, which clears the two
        self.die.touch()
        self.dead_restart()
        self.dead_restart()                                     # two more: still under three since the good start
        self.assertEqual(self.starts(), 6)

    def test_a_single_bad_start_is_still_tried_again(self):
        """One death is a bad moment, not a verdict: the guard only speaks once three have piled up."""
        self.die.touch()
        self.dead_restart()
        self.assertEqual(self.starts(), 2)                    # the second call was a real attempt, not a refusal
        self.dead_restart()
        self.assertEqual(self.starts(), 3)                    # and so was the third


if __name__ == "__main__":
    unittest.main()
