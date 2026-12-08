"""A crash in the server process leaves a Python traceback, not just a dead process.

`python -m serve.server` (and `basalt serve`, which runs it) imports this module, and importing it enables
`faulthandler`. That matters here more than in a pure-Python server: the server calls the CUDA driver through ctypes
(`serve/engine/suspend.py` -> `ctypes.CDLL("libcuda.so.1")`) to park and wake a model, so the process can fault inside
a driver call, where Python has no frame of its own to report. Measured on 2026-12-05, an uncaught SIGSEGV leaves
nothing at all on stderr - the engine log says only that the process stopped - and with the handler enabled the same
crash leaves the fatal-signal line, the Python frames, and the C stack.
"""
from __future__ import annotations

import signal
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The way the launcher imports the server, then the signal a native fault delivers.
CRASH = """
import os
import signal

import serve.server

os.kill(os.getpid(), signal.SIGSEGV)
"""


class CrashLeavesATraceback(unittest.TestCase):
    def test_the_import_of_the_server_enables_the_fault_handler(self):
        """The cheap half of the claim, and it has to be a child process: pytest enables `faulthandler` itself, so
        `faulthandler.is_enabled()` is true inside this test whether or not the server ever turned it on - measured
        that way, the in-process version of this assertion passed with the `enable()` call deleted."""
        probe = ("import faulthandler, serve.server; print('enabled' if faulthandler.is_enabled() else 'off')")
        out = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True, timeout=180)
        self.assertEqual("enabled", out.stdout.strip(),
                         f"importing serve.server left the handler {out.stdout.strip() or out.stderr.strip()[:60]!r}: "
                         f"a fault inside the ctypes CUDA driver call would leave no traceback")

    def test_a_segfault_after_the_import_dumps_the_python_stack(self):
        """The half that has to be shown in a child process: the dump happens at the fault, not at exit."""
        proc = subprocess.run([sys.executable, "-c", CRASH], cwd=ROOT, capture_output=True, text=True, timeout=180)
        self.assertEqual(-signal.SIGSEGV, proc.returncode, proc.stderr)
        self.assertIn("Fatal Python error: Segmentation fault", proc.stderr,
                      "a crash of the server process left no fatal-signal line: nothing in the log would say why "
                      "it stopped")
        self.assertIn("<string>", proc.stderr, "no Python frame was dumped - the fault is reported as a bare signal")


if __name__ == "__main__":
    unittest.main()
