"""A stop that lands while the model is still loading stops the server the same way a stop after it does.

The signal handlers used to go in only once the load had been asked for, and SIGHUP was never handled at all. A
`systemctl stop`, a container stop or a dropped terminal during a weights load therefore killed the Python server
by the default action: no QUIT to the engine, which was left running and holding the cards, and the next start
found the port and the memory taken.

Two models in the config make this deterministic: the start-up load runs through the queue and blocks the main
thread, so the signal always arrives mid-load rather than by luck after it.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.engine import modelfile  # noqa: F401  (importing it puts tools/ on sys.path)
from model_file import ModelWriter  # noqa: E402
from tokenizer import BYTE_TO_UNICODE  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

# every byte as one token plus one merge (merges.txt is split on "\n", so it is one pair and no trailing newline):
# the server builds the tokenizer before the load finishes, and it has to be able to encode
TOKENIZER = {"vocab.json": json.dumps({**{BYTE_TO_UNICODE[b]: b for b in range(256)},
                                       BYTE_TO_UNICODE[97] + BYTE_TO_UNICODE[98]: 256}).encode(),
             "merges.txt": (BYTE_TO_UNICODE[97] + " " + BYTE_TO_UNICODE[98]).encode(),
             "token_type.json": b"[1]", "chat_template.jinja": b"{{ messages }}"}

# Stands in for an engine that is still reading weights: it answers the start-up flag check with a one-card plan,
# says its pid (the path is baked in below), then never answers again. It does not read stdin, so an orphan cannot
# escape by seeing the pipe close - only the server's kill can end it.
FAKE = """
import json, os, pathlib, sys, time
if "--gpu-plan" in sys.argv:
    print(json.dumps({"devices": "0", "cards": [{"smi": 0}]}))
    raise SystemExit(0)
pathlib.Path(%r).write_text(str(os.getpid()))
time.sleep(600)
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StopDuringLoad(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name)
        self.pidfile = d / "engine.pid"
        src, self.fake = d / "engine_src.py", d / "fake-engine.py"
        if os.name == "nt":                   # no shebangs on Windows: a .cmd runs the same fake engine
            src.write_text(FAKE % str(self.pidfile))
            self.fake = d / "fake-engine.cmd"
            self.fake.write_text(f'@"{sys.executable}" "{src}" %*\r\n')
        else:
            self.fake.write_text("#!" + sys.executable + "\n" + (FAKE % str(self.pidfile)))
            self.fake.chmod(0o700)
        def tiny(name: str) -> Path:
            path = d / f"{name}.basalt"
            w = ModelWriter(str(path))
            w.add_bytes("meta", json.dumps({"name": name, "gguf_kv": {}}).encode())
            for n, b in TOKENIZER.items():
                w.add_bytes("tokenizer/" + n, b)
            w.close()
            return path
        one, two = tiny("tiny-one"), tiny("tiny-two")
        self.port = free_port()
        (d / "config.json").write_text(json.dumps({
            "version": 2, "server": {"host": "127.0.0.1", "port": self.port}, "engine": {},
            "models": [{"model": str(one), "alias": "one"}, {"model": str(two), "alias": "two"}]}))
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "serve.server", "--engine-bin", str(self.fake), "--config", str(d / "config.json"),
             "--api-key", "test-key"],
            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            # HOME moves the model's cache directory into this test's temp folder
            env={**os.environ, "PYTHONPATH": str(ROOT), "HOME": str(d)})

    def wait_for_load(self) -> int:
        """The engine has started and the start-up load has it: the window the stop has to survive."""
        deadline = time.time() + 60
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.fail(f"the server exited before the load: {self.proc.stdout.read()[-500:]}")
            if self.pidfile.exists():
                try:                                   # the API is up: a request now would only queue
                    with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                        if r.status == 200:
                            return int(self.pidfile.read_text())
                except (urllib.error.URLError, OSError):
                    pass
            time.sleep(0.1)
        self.fail("the engine never started within 60 s")

    def assert_engine_gone(self, pid: int) -> None:
        deadline = time.time() + 60                  # the QUIT grace, then the kill
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.5)
        self.fail(f"the engine (PID {pid}) outlived the server and still holds the port")

    def _stop(self, sig):
        pid = self.wait_for_load()
        os.kill(self.proc.pid, sig)
        out = self.proc.communicate(timeout=120)[0]
        return pid, out

    def assert_stopped_is_the_last_word(self, out: str) -> None:
        """The stop's own line is the server's last output.

        A load the closers ended is on the router's thread, so it can still be printing when the main thread finishes:
        one of its lines after "[server] stopped" reports a model that did not load in the log of a clean stop, and it
        is a thread caught inside `print()` by an interpreter that is finalising - `Fatal Python error:
        _enter_buffered_busy`, abort, exit -6, which is what main's run of this test looked like."""
        self.assertEqual(out.rstrip().splitlines()[-1], "[server] stopped", out[-300:])

    def test_sigterm_during_the_load_is_a_clean_stop(self):
        pid, out = self._stop(signal.SIGTERM)
        self.assertEqual(self.proc.returncode, 0, out[-500:])
        self.assertIn("stopped", out)                # the orderly path ran, not the default kill
        self.assert_stopped_is_the_last_word(out)
        self.assert_engine_gone(pid)

    @unittest.skipUnless(hasattr(signal, "SIGHUP"), "no SIGHUP on this platform")
    def test_sighup_during_the_load_is_a_clean_stop(self):
        pid, out = self._stop(signal.SIGHUP)
        self.assertEqual(self.proc.returncode, 0, out[-500:])
        self.assertIn("stopped", out)
        self.assert_stopped_is_the_last_word(out)
        self.assert_engine_gone(pid)


if __name__ == "__main__":
    unittest.main()
