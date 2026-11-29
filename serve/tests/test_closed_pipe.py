"""A closed engine pipe is the engine gone — never the request's fault.

`close()` shuts the engine's own stdin and stdout, so a request that was starting when the server began to stop
writes to a **closed file object**. That raises `ValueError: I/O operation on closed file`, and `ValueError` is the
exception the engine's ERR line is carried by — so the client was answered **400 invalid_request_error** with that
text: a request blamed for a server that was being restarted. Measured on the Ampere box: four of them, every one
directly after a `[server] stopping` line, one on a 420 672-token prompt that had just been restored from cache.

`EngineDied` is the honest exception here — the handler answers it 503 with "the engine ended (the next request
restarts it)". The vision sidecar had the same gap on its write, right beside a read that was already handled.
"""
from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import process
from serve.engine.errors import EngineDied
from serve.engine.process import ProcessEngine
from serve.engine.vision import Vision

# Reports READY and then never reads stdin again: the process is alive, its pipe is not being drained, so closing
# that pipe reproduces the stop's race exactly (a real engine inside a long prompt read is the same shape).
FAKE = r"""
import sys, time
print("READY 4096 stop", flush=True)
while True:
    time.sleep(0.2)
"""


class ClosedPipe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        fake = Path(self.tmp.name) / "fake_engine.py"
        fake.write_text(FAKE, encoding="utf-8")
        real = process.subprocess.Popen
        self.patches = [mock.patch.object(process.subprocess, "Popen",
                                          lambda cmd, **kw: real([sys.executable, str(fake), *cmd[1:]], **kw))]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in self.patches])
        self.engine = ProcessEngine("basalt", ["--serve"])
        self.addCleanup(self.engine.close)

    def close_the_pipe(self):
        """The closer's half of the race: the process still runs, the pipe is gone."""
        self.engine.proc.stdin.close()
        self.assertIsNone(self.engine.proc.poll())         # alive: so this is the pipe, not the process

    def test_a_request_started_on_a_closed_pipe_is_the_engine_gone(self):
        self.close_the_pipe()
        with self.assertRaises(EngineDied) as cm:
            list(self.engine.generate([1, 2, 3], 4, {}, threading.Event()))
        # A ValueError here is what reached the client as a 400 about its own request.
        self.assertNotIsInstance(cm.exception, ValueError)
        self.assertIn("stopped unexpectedly", str(cm.exception))

    def test_the_engine_gone_survives_the_stop_that_follows_it(self):
        """The generator's `finally` sends STOP, and the request write has already failed: a raise from that finally
        would replace EngineDied with the closed-file ValueError, which is how the mislabel got past a first fix."""
        self.close_the_pipe()
        gen = self.engine.generate([1, 2, 3], 4, {}, threading.Event())
        with self.assertRaises(EngineDied):
            next(gen)
        gen.close()                                        # the early leave: STOP on a closed pipe, no exception

    def test_a_control_line_on_a_closed_pipe_is_the_engine_gone(self):
        self.close_the_pipe()
        with self.assertRaises(EngineDied):
            self.engine._send("SLEEP 0")

    def test_a_vram_command_on_a_closed_pipe_is_the_engine_gone(self):
        self.close_the_pipe()                              # alive() passed a moment before the write
        with self.assertRaises(EngineDied) as cm:
            self.engine._vram_command("WAKE", 2.0)
        self.assertIn("WAKE", str(cm.exception))


class ClosedVisionPipe(unittest.TestCase):
    """The sidecar's write: the read beside it already said the image could not be read and restarted the encoder."""

    def _vision(self):
        v = Vision({"vision_bin": "/bin/true", "model": "m"}, start=False)
        stdin = tempfile.TemporaryFile(mode="wt", encoding="utf-8")   # as lifeline.popen opens it: text, utf-8
        stdin.close()

        class Stub:
            pass

        v.proc = Stub()
        v.proc.stdin = stdin
        return v

    def test_an_image_on_a_closed_sidecar_pipe_says_what_failed(self):
        v = self._vision()
        with self.assertRaises(ValueError) as cm:
            v._enc(Path("a.png"), Path("a.bin"))
        self.assertEqual(str(cm.exception), "the image could not be read")
        self.assertTrue(v.stopped, "the sidecar has to be started again for the next request")

    def test_a_video_on_a_closed_sidecar_pipe_says_what_failed(self):
        v = self._vision()
        with self.assertRaises(ValueError) as cm:
            v._encv(Path("a.mp4"), Path("a.bin"), "words")
        self.assertEqual(str(cm.exception), "the video could not be read")
        self.assertTrue(v.stopped)


if __name__ == "__main__":
    unittest.main()
