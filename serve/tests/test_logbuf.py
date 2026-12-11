"""serve/util/logbuf.py: the line buffer behind GET /api/logs, the stream tee and the file tail."""
import io
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.util.logbuf import CAPACITY, MAX_LINE, ColorStream, LogBuffer, TeeStream, start_tail, stop_tail, tail_file
from serve.util.loglevel import LevelReader, engine_line


class Levels(unittest.TestCase):
    """The level is read from the marker the writer put on the line, never from the words of the message."""

    def read(self, *lines):
        r = LevelReader()
        return [r.read(x) for x in lines]

    def test_engine_markers(self):
        self.assertEqual(self.read("basalt generate: ready", "basalt generate: warning: low", "basalt serve: error: x",
                                   "basalt: error: CUDA out of memory", "basalt batch adapt: window 3: 2 swaps",
                                   "basalt-bench: warning: NVML is unavailable"),
                         ["info", "warn", "err", "err", "info", "warn"])

    def test_older_engine_markers(self):
        self.assertEqual(self.read("basalt error: boom", "basalt warning: slow disk"), ["err", "warn"])

    def test_words_decide_nothing(self):
        for text in ("basalt serve: no error, 0 failures", "basalt generate: failed over to the CPU path",
                     "basalt load: cuda0 10 100", "basalt serve: prompt 5 tokens = 0 reused, error=0",
                     "request failed with a timeout", "WARNING: low on RAM", "CUDA error: out of memory",
                     "a fatal exception was aborted", "[server] stuck? no, retrying is not a marker"):
            self.assertEqual(self.read(text), ["info"], text)

    def test_server_markers(self):
        self.assertEqual(self.read("[server] ready", "[server] warning: no API key", "[server] error: boom",
                                   "[server] error-free run"), ["info", "warn", "err", "info"])

    def test_a_traceback_is_an_error_to_its_last_line(self):
        self.assertEqual(self.read("ready", "Traceback (most recent call last):", '  File "x.py", line 3, in f',
                                   "    g()", "ValueError: nope", "[server] ready"),
                         ["info", "err", "err", "err", "err", "info"])
        self.assertEqual(self.read("Traceback (most recent call last):", "  x", "KeyError: 1",
                                   "During handling of the above exception, another exception occurred:",
                                   "Traceback (most recent call last):", "  y", "OSError: 2", "ok"),
                         ["err"] * 7 + ["info"])

    def test_engine_line_parts(self):
        e = engine_line("basalt mtp: warning: the draft head over 5 tokens")
        self.assertEqual((e.tag, e.level, e.text), ("basalt mtp", "warn", "the draft head over 5 tokens"))
        self.assertEqual(engine_line("basalt error: x"), ("basalt", "err", "x"))
        self.assertIsNone(engine_line("CUDA error: x"))
        self.assertIsNone(engine_line("  chunk share 0.50: 12 ms"))

    def test_the_buffer_reads_markers_and_keeps_traceback_state_per_source(self):
        b = LogBuffer()
        b.add("eng", "basalt generate: error: no GPU\nbasalt generate: no error here\nFATAL: not a marker")
        b.add("srv", "Traceback (most recent call last):")
        b.add("eng", "basalt load: cuda0 1 2")            # another source: not part of the server's traceback
        b.add("srv", '  File "a.py", line 1\nOSError: x\n[server] warning: low RAM')
        self.assertEqual([(x["lvl"], x["msg"]) for x in b.since(0)[0]],
                         [("err", "basalt generate: error: no GPU"), ("info", "basalt generate: no error here"),
                          ("info", "FATAL: not a marker"), ("err", "Traceback (most recent call last):"),
                          ("info", "basalt load: cuda0 1 2"), ("err", '  File "a.py", line 1'), ("err", "OSError: x"),
                          ("warn", "warning: low RAM")])

    def test_a_startup_block_warning_reads_as_a_warning(self):
        b = LogBuffer()
        b.add("srv", "[server] warning  no api key, open to the network\n[server] warnings=0 ok\n[server] error: x")
        self.assertEqual([(x["lvl"], x["msg"]) for x in b.since(0)[0]],
                         [("warn", "warning  no api key, open to the network"), ("info", "warnings=0 ok"), ("err", "error: x")])


class Buffer(unittest.TestCase):
    def test_ids_lines_and_fields(self):
        b = LogBuffer()
        b.add("srv", "one\ntwo\n\n   \nthree")
        lines, last = b.since(0)
        self.assertEqual([x["msg"] for x in lines], ["one", "two", "three"])
        self.assertEqual([x["id"] for x in lines], [1, 2, 3])
        self.assertEqual(last, 3)
        first = lines[0]
        self.assertEqual(set(first), {"id", "t", "src", "lvl", "msg"})
        self.assertEqual((first["src"], first["lvl"]), ("srv", "info"))
        self.assertIsInstance(first["t"], float)
        self.assertEqual(first["t"], round(first["t"], 3))
        self.assertEqual(b.since(0)[0][0], first)

    def test_after_and_limit(self):
        b = LogBuffer()
        for i in range(10):
            b.add("eng", f"line {i}")
        lines, last = b.since(7)
        self.assertEqual([x["id"] for x in lines], [8, 9, 10])
        self.assertEqual(b.since(10), ([], 10))
        lines, last = b.since(0, limit=4)                                  # the newest four, oldest first
        self.assertEqual([x["id"] for x in lines], [7, 8, 9, 10])
        self.assertEqual(last, 10)
        self.assertEqual(LogBuffer().since(0), ([], 0))

    def test_ansi_is_removed_and_long_lines_cut(self):
        b = LogBuffer()
        b.add("eng", "\x1b[31mred\x1b[0m and \x1b[1;32mgreen\x1b[0m")
        b.add("eng", "x" * (MAX_LINE + 50))
        lines = b.since(0)[0]
        self.assertEqual(lines[0]["msg"], "red and green")
        self.assertEqual(len(lines[1]["msg"]), MAX_LINE)

    def test_a_ring(self):
        b = LogBuffer()
        for i in range(CAPACITY + 5):
            b.add("srv", f"n{i}")
        lines, last = b.since(0, limit=CAPACITY * 2)
        self.assertEqual((len(lines), last), (CAPACITY, CAPACITY + 5))
        self.assertEqual(lines[0]["id"], 6)

    def test_threads_get_distinct_ids(self):
        b = LogBuffer()
        threads = [threading.Thread(target=lambda: [b.add("srv", "x") for _ in range(100)]) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        ids = [x["id"] for x in b.since(0, 1000)[0]]
        self.assertEqual(ids, list(range(1, 801)))

    def test_stream_pages_without_skipping_and_reports_overflow(self):
        b = LogBuffer(capacity=4)
        for i in range(6):
            b.add("srv", str(i))
        first = b.snapshot(0, 2)
        self.assertTrue(first["dropped"])
        self.assertEqual([x["id"] for x in first["lines"]], [3, 4])
        self.assertEqual((first["next"], first["last"]), (4, 6))
        second = b.snapshot(first["next"], 2, first["instance_id"])
        self.assertFalse(second["dropped"])
        self.assertEqual([x["id"] for x in second["lines"]], [5, 6])
        self.assertEqual([x["id"] for x in b.snapshot(None, 2)["lines"]], [5, 6])
    def test_stream_restart_detected_even_after_ids_catch_up(self):
        b = LogBuffer()
        for i in range(10):
            b.add("srv", str(i))
        data = b.snapshot(2, 3, "previous-server")
        self.assertTrue(data["reset"])
        self.assertEqual([x["id"] for x in data["lines"]], [8, 9, 10])
        self.assertTrue(b.snapshot(99, 3)["reset"])


class Tee(unittest.TestCase):
    def test_the_stream_is_unchanged_and_whole_lines_are_kept(self):
        out, b = io.StringIO(), LogBuffer()
        tee = TeeStream(out, b, "srv")
        print("[server] model unloaded", file=tee)
        tee.write("part")
        self.assertEqual([x["msg"] for x in b.since(0)[0]], ["model unloaded"])     # prefix stripped, no partial line
        tee.write("ial\nnext: failed\n")
        self.assertEqual([(x["msg"], x["lvl"], x["src"]) for x in b.since(0)[0]][1:],
                         [("partial", "info", "srv"), ("next: failed", "info", "srv")])    # words decide nothing
        self.assertEqual(out.getvalue(), "[server] model unloaded\npartial\nnext: failed\n")
        tee.flush()
        self.assertFalse(tee.closed)                                                  # the stream's own attributes


class Tail(unittest.TestCase):
    def wait_for(self, b, count, timeout=5):
        end = time.time() + timeout
        while time.time() < end and len(b.since(0)[0]) < count:
            time.sleep(0.02)

    def test_follows_from_the_end_and_survives_truncation(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("an earlier run\n", encoding="utf-8")
            b = LogBuffer()
            threading.Thread(target=tail_file, args=(b, str(log), "eng", 0.02), daemon=True).start()
            time.sleep(0.2)
            with open(log, "a", encoding="utf-8") as f:
                f.write("basalt: ready\nhalf a li")
            self.wait_for(b, 1)
            self.assertEqual([x["msg"] for x in b.since(0)[0]], ["basalt: ready"])
            with open(log, "a", encoding="utf-8") as f:
                f.write("ne\n")
            self.wait_for(b, 2)
            self.assertEqual(b.since(0)[0][1]["msg"], "half a line")
            log.write_text("new run\n", encoding="utf-8")                              # emptied and written again
            self.wait_for(b, 3)
            lines = b.since(0)[0]
            self.assertEqual((lines[2]["msg"], lines[2]["src"]), ("new run", "eng"))

    def test_a_file_that_appears_later(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "later.log"
            b = LogBuffer()
            threading.Thread(target=tail_file, args=(b, str(log), "eng", 0.02), daemon=True).start()
            time.sleep(0.1)
            log.write_text("hello\n", encoding="utf-8")
            self.wait_for(b, 1)
            self.assertEqual(b.since(0)[0][0]["msg"], "hello")

    def test_a_stop_flag_ends_the_tail(self):
        """The engine-log threads are daemons with no owner, so an exit can only hope the interpreter is finished
        with them. With a flag the caller sets the tail returns, and the thread can be joined like any other."""
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("", encoding="utf-8")
            stop = threading.Event()
            b = LogBuffer()
            th = threading.Thread(target=tail_file, args=(b, str(log), "eng", 0.02, stop), daemon=True)
            th.start()
            time.sleep(0.1)                       # it has to be inside the loop for the flag to have to end it
            stop.set()
            th.join(5)
            self.assertFalse(th.is_alive(), "the tail ignored its stop flag and is still polling the file")

    def test_a_stop_loses_no_line_the_file_already_held(self):
        """Stopping must not cost the last lines of a run: the point of the tail is the engine's final words, and a
        shutdown that drops them is worse than one that waits."""
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("", encoding="utf-8")
            b, stop = LogBuffer(), threading.Event()
            th = threading.Thread(target=tail_file, args=(b, str(log), "eng", 0.02, stop), daemon=True)
            th.start()
            time.sleep(0.1)
            with open(log, "a", encoding="utf-8") as f:
                f.write("basalt: ended, 3 conversations flushed\n")     # written, closed, and only then stopped
            stop.set()
            th.join(5)
            self.assertFalse(th.is_alive(), "the tail ignored its stop flag")
            self.assertIn("basalt: ended, 3 conversations flushed", [x["msg"] for x in b.since(0)[0]],
                          "the tail stopped before delivering a line the file already held")

    def test_start_tail_and_stop_tail_end_the_thread(self):
        """The pair the server uses: a tailer it can end, named for what it is, and losing nothing on the way out."""
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("", encoding="utf-8")
            b = LogBuffer()
            stop, th = start_tail(b, str(log), poll_s=0.02)
            self.assertEqual(th.name, "log-tail", "a thread that survives an exit should say which one it is")
            # no sleep and no ordering bet: the position was taken when the tail was asked for, so a line written
            # this instant is ahead of the tail however long the thread waits for a CPU that
            with open(log, "a", encoding="utf-8") as f:
                f.write("basalt: ended cleanly\n")
            self.assertTrue(stop_tail(stop, th, timeout=2.0), "the tailer outlived its stop")
            self.assertIn("basalt: ended cleanly", [x["msg"] for x in b.since(0)[0]],
                          "stopping the tail dropped the engine's last line")

    def test_a_line_written_before_the_tail_ever_ran_is_still_delivered(self):
        """The starting position belongs to when the tail is ASKED FOR, not to when its thread next gets a CPU.

        Following a file from its end is right - the log page shows what the engine writes from now on, not the last
        run's - but taking that position inside the thread leaves a hole exactly as wide as the scheduler's delay:
        every line appended in the meantime sits BEHIND the tail's start and is never read. `stop_tail` then joins a
        thread that ended cleanly and reports nothing wrong while the engine's last line is simply gone. The test
        above dodges this with `time.sleep(0.1)`, which is a bet on the scheduler rather than a test of the promise.

        So the interleaving is forced, not raced: the tail thread's first look at this file parks until the test has
        written the line and asked for the stop. The thread then sees a file that already holds the line it must not
        miss - which is what an engine that writes its goodbye and is closed at once really looks like.
        """
        from unittest import mock

        from serve.util import logbuf

        real = os.path.getsize
        state = {"target": None}
        inside, release = threading.Event(), threading.Event()

        def parked_getsize(path, *a, **k):
            # the tail THREAD's look, whatever code path asks: that is the one the scheduler can delay
            if state["target"] and str(path) == state["target"] and threading.current_thread().name == "log-tail":
                inside.set()
                release.wait(10)
            return real(path, *a, **k)

        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("", encoding="utf-8")
            state["target"] = str(log)
            b = LogBuffer()
            with mock.patch.object(logbuf.os.path, "getsize", parked_getsize):
                stop, th = start_tail(b, state["target"], poll_s=0.02)
                self.assertTrue(inside.wait(5), "the tailer never reached its first look at the file")
                with open(log, "a", encoding="utf-8") as f:
                    f.write("basalt: ended, 2 conversations flushed\n")     # the LAST line it will ever write
                stop.set()
                release.set()
                self.assertTrue(stop_tail(stop, th, timeout=5.0), "the tailer outlived its stop")
            msgs = [x["msg"] for x in b.since(0)[0]]
            self.assertIn("basalt: ended, 2 conversations flushed", msgs,
                          "the line predates the tail's starting position, so it sat behind the tail and was lost "
                          "while the stop reported no stuck tailer")

    def test_stop_tail_reports_a_tailer_that_does_not_end(self):
        """The return value is what keeps the stop honest: it waits briefly and then says so, rather than hanging on a
        thread that ignores its flag. The wait being capped is the whole reason the stop can call it at all."""
        class Stubborn:
            def join(self, timeout=None):
                pass

            def is_alive(self):
                return True

        self.assertFalse(stop_tail(threading.Event(), Stubborn(), timeout=0.1))


class Tty(io.StringIO):
    def isatty(self):
        return True


LINES = ("[server] warning: model 76.9 GiB\nbasalt generate: error: boom\n[server] error: refused Host 'x'\n"
         "[server] listening\nbasalt serve: warning: low\nbasalt serve: no error here\n")


class Color(unittest.TestCase):
    def wrapped(self, stream, env=None):
        with mock.patch.dict(os.environ, env or {}, clear=False):
            if env is None:
                os.environ.pop("NO_COLOR", None)
            return ColorStream.wrap(stream)

    def test_plain_off_a_terminal(self):
        out = io.StringIO()
        w = self.wrapped(out)
        self.assertIs(w, out)
        w.write(LINES)
        self.assertEqual(out.getvalue(), LINES)

    def test_terminal_colors_warning_error_refused(self):
        out = Tty()
        w = self.wrapped(out)
        for ch in LINES:                                 # print() style: pieces, newline apart
            w.write(ch)
        w.flush()
        y, r, z = "\x1b[33m", "\x1b[31m", "\x1b[0m"
        self.assertEqual(out.getvalue(), f"{y}[server] warning: model 76.9 GiB{z}\n{r}basalt generate: error: boom{z}\n"
                         f"{r}[server] error: refused Host 'x'{z}\n[server] listening\n{y}basalt serve: warning: low{z}\n"
                         f"basalt serve: no error here\n")

    def test_no_color_disables(self):
        out = Tty()
        self.assertIs(self.wrapped(out, {"NO_COLOR": "1"}), out)

    def test_empty_no_color_still_colors(self):
        self.assertIsInstance(self.wrapped(Tty(), {"NO_COLOR": ""}), ColorStream)

    def test_redraw_passes_through_at_once(self):
        out = Tty()
        w = self.wrapped(out)
        w.write("\x1b[1A\x1b[2K")
        w.write("bar 50%\r")
        self.assertEqual(out.getvalue(), "\x1b[1A\x1b[2Kbar 50%\r")

    def test_tee_logs_plain_text(self):
        b = LogBuffer()
        t = TeeStream(self.wrapped(Tty()), b, "srv")
        t.write("[server] warning: x\n")
        self.assertEqual(b.since(0)[0][0]["msg"], "warning: x")
        self.assertTrue(t.isatty())


if __name__ == "__main__":
    unittest.main()
