"""The engine's console line: its parser, the figures derived from it, and where those lines must NOT end up.

The engine writes XSLOT only after the server sends STATS (src/program/serve/console_stats.hpp; the server does not ask
yet, which is what the next change turns on), so everything here drives the lines directly. What is checked, in order:
the line parses or is refused, the per-slot figures come out as the web console reads them, a line is taken by the
console instead of reaching the reply stream or the engine log, and the slot table carries the fields only once the
engine has actually answered (tests/test_console_page.py enforces that a field the server is not fed stays absent).
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import time
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.console import ConsoleLines, parse_xslot
from serve.engine.mock import MockEngine
from serve.engine.process import EngineDied, ProcessEngine, log_unparsed
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve/chat_template.jinja"

# one line as the engine writes it: 2 windows, 6 tokens, 40 hits of 100 lookups, 20 offloaded, 5 file reads,
# drafts accepted/offered at two positions
LINE = "XSLOT 0 2 6 40 100 20 5 4/6,2/6"

FAKE = r'''
import sys
print("INFO engine=fake context=4096 stats=1", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("GEN"):
        print("T 65", flush=True)
        print("XSLOT 0 2 6 40 100 20 5 4/6,2/6", flush=True)
        print("T 66", flush=True)
        print("DONE 2 3 1.0 1.0 stop 2 6 0 0 0 0 0 0.0 0 0", flush=True)
    elif raw.startswith("QUIT"):
        break
'''

# Asks to be told what it is given: one command word per line into $FAKE_RECORD, so a test can read the order the
# server sends them in and how often. It answers a GEN with one token, and the console with nothing at all - the
# order is the question here, not the reply.
ASKING = r'''
import os, sys


def note(line):
    path = os.environ.get("FAKE_RECORD")
    if path and line.split():
        with open(path, "a") as f:
            f.write(line.split()[0] + "\n")


print("INFO engine=fake context=4096 stats=1", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    note(raw)
    if raw.startswith("GEN"):
        print("T 65", flush=True)
        print("DONE 1 3 1.0 1.0 stop 1 2 0 0 0 0 0 0.0 0 0", flush=True)
    elif raw.startswith("QUIT"):
        break
'''


class Parse(unittest.TestCase):
    def test_the_line_as_the_engine_writes_it(self):
        slot, c = parse_xslot(LINE)
        self.assertEqual(slot, 0)
        self.assertEqual([c[k] for k in ("windows", "tokens", "hits", "lookups", "offloaded", "files")],
                         [2, 6, 40, 100, 20, 5])
        self.assertEqual(c["accept"], [(4, 6), (2, 6)])

    def test_a_slot_with_no_drafts_yet(self):
        self.assertEqual(parse_xslot("XSLOT 3 1 1 0 0 0 0 -")[1]["accept"], [])

    def test_extra_fields_are_ignored_not_refused(self):
        self.assertEqual(parse_xslot(LINE + " trailing")[0], 0)

    def test_what_is_refused(self):
        for bad in ("", "T 65", "XSLOT", "XSLOT 0 1 1 1 1 1", "XSLOT x 2 6 40 100 20 5 -",
                    "XSLOT 0 two 6 40 100 20 5 -", "XSLOT 0 2 6 40 100 20 5 4-6"):
            self.assertIsNone(parse_xslot(bad), bad)


class Figures(unittest.TestCase):
    """The derived figures, on a clock the test turns."""

    def lines(self, at=100.0):
        self.now = at
        return ConsoleLines(clock=lambda: self.now)

    def test_nothing_was_sent(self):
        c = self.lines()
        self.assertFalse(c.seen)
        self.assertEqual(c.slot(0), {"accept_pos": None, "accept_hist": None, "hit": None})

    def test_the_ratios_of_one_line(self):
        c = self.lines()
        self.assertTrue(c.feed(LINE))
        self.assertTrue(c.seen)
        v = c.slot(0)
        self.assertEqual(v["accept_pos"], [0.667, 0.333])
        self.assertEqual(v["hit"]["vram"], 0.333)            # 40 of 40+20 served from VRAM
        self.assertEqual(v["hit"]["peer"], 0.167)
        self.assertEqual(v["hit"]["cpu"], 0.5)               # 100 - 40 came over RAM/CPU
        self.assertEqual(v["drafts_accepted"], 6)
        self.assertEqual(v["drafts_offered"], 12)

    def test_a_line_that_is_not_the_console_is_left_alone(self):
        c = self.lines()
        for other in ("T 65", "DONE 2 3 1.0 1.0 stop", "INFO engine=fake", "XMAP 20480 012 1,2,3"):
            self.assertFalse(c.feed(other), other)           # XMAP: no such line from this fork's engine
        self.assertFalse(c.seen)

    def test_the_rates_are_zero_once_the_windows_stopped(self):
        c = self.lines(at=100.0)
        c.feed(LINE)
        self.now = 100.4
        c.feed("XSLOT 0 4 12 80 200 40 10 8/12,4/12")
        self.assertIsNotNone(c.slot(0)["hit"]["lookups_s"])   # two lines in a row: a rate exists
        self.now = 100.0 + 9.0                                # nothing since: the slot stopped drawing windows
        self.assertEqual(c.slot(0)["hit"]["lookups_s"], 0)
        self.assertEqual(c.slot(0)["hit"]["peer_s"], 0)

    def test_a_run_that_starts_from_zero_is_a_new_run(self):
        c = self.lines(at=100.0)
        c.feed("XSLOT 0 5 20 50 90 10 1 9/15")
        self.now = 110.0
        c.feed("XSLOT 0 1 2 5 10 0 0 -")                     # fewer windows: a new request began
        v = c.slot(0)
        self.assertIsNone(v["accept_pos"])                   # the new run has offered no draft
        self.assertEqual(v["hit"]["vram"], 0.5)              # 5 of 5+10 of THIS run: not 55 of the two runs' 110
        self.assertEqual(v["hit"]["peer"], 0.0)
        self.assertEqual(c.slot(0, since=105.0)["hit"]["cpu"], 0.5)     # the run that started at 110 only
        self.assertIsNone(c.slot(0, since=200.0)["hit"], "a request with no run of its own shows none")

    def test_the_history_is_one_entry_per_recent_second(self):
        c = self.lines(at=100.0)
        c.feed(LINE)                                         # 2 windows, 6 tokens this second
        h = c.slot(0)["accept_hist"]
        self.assertEqual(len(h), 60)                         # HISTORY seconds, oldest first
        self.assertEqual(h[-1], 3.0)                         # 6 tokens over 2 windows
        self.assertIsNone(h[0])


class Routing(unittest.TestCase):
    """The line is the console's: never a reply token, never a log line."""

    def engine(self, log):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        script = Path(d.name) / "fake_engine.py"
        script.write_text(FAKE, encoding="utf-8")
        real = subprocess.Popen
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            return ProcessEngine("basalt", [], log=str(log))

    def test_the_reply_is_untouched_and_the_console_gets_the_line(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            engine = self.engine(log)
            self.addCleanup(engine.close)
            out = [t for t in engine.generate([1, 2, 3], 4, {}, threading.Event()) if t is not None]
            self.assertEqual(out, [65, 66])                  # the console line did not become a token or break the run
            self.assertEqual(engine.last["generated"], 2)
            deadline = time.monotonic() + 10
            while not engine.console.seen and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(engine.console.seen, "the console line was dropped instead of taken")
            self.assertEqual(engine.console.slot(0)["accept_pos"], [0.667, 0.333])
            written = log.read_text(encoding="utf-8").splitlines()
            self.assertNotIn(LINE, written)                  # protocol: not the engine talking to its log

    def test_a_console_line_never_reaches_the_engine_log_through_the_unparsed_writer(self):
        buf = io.StringIO()

        class Log:
            def write(self, text):
                buf.write(text)

        log_unparsed(LINE, Log())
        self.assertEqual(buf.getvalue(), "")


# READY with its input already gone: the console must not be what fails a start.
DEAF = r'''
import os, sys, time
os.close(0)              # the pipe's read end goes BEFORE READY, so the server's next write cannot race it
print("INFO engine=fake context=4096 stats=1", flush=True)
print("READY 4096 stop", flush=True)
time.sleep(5)
'''


class Asking(unittest.TestCase):
    """The console is asked for when the engine becomes usable: the tally then covers a request from its first window,
    and the ask is one line per process rather than one per request."""

    def engine(self, record, script=ASKING):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = Path(d.name) / "fake_engine.py"
        path.write_text(script, encoding="utf-8")
        real = subprocess.Popen

        def spawn(cmd, **kw):               # the engine's own env, plus where the fake is to write what it read
            kw["env"] = dict(kw.get("env") or os.environ, FAKE_RECORD=str(record))
            return real([sys.executable, str(path), *cmd[1:]], **kw)

        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(subprocess, "Popen", spawn):
            return ProcessEngine("basalt", [], log=str(Path(d.name) / "engine.log"))

    def words(self, record, at_least):
        """The command words the engine read, once that many have arrived (its writes are its own time)."""
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            got = record.read_text(encoding="utf-8").split() if record.exists() else []
            if len(got) >= at_least:
                return got
            time.sleep(0.05)
        return record.read_text(encoding="utf-8").split() if record.exists() else []

    def test_the_ask_comes_before_the_first_request(self):
        with tempfile.TemporaryDirectory() as d:
            record = Path(d) / "commands.txt"
            engine = self.engine(record)
            self.addCleanup(engine.close)
            out = [t for t in engine.generate([1, 2, 3], 2, {}, threading.Event()) if t is not None]
            self.assertEqual(out, [65])                       # the ask did not disturb the reply
            got = self.words(record, 2)
            self.assertEqual(got[0], "STATS", f"the engine read {got} before it read a request")
            self.assertEqual(got[1], "GEN")

    def test_one_ask_per_engine_process_not_per_request(self):
        with tempfile.TemporaryDirectory() as d:
            record = Path(d) / "commands.txt"
            engine = self.engine(record)
            self.addCleanup(engine.close)
            for _ in range(3):
                [t for t in engine.generate([1, 2, 3], 2, {}, threading.Event()) if t is not None]
            got = self.words(record, 4)
            self.assertEqual(got, ["STATS", "GEN", "GEN", "GEN"], "the console was asked for more than once per start")

    def test_an_engine_with_no_console_is_never_asked(self):
        """No `stats=` in INFO is the end of the conversation. The ask is not a harmless probe: `dispatch` takes a
        line the engine does not know as a request, so sending one to an older build spends the first real prompt on
        a tally nobody read - the page would simply stay empty either way."""
        with tempfile.TemporaryDirectory() as d:
            record = Path(d) / "commands.txt"
            unadvertised = ASKING.replace(" context=4096 stats=1", " context=4096")
            engine = self.engine(record, unadvertised)
            self.addCleanup(engine.close)
            out = [t for t in engine.generate([1, 2, 3], 2, {}, threading.Event()) if t is not None]
            self.assertEqual(out, [65])                         # the request it did not spend is the one that worked
            self.assertNotIn("STATS", self.words(record, 1), "asked an engine that advertised no console")

    def test_an_ask_that_finds_no_input_still_starts_the_engine(self):
        """The ask is best-effort: an engine that ends, or closes its input, between READY and here is a death the
        first request reports through the path that already reports every death. Failing the start from the ask would
        land in restart(), which retries only EngineStartError, and skip the retry it is there to do."""
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        script = Path(d.name) / "fake_engine.py"
        script.write_text(DEAF, encoding="utf-8")
        real = subprocess.Popen
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            engine = ProcessEngine("basalt", [], log=str(Path(d.name) / "engine.log"))
        self.addCleanup(engine.close)
        self.assertEqual(engine.max_context, 4096)             # READY was read: the start itself succeeded
        with self.assertRaises(EngineDied):                    # the death surfaces where it always has
            list(engine.generate([1, 2, 3], 2, {}, threading.Event()))


class SlotRow(unittest.TestCase):
    """The slot table carries the console's fields, and only once the engine has answered."""

    def service(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "Hi.")
        return Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))

    def test_no_console_and_no_lines_means_no_fields(self):
        row = self.service().slot_table()[0][0]
        for k in ("accept_pos", "accept_hist", "hit"):
            self.assertNotIn(k, row)                         # the pending-fields contract: absent, not None

    def test_a_line_from_the_engine_shows_up_on_its_slot(self):
        svc = self.service()
        con = ConsoleLines()
        con.feed("XSLOT 0 2 6 40 100 20 5 4/6,2/6")
        self.engine.console = con
        rows = svc.slot_table()[0]
        self.assertEqual(rows[0]["accept_pos"], [0.667, 0.333])
        self.assertEqual(rows[0]["hit"]["cpu"], 0.5)

    def test_another_slots_line_is_not_this_slots_figure(self):
        svc = self.service()
        con = ConsoleLines()
        con.feed("XSLOT 1 3 9 30 60 30 0 6/9")               # slot 1 ran; slot 0 did not
        self.engine.console = con
        self.assertIsNone(svc.slot_table()[0][0]["accept_pos"])

    def test_the_row_keeps_its_own_draft_counts(self):
        svc = self.service()
        con = ConsoleLines()
        con.feed("XSLOT 0 2 6 40 100 20 5 40/60,20/60")
        self.engine.console = con
        row = svc.slot_table()[0][0]
        self.assertEqual(row["accept_pos"], [0.667, 0.333])  # the console's, per position
        self.assertNotEqual(row.get("drafts_offered"), 120)  # and not the console's totals over the server's own


if __name__ == "__main__":
    unittest.main()
