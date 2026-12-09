"""The port-comparison gate gets a verdict here, from fake engines, without a card.

    python3 -m unittest tools.test_greedy_identity

`tools/greedy_identity.py` answers the question a bitwise-neutral port rests on: do two engine builds give the
same greedy tokens? Its exit code decides merges, so the comparison itself has to be checked: which flags
reach the engine, what a request line looks like, how a reply is read, and what the tool says when the builds
disagree. The fakes below speak the protocol the engine speaks on stdin and stdout (`READY`, `T <id>`, `DONE`,
`ERR`, `QUIT`), so every path runs with no GPU and no engine build. Spawning a scripted engine needs a POSIX
exec, so those cases are skipped elsewhere; the argument handling runs everywhere.
"""
import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "greedy_identity.py"

# the fixtures this test writes, and the id range the fake engine answers each one with
FIXTURES = {"conv": "10,11,12", "struct": "20,21", "prose": "30"}
BASES = {ids: 1000 * (i + 1) for i, ids in enumerate(sorted(FIXTURES.values()))}

# FAIL is baked into the script rather than passed on the command line: the tool builds the engine's argv,
# so a test cannot add an argument of its own to it.
FAKE = """#!{python}
import json, sys
FAIL = {fail!r}              # None | "no-ready" | "say-err" | "no-done"
DIFF_IDS, DIFF_AT = {diff!r}
SHORT_IDS, SHORT_BY = {short!r}
argv = sys.argv[1:]
if FAIL == "no-ready":
    sys.exit(3)
print("READY", flush=True)
asked = []
for line in sys.stdin:
    asked.append(line.strip())
    parts = line.split()
    if parts and parts[0] == "QUIT":
        break
    if not parts or parts[0] != "GEN":
        continue
    count, ids = int(parts[1]), parts[-1]
    if FAIL == "say-err":
        print("ERR the fake engine refused", flush=True)
        continue
    start = {bases}.get(ids, 9000)
    if ids == SHORT_IDS:
        count -= SHORT_BY
    for i in range(count):
        token = start + i
        if ids == DIFF_IDS and i == DIFF_AT:
            token += 7
        print("T", token, flush=True)
    if FAIL == "no-done":
        sys.exit(4)           # the reply stops mid-stream: no DONE, the pipe closes
    print("DONE", flush=True)
with open({log!r}, "w") as handle:
    json.dump(dict(argv=argv, asked=asked), handle)
"""


def fake_engine(directory: Path, name: str, log: Path, *, differ_at=None, short=None, fail=None) -> Path:
    """An executable that answers `GEN` the way the engine does.

    `differ_at` is (fixture ids, token index); `short` is (fixture ids, how many tokens to drop).
    """
    path = directory / name
    diff = ("", -1) if differ_at is None else differ_at
    short_ = ("", 0) if short is None else short
    path.write_text(FAKE.format(python=sys.executable, bases=BASES, log=str(log), diff=diff,
                                short=short_, fail=fail))
    # Popen execs this by path, so the mode has to carry the execute bit
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return path


def load_tool():
    spec = importlib.util.spec_from_file_location("greedy_identity", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call_main(tool, argv):
    """main() reads sys.argv, so the arguments are set the way a shell would set them."""
    saved = sys.argv
    sys.argv = ["greedy_identity.py", *argv]
    out, err = StringIO(), StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(err):
            code = tool.main()
    finally:
        sys.argv = saved
    return code, out.getvalue() + err.getvalue()


class SetArgs(unittest.TestCase):
    """A flag after `--` replaces the base argument of that name; a flag without a value eats nothing."""

    def setUp(self):
        self.tool = load_tool()

    def test_replaces_in_place_and_keeps_the_neighbours(self):
        out = self.tool.set_args(["--spec", "7", "--max-context", "8192"], ["--spec", "0"])
        self.assertEqual(out, ["--spec", "0", "--max-context", "8192"])

    def test_appends_a_flag_that_is_not_in_the_base(self):
        self.assertEqual(self.tool.set_args(["--spec", "7"], ["--prompt-cache", "0"]),
                         ["--spec", "7", "--prompt-cache", "0"])

    def test_a_valueless_flag_does_not_swallow_the_flag_after_it(self):
        out = self.tool.set_args(["--spec", "7"], ["--greedy", "--spec", "0"])
        self.assertEqual(out, ["--spec", "0", "--greedy"])

    def test_a_value_becomes_a_switch(self):
        out = self.tool.set_args(["--expert-cache", "12", "--spec", "7"], ["--expert-cache"])
        self.assertEqual(out, ["--expert-cache", "--spec", "7"])


class FixtureInput(unittest.TestCase):
    def setUp(self):
        self.tool = load_tool()
        self.dir = Path(tempfile.mkdtemp(prefix="gi-fixture-"))
        for name, ids in FIXTURES.items():
            (self.dir / f"{name}.ids").write_text(ids + "\n")

    def test_a_missing_fixture_is_refused_with_its_path(self):
        (self.dir / "prose.ids").unlink()
        code, text = call_main(self.tool, ["ref", "new", "--model", "M.basalt", "--fixtures", str(self.dir)])
        self.assertEqual(code, 2)
        self.assertIn("prose.ids", text)

    def test_no_engine_starts_for_a_missing_fixture(self):
        (self.dir / "conv.ids").unlink()
        log = self.dir / "ref.json"
        fake = fake_engine(self.dir, "fake-both", log)
        call_main(self.tool, [str(fake), str(fake), "--model", "M.basalt", "--fixtures", str(self.dir)])
        self.assertFalse(log.exists(), "an engine was started before the fixtures were checked")


@unittest.skipUnless(os.name == "posix", "the fake engine is exec'd by path, which needs a POSIX shebang")
class Comparison(unittest.TestCase):
    """The end of the tool: what reaches the engine, and what the verdict says."""

    def setUp(self):
        self.tool = load_tool()
        self.dir = Path(tempfile.mkdtemp(prefix="gi-run-"))
        for name, ids in FIXTURES.items():
            (self.dir / f"{name}.ids").write_text(ids + "\n")
        self.model = str(self.dir / "M.basalt")

    def run_tool(self, ref, new, extra=()):
        """As the gate runs it: a process whose exit code and stdout decide a merge. In-process capture would
        hide anything the interpreter reports while the pipes close, which is exactly one failure mode."""
        p = subprocess.run([sys.executable, str(TOOL), str(ref), str(new), "--model", self.model,
                            "--fixtures", str(self.dir), "--tokens", "5", *extra],
                           capture_output=True, text=True, timeout=180)
        return p.returncode, p.stdout + p.stderr

    def test_the_base_arguments_reach_the_engine(self):
        log = self.dir / "ref.json"
        fake = fake_engine(self.dir, "fake-both", log)
        code, text = self.run_tool(fake, fake)
        self.assertEqual(code, 0, text)
        argv = json.loads(log.read_text())["argv"]
        for flag in ("--serve", "--model", "--spec", "7", "--max-context", "8192"):
            self.assertIn(flag, argv)
        # placement is pinned off, or two builds could differ by where an expert landed rather than by code
        self.assertEqual(argv[argv.index("--adapt-swaps") + 1], "0")
        self.assertEqual(argv[argv.index("--peer-adapt-swaps") + 1], "0")

    def test_every_request_is_greedy_and_the_session_ends_with_quit(self):
        log = self.dir / "ref.json"
        fake = fake_engine(self.dir, "fake-both", log)
        self.run_tool(fake, fake)
        asked = json.loads(log.read_text())["asked"]
        self.assertEqual([line.split()[0] for line in asked], ["GEN", "GEN", "GEN", "QUIT"])
        for line in asked[:-1]:
            self.assertIn("temperature=0", line)
            self.assertEqual(line.split()[1], "5")

    def test_two_builds_that_agree_say_identical(self):
        log = self.dir / "ref.json"
        fake = fake_engine(self.dir, "fake-both", log)
        code, text = self.run_tool(fake, fake)
        self.assertEqual(code, 0, text)
        self.assertIn("GREEDY IDENTICAL", text)

    def test_a_differing_build_names_the_fixture_and_the_token_index(self):
        ref = fake_engine(self.dir, "fake-ref", self.dir / "ref.json")
        new = fake_engine(self.dir, "fake-new", self.dir / "new.json", differ_at=("10,11,12", 3))
        code, text = self.run_tool(ref, new)
        self.assertEqual(code, 1, text)
        self.assertIn("GREEDY DIFFERS: conv, token 3", text)

    def test_a_difference_on_the_last_fixture_is_still_found(self):
        ref = fake_engine(self.dir, "fake-ref", self.dir / "ref.json")
        new = fake_engine(self.dir, "fake-new", self.dir / "new.json", differ_at=("30", 4))
        code, text = self.run_tool(ref, new)
        self.assertEqual(code, 1, text)
        self.assertIn("GREEDY DIFFERS: prose", text)

    def test_a_shorter_reply_is_a_difference_not_a_prefix_match(self):
        """A build that answers four tokens where the other answered five is not the same build. Comparing
        only as far as the shorter one goes would call that a match, which is the mistake this guards."""
        ref = fake_engine(self.dir, "fake-ref", self.dir / "ref.json")
        new = fake_engine(self.dir, "fake-new", self.dir / "new.json", short=("20,21", 1))
        code, text = self.run_tool(ref, new)
        self.assertEqual(code, 1, text)
        self.assertIn("GREEDY DIFFERS: struct", text)

    def test_a_reply_that_stops_mid_stream_is_a_failed_engine_not_an_empty_answer(self):
        """Tokens without their `DONE` are a broken pipe, not a reply of that length: read as a reply it
        would compare against the other build's full answer and be called a difference, sending someone
        looking for a numerical change that is not there. The failure has to arrive as the one line that
        names which side died, because this verdict decides merges and a traceback decides nothing."""
        ref = fake_engine(self.dir, "fake-ref", self.dir / "ref.json", fail="no-done")
        new = fake_engine(self.dir, "fake-new", self.dir / "new.json")
        code, text = self.run_tool(ref, new)
        self.assertEqual(code, 2, text)
        self.assertIn("the ref engine failed", text)
        for verdict in ("GREEDY IDENTICAL", "GREEDY DIFFERS"):
            self.assertNotIn(verdict, text)
        for leak in ("Traceback", "BrokenPipeError"):
            self.assertNotIn(leak, text, f"the gate reported itself instead of the engine: {text}")

    def test_an_engine_that_answers_err_is_not_reported_as_a_mismatch(self):
        ref = fake_engine(self.dir, "fake-ref", self.dir / "ref.json", fail="say-err")
        new = fake_engine(self.dir, "fake-new", self.dir / "new.json")
        code, text = self.run_tool(ref, new)
        self.assertEqual(code, 2, text)
        self.assertIn("the ref engine failed", text)
        self.assertNotIn("GREEDY DIFFERS", text)

    def test_an_engine_that_never_says_ready_is_a_failure_not_an_empty_match(self):
        ref = fake_engine(self.dir, "fake-ref", self.dir / "ref.json", fail="no-ready")
        new = fake_engine(self.dir, "fake-new", self.dir / "new.json")
        code, text = self.run_tool(ref, new)
        self.assertEqual(code, 2, text)
        self.assertIn("the ref engine failed", text)
        self.assertNotIn("GREEDY IDENTICAL", text)

    def test_flags_after_the_separator_replace_the_base_and_are_not_duplicated(self):
        log = self.dir / "ref.json"
        fake = fake_engine(self.dir, "fake-both", log)
        self.run_tool(fake, fake, extra=["--", "--spec", "0", "--prompt-cache", "0"])
        argv = json.loads(log.read_text())["argv"]
        self.assertEqual(argv[argv.index("--spec") + 1], "0")
        self.assertEqual(argv[argv.index("--prompt-cache") + 1], "0")
        self.assertEqual(argv.count("--spec"), 1, f"--spec given twice: {argv}")


if __name__ == "__main__":
    unittest.main()
