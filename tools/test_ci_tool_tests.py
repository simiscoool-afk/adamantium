"""Every `tools/test_*.py` has to be named in the `Tool tests` step, or it never runs.

Measured 2026-12-09: `tools/` holds five test files and the step in `.github/workflows/ci.yml` listed four.
`tools/test_check_docs.py` (2 tests, 13 subtests, added by `e11c87520` on 2026-11-30) had not run in CI once in
the nine days since it landed — it passes at HEAD, which is the point: a green checkmark was hiding a test that
was never executed. A step that enumerates files drifts the moment anyone adds one, and until this file existed
nothing said so.

The assertion covers itself: this file is only useful if it runs, so it fails if `ci.yml` does not list it too.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / ".github" / "workflows" / "ci.yml"
STEP = re.compile(r"- name: Tool tests\n\s+run: (.+)")
NAMED = re.compile(r"tools/(test_[A-Za-z0-9_]+\.py)")


class ToolTestsAllRun(unittest.TestCase):
    def setUp(self):
        self.assertTrue(CI.is_file(), f"{CI} is not where this test assumes it is")
        self.text = CI.read_text(encoding="utf-8")

    def step(self) -> str:
        m = STEP.search(self.text)
        self.assertIsNotNone(m, "no step named 'Tool tests' in ci.yml — if it was renamed, update this test")
        return m.group(1)

    def test_every_tool_test_on_disk_is_named_in_ci(self):
        named = set(NAMED.findall(self.step()))
        on_disk = {p.name for p in (ROOT / "tools").glob("test_*.py")}
        self.assertEqual(
            sorted(on_disk - named), [],
            f"these exist but ci.yml never runs them (it names: {sorted(named)})",
        )

    def test_ci_names_no_tool_test_that_has_been_removed(self):
        """The other direction: a file list that outlives its files reports a suite that no longer exists."""
        named = set(NAMED.findall(self.step()))
        on_disk = {p.name for p in (ROOT / "tools").glob("test_*.py")}
        self.assertEqual(
            sorted(named - on_disk), [],
            "ci.yml names test files that are not in tools/ — remove them from the step or restore the files",
        )

    def test_the_step_still_uses_a_file_list(self):
        """If someone replaces the list with a `pytest tools -q` glob, this test is the wrong guard: say so loudly."""
        self.assertRegex(
            self.step(), r"tools/test_\w+\.py.*tools/test_",
            "the Tool tests step no longer enumerates files, so this guard is obsolete — delete it",
        )


if __name__ == "__main__":
    unittest.main()
