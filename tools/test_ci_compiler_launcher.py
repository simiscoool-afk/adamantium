"""The build jobs must not die because a cache could not be restored.

Measured on 2026-12-01 (`build-test (windows-2022)` of #54) and twice on 2026-12-10 (#109 and #113): the job failed
with `Restoring cache failed: Error: The process 'C:\\Program Files\\Git\\bin\\sh.exe' failed` inside
`./.github/actions/toolchain`, with **no compiler and no test ever run** - a red PR whose code was never compiled, and
a re-run was the whole fix each time. A cache is an optimization; when it fails, the job should still build, slower.

Making only that step non-fatal would trade one red for another, because both workflows passed
`-DCMAKE_<LANG>_COMPILER_LAUNCHER=ccache` unconditionally: with ccache missing, CMake prefixes every compile with a
program that is not there. So the launcher is passed only when ccache actually is, and these tests run that guard -
both of its branches, with PATH under test - rather than trusting its wording.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTION = ROOT / ".github" / "actions" / "toolchain" / "action.yml"
CI = ROOT / ".github" / "workflows" / "ci.yml"
RELEASE = ROOT / ".github" / "workflows" / "release.yml"
GUARD_STEP = "Compiler launcher only if ccache is there"
BASH = shutil.which("bash") or "/bin/bash"       # resolved once: the guard runs with PATH under test


def step_block(text: str, marker: str) -> str:
    """Every line of the step containing `marker`, found by list indentation rather than by an assumed one."""
    lines = text.split("\n")
    i = next((k for k, l in enumerate(lines) if marker in l), None)
    assert i is not None, f"nothing in the action mentions {marker!r}"
    start = max(k for k in range(i + 1) if lines[k].lstrip().startswith("- "))
    pad = len(lines[start]) - len(lines[start].lstrip())
    end = len(lines)
    for k in range(i + 1, len(lines)):
        if lines[k].strip() and len(lines[k]) - len(lines[k].lstrip()) == pad and lines[k].lstrip().startswith("- "):
            end = k
            break
    return "\n".join(lines[start:end])


def guard_script(action_text: str) -> str:
    """The shell of the guard step: its `run: |` block, dedented by its own common indentation."""
    block = step_block(action_text, f"- name: {GUARD_STEP}").split("\n")
    run_at = next((k for k, l in enumerate(block) if l.strip() == "run: |"), None)
    assert run_at is not None, f"step {GUARD_STEP!r} has no `run: |` block"
    body = [l for l in block[run_at + 1:] if l.strip()]
    pad = min(len(l) - len(l.lstrip()) for l in body)
    return "\n".join(l[pad:] for l in body)


def run_guard(script: str, with_ccache: bool) -> str:
    """Run the extracted shell the way the runner does, and return what it wrote to GITHUB_ENV.

    `with_ccache=False` runs it with an empty PATH, the strictest form of "not installed": everything the guard then
    runs has to be a shell builtin, which is the property that keeps a build alive through a missing cache.
    """
    with tempfile.TemporaryDirectory() as td:
        env_file = Path(td) / "github_env"
        env_file.write_text("", encoding="utf-8")
        if with_ccache:                           # a stub on PATH stands in for the runner having installed ccache
            stub = Path(td) / "ccache"
            stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            stub.chmod(0o755)
        env = dict(os.environ, GITHUB_ENV=str(env_file), PATH=td if with_ccache else "")
        r = subprocess.run([BASH, "-c", script], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, f"the guard exited {r.returncode}: {r.stderr.strip()[:200]}"
        assert not r.stderr.strip(), f"the guard wrote to stderr: {r.stderr.strip()[:200]}"
        return env_file.read_text(encoding="utf-8")


class CacheMustNotBreakTheBuild(unittest.TestCase):
    def setUp(self):
        self.assertTrue(ACTION.is_file(), f"{ACTION} is not where this test assumes it is")
        self.action = ACTION.read_text(encoding="utf-8")

    def test_the_ccache_step_cannot_fail_the_job(self):
        block = step_block(self.action, "hendrikmuhs/ccache-action")
        self.assertIn("continue-on-error: true", block,
                      "a failed cache restore ends the whole build job: it has done so on #54, #109 and #113, each "
                      "time with no compiler run and no test line in the log")
        for kept in ("max-size: 2G", "restore-keys:", "key:"):
            self.assertIn(kept, block, f"the ccache step lost `{kept}` on its way to being non-fatal")

    def test_no_workflow_names_the_launcher_unconditionally(self):
        for f in (CI, RELEASE):
            text = f.read_text(encoding="utf-8")
            self.assertNotIn("-DCMAKE_C_COMPILER_LAUNCHER=ccache", text,
                             f"{f.name} still names a ccache launcher even when ccache was never installed")
            self.assertIn("${{ env.CCACHE_FLAGS }}", text, f"{f.name} lost the guarded launcher flags")

    def test_the_guard_runs_before_any_configure(self):
        """The launcher reaches CMake through `GITHUB_ENV`, so the step that writes it has to precede every step that
        reads it - a reorder would silently configure without a launcher rather than fail loudly."""
        for f in (CI, RELEASE):
            text = f.read_text(encoding="utf-8")
            guard, cfg = text.find("toolchain"), text.find("- name: Configure")
            self.assertNotEqual(cfg, -1, f"{f.name} has no Configure step to check")
            self.assertLess(guard, cfg, f"{f.name} configures before the toolchain action ran")
            self.assertIn("CCACHE_FLAGS", text[cfg:], f"{f.name}'s Configure stopped reading the guarded flags")

    def test_the_guard_passes_the_launcher_when_ccache_is_there(self):
        out = run_guard(guard_script(self.action), with_ccache=True)
        self.assertIn("CCACHE_FLAGS=", out, "the guard writes nothing, so the configure step gets nothing")
        flags = out.split("CCACHE_FLAGS=", 1)[1]
        for lang in ("C", "CXX", "CUDA"):
            self.assertIn(f"-DCMAKE_{lang}_COMPILER_LAUNCHER=ccache", flags, f"the {lang} launcher is missing")

    def test_the_guard_passes_nothing_when_ccache_is_absent(self):
        out = run_guard(guard_script(self.action), with_ccache=False)
        self.assertIn("CCACHE_FLAGS=", out, "with ccache missing the guard must still define the variable: the runner "
                                           "treats an unset one differently from an empty one")
        self.assertNotIn("ccache", out.split("CCACHE_FLAGS=", 1)[1],
                         "a launcher naming a program that is not installed breaks every compile in the job")


if __name__ == "__main__":
    unittest.main()
