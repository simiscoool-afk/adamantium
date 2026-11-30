#!/usr/bin/env python3
"""The docs keep their own promises: every relative link resolves.

Two rules, each with no legitimate exception in this repository, so a failure is always a defect to fix (in the docs,
or in this file if a rule has genuinely changed):

1. A relative link to a `.md` names a file that exists. A page deleted or renamed leaves its links behind.
2. When a link names a section, that heading exists in the page. A reworded heading leaves its links behind.

Docs here are written in English only. The Simplified Chinese mirrors inherited from upstream were dropped from this
fork, so there is no translation to keep in step and nothing checks a `docs/zh/` tree.

    python3 tools/check_docs.py [PATH ...]      # defaults to docs/, the README and CONTRIBUTING
Exit status 1 with one line per problem.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
LINK = re.compile(r"\[[^\]]*\]\(\s*(?!https?://|mailto:)([^)\s]+)")
HEAD = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+?)[ \t]*$", re.M)
FENCE = re.compile(r"^ {0,3}(```|~~~)")


def anchor(heading: str) -> str:
    """The slug GitHub gives a heading: markup removed, punctuation dropped, spaces to hyphens, letters lowered. Word
    characters of any script are kept, `_` among them: GitHub anchors "Ampere (sm_86)" as `ampere-sm_86`. A repeated heading takes a `-1` suffix,
    which the base slug below already stands for."""
    text = re.sub(r"`([^`]*)`", r"\1", heading)                 # `code` keeps its text
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)        # a link keeps its label
    text = re.sub(r"\*\*|__|~~|\*|~", "", text)                 # emphasis; `_` is NOT emphasis here,
                                             # GitHub anchors "Ampere (sm_86)" as ampere-sm_86
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    return text.strip().lower().replace(" ", "-")


def blocks(path: Path) -> tuple[list[str], str]:
    """The file's heading anchors, and its text with fenced blocks removed (a link inside an example is not a claim
    about this repository)."""
    heads, prose, fenced = [], [], False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        prose.append(line)
        if m := HEAD.match(line):
            heads.append(anchor(m.group(1)))
    return heads, "\n".join(prose)


def bad_links(path: Path) -> list[str]:
    out = []
    _, prose = blocks(path)
    for m in LINK.finditer(prose):
        file, _, anchor_name = m.group(1).partition("#")
        to = path if not file else (path.parent / file).resolve()
        if not to.exists():
            out.append(f"{path}: {m.group(0).strip()}) -> no such file")
        elif to.suffix == ".md" and anchor_name:
            known = blocks(to)[0]
            if anchor_name.lower() not in known:
                near = sorted(a for a in known if a.startswith(anchor_name.split("-")[0])) or sorted(known)
                out.append(f"{path}: {m.group(0).strip()}) -> no section {anchor_name!r} in {to.name} "
                           f"({', '.join(near[:4]) if near else 'that page has no headings'})")
    return out


def main(argv: list[str]) -> int:
    roots = [Path(a) for a in argv[1:]] or [DOCS, ROOT / "README.md", ROOT / "CONTRIBUTING.md"]
    files = [p for r in roots for p in ([r] if r.is_file() else sorted(r.rglob("*.md")))]
    bad = [line for f in files for line in bad_links(f)]
    for line in bad:
        print(line)
    print(f"{len(files)} files, {len(bad)} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
