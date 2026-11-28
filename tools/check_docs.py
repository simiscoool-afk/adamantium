#!/usr/bin/env python3
"""The docs keep their own promises: links resolve, and the Chinese pages that exist stay honest.

Three rules, each with no legitimate exception in this repository, so a failure is always a defect to fix (in the docs,
or in this file if a rule has genuinely changed):

1. A relative link to a `.md` names a file that exists, and when it names a section, a heading that exists there.
   A reworded heading leaves its links behind. Anchors are per-language: a Chinese heading's anchor is Chinese, so a
   link copied from an English page into its mirror breaks even though the mirror has the same section.
2. Every page under `docs/zh/` has an English original. `docs/` is the source and the translation follows it, never the
   other way round, so a Chinese page whose English was renamed or dropped now contradicts the source. New pages need
   no translation: this fork documents in English.
3. Every page under `docs/zh/` links back to its English original in its first lines, by the right relative path.

    python3 tools/check_docs.py [PATH ...]      # defaults to docs/, the README and CONTRIBUTING pairs
Exit status 1 with one line per problem.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ZH = DOCS / "zh"
LINK = re.compile(r"\[[^\]]*\]\(\s*(?!https?://|mailto:)([^)\s]+)")
HEAD = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+?)[ \t]*$", re.M)
FENCE = re.compile(r"^ {0,3}(```|~~~)")


def anchor(heading: str) -> str:
    """The slug GitHub gives a heading: markup removed, punctuation dropped, spaces to hyphens, letters lowered. Letters
    of any script are kept, which is why a Chinese heading has a Chinese anchor. A repeated heading takes a `-1` suffix,
    which the base slug below already stands for."""
    text = re.sub(r"`([^`]*)`", r"\1", heading)                 # `code` keeps its text
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)        # a link keeps its label
    text = re.sub(r"[*_~]", "", text)                           # emphasis marks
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


def mirrors() -> list[str]:
    """Every Chinese page has its English original, and links back to it. Adding an English page asks for no
    translation; deleting or renaming one leaves a Chinese page stranded, and that is what this reports."""
    out = []
    en = {p.relative_to(DOCS) for p in DOCS.rglob("*.md") if p.relative_to(DOCS).parts[0] != "zh"}
    zh = {p.relative_to(ZH) for p in ZH.rglob("*.md")}
    for rel in sorted(str(r) for r in zh - en):
        out.append(f"{ZH / rel}: no English original (docs/{rel} is missing)")
    for rel in sorted(zh & en):
        page = ZH / rel
        want = f"]({'../' * len(rel.parts)}{rel})"
        if want not in page.read_text(encoding="utf-8")[:400]:
            got = re.findall(r"\[English\]\([^)]*\)", page.read_text(encoding="utf-8")[:400])
            out.append(f"{page}: links back to its English original as {want[2:-1]!r}, found {got or 'nothing'}")
    return out


def main(argv: list[str]) -> int:
    roots = [Path(a) for a in argv[1:]] or [DOCS, ROOT / "README.md", ROOT / "README.zh-CN.md",
                                            ROOT / "CONTRIBUTING.md", ROOT / "CONTRIBUTING.zh-CN.md"]
    files = [p for r in roots for p in ([r] if r.is_file() else sorted(r.rglob("*.md")))]
    bad = [line for f in files for line in bad_links(f)] + (mirrors() if DOCS.exists() else [])
    for line in bad:
        print(line)
    print(f"{len(files)} files, {len(bad)} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
