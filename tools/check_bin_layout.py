#!/usr/bin/env python3
"""Keep every shipped binary in `bin/`, whatever generator the build uses.

A multi-config generator (Visual Studio, Xcode, Ninja Multi-Config) appends the configuration name to
`RUNTIME_OUTPUT_DIRECTORY`, which turned `bin/basalt` into `bin/Debug/basalt.exe`. Three things followed: `data/` was
no longer beside `bin/`, and `basalt serve` — which looks for the server package one directory above its own binary —
found `bin/` and answered `No module named 'serve'`. Upstream issue #11 was a user hitting exactly this on Windows 11.
The fix is `basalt_ship_to_bin()`, which wraps the path in a generator expression so the suffix is not added; Basalt
0.6.0 grew the same helper, and it is kept name-identical here.

Three rules, all cheap to keep:

1. Nothing sets `RUNTIME_OUTPUT_DIRECTORY*` directly. It may appear only inside `basalt_ship_to_bin()`, and only in
   the generator-expression form — a plain path silently regresses for the configurations nobody thought of.
2. Every binary the project ships (the names in `SHIPPED`) is routed through the helper, and a multi-config build
   keeps `Release` first, so the same command line means the same build type on every platform.
3. The helper takes the source root as its second argument; `CMAKE_SOURCE_DIR`/`VISION_ROOT` stay at the call sites.

    python3 tools/check_bin_layout.py
Exit status 1 with one line per problem.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ("basalt", "basalt-bench", "basalt-probe", "basalt-vision")
HELPER = "basalt_ship_to_bin"
PROP = re.compile(r"RUNTIME_OUTPUT_DIRECTORY(_[A-Z]+)?\b")
CALL = re.compile(rf"{HELPER}\(\s*([A-Za-z0-9_.-]+)\s")


def cmake_files() -> list[Path]:
    return sorted(p for p in ROOT.rglob("CMakeLists.txt") if "build" not in p.parts and ".git" not in p.parts)


def helper_body(text: str) -> str:
    i = text.find(f"function({HELPER}")
    if i < 0:
        return ""
    rest = text[i:]
    j = rest.find("endfunction()")
    return rest[:j] if j >= 0 else ""


def check_file(path: Path, texts: dict[Path, str]) -> list[str]:
    text = texts[path]
    bad, in_helper = [], False
    for n, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith(f"function({HELPER}"):
            in_helper = True
        elif in_helper and stripped.startswith("endfunction()"):
            in_helper = False
        if PROP.search(line) and not in_helper and not stripped.startswith("#"):
            bad.append(f"{path}:{n}: sets RUNTIME_OUTPUT_DIRECTORY directly — call {HELPER}(<target> <dir>) so a "
                       f"multi-config generator still puts the binary in bin/")
    if f"function({HELPER}" in text:
        body = helper_body(text)
        if not re.search(r'RUNTIME_OUTPUT_DIRECTORY\s+"\$<1:\$\{dir\}>"', body):
            bad.append(f"{path}: {HELPER}() must set RUNTIME_OUTPUT_DIRECTORY to \"$<1:${{dir}}>\" — a plain path "
                       f"gets a per-configuration subdirectory from Visual Studio and Ninja Multi-Config")
        routed = {m for t in texts.values() for m in CALL.findall(t)}
        for name in SHIPPED:
            if name not in routed:
                bad.append(f"{path}: {name} is not routed through {HELPER}()")
        cfg = re.search(r"set\(CMAKE_CONFIGURATION_TYPES\b", text)
        if cfg and not re.search(r"list\(PREPEND\s+\w+\s+Release\)", text):
            bad.append(f"{path}: CMAKE_CONFIGURATION_TYPES is set without putting Release first "
                       f"(a build that names no configuration takes the first one)")
    return bad


def main() -> int:
    files = cmake_files()
    texts = {f: f.read_text(encoding="utf-8", errors="replace") for f in files}
    bad = [line for f in files for line in check_file(f, texts)]
    for line in bad:
        print(line)
    print(f"{len(files)} CMake files, {len(bad)} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
