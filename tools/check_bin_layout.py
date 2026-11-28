#!/usr/bin/env python3
"""Keep every shipped binary in `bin/`, whatever generator the build uses.

A multi-config generator (Visual Studio, Xcode, Ninja Multi-Config) appends the configuration name to
`RUNTIME_OUTPUT_DIRECTORY` unless the per-configuration property is set too. That turned `bin/basalt` into
`bin/Debug/basalt.exe`, and three things followed: `data/` was no longer beside `bin/`, a bare `cmake --build`
silently built Debug (the first configuration), and `basalt serve` — which looks for the server package one
directory above its own binary — found `bin/` and answered `No module named 'serve'`. Upstream issue #11 was a
user hitting exactly this on Windows 11.

Two rules, both cheap to keep:

1. Nothing sets `RUNTIME_OUTPUT_DIRECTORY*` directly. The only place it may appear is inside `basalt_bin_dir()`,
   which sets the base property and all four per-configuration ones. Call that for any new binary that installs
   into `bin/`.
2. Every binary the project ships — the names in `SHIPPED` — is routed through it, and a multi-config build keeps
   `Release` first, so the same command line means the same build type on every platform.

    python3 tools/check_bin_layout.py
Exit status 1 with one line per problem.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ("basalt", "basalt-bench", "basalt-probe", "basalt-vision")
PROP = re.compile(r"RUNTIME_OUTPUT_DIRECTORY(_[A-Z]+)?\b")
CALL = re.compile(r"basalt_bin_dir\(\s*([A-Za-z0-9_.-]+)\s")
SETTING = re.compile(r"set_target_properties\s*\(")


def cmake_files() -> list[Path]:
    return sorted(p for p in ROOT.rglob("CMakeLists.txt") if "build" not in p.parts and ".git" not in p.parts)


def check_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines, bad, in_helper = text.splitlines(), [], False
    for n, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("function(basalt_bin_dir"):
            in_helper = True
        elif in_helper and stripped.startswith("endfunction()"):
            in_helper = False
        if PROP.search(line) and not in_helper and not stripped.startswith("#"):
            bad.append(f"{path}:{n}: sets RUNTIME_OUTPUT_DIRECTORY directly — call basalt_bin_dir(<target> <dir>) "
                       f"so a multi-config generator still puts the binary in bin/")
    if path == ROOT / "CMakeLists.txt":
        helpers = text[text.index("function(basalt_bin_dir"):] if "function(basalt_bin_dir" in text else ""
        helpers = helpers[:helpers.index("endfunction()")] if "endfunction()" in helpers else ""
        for suffix in ("", "_DEBUG", "_RELEASE", "_RELWITHDEBINFO", "_MINSIZEREL"):
            if not re.search(rf"RUNTIME_OUTPUT_DIRECTORY{suffix}\s+\${{dir}}", helpers):
                bad.append(f"{path}: basalt_bin_dir() does not set RUNTIME_OUTPUT_DIRECTORY{suffix}")
        cfg = re.search(r"set\(CMAKE_CONFIGURATION_TYPES\b", text)
        if cfg and not re.search(r"list\(PREPEND\s+\w+\s+Release\)", text):
            bad.append(f"{path}: CMAKE_CONFIGURATION_TYPES is set without putting Release first "
                       f"(a build that names no configuration takes the first one)")
    return bad


def main() -> int:
    files = cmake_files()
    texts = {f: f.read_text(encoding="utf-8", errors="replace") for f in files}
    routed = {m for t in texts.values() for m in CALL.findall(t)}
    bad = [line for f in files for line in check_file(f)]
    for name in SHIPPED:
        if name not in routed:
            where = "any CMake file" if len(files) > 1 else "CMakeLists.txt"
            bad.append(f"{ROOT / 'CMakeLists.txt'}: {name} is not routed through basalt_bin_dir() in {where}")
    for line in bad:
        print(line)
    print(f"{len(files)} CMake files, {len(bad)} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
