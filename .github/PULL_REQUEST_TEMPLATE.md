<!-- Delete this comment before posting. What a review here checks, in the order it fails. -->

**What changes, for someone reading the changelog**
One or two sentences about behaviour, not about which files were touched.

**Issue this fixes**
`Fixes #NN`, one per line, for every issue this change closes: GitHub closes them when it lands and the issue keeps a
link back to the code that answered it. Where a PR changes an issue's status without finishing it, name the issue and
say what is left. An issue nothing points at stays open after its fix ships, and the next reader has no way to find
the change that resolved it.

**What was measured, and where**
- [ ] `ctest --test-dir build -L cpu -LE avx512` (what CI's step selects, on Linux and Windows)
- [ ] `python -m pytest serve/tests -q -n auto` (CI's line; `-n 4` locally is the same tests)
- [ ] `node serve/tests/test_web_logs.cjs`, if the console page changed - pytest never collects a `.cjs` file
- [ ] The repo gates: `python3 tools/check_docs.py`, `python3 tools/check_model_layering.py`,
      `bash tools/check_platform_boundary.sh`, `bash tools/check_stderr_logging.sh`
- [ ] A new `tools/test_*.py` was added to the `Tool tests` step in `.github/workflows/ci.yml`. That step names
      files, so an unlisted one is written, passes at home, and never runs again — `tools/test_ci_tool_tests.py`
      now fails the build if it happens, and also if the step names a file that is gone.
- [ ] `gpu`-labelled tests, if the change can touch the engine - with which card, and its power limit
- [ ] `docs/precision/` updated in this change if numerics can move: weight formats, accumulation,
      KV or state formats, reduction order, the decode or MTP paths

**Parity, if a kernel changed**
The changed kernel against the current one and against a plain CPU reference, with random inputs and real
geometry. The engine's own kernels are the reference here - Strata's originals are not kept as oracles, and a
parity test that cannot fail is worse than none: say what you broke on purpose to prove the test bites.

**Quality, if an output can change**
PPL/KLD against the BF16 reference through the decode path (`basalt-bench --quality`). A change claimed
bitwise-neutral needs the greedy-identity check instead (`tools/greedy_identity.py`), which pins
`--adapt-swaps 0 --peer-adapt-swaps 0` for a reason: expert placement moves between requests otherwise, and an
unpinned comparison cannot see a difference that is not there. If neither ran, say that below.

**Not verified**
What was not run, and why. "No card available" is a fine answer. Silence is not: CI has no GPU, so a green
build says nothing about a kernel.

**Rules this repo holds you to**
Interfaces are never renamed - `bin/basalt`, `.basalt`, `basalt_config.json`, the `basalt_*` metric names,
`basalt.version`. No shims for a removed flag, field or path. Engine code names no OS or compiler; the seam is
`src/platform/`. Every engine stderr line goes through `include/basalt/log.hpp` with its real level, and lines
the server parses keep their text. Docs in English, no file over 300 lines, and the docs update lives in the same
change as the behaviour. Commits are small, in `area: what it does` form, and history is not rewritten.
