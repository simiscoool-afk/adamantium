# Versioning

Adamantium's release numbers live on the upstream line the tree is built on, and never take a
number upstream has already used.

That is a constraint, not a preference. The repository carries upstream's tags:
`v0.4.0`, `v0.4.1`, `v0.5.0`, `v0.5.5`, `v0.5.6`, `v0.5.7` and `v0.6.0` are Basalt's, none of
them is on this `main`, and they are still in the object store where any `git fetch` brings
them. So a scheme like "we'll number ours above theirs" has a short shelf life — Basalt put
out seven releases in the sixteen days after it left 0.3 behind, and any number above them is
theirs within weeks.

The 0.3 line runs the other way. Upstream closed it at 0.3.3 on 2026-11-12 and shipped 0.4.0
two days later; it has not looked back since. Numbers from `0.3.4` up are therefore free, and
`0.3.4` and `0.3.5` are already Adamantium's.

| Situation | Number |
|---|---|
| Any Adamantium release while the tree is Basalt 0.3.x — patch or substantial | the next free `0.3.N`. A minor bump is upstream's to grant, not ours. |
| Rebased onto a newer upstream | their number, continued above wherever they are: rebased onto Basalt 0.6.x, the next release is `0.6.1` or later. |
| Any number that already exists as a tag here | never. Check before deciding, not after: `git tag -l "v0.4.0"`. |

What the number is worth to a reader is provenance, not scale: `0.3.7` says "Basalt 0.3.3 plus
Adamantium's work", which for a hardware-support fork is the most useful thing a version can
carry. Scale belongs to the [changelog](changelog/index.md), where the size of a release is
visible anyway.

A consequence worth knowing before you need it: a version bump is not a cheap edit. The
version reaches the engine as a generated header (`cmake/version.hpp.in`), so only the files
that report it rebuild — but the tags and the archives are named from it, and any release
whose C++ actually changed pays a full build on both platforms.

## Cutting a release

1. Land the release PR: the `project(basalt VERSION …)` bump, the new
   `docs/changelog/<version>.md`, and its row in `docs/changelog/index.md` (plus the Chinese
   mirror of any page it touches).
2. Wait for CI green on `main`. Tag the commit that was green — an annotated tag whose subject
   is the release title — and push only the tag.
3. `gh release create <tag> --notes-file docs/changelog/<version>.md`, with relative links in
   the notes rewritten to `…/blob/<tag>/…` so they resolve on the release page. Create it as a
   user, not with `GITHUB_TOKEN`: a release made by the workflow token does not start
   workflows.
4. `release.yml` builds the tag on `ubuntu-24.04` and `windows-2022` and attaches
   `basalt-<tag>-linux-x64.tar.gz` and `basalt-<tag>-windows-x64.zip`. Nothing is packaged
   locally.
5. Check what landed, rather than that it landed: the archive should carry the version in
   `bin/basalt` and contain the files the release says it changed.
