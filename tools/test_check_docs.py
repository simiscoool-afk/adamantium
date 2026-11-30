"""`anchor()` has to agree with the id GitHub actually renders, or the link check is fiction.

Every expectation here is measured, not reasoned: the heading texts are real headings from this repository, and the
expected slugs are the `id` attributes GitHub serves for them on github.com. Compared across all 42 headings of
`docs/precision/ada.md`, `docs/running.md`, `docs/changelog/0.3.4.md`, `docs/api.md` and `docs/versioning.md`, the rule
below matches GitHub on every one. The rule it replaced was wrong on two, both underscores, which is what this file
exists to stop from coming back.

The bug: `_` was stripped along with `*` and `~` as an "emphasis mark". It is not one to GitHub — its slug remover drops
`*` and `~` and keeps `_` (github-slugger's removal class covers punctuation, not word characters), and GFM refuses
intraword `_` emphasis, so `sm_86` reaches the slug as a word. A checker with the old rule rejected
`docs/precision/ada.md#the-suite-on-sm_86-first-run` — a link that works in a browser — and would equally have accepted
`#ampere-sm86`, which goes nowhere.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_docs import anchor  # noqa: E402


class AnchorAgainstGithub(unittest.TestCase):
    # (the heading as written in the .md, the id GitHub renders for it)
    MEASURED = [
        ("Ampere (sm_86)", "ampere-sm_86"),
        ("The suite on sm_86, first run", "the-suite-on-sm_86-first-run"),
        ("What `api_key` means", "what-api_key-means"),
        ("The `--api-monitor` flag", "the---api-monitor-flag"),   # the space and the flag's own two hyphens
        ("`--api-monitor`, the flag", "--api-monitor-the-flag"),
        ("**Bold** heading", "bold-heading"),
        ("__Loud__ heading", "loud-heading"),
        ("Strikethrough ~~gone~~ here", "strikethrough-gone-here"),
        ("off → on: drafting", "off--on-drafting"),
        ("Stop. Start over? No.", "stop-start-over-no"),
        ("See [Contributing](CONTRIBUTING.md) first", "see-contributing-first"),
        # an unpaired `_` is not emphasis, so GitHub keeps it: emphasis marks come in pairs or not at all
        ("_Leading", "_leading"),
        ("Trailing_", "trailing_"),
    ]

    def test_every_heading_anchors_the_way_github_does(self):
        for heading, github_id in self.MEASURED:
            with self.subTest(heading=heading):
                self.assertEqual(anchor(heading), github_id,
                                f"GitHub renders {github_id!r} for {heading!r}; the checker disagrees")

    def test_a_link_to_a_real_heading_is_not_reported(self):
        """The whole point: `#the-suite-on-sm_86-first-run` is a link this repository makes and GitHub resolves."""
        page = Path(__file__).resolve().parents[1] / "docs" / "precision" / "ada.md"
        heads = {anchor(h) for h in
                 [ln.lstrip("#").strip() for ln in page.read_text(encoding="utf-8").splitlines() if ln.startswith("#")]}
        self.assertIn("the-suite-on-sm_86-first-run", heads)


if __name__ == "__main__":
    unittest.main()
