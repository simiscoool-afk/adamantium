"""`for_architecture` refuses a family it has no rules for, instead of converting it as Flash-Next.

This registry lookup used to end in `REGISTRY.get(name) or REGISTRY["qwen4exp"]`, so any unrecognised
`general.architecture` was mapped through Qwen3.8-Flash-Next's rules. The result was a pack of the right shape
holding the wrong tensors: it loads, it answers, and nothing says the mapping was invented.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arch import REGISTRY, UnknownArchitecture, for_architecture  # noqa: E402


class ForArchitecture(unittest.TestCase):
    def test_a_registered_family_gets_its_own_rules(self):
        self.assertIs(for_architecture("qwen4exp"), REGISTRY["qwen4exp"])

    def test_an_unregistered_family_is_refused_and_named_in_the_error(self):
        # Both values are architectures read out of real GGUF files on the maintainer's box: "qwen35moe" (a
        # Qwen3.6-35B-A3B quant) and "ernie5_5" (the ERNIE-5.5-Flash F8M4 shards). Under the fallback each was
        # written out as a Flash-Next pack without a word of complaint.
        for name in ("qwen35moe", "ernie5_5"):
            with self.subTest(name=name):
                with self.assertRaises(UnknownArchitecture) as cm:
                    for_architecture(name)
                msg = str(cm.exception)
                self.assertIn(name, msg, "the error has to name what it refused")
                self.assertIn("qwen4exp", msg, "and say which families it does know")

    def test_a_source_without_general_architecture_is_refused(self):
        # Missing metadata is not "assume the common case"; it is the same unknown with less evidence.
        for missing in (None, ""):
            with self.subTest(missing=repr(missing)):
                with self.assertRaises(UnknownArchitecture):
                    for_architecture(missing)

    def test_only_registered_families_are_acceptable(self):
        # Whatever the registry holds is exactly what converts; there is no second, implicit path.
        self.assertIn("qwen4exp", REGISTRY)
        with self.assertRaises(UnknownArchitecture):
            for_architecture("some_future_family")


if __name__ == "__main__":
    unittest.main()
