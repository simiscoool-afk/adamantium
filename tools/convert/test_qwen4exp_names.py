"""What `default_name` calls a pack: the quant the file name states, and no other.

It used to answer `Qwen3.8-Flash-Next IQ3_XXS` for every pack built from a checkpoint — a guessed quant on a pack
that had never seen IQ3_XXS — and to build the name differently depending on `sections_from`, so the same file
converted two ways carried two names. `meta.name` is what the stats page and the quality tables quote, so a guess
there is a wrong number that looks like a fact.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arch import gguf_stem, for_architecture  # noqa: E402

ARCH = for_architecture("qwen4exp")
SHARD = "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00005.gguf"


class DefaultName(unittest.TestCase):
    def test_a_shard_keeps_the_quant_its_name_states(self):
        self.assertEqual(ARCH.default_name(SHARD, {}, True), "Qwen3.8-Flash-Next UD-Q4_K_XL")

    def test_a_checkpoint_build_gets_the_same_name_as_a_shard_build(self):
        """`sections_from` used to decide the name, so one file converted two ways said two things."""
        self.assertEqual(ARCH.default_name(SHARD, {}, False), "Qwen3.8-Flash-Next UD-Q4_K_XL")

    def test_no_tag_no_quant(self):
        self.assertEqual(ARCH.default_name("model-00001-of-00005.gguf", {}, False), "Qwen3.8-Flash-Next")
        self.assertEqual(ARCH.default_name("flash-next.gguf", {}, True), "Qwen3.8-Flash-Next")

    def test_a_dot_and_the_case_of_the_name_are_both_fine(self):
        self.assertEqual(ARCH.default_name("Qwen3.8-FLASH-NEXT.IQ3_S.GGUF", {}, True), "Qwen3.8-Flash-Next IQ3_S")

    def test_a_directory_path_is_read_by_its_file_name(self):
        self.assertEqual(ARCH.default_name("/models/fn/Qwen3.8-Flash-Next-Q8_0.gguf", {}, True),
                         "Qwen3.8-Flash-Next Q8_0")


class GgufStem(unittest.TestCase):
    def test_the_suffix_a_shard_carries_is_not_part_of_its_name(self):
        self.assertEqual(gguf_stem(SHARD), "Qwen3.8-Flash-Next-UD-Q4_K_XL")
        self.assertEqual(gguf_stem(Path("/tmp/x/Qwen3.8-Flash-Next-IQ3_S.gguf")), "Qwen3.8-Flash-Next-IQ3_S")
        self.assertEqual(gguf_stem("plain"), "plain")


if __name__ == "__main__":
    unittest.main()
