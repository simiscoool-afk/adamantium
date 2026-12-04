"""`native()` names a tensor's shape, not the one layer Flash-Next happens to keep its n-gram table on.

`qwen4exp` stores a per-layer n-gram embedding (PLE), and the key tensor is served from the source bytes when it is
quantized in an encoding the engine reads. That test used to be `name == "blk.1.ple_key.weight"`, true only for the
second layer, because Flash-Next is the only model this fork had. On a Qwen4 release of the same architecture, every
other layer's key fell through to "needs a conversion", so a pack converted without `--compat-bf16` would fail - or,
worse, convert with the flag and silently round a table the engine could have read as it stood.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arch import for_architecture  # noqa: E402

ARCH = for_architecture("qwen4exp")


class NativePleKey(unittest.TestCase):
    def test_the_layer_flash_next_uses_still_reads_natively(self):
        self.assertTrue(ARCH.native("blk.1.ple_key.weight", "Q8_0"))
        self.assertTrue(ARCH.native("blk.1.ple_key.weight", "Q2_0"))

    def test_any_other_layer_is_meant_too(self):
        """The rule is the tensor's shape; the layer number belongs to one model's config."""
        self.assertTrue(ARCH.native("blk.7.ple_key.weight", "Q2_0"))
        self.assertTrue(ARCH.native("blk.23.ple_key.weight", "Q8_0"))

    def test_an_encoding_the_engine_cannot_read_is_still_a_conversion(self):
        self.assertFalse(ARCH.native("blk.7.ple_key.weight", "IQ4_XS"))

    def test_the_other_ple_tensors_are_still_converted(self):
        """Only the key is read from the source; the value table and the conv1d are listed for conversion."""
        self.assertFalse(ARCH.native("blk.7.ple_value.weight", "Q2_0"))        # FORM: to BF16
        self.assertFalse(ARCH.native("blk.7.ple_conv1d.weight", "F32"))       # FORM: narrowed to F16

    def test_an_unlisted_tensor_is_written_as_stored(self):
        self.assertTrue(ARCH.native("blk.3.attn_qkv.weight", "Q5_K_XL"))


if __name__ == "__main__":
    unittest.main()
