"""llama.cpp's merged Qwen4 weights are split back into the tensors the engine names.

Ported from upstream's `test_convert_qwen4exp_gguf.py`, taking the half this fork can run. The other half of that
file converts tiny real GGUFs from `BASALT_QWEN4_GGUF_DIR`, a directory produced by a proof-of-concept script
(`~/poc/qwen4/mk_gguf.py`) that is not in either repository - a test nobody here can execute is not evidence, so it
is left out rather than carried as decoration.

The assertions are the byte arithmetic, not just the names: a half that lands at the wrong offset reads the other
half's weights and still produces a pack of the right shape.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arch as A  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import TensorInfo  # noqa: E402

KV = {"qwen4exp.ssm.state_size": 8, "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 4,
      "qwen4exp.hyper_connection.low_rank": 6, "qwen4exp.hyper_connection.count": 4}


class FakeModel:
    """Only `where` is read: the halves are views of bytes a real shard would hold."""

    def __init__(self, tensors):
        self.where = {t.name: (None, t, Path("a.gguf")) for t in tensors}


class SplitMergedTest(unittest.TestCase):
    def split(self, tensors, kv=KV):
        model = FakeModel(tensors)
        A.for_architecture("qwen4exp").split_source(model, kv)
        return {n: (t.shape, t.offset, t.type_name) for n, (_, t, _) in model.where.items()}

    def test_each_merged_weight_is_two_views_of_its_rows(self):
        conv, value = 2 * 2 * 8 + 4 * 8, 4 * 8
        got = self.split([
            TensorInfo("blk.0.attn_qkv_gate.weight", [64, conv + value], 8, "Q8_0", 1000),
            TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 5000),
            TensorInfo("blk.3.hc_attn_down_inject.weight", [96, 10], 30, "BF16", 7000),
            TensorInfo("blk.3.hc_ffn_down_inject.weight", [96, 10], 30, "BF16", 9000),
            TensorInfo("blk.3.attn_q.weight", [64, 16], 8, "Q8_0", 11000)])
        row_q8 = 64 // 32 * 34
        self.assertEqual(got["blk.0.attn_qkv.weight"], ([64, conv], 1000, "Q8_0"))
        self.assertEqual(got["blk.0.attn_gate.weight"], ([64, value], 1000 + conv * row_q8, "Q8_0"))
        self.assertEqual(got["blk.0.ssm_beta.weight"], ([64, 4], 5000, "BF16"))
        self.assertEqual(got["blk.0.ssm_alpha.weight"], ([64, 4], 5000 + 4 * 64 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_down.weight"], ([96, 6], 7000, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_inject.weight"], ([96, 4], 7000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_ffn_inject.weight"], ([96, 4], 9000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.attn_q.weight"], ([64, 16], 11000, "Q8_0"))
        self.assertFalse([n for n in got if "gate.weight" in n and "attn_qkv_gate" in n or "inject" in n and "down_inject" in n],
                         "the merged name must be gone, not left beside its halves")

    def test_a_merged_weight_of_the_wrong_height_is_refused(self):
        with self.assertRaises(S.ConvertError):
            self.split([TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 9], 30, "BF16", 0)])

    def test_a_merged_weight_from_a_pack_without_the_architecture_keys_names_them(self):
        """The reachable version of the same refusal: a GGUF that carries llama.cpp's merged name but none of the
        `qwen4exp.*` keys has no height to check against. An operator reading this has to learn which keys to set."""
        with self.assertRaises(S.ConvertError) as e:
            self.split([TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 0)], kv={})
        self.assertIn("hyper_connection", str(e.exception))

    def test_a_merged_weight_that_is_not_a_matrix_is_refused_rather_than_crashing(self):
        """A height comes from `shape[1]`, so a tensor stored flat has none, and a flat tensor with no
        architecture keys has a wanted height of 0 too — the two match, and the byte count is next, divided by that
        zero. A crash is not a diagnosis of a malformed pack, so the height guard is checked against 0 first."""
        with self.assertRaises(S.ConvertError):
            self.split([TensorInfo("blk.0.ssm_beta_alpha.weight", [32], 30, "BF16", 0)], kv={})

    def test_flash_nexts_unmerged_tensors_are_untouched(self):
        t = [TensorInfo("blk.0.attn_qkv.weight", [64, 48], 8, "Q8_0", 0),
             TensorInfo("blk.0.attn_gate.weight", [64, 32], 8, "Q8_0", 48 * 68)]
        self.assertEqual(set(self.split(t)), {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"})

    def test_the_two_halves_together_are_the_bytes_of_the_merged_tensor(self):
        """The rule that makes a view legal: blocks run along the first axis, so a column range is contiguous."""
        merged = TensorInfo("blk.0.hc_ffn_down_inject.weight", [96, 10], 8, "Q8_0", 4096)
        got = self.split([merged])
        per = merged.expected_bytes() // 10
        self.assertEqual(got["blk.0.hc_ffn_down.weight"][1], 4096)
        self.assertEqual(got["blk.0.hc_ffn_inject.weight"][1], 4096 + 6 * per)
        self.assertEqual(6 * per + 4 * per, merged.expected_bytes())


class WiredIntoTheConversion(unittest.TestCase):
    def test_convert_py_asks_the_architecture_to_split_its_source_before_reading_it(self):
        """A hook nothing calls converts nothing, and the position is the part that breaks silently: the split has
        to happen before any section, index or `check` looks a tensor up in `where`."""
        src = (Path(__file__).resolve().parent / "convert.py").read_text(encoding="utf-8")
        self.assertIn("arch.split_source(model,", src)
        self.assertLess(src.index("arch.split_source(model,"), src.index("kv, tensors = source_tensors(model,"))

    def test_the_base_class_leaves_a_family_that_merges_nothing_alone(self):
        model = FakeModel([TensorInfo("blk.0.attn_qkv.weight", [64, 48], 8, "Q8_0", 0)])
        A.Arch().split_source(model, KV)
        self.assertEqual(list(model.where), ["blk.0.attn_qkv.weight"])


if __name__ == "__main__":
    unittest.main()
