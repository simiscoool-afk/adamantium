"""A requant's sources are checked before they are compared.

`--requant-dense-q6k` reads two things per row range: the pack's own Q8_0 values and the BF16 checkpoint it is asked
to match against. Neither was checked for non-finite values, and the comparison that follows cannot report one - the
distance of a NaN is a NaN, `NaN > 1.05` is False, and Python's `max(0.0, nan)` returns **0.0**. So a checkpoint
holding a NaN did not merely pass the mismatch guard: the run printed `max BF16-to-Q8_0 distance 0.000 steps`, wrote a
pack, and said nothing was wrong.

These tests call the worker directly, which is also the coverage gap that let it through - the one existing requant
test (`test_pack_rewrite`) passes `checkpoint=None` and so never reaches the comparison at all.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_sections as S  # noqa: E402

NE0, ROWS = 128, 2          # 256 values: one Q6_K block, the smallest legal tensor
BF16_NAN, BF16_INF = 0x7FC0, 0x7F80          # the u2 patterns for a quiet NaN and a +Inf


def fixtures(t: Path, corrupt_at: int | None = None, pattern: int = BF16_NAN):
    """A pack holding Q8_0 bytes for a small finite tensor, and a BF16 source beside it."""
    values = (np.random.default_rng(3).standard_normal((ROWS, NE0)) * 0.02).astype(np.float32)
    pack = t / "base.q8"
    pack.write_bytes(S.q8_0(values))
    u16 = np.zeros(ROWS * NE0, dtype="<u2")
    for i, v in enumerate(values.reshape(-1)):
        u16[i] = int(np.float32(v).view(np.uint32)) >> 16          # BF16: the top half of the FP32 bits
    if corrupt_at is not None:
        u16[corrupt_at] = pattern
    src = t / "source.bin"
    src.write_bytes(u16.tobytes())
    return str(pack), str(src)


class NonFiniteRequantSource(unittest.TestCase):
    def job(self, pack, src, name="blk.0.attn_qkv.weight"):
        return S._q6k_job((name, pack, 0, NE0, 0, ROWS, src, 0, None))

    def test_a_nan_in_the_bf16_source_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack, src = fixtures(Path(tmp), corrupt_at=7)
            with self.assertRaises(S.ConvertError) as cm:
                self.job(pack, src)
            text = str(cm.exception)
            self.assertIn("blk.0.attn_qkv.weight", text, "the refusal does not name the tensor an operator must fix")
            self.assertIn("non-finite", text.lower())

    def test_an_inf_in_the_bf16_source_is_refused_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack, src = fixtures(Path(tmp), corrupt_at=0, pattern=BF16_INF)
            with self.assertRaises(S.ConvertError):
                self.job(pack, src)

    def test_a_finite_source_still_quantises_as_before(self):
        """The refusal must not become a refusal of everything: the good path returns its bytes and a real distance."""
        with tempfile.TemporaryDirectory() as tmp:
            pack, src = fixtures(Path(tmp))
            blob, worst = self.job(pack, src)
            want = -(-ROWS * NE0 // S.Q6K_BLOCK) * S.Q6K_BYTES
            self.assertEqual(want, len(blob), f"unexpected Q6_K size for {ROWS} rows of {NE0}")
            self.assertTrue(np.isfinite(worst), f"the distance came back {worst!r}")
            self.assertLessEqual(worst, 1.05, f"a finite source should match its own Q8_0: {worst}")

    def test_a_pack_whose_q8_0_scale_is_nan_is_refused(self):
        """The other input, and the one that says which file to go look at. A Q8_0 block is an f16 scale plus 32
        nibble bytes, and a scale of 0x7FC0 makes every value of the block NaN (0 x NaN is NaN) - so the pack itself
        can be the corrupt side, and the message has to say so rather than blame the checkpoint."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            block = bytearray()
            for _ in range(ROWS * NE0 // 32):
                block += (0x7FC0).to_bytes(2, "little") + bytes(32)   # NaN scale, zero nibbles
            pack = t / "corrupt.q8"
            pack.write_bytes(bytes(block))
            with self.assertRaises(S.ConvertError) as cm:
                S._q6k_job(("blk.0.attn_qkv.weight", str(pack), 0, NE0, 0, ROWS, None, 0, None))
            self.assertIn("not finite", str(cm.exception).lower())
            self.assertIn("corrupt.q8", str(cm.exception), "the refusal does not name the file that is corrupt")

    def test_the_distance_guard_fails_closed_on_a_nan(self):
        """`worst > 1.05` is the wrong shape for a number that may not be a number: NaN compares False against
        everything, so the guard lets it through. `not (worst <= 1.05)` does not."""
        self.assertFalse(float("nan") > 1.05, "the old guard would have accepted this")
        self.assertTrue(not (float("nan") <= 1.05), "the new guard must reject it")


class DistanceGuard(unittest.TestCase):
    """The guard in `DenseQ6K.chunks`, driven directly: the checks above stop a NaN reaching here, and this one is the
    reason a future check cannot be added in the wrong place and reopen the hole."""

    class Pool:
        def __init__(self, results):
            self.results = results

        def imap(self, fn, jobs, chunksize=1):
            return iter(self.results)

    class Held:                       # only what chunks() reads of a DenseQ6K
        worst = 0.0

        def jobs(self, name, info, pack, gguf_off):
            return iter(())

    def test_a_nan_distance_is_refused_rather_than_reported_as_zero(self):
        chunks = S.DenseQ6K.chunks(self.Held(), "blk.0.attn_qkv.weight", {}, "p", 0,
                                   self.Pool([(b"blob", float("nan"))]))
        with self.assertRaises(S.ConvertError) as cm:
            list(chunks)
        self.assertIn("nan", str(cm.exception).lower(), "the refusal hides the number that says why")

    def test_a_distance_within_the_band_still_streams_its_blocks(self):
        chunks = S.DenseQ6K.chunks(self.Held(), "blk.0.attn_qkv.weight", {}, "p", 0,
                                   self.Pool([(b"first", 0.99), (b"second", 1.05)]))
        self.assertEqual([b"first", b"second"], list(chunks))


if __name__ == "__main__":
    unittest.main()
