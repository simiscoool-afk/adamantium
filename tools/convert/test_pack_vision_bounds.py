"""`pack_vision`'s GGUF metadata walk stops at the end of the file.

The walker computes where each value ends and slices the buffer to get it, but it never asked whether that position is
inside the buffer. A slice past the end is not an error in Python - it is a short result - so a header whose last value
declares more bytes than the file holds parsed "successfully", and `vocab_only_gguf` wrote that short entry into the
metadata block it emits, under a header that still claims the full length.

`_read_header_prefix` grows its window and retries on `struct.error`, which is how a header bigger than the first 8 MiB
is told apart from a file that simply ends. That is also why the walker's own refusal has to be a `struct.error`: it is
the one signal the caller already understands as "read more, then try again".
"""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pack_vision as P  # noqa: E402


def string(text: str) -> bytes:
    return struct.pack("<Q", len(text)) + text.encode()


def entry(key: str, vtype: int, raw: bytes) -> bytes:
    return string(key) + struct.pack("<I", vtype) + raw


def header(entries: list[bytes]) -> bytes:
    return P.GGUF_MAGIC + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(entries)


GOOD = [entry("tokenizer.ggml.tokens", 8, string("hello")), entry("vision.data_type", 0, b"\x06")]
# A string entry that declares 4000 bytes and is followed by 21 - the last entry, so the walk never looks again.
TRUNCATED_TAIL = header([GOOD[0], entry("my.trailing", 8, struct.pack("<Q", 4000) + b"only a few bytes")])


class TruncatedHeader(unittest.TestCase):
    def test_a_value_running_past_the_buffer_is_not_a_successful_parse(self):
        with self.assertRaises(struct.error):
            list(P._kv_entries(TRUNCATED_TAIL))

    def test_a_key_length_past_the_buffer_is_refused(self):
        """This one `unpack_from` already caught, and it is kept so the new checks cannot quietly replace it with a
        short read: a key that runs past the end must still be an error, not a mangled name."""
        buf = P.GGUF_MAGIC + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 5000) + b"short"
        with self.assertRaises(struct.error):
            list(P._kv_entries(buf))

    def test_vocab_only_gguf_names_the_file_it_cannot_read(self):
        """The caller's view: `convert.py` calls this with a source path and catches nothing, so a bare traceback
        over a corrupt mmproj is what an operator would otherwise get."""
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "broken.gguf"
            f.write_bytes(TRUNCATED_TAIL)
            with self.assertRaises(ValueError) as cm:
                P.vocab_only_gguf(str(f))
            self.assertIn("broken.gguf", str(cm.exception), "the refusal does not name the file to look at")

    def test_a_fixed_value_cut_short_is_refused(self):
        """A FLOAT32 (type 4, four bytes) with two of its bytes missing: `_skip_value` used to answer `pos + 4`
        whatever the buffer held, so the entry slice simply came back short."""
        tail = entry("vision.data_type", 4, b"\x01\x02")          # says 4 bytes, gives 2
        with self.assertRaises(struct.error):
            list(P._kv_entries(P.GGUF_MAGIC + struct.pack("<IQQ", 3, 0, 1) + tail))

    def test_a_truncated_array_of_fixed_values_is_refused(self):
        """Same shape one level down: four FLOAT32 elements declared, two of them present. The array branch answers
        with `pos + size * count` without looking, which is past the end."""
        raw = struct.pack("<IQ", 6, 4) + struct.pack("<ff", 1.0, 2.0)      # 4 floats claimed, 2 supplied
        with self.assertRaises(struct.error):
            list(P._kv_entries(header([entry("tokenizer.ggml.scores", 9, raw)])))

    def test_a_whole_header_still_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "good.gguf"
            f.write_bytes(header(GOOD) + b"\0" * 4096)
            data = P.vocab_only_gguf(str(f))
            self.assertIsNotNone(data, "a valid header carrying the tokenizer key must be kept")
            keys = [k for k, _raw in P._kv_entries(data)]
            self.assertEqual(["tokenizer.ggml.tokens", "vision.data_type"], keys)
            self.assertEqual(0, len(data) % P.ALIGNMENT, "the emitted block is not aligned")

    def test_an_array_whose_elements_run_past_the_buffer_is_refused(self):
        """The array branch, which is the one that walks element by element."""
        raw = struct.pack("<IQ", 8, 3) + string("one") + string("two")     # says three strings, gives two
        buf = header([entry("tokenizer.ggml.tokens", 9, raw)])
        with self.assertRaises(struct.error):
            list(P._kv_entries(buf))


if __name__ == "__main__":
    unittest.main()
