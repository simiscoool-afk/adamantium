"""Tokenizer helpers: the byte tokenizer used without a model, streaming detokenizing and stop strings."""
from __future__ import annotations

import codecs


IM_END = "<|im_end|>"


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
                "<|video_pad|>"]

    ALWAYS = ()                                     # specials matched without parse_special

    @property
    def control_tokens(self):
        return [s for s in self.SPECIALS if s not in self.ALWAYS]

    def encode(self, text, parse_special=False, plain=()):
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if (parse_special or s in self.ALWAYS) and text.startswith(s, i) and not any(
                        a <= i < b for a, b in plain):
                    out.append(256 + k)
                    i += len(s)
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


def control_literals(tok) -> list[str]:
    """The tokenizer's control tokens: the special literals it reads as tokens only when asked to parse them."""
    named = getattr(tok, "control_tokens", None)
    if named is not None:
        return list(named)
    return [s for s in getattr(tok, "special_tokens", ()) if s and
            tok.encode(s, parse_special=False) != tok.encode(s, parse_special=True)]


class Detokenizer:
    """Constant-time incremental decode: token bytes go through an incremental UTF-8 decoder that holds a split
    multi-byte character. A tokenizer without `token_bytes` re-decodes instead."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def pending(self) -> bool:
        """A character is split across the tokens so far: its first bytes are held."""
        if self.inc is not None:
            return bool(self.inc.getstate()[0])
        return self.tok.decode(self.ids).endswith("\ufffd")

    def push(self, t: int) -> str:
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


OPENAI_MAX_STOP = 4                                  # OpenAI's `stop` limit


def cap_tokens(value, field: str = "max_tokens") -> int:
    """A request's token cap as the engine wants it: a whole number; 0 and -1 mean the rest of the context.

    The routes read this with `int(value or 0)`, outside the block that turns a ValueError into a 400. JSON
    gives a client more shapes than that can handle. Measured on `9f5aa053` against `/v1/chat/completions`:

    ```
    null / false / {} / []   -> 200, capped at "the rest of the context" (they are falsy, so `or 0` took over)
    true                     -> 200, cap of ONE token        1.5 -> 200, cap of one token (truncated)
    {"a": 1} / [16]          -> 400 "the request body could not be read (TypeError)" - the body read fine, and the
                                 server logged a traceback - because `int()` rejects them
    NaN                      -> 400 "cannot convert float NaN to integer"
    Infinity                 -> **the connection is closed with no HTTP response at all** (OverflowError)
    ```

    So a template that leaves a slot unfilled silently asks for the whole window, and one that sends `Infinity` gets a
    dropped connection rather than an error. This refuses every non-number by name instead, keeps the documented `0`
    and `-1`, and keeps accepting numeric strings because clients send them.
    """
    want = f"{field}: expected a whole number of tokens (0 or -1 for the rest of the context)"
    if value is None:
        return 0
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("+-").isdigit():
            return int(text)
    elif isinstance(value, int) and not isinstance(value, bool):
        return value
    elif isinstance(value, float) and value.is_integer():     # NaN and Infinity both answer False here
        return int(value)
    raise ValueError(f"{want}, not {value!r}")


OPENAI_CAP_FIELDS = ("max_completion_tokens", "max_tokens")


def cap_of(req: dict, *fields: str) -> int:
    """The first of `fields` the request set, as a token cap - the precedence the routes have always used.

    `fields` defaults to the OpenAI pair rather than to nothing: a caller that forgets them should get the rule the
    OpenAI route uses, not a silent cap of 0 (which is "no limit" here, the wrong direction to fail in).
    """
    for f in fields or OPENAI_CAP_FIELDS:
        v = req.get(f)
        if v is not None:
            return cap_tokens(v, f)
    return 0


def stop_strings(req: dict) -> list[str]:
    """The request's stop strings (OpenAI `stop` or Anthropic `stop_sequences`), empties dropped; ValueError if bad."""
    req = req or {}
    if req.get("stop") is not None:
        stop = req["stop"]
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop must be a string or a list of strings")
        if len(stop) > OPENAI_MAX_STOP:
            raise ValueError(f"stop takes at most {OPENAI_MAX_STOP} strings")
    elif req.get("stop_sequences") is not None:
        stop = req["stop_sequences"]
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop_sequences must be a list of strings")
    else:
        return []
    return [x for x in stop if x]


class StopMatcher:
    """Cuts text at the first stop string, holding back only a tail that could start one."""

    def __init__(self, stops: list[str]):
        self.stops, self.held, self.hit = stops, "", None

    def push(self, text: str) -> str:
        """Return the text safe to send; after a match self.hit is the stop string and nothing more comes."""
        if self.hit is not None:
            return ""
        buf = self.held + text
        first = None
        for s in self.stops:
            i = buf.find(s)
            if i >= 0 and (first is None or i < first[0]):
                first = (i, s)
        if first is not None:
            self.held, self.hit = "", first[1]
            return buf[:first[0]]
        keep = 0                                      # longest end of buf that starts a stop string
        for s in self.stops:
            for k in range(min(len(s) - 1, len(buf)), keep, -1):
                if buf.endswith(s[:k]):
                    keep = k
                    break
        self.held = buf[len(buf) - keep:] if keep else ""
        return buf[:len(buf) - keep]

    def flush(self) -> str:
        held, self.held = self.held, ""
        return held
