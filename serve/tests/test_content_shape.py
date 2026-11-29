"""Chat Completions keeps `content` a string, and reserves `null` for a message that is a tool call.

That is OpenAI's own shape: the reference types `message.content` as `string | null`, its tool-call example returns
exactly `"content": null` with `finish_reason: "tool_calls"`, and a reply cut off by `max_tokens` is described as
returning empty content. The two are different answers and clients read them differently: `content.strip()` on null
is an AttributeError, on "" it is just empty. A reasoning model that spends its whole budget thinking is the case
that shows up as a truncation with no text at all."""
from __future__ import annotations

import unittest

from serve.api.openai import openai_collect


def reply(*deltas, finish="stop"):
    """The chunk stream a reply of those deltas produces, in the shape openai_chunks writes."""
    def wrap(delta, done=None):
        return {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 1700000000, "model": "basalt",
                "choices": [{"index": 0, "delta": delta, "finish_reason": done}]}
    out = [wrap({"role": "assistant", "content": ""})] + [wrap(d) for d in deltas]
    last = wrap({}, finish)
    last["usage"] = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    return out + [last]


def message(*deltas, finish="stop"):
    return openai_collect(reply(*deltas, finish=finish))["choices"][0]["message"]


class ContentShape(unittest.TestCase):
    def test_thinking_that_ate_the_whole_budget_answers_with_empty_content(self):
        m = message({"reasoning_content": "weighing the options"}, finish="length")
        self.assertEqual(m["content"], "", "a truncation is not a tool call; null makes clients crash on .strip()")
        self.assertEqual(m["reasoning_content"], "weighing the options")

    def test_an_answer_is_the_text(self):
        self.assertEqual(message({"content": "25 times 4 is 100"})["content"], "25 times 4 is 100")

    def test_a_tool_call_keeps_the_documented_null(self):
        call = {"index": 0, "id": "call_1", "type": "function",
                "function": {"name": "calculator", "arguments": '{"expr": "25*4"}'}}
        m = message({"tool_calls": [call]}, finish="tool_calls")
        self.assertIsNone(m["content"])
        self.assertEqual(m["tool_calls"][0]["function"]["name"], "calculator")

    def test_text_beside_a_tool_call_is_still_that_text(self):
        call = {"index": 0, "id": "call_1", "type": "function",
                "function": {"name": "calculator", "arguments": '{"expr": "25*4"}'}}
        m = message({"content": "one moment"}, {"tool_calls": [call]}, finish="tool_calls")
        self.assertEqual(m["content"], "one moment")


if __name__ == "__main__":
    unittest.main()
