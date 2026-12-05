"""One truncated tool call must not cost a conversation every turn that follows it.

A model that runs out of tokens mid-call writes half a JSON object. The client stores that turn, gets an error result
for it, and replays the pair on every later request - so the `json.loads` in `openai_to_messages` was not validating a
request, it was validating a *record*, and its failure was a 400 for that turn and for all the ones after it. The
history cannot be repaired from the client without editing it. Upstream took the same view in basalt `42d21175`; this
also covers the arguments that parse but are not an object, which used to reach the chat template and raise there
("must be an object/map" / "were passed as a JSON string") with the same permanent effect.
"""
from __future__ import annotations

import unittest

from serve.frontend import openai_to_messages, tool_args_of
from serve.tests.test_router import Base

CUT = '{"path": "a'                       # what a call cut off at the token limit actually looks like


def conversation(args):
    return [{"role": "user", "content": "write it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "write", "arguments": args}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "the arguments were not valid JSON"},
            {"role": "user", "content": "then try again"}]


class ToolArgsOf(unittest.TestCase):
    def test_arguments_that_are_not_json_are_kept_as_written(self):
        self.assertEqual({"arguments": CUT}, tool_args_of(CUT))
        self.assertEqual({"arguments": "{\"a\": "}, tool_args_of("{\"a\": "))

    def test_json_that_is_not_an_object_is_kept_as_written(self):
        """`5`, `[1, 2]` and `"hello"` are valid JSON and invalid arguments: the template wants a mapping, and it
        says so with a request error - which for a history turn is the same permanent 400."""
        for text in ("5", "[1, 2]", '"hello"', "true"):
            self.assertEqual({"arguments": text}, tool_args_of(text), text)

    def test_what_meant_no_arguments_before_still_means_that(self):
        """The unchanged paths, kept honest: this change must not start inventing arguments where there were none."""
        for text in ("", "   ", "null"):
            self.assertEqual({}, tool_args_of(text), repr(text))

    def test_a_real_mapping_is_left_alone(self):
        self.assertEqual({"path": "a", "content": ""}, tool_args_of('{"path": "a", "content": ""}'))


class HistoryTurn(unittest.TestCase):
    def arguments_of(self, args):
        msgs, _tools, _kw = openai_to_messages({"model": "m", "messages": conversation(args)})
        return msgs[1]["tool_calls"][0]["function"]["arguments"]

    def test_a_poisoned_history_converts_instead_of_raising(self):
        """Before, this raised `json.JSONDecodeError`, which the API answers as a 400."""
        self.assertEqual({"arguments": CUT}, self.arguments_of(CUT))
        self.assertEqual({"arguments": "5"}, self.arguments_of("5"))

    def test_a_valid_history_call_still_converts_to_its_mapping(self):
        self.assertEqual({"path": "a"}, self.arguments_of('{"path": "a"}'))


class PoisonedConversation(Base):
    """The user-visible claim, checked over HTTP: the turn after a half-written tool call is answered."""

    def test_the_next_turn_of_a_conversation_with_a_cut_off_call_is_answered(self):
        status, body = self.post("/v1/chat/completions",
                                 {"model": "A", "messages": conversation(CUT), "max_tokens": 64})
        self.assertEqual(200, status, body)

    def test_a_later_turn_after_a_scalar_arguments_is_answered_too(self):
        status, body = self.post("/v1/chat/completions",
                                 {"model": "A", "messages": conversation("5"), "max_tokens": 64})
        self.assertEqual(200, status, body)


if __name__ == "__main__":
    unittest.main()
