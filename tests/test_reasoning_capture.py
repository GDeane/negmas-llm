"""Hidden reasoning returned with an answer is kept apart from its content."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from negmas_llm import LLMNegotiator
from negmas_llm.ufun_tools import response_reasoning


def _response(content: str, **message_fields) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=None, **message_fields)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({"reasoning_content": "Think."}, "Think."),
        ({"reasoning": "Think."}, "Think."),
        ({"reasoning_content": "First.", "reasoning": "Second."}, "First."),
        ({"reasoning_content": ""}, None),
        ({"reasoning_content": None}, None),
        ({}, None),
    ],
)
def test_response_reasoning(fields, expected):
    message = SimpleNamespace(content="{}", **fields)
    assert response_reasoning(message) == expected


def test_a_mocked_message_has_no_reasoning():
    assert response_reasoning(MagicMock()) is None


def _negotiator() -> LLMNegotiator:
    return LLMNegotiator(provider="ollama", model="test-model", name="t")


def test_the_last_calls_reasoning_is_kept_and_not_in_the_text():
    negotiator = _negotiator()
    with patch(
        "negmas_llm.ufun_tools.litellm.completion",
        return_value=_response("{}", reasoning_content="Think."),
    ):
        text = negotiator._call_llm([{"role": "user", "content": "hi"}])
    assert text == "{}"
    assert negotiator.last_reasoning == "Think."


def test_a_call_without_reasoning_clears_the_last_one():
    negotiator = _negotiator()
    responses = [_response("{}", reasoning_content="Think."), _response("{}")]
    with patch("negmas_llm.ufun_tools.litellm.completion", side_effect=responses):
        negotiator._call_llm([{"role": "user", "content": "hi"}])
        negotiator._call_llm([{"role": "user", "content": "hi"}])
    assert negotiator.last_reasoning is None


def test_a_failed_call_clears_the_last_reasoning():
    negotiator = _negotiator()
    responses = [_response("{}", reasoning_content="Think."), RuntimeError("timeout")]
    with patch("negmas_llm.ufun_tools.litellm.completion", side_effect=responses):
        negotiator._call_llm([{"role": "user", "content": "hi"}])
        with pytest.raises(RuntimeError):
            negotiator._call_llm([{"role": "user", "content": "hi"}])
    assert negotiator.last_reasoning is None


def test_reasoning_never_enters_the_conversation_history():
    negotiator = _negotiator()
    with patch(
        "negmas_llm.ufun_tools.litellm.completion",
        return_value=_response("{}", reasoning_content="Think."),
    ):
        negotiator._send_to_llm("hi")
    assert "Think." not in repr(negotiator._conversation_history)