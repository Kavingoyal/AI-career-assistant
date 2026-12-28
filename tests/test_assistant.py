"""Unit tests for CareerAssistantService using a fake offline LLMClient."""

from collections.abc import Sequence

import pytest

from src.llm.base import ChatMessage, LLMClient, LLMError
from src.prompts.career_prompt import CAREER_MENTOR_SYSTEM_PROMPT
from src.services.assistant import CareerAssistantService


class FakeLLMClient(LLMClient):
    """Test double that records received inputs without calling any API."""

    def __init__(
        self,
        reply: str = "Mocked mentor reply.",
        error_to_raise: Exception | None = None,
    ) -> None:
        self.reply = reply
        self.error_to_raise = error_to_raise
        self.last_messages: list[ChatMessage] = []
        self.last_system_prompt: str = ""

    def generate(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str,
    ) -> str:
        """Record arguments and return a fake reply (or raise a fake error)."""
        self.last_messages = list(messages)
        self.last_system_prompt = system_prompt
        if self.error_to_raise is not None:
            raise self.error_to_raise
        return self.reply


def test_reply_returns_llm_response_and_sends_system_prompt() -> None:
    """Service strips user input, sends system prompt, and returns reply."""
    fake_client = FakeLLMClient(reply="Start with Python and SQL.")
    service = CareerAssistantService(llm_client=fake_client)

    history = [
        ChatMessage(role="user", content="I want a Data Science internship."),
        ChatMessage(role="assistant", content="Great goal!"),
    ]

    result = service.reply(history, "  What should I learn first?  ")

    assert result == "Start with Python and SQL."
    assert fake_client.last_system_prompt == CAREER_MENTOR_SYSTEM_PROMPT
    assert len(fake_client.last_messages) == 3
    assert fake_client.last_messages[-1] == ChatMessage(
        role="user",
        content="What should I learn first?",
    )


def test_reply_does_not_mutate_caller_history() -> None:
    """Calling reply() must leave the caller's history list unchanged."""
    fake_client = FakeLLMClient()
    service = CareerAssistantService(llm_client=fake_client)
    history = [ChatMessage(role="user", content="Hello")]

    service.reply(history, "How do I prepare for DSA?")

    assert len(history) == 1
    assert history[0].content == "Hello"


def test_reply_rejects_empty_or_whitespace_input() -> None:
    """Blank or whitespace-only prompts raise ValueError before calling LLM."""
    fake_client = FakeLLMClient()
    service = CareerAssistantService(llm_client=fake_client)

    with pytest.raises(ValueError, match="enter a question"):
        service.reply([], "")

    with pytest.raises(ValueError, match="enter a question"):
        service.reply([], "   \n\t  ")

    assert fake_client.last_messages == []


def test_history_trimming_drops_orphan_assistant_message() -> None:
    """Trimmed context stays within limit and always starts on a user turn."""
    fake_client = FakeLLMClient()
    service = CareerAssistantService(
        llm_client=fake_client,
        max_history_messages=4,
    )
    history = [
        ChatMessage(role="user", content="Hi, I want an ML internship."),
        ChatMessage(role="assistant", content="Cool! Learn Python and SQL."),
        ChatMessage(role="user", content="What about math?"),
        ChatMessage(role="assistant", content="Linear algebra and probability."),
    ]

    service.reply(history, "Give me a 2-week plan.")

    # Last 4 messages would start with the orphan assistant reply (#2),
    # so the service drops #2 and sends #3, #4, #5.
    assert [m.role for m in fake_client.last_messages] == [
        "user",
        "assistant",
        "user",
    ]
    assert fake_client.last_messages[0].content == "What about math?"
    assert fake_client.last_messages[-1].content == "Give me a 2-week plan."


def test_reply_propagates_llm_error() -> None:
    """Unified LLMError from the client propagates cleanly to the caller."""
    fake_client = FakeLLMClient(error_to_raise=LLMError("Service unavailable"))
    service = CareerAssistantService(llm_client=fake_client)

    with pytest.raises(LLMError, match="Service unavailable"):
        service.reply([], "Explain binary search.")


def test_init_rejects_max_history_below_two() -> None:
    """Service refuses context limits smaller than one conversation turn."""
    fake_client = FakeLLMClient()

    with pytest.raises(ValueError, match="at least 2"):
        CareerAssistantService(llm_client=fake_client, max_history_messages=1)
