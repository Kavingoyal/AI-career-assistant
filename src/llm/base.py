"""Provider-agnostic interface and shared types for LLM clients."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    """Normalized chat message shared across UI, services, and LLM providers."""

    role: Role
    content: str


class LLMError(Exception):
    """Unified error raised when any LLM provider fails to generate a reply."""


class LLMClient(ABC):
    """Contract that every LLM provider adapter must implement."""

    @abstractmethod
    def generate(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str,
    ) -> str:
        """Generate an assistant reply from a conversation and system prompt.

        Args:
            messages: Ordered conversation history using normalized roles.
            system_prompt: Instructions defining the assistant's role and rules.

        Returns:
            The generated assistant text.

        Raises:
            ValueError: If ``messages`` is empty.
            LLMError: If the provider call fails or returns an empty reply.
        """
