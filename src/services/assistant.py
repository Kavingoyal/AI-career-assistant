"""Core service layer orchestrating the V1 AI Career Assistant."""

from collections.abc import Sequence

from src.llm.base import ChatMessage, LLMClient
from src.prompts.career_prompt import CAREER_MENTOR_SYSTEM_PROMPT
from src.utils.logger import get_logger


class CareerAssistantService:
    """Stateless career-chat coordinator sitting between UI and LLMClient.

    This class does not store conversation history itself. Callers pass the
    saved history on each turn, and this service validates the new input,
    applies a sliding-window context limit, attaches the system prompt, and
    delegates generation to the injected ``LLMClient``.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        max_history_messages: int = 20,
        system_prompt: str = CAREER_MENTOR_SYSTEM_PROMPT,
        log_level: str = "INFO",
    ) -> None:
        """Initialize the service with an LLMClient and prompt settings.

        Args:
            llm_client: Any object implementing the ``LLMClient`` contract.
            max_history_messages: Maximum recent messages sent per request.
            system_prompt: System instructions guiding assistant behavior.
            log_level: Logging threshold for this service.

        Raises:
            ValueError: If ``max_history_messages`` is less than 2.
        """
        if max_history_messages < 2:
            raise ValueError(
                f"max_history_messages must be at least 2, got "
                f"{max_history_messages}."
            )

        self._llm_client = llm_client
        self._max_history_messages = max_history_messages
        self._system_prompt = system_prompt
        self._logger = get_logger(__name__, log_level)

    def _trim_history(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Keep only the most recent messages, starting on a user turn."""
        if len(messages) <= self._max_history_messages:
            return messages

        trimmed = messages[-self._max_history_messages :]

        # Ensure the trimmed window starts cleanly with a user message.
        while trimmed and trimmed[0].role != "user":
            trimmed = trimmed[1:]

        self._logger.warning(
            "Trimmed conversation history from %d to %d message(s).",
            len(messages),
            len(trimmed),
        )
        return trimmed

    def reply(self, history: Sequence[ChatMessage], user_input: str) -> str:
        """Generate the next mentor reply without mutating ``history``.

        Args:
            history: Previous normalized conversation messages.
            user_input: The student's newest message text.

        Returns:
            The assistant's reply text.

        Raises:
            ValueError: If ``user_input`` is empty or whitespace only.
            LLMError: Propagated from the underlying ``LLMClient`` on failure.
        """
        cleaned_input = user_input.strip()
        if not cleaned_input:
            raise ValueError("Please enter a question before sending.")

        conversation = [
            *history,
            ChatMessage(role="user", content=cleaned_input),
        ]
        trimmed_conversation = self._trim_history(conversation)

        self._logger.debug(
            "Requesting reply with %d message(s) in context.",
            len(trimmed_conversation),
        )
        return self._llm_client.generate(
            messages=trimmed_conversation,
            system_prompt=self._system_prompt,
        )
