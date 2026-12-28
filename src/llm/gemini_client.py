"""Google Gemini adapter implementing the provider-agnostic LLMClient."""

from collections.abc import Sequence

from google import genai
from google.genai import errors, types

from src.llm.base import ChatMessage, LLMClient, LLMError
from src.utils.logger import get_logger

# Gemini expects "model" where our internal format and OpenAI use "assistant".
_ROLE_MAP: dict[str, str] = {
    "user": "user",
    "assistant": "model",
}


def _to_gemini_contents(
    messages: Sequence[ChatMessage],
) -> list[types.Content]:
    """Translate normalized ChatMessage items into Gemini Content objects."""
    contents: list[types.Content] = []
    for message in messages:
        gemini_role = _ROLE_MAP.get(message.role)
        if gemini_role is None:
            raise ValueError(f"Unsupported chat message role: '{message.role}'.")
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=message.content)],
            )
        )
    return contents


def _format_api_error(exc: errors.APIError) -> str:
    """Convert a Gemini API error into a clear, user-friendly message."""
    code = getattr(exc, "code", None)
    if code in (401, 403):
        return (
            "Authentication failed with the Gemini API. "
            "Check that GEMINI_API_KEY in your .env file is valid."
        )
    if code == 404:
        return (
            "The configured Gemini model was not found. "
            "Check GEMINI_MODEL in your .env file."
        )
    if code == 429:
        return (
            "Gemini API rate limit reached. "
            "Please wait a moment and try again."
        )
    if code in (500, 502, 503, 504):
        return (
            "The Gemini service is temporarily unavailable. "
            "Please try again shortly."
        )
    return f"Gemini API returned an error (status {code}). Please try again."


class GeminiClient(LLMClient):
    """LLMClient implementation backed by the official google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model: str,
        log_level: str = "INFO",
    ) -> None:
        """Initialize the Gemini SDK client and module logger.

        Args:
            api_key: Gemini API key loaded from environment configuration.
            model: Gemini model identifier (e.g., ``gemini-3.8-flash``).
            log_level: Logging threshold for this client.
        """
        self._model = model
        self._client = genai.Client(api_key=api_key)
        self._logger = get_logger(__name__, log_level)
        self._logger.info("Initialized GeminiClient with model '%s'.", model)

    def generate(
        self,
        messages: Sequence[ChatMessage],
        system_prompt: str,
    ) -> str:
        """Send normalized conversation history to Gemini and return text."""
        if not messages:
            raise ValueError(
                "Cannot generate a response without at least one message."
            )

        contents = _to_gemini_contents(messages)
        config = types.GenerateContentConfig(system_instruction=system_prompt)

        self._logger.debug(
            "Sending %d message(s) to Gemini model '%s'.",
            len(contents),
            self._model,
        )

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )
        except errors.APIError as exc:
            self._logger.error(
                "Gemini APIError (code=%s): %s",
                getattr(exc, "code", None),
                exc,
            )
            raise LLMError(_format_api_error(exc)) from exc
        except Exception as exc:
            self._logger.error("Unexpected Gemini request failure: %s", exc)
            raise LLMError(
                "Unable to reach the Gemini API. "
                "Check your internet connection and try again."
            ) from exc

        response_text = (response.text or "").strip()
        if not response_text:
            self._logger.warning(
                "Gemini returned an empty response for model '%s'.",
                self._model,
            )
            raise LLMError(
                "Gemini returned an empty response. "
                "Please try rephrasing your question."
            )

        return response_text
