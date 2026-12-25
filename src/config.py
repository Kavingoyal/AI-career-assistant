"""Environment-based configuration loading and validation."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

from src.utils.logger import VALID_LOG_LEVELS

PLACEHOLDER_API_KEY = "your_gemini_api_key_here"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_MAX_HISTORY_MESSAGES = 20
DEFAULT_LOG_LEVEL = "INFO"


class ConfigurationError(Exception):
    """Raised when required application configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    gemini_api_key: str = field(repr=False)
    gemini_model: str
    max_history_messages: int
    log_level: str


def load_settings() -> Settings:
    """Load and validate V1 application settings from the environment.

    Reads values from a local ``.env`` file if present without overriding
    environment variables already set in the operating system.

    Returns:
        A validated, immutable ``Settings`` instance.

    Raises:
        ConfigurationError: If any required value is missing or invalid.
    """
    load_dotenv(override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == PLACEHOLDER_API_KEY:
        raise ConfigurationError(
            "GEMINI_API_KEY is missing or still set to the placeholder value. "
            "Add your real Gemini API key to your local .env file."
        )

    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    if not model:
        raise ConfigurationError(
            "GEMINI_MODEL cannot be empty. "
            f"Set a valid model name (e.g., {DEFAULT_GEMINI_MODEL})."
        )

    raw_max_history = os.getenv(
        "MAX_HISTORY_MESSAGES", str(DEFAULT_MAX_HISTORY_MESSAGES)
    ).strip()
    try:
        max_history = int(raw_max_history)
    except ValueError as exc:
        raise ConfigurationError(
            f"MAX_HISTORY_MESSAGES must be an integer, got '{raw_max_history}'."
        ) from exc

    if max_history < 2:
        raise ConfigurationError(
            f"MAX_HISTORY_MESSAGES must be at least 2, got {max_history}."
        )

    log_level = os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL).strip().upper()
    if log_level not in VALID_LOG_LEVELS:
        valid_options = ", ".join(sorted(VALID_LOG_LEVELS))
        raise ConfigurationError(
            f"LOG_LEVEL must be one of {valid_options}, got '{log_level}'."
        )

    return Settings(
        gemini_api_key=api_key,
        gemini_model=model,
        max_history_messages=max_history,
        log_level=log_level,
    )
