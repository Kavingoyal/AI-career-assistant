"""Unit tests for environment-based configuration loading and validation."""

import pytest

from src.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_HISTORY_MESSAGES,
    PLACEHOLDER_API_KEY,
    ConfigurationError,
    load_settings,
)


def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent tests from reading the developer's real local .env file."""
    monkeypatch.setattr("src.config.load_dotenv", lambda **kwargs: None)
    for key in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "MAX_HISTORY_MESSAGES",
        "LOG_LEVEL",
    ):
        monkeypatch.delenv(key, raising=False)


def test_load_settings_valid_values_and_hides_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid env vars produce Settings without exposing the secret in repr."""
    _isolate_env(monkeypatch)
    fake_secret = "test-fake-secret-key-123"
    monkeypatch.setenv("GEMINI_API_KEY", fake_secret)
    monkeypatch.setenv("GEMINI_MODEL", "custom-test-model")
    monkeypatch.setenv("MAX_HISTORY_MESSAGES", "12")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    settings = load_settings()

    assert settings.gemini_api_key == fake_secret
    assert settings.gemini_model == "custom-test-model"
    assert settings.max_history_messages == 12
    assert settings.log_level == "DEBUG"
    assert fake_secret not in repr(settings)


def test_load_settings_uses_defaults_when_optional_vars_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only GEMINI_API_KEY is required; optional settings use sane defaults."""
    _isolate_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    settings = load_settings()

    assert settings.gemini_model == DEFAULT_GEMINI_MODEL
    assert settings.max_history_messages == DEFAULT_MAX_HISTORY_MESSAGES
    assert settings.log_level == "INFO"


def test_load_settings_rejects_missing_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing GEMINI_API_KEY raises ConfigurationError."""
    _isolate_env(monkeypatch)

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        load_settings()


def test_load_settings_rejects_placeholder_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unedited placeholder key from .env.example raises ConfigurationError."""
    _isolate_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", PLACEHOLDER_API_KEY)

    with pytest.raises(ConfigurationError, match="placeholder"):
        load_settings()


def test_load_settings_rejects_non_integer_max_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-integer MAX_HISTORY_MESSAGES raises ConfigurationError."""
    _isolate_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("MAX_HISTORY_MESSAGES", "twenty")

    with pytest.raises(ConfigurationError, match="integer"):
        load_settings()


def test_load_settings_rejects_max_history_below_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MAX_HISTORY_MESSAGES smaller than 2 raises ConfigurationError."""
    _isolate_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("MAX_HISTORY_MESSAGES", "1")

    with pytest.raises(ConfigurationError, match="at least 2"):
        load_settings()


def test_load_settings_rejects_invalid_log_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unrecognized LOG_LEVEL raises ConfigurationError."""
    _isolate_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LOG_LEVEL", "VERBOSE")

    with pytest.raises(ConfigurationError, match="LOG_LEVEL"):
        load_settings()
