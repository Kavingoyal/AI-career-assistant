"""Centralized logging configuration for the AI Career & Interview Agent."""

import logging
import sys

VALID_LOG_LEVELS: frozenset[str] = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a configured console logger without adding duplicate handlers.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.
        level: Logging threshold (DEBUG, INFO, WARNING, ERROR, CRITICAL).

    Returns:
        A configured ``logging.Logger`` instance.

    Raises:
        ValueError: If ``level`` is not a recognized logging level name.
    """
    normalized_level = level.strip().upper()
    if normalized_level not in VALID_LOG_LEVELS:
        valid_options = ", ".join(sorted(VALID_LOG_LEVELS))
        raise ValueError(
            f"Invalid log level '{level}'. Expected one of: {valid_options}."
        )

    logger = logging.getLogger(name)
    logger.setLevel(normalized_level)

    # Guard against duplicate handlers on repeated imports or Streamlit reruns.
    if not logger.handlers:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setFormatter(
            logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)
        )
        logger.addHandler(handler)
        logger.propagate = False

    return logger
