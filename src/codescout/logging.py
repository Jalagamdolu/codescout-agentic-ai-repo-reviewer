"""Structured logging setup with automatic secret redaction."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from codescout.redaction import get_active_run_secrets, redact_secrets

_STD_RECORD_ATTRS = frozenset(logging.makeLogRecord({}).__dict__.keys())
_TRACEBACK_FORMATTER = logging.Formatter()


class SecretRedactionFilter(logging.Filter):
    """Scrubs known API key patterns and explicit secret strings from log records."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s)

    def _redact(self, text: str) -> str:
        active = get_active_run_secrets()
        combined = (*self._secrets, *active) if active else self._secrets
        return redact_secrets(text, secrets=combined)

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact message, exception traceback, and extra string fields before emission."""
        message = record.getMessage()
        redacted = self._redact(message)
        if redacted != message:
            record.msg = redacted
            record.args = ()

        if record.exc_text:
            record.exc_text = self._redact(record.exc_text)
        elif record.exc_info:
            formatted_exc = _TRACEBACK_FORMATTER.formatException(record.exc_info)
            record.exc_text = self._redact(formatted_exc)

        for key, value in list(record.__dict__.items()):
            if key not in _STD_RECORD_ATTRS and isinstance(value, str):
                record.__dict__[key] = self._redact(value)

        return True


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        run_id = getattr(record, "run_id", None)
        if run_id is not None:
            payload["run_id"] = run_id
        step_id = getattr(record, "step_id", None)
        if step_id is not None:
            payload["step_id"] = step_id
        if record.exc_text:
            payload["exception"] = record.exc_text
        elif record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """Formats log records as readable plain text."""

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )


def configure_logging(
    level: str = "INFO",
    log_format: str = "json",
    secrets: Iterable[str] = (),
) -> logging.Logger:
    """Configure and return the root `codescout` package logger."""
    logger = logging.getLogger("codescout")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    # Clear existing handlers to avoid duplicate output across reconfigurations.
    for existing in list(logger.handlers):
        logger.removeHandler(existing)

    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setLevel(numeric_level)
    handler.setFormatter(JsonFormatter() if log_format == "json" else TextFormatter())
    handler.addFilter(SecretRedactionFilter(secrets=secrets))
    logger.addHandler(handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the `codescout` namespace."""
    if name == "codescout" or name.startswith("codescout."):
        return logging.getLogger(name)
    return logging.getLogger(f"codescout.{name}")
