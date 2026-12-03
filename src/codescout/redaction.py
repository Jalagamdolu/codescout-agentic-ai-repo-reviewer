"""Dependency-neutral secret redaction and bounded payload sanitization helpers."""

from __future__ import annotations

import re
from collections.abc import Iterable
from contextvars import ContextVar, Token
from typing import Any

_ACTIVE_RUN_SECRETS: ContextVar[tuple[str, ...]] = ContextVar("_ACTIVE_RUN_SECRETS", default=())

_REDACTED = "[REDACTED]"
_REDACTED_CYCLE = "[REDACTED: cycle]"
_REDACTED_DEPTH = "[REDACTED: max_depth]"

DEFAULT_REDACTION_MAX_DEPTH = 32

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Known provider/VCS token formats
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"gsk_[0-9A-Za-z_\-]{20,}"),
    re.compile(r"gh[pousr]_[0-9A-Za-z]{20,}"),
    re.compile(r"github_pat_[0-9A-Za-z_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z_\-]{20,}"),
    # Authorization headers / Bearer tokens
    re.compile(r"(?i)(Authorization\s*[:=]\s*(?:Bearer\s+)?)[0-9A-Za-z._\-]{8,}"),
    re.compile(r"(?i)(Bearer\s+)[0-9A-Za-z._\-]{8,}"),
    # URL query key= credentials (?key=..., &key=...)
    re.compile(r"(?i)([?&]key=)[0-9A-Za-z._~%\-+]{6,}"),
    # HTTP headers, key=value pairs, URL query params, and JSON key-value credentials
    re.compile(
        r"""(?i)(["']?\b(?:x-goog-api-key|x-api-key|api[-_]?key|access[-_]?token|token)"""
        r"""["']?\s*(?:=|:)\s*["']?)[0-9A-Za-z._~%\-+]{6,}"""
    ),
)

_SENSITIVE_FIELD_KEY_RE = re.compile(
    r"(?i)(?:x-goog-api-key|x-api-key|authorization|api[-_]?key|access[-_]?token|token)"
)


def _normalize_secrets(secrets: Iterable[str]) -> tuple[str, ...]:
    unique = {s for s in secrets if s}
    return tuple(sorted(unique, key=len, reverse=True))


def get_active_run_secrets() -> tuple[str, ...]:
    """Return secret values bound to the current asyncio task context."""
    return _ACTIVE_RUN_SECRETS.get()


def push_active_run_secrets(secrets: Iterable[str]) -> Token[tuple[str, ...]]:
    """Bind run-scoped secrets to the current asyncio task context only."""
    combined = _normalize_secrets((*_ACTIVE_RUN_SECRETS.get(), *secrets))
    return _ACTIVE_RUN_SECRETS.set(combined)


def reset_active_run_secrets(token: Token[tuple[str, ...]]) -> None:
    """Restore previous asyncio task secret context."""
    _ACTIVE_RUN_SECRETS.reset(token)


def redact_secrets(text: str, *, secrets: Iterable[str] = ()) -> str:
    """Scrub explicit secrets (case-insensitive) and credential patterns from text."""
    cleaned = text
    for secret in _normalize_secrets(secrets):
        if secret.lower() in cleaned.lower():
            cleaned = re.sub(re.escape(secret), _REDACTED, cleaned, flags=re.IGNORECASE)

    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            cleaned = pattern.sub(rf"\1{_REDACTED}", cleaned)
        else:
            cleaned = pattern.sub(_REDACTED, cleaned)
    return cleaned


def sanitize_error_detail(
    text: str,
    *,
    secrets: Iterable[str] = (),
    max_len: int = 240,
) -> str:
    """Scrub secret values/patterns, collapse whitespace, and bound length."""
    cleaned = redact_secrets(" ".join(text.split()), secrets=secrets)
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3].rstrip() + "..."
    return cleaned


def scrub_json_value(
    value: Any,
    *,
    secrets: Iterable[str] = (),
    max_depth: int = DEFAULT_REDACTION_MAX_DEPTH,
    _depth: int = 0,
    _active: set[int] | None = None,
) -> Any:
    """Recursively scrub secrets in nested JSON-like values with cycle and depth guards."""
    if max_depth < 1:
        raise ValueError("max_depth must be >= 1")

    if isinstance(value, str):
        return redact_secrets(value, secrets=secrets)

    if isinstance(value, (int, float, bool)) or value is None:
        return value

    if _depth >= max_depth:
        return _REDACTED_DEPTH

    active = _active if _active is not None else set()
    obj_id = id(value)

    if isinstance(value, (list, tuple)):
        if obj_id in active:
            return _REDACTED_CYCLE
        active.add(obj_id)
        try:
            scrubbed_items = [
                scrub_json_value(
                    item,
                    secrets=secrets,
                    max_depth=max_depth,
                    _depth=_depth + 1,
                    _active=active,
                )
                for item in value
            ]
            return scrubbed_items if isinstance(value, list) else tuple(scrubbed_items)
        finally:
            active.discard(obj_id)

    if isinstance(value, dict):
        if obj_id in active:
            return _REDACTED_CYCLE
        active.add(obj_id)
        try:
            scrubbed_dict: dict[Any, Any] = {}
            for k, v in value.items():
                safe_key = redact_secrets(k, secrets=secrets) if isinstance(k, str) else k
                if (
                    isinstance(k, str)
                    and _SENSITIVE_FIELD_KEY_RE.fullmatch(k.strip())
                    and isinstance(v, str)
                    and v
                ):
                    scrubbed_dict[safe_key] = _REDACTED
                    continue
                scrubbed_dict[safe_key] = scrub_json_value(
                    v,
                    secrets=secrets,
                    max_depth=max_depth,
                    _depth=_depth + 1,
                    _active=active,
                )
            return scrubbed_dict
        finally:
            active.discard(obj_id)

    return redact_secrets(str(value), secrets=secrets)
