"""Typed configuration, errors, sanitization helpers, and observability records."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from codescout.llm.base import PlannerProviderError
from codescout.models.enums import ProviderFailureCategory
from codescout.redaction import redact_secrets as redact_secrets
from codescout.redaction import sanitize_error_detail as sanitize_error_detail

APPROVED_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
APPROVED_GROQ_BASE_URL = "https://api.groq.com/openai/v1"

_APPROVED_ENDPOINT_RULES: dict[str, tuple[str, tuple[str, ...]]] = {
    "gemini": ("generativelanguage.googleapis.com", ("/v1beta", "/v1")),
    "groq": ("api.groq.com", ("/openai/v1",)),
}


class InvalidCredentialError(ValueError):
    """Raised when a visitor-supplied credential fails syntax or safety validation."""


def is_approved_provider_base_url(provider_name: str, base_url: str) -> bool:
    """Return True if `base_url` matches the approved HTTPS endpoint policy for `provider_name`."""
    normalized_provider = provider_name.strip().lower()
    rule = _APPROVED_ENDPOINT_RULES.get(normalized_provider)
    if rule is None:
        return False

    cleaned = base_url.strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return False

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username or parsed.password or parsed.port is not None:
        return False
    if parsed.query or parsed.fragment:
        return False

    expected_host, allowed_prefixes = rule
    if (parsed.hostname or "").lower() != expected_host:
        return False

    normalized_path = parsed.path.rstrip("/") or "/"
    if ".." in normalized_path.split("/"):
        return False
    return any(
        normalized_path == prefix or normalized_path.startswith(f"{prefix}/")
        for prefix in allowed_prefixes
    )


def validate_provider_base_url(
    provider_name: str,
    base_url: str,
    *,
    model_name: str = "",
) -> str:
    """Validate `base_url` against approved provider endpoints, failing closed on mismatch."""
    normalized_provider = provider_name.strip().lower()
    if normalized_provider in _APPROVED_ENDPOINT_RULES and not is_approved_provider_base_url(
        normalized_provider, base_url
    ):
        raise ProviderError(
            provider=provider_name,
            model=model_name or "unconfigured",
            category=ProviderFailureCategory.CONFIGURATION,
            message=f"Disallowed endpoint URL for provider '{provider_name}'",
            retryable=False,
            fallback_eligible=False,
        )
    return base_url.strip().rstrip("/")


def validate_visitor_api_key(
    raw_key: str,
    *,
    provider: Literal["gemini", "groq"],
) -> SecretStr:
    """Validate visitor API key format without echoing secret material in errors."""
    if not isinstance(raw_key, str):
        raise InvalidCredentialError(f"Invalid {provider} visitor API key")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw_key):
        raise InvalidCredentialError(
            f"Invalid {provider} visitor API key: whitespace or control characters are not allowed"
        )
    if len(raw_key) < 8 or len(raw_key) > 512:
        raise InvalidCredentialError(f"Invalid {provider} visitor API key length")
    return SecretStr(raw_key)


class VisitorCredentials(BaseModel):
    """Ephemeral in-memory BYOK credentials scoped strictly to a single run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None

    @model_validator(mode="after")
    def _validate_keys(self) -> VisitorCredentials:
        if self.gemini_api_key is not None:
            validate_visitor_api_key(
                self.gemini_api_key.get_secret_value(),
                provider="gemini",
            )
        if self.groq_api_key is not None:
            validate_visitor_api_key(
                self.groq_api_key.get_secret_value(),
                provider="groq",
            )
        return self

    def has_any_key(self) -> bool:
        """Return True if at least one visitor key is supplied."""
        return self.gemini_api_key is not None or self.groq_api_key is not None

    def secret_values(self) -> tuple[str, ...]:
        """Return raw visitor secrets strictly for in-memory HTTP auth and redaction."""
        values: list[str] = []
        if self.gemini_api_key is not None:
            values.append(self.gemini_api_key.get_secret_value())
        if self.groq_api_key is not None:
            values.append(self.groq_api_key.get_secret_value())
        return tuple(values)


def extract_sanitized_provider_error(
    response: httpx.Response,
    *,
    secrets: Iterable[str] = (),
    max_len: int = 240,
) -> str | None:
    """Safely extract and sanitize a concise message from a provider HTTP error body."""
    try:
        payload = response.json()
    except (ValueError, Exception):
        return None

    if not isinstance(payload, dict):
        return None

    raw_msg: str | None = None
    code_or_status: str | None = None
    err_obj = payload.get("error")
    if isinstance(err_obj, dict):
        msg_val = err_obj.get("message")
        if isinstance(msg_val, str) and msg_val.strip():
            raw_msg = msg_val
        for key in ("status", "code", "type"):
            meta_val = err_obj.get(key)
            if isinstance(meta_val, (str, int)) and str(meta_val).strip():
                code_or_status = str(meta_val).strip()
                break
    elif isinstance(err_obj, str) and err_obj.strip():
        raw_msg = err_obj
    elif isinstance(payload.get("message"), str) and payload["message"].strip():
        raw_msg = payload["message"]

    if not raw_msg:
        return None

    sanitized = sanitize_error_detail(raw_msg, secrets=secrets, max_len=max_len)
    if code_or_status:
        safe_code = sanitize_error_detail(code_or_status, secrets=secrets, max_len=40)
        if safe_code and safe_code not in sanitized:
            return sanitize_error_detail(
                f"{safe_code}: {sanitized}", secrets=secrets, max_len=max_len
            )
    return sanitized


class LLMProviderConfig(BaseModel):
    """Validated configuration for a single LLM planner provider."""

    provider_name: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    api_key: SecretStr | None = None
    base_url: str = Field(..., min_length=1)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    max_retries: int = Field(default=1, ge=0, le=3)


class TokenUsage(BaseModel):
    """Actual token usage reported by an LLM provider (never fabricated)."""

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class ProviderCallRecord(BaseModel):
    """Safe observability metadata recorded for every LLM provider call."""

    provider: str
    model: str
    operation: Literal["plan", "replan", "repair", "reflect", "synthesize"]
    duration_ms: float = Field(default=0.0, ge=0.0)
    success: bool
    failure_category: ProviderFailureCategory | None = None
    error_message: str | None = None
    token_usage: TokenUsage | None = None
    is_fallback: bool = False
    budget_calls_used: int = Field(default=0, ge=0)


class ProviderError(PlannerProviderError):
    """Typed provider error carrying failure category and retry/fallback eligibility."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        category: ProviderFailureCategory,
        message: str,
        status_code: int | None = None,
        retryable: bool = False,
        fallback_eligible: bool = False,
        token_usage: TokenUsage | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.category = category
        self.status_code = status_code
        self.retryable = retryable
        self.fallback_eligible = fallback_eligible
        self.token_usage = token_usage
        super().__init__(f"[{provider}/{model}] ({category.value}) {message}")
