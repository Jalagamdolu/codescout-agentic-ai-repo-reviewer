"""Application configuration powered by Pydantic Settings."""

from __future__ import annotations

import ipaddress
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class StartupConfigurationError(ValueError):
    """Raised when runtime settings fail fail-closed startup validation."""


def _is_valid_provider_url(
    raw_url: str, *, expected_host: str, allowed_prefixes: tuple[str, ...]
) -> bool:
    cleaned = raw_url.strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return False
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username or parsed.password or parsed.port is not None:
        return False
    if parsed.query or parsed.fragment:
        return False
    if (parsed.hostname or "").lower() != expected_host:
        return False
    normalized_path = parsed.path.rstrip("/") or "/"
    if ".." in normalized_path.split("/"):
        return False
    return any(
        normalized_path == prefix or normalized_path.startswith(f"{prefix}/")
        for prefix in allowed_prefixes
    )


def parse_trusted_proxy_cidrs(
    raw_cidrs: str,
) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    """Parse comma-separated trusted proxy IP/CIDR entries, failing closed on invalid input."""
    cleaned = raw_cidrs.strip()
    if not cleaned:
        return ()
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for part in cleaned.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            networks.append(ipaddress.ip_network(token, strict=False))
        except ValueError as exc:
            raise StartupConfigurationError(
                f"Invalid CODESCOUT_TRUSTED_PROXY_CIDRS entry '{token}'."
            ) from exc
    return tuple(networks)


def validate_startup_settings(settings: Settings) -> Settings:
    """Validate configuration safety and filesystem paths before starting the web service."""
    if not settings.gemini_model.strip():
        raise StartupConfigurationError("GEMINI_MODEL must not be blank.")
    if not settings.groq_model.strip():
        raise StartupConfigurationError("GROQ_MODEL must not be blank.")

    if not _is_valid_provider_url(
        settings.gemini_base_url,
        expected_host="generativelanguage.googleapis.com",
        allowed_prefixes=("/v1beta", "/v1"),
    ):
        raise StartupConfigurationError(
            "GEMINI_BASE_URL must use the approved HTTPS Gemini endpoint."
        )

    if not _is_valid_provider_url(
        settings.groq_base_url,
        expected_host="api.groq.com",
        allowed_prefixes=("/openai/v1",),
    ):
        raise StartupConfigurationError("GROQ_BASE_URL must use the approved HTTPS Groq endpoint.")

    for label, raw_dir in (
        ("CODESCOUT_WORKSPACE_DIR", settings.codescout_workspace_dir),
        ("CODESCOUT_TRACE_DIR", settings.codescout_trace_dir),
    ):
        try:
            target = raw_dir.expanduser()
            if target.exists() and not target.is_dir():
                raise StartupConfigurationError(f"{label} must reference a directory, not a file.")
            target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StartupConfigurationError(f"{label} is not writable/accessible: {exc}") from exc

    parse_trusted_proxy_cidrs(settings.trusted_proxy_cidrs)
    return settings


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM & external service credentials (never hardcoded)
    gemini_api_key: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta",
        alias="GEMINI_BASE_URL",
    )

    groq_api_key: SecretStr | None = Field(default=None, alias="GROQ_API_KEY")
    groq_model: str = Field(default="openai/gpt-oss-120b", alias="GROQ_MODEL")
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        alias="GROQ_BASE_URL",
    )

    llm_primary_provider: Literal["gemini", "groq", "fake"] = Field(
        default="gemini",
        alias="LLM_PRIMARY_PROVIDER",
    )
    llm_request_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        le=300.0,
        alias="LLM_REQUEST_TIMEOUT_SECONDS",
    )
    llm_max_retries: int = Field(default=1, ge=0, le=3, alias="LLM_MAX_RETRIES")
    llm_max_json_repairs: int = Field(default=1, ge=0, le=2, alias="LLM_MAX_JSON_REPAIRS")
    llm_enable_reflection: bool = Field(default=True, alias="LLM_ENABLE_REFLECTION")
    llm_enable_synthesis: bool = Field(default=True, alias="LLM_ENABLE_SYNTHESIS")

    github_token: SecretStr | None = Field(default=None, alias="GITHUB_TOKEN")

    # Runtime & logging
    codescout_env: Literal["development", "test", "production"] = Field(
        default="development",
        alias="CODESCOUT_ENV",
    )
    codescout_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        alias="CODESCOUT_LOG_LEVEL",
    )
    codescout_log_format: Literal["json", "text"] = Field(
        default="json",
        alias="CODESCOUT_LOG_FORMAT",
    )

    # Execution guardrails
    codescout_max_retries: int = Field(default=2, ge=0, le=10, alias="CODESCOUT_MAX_RETRIES")
    codescout_tool_timeout_seconds: int = Field(
        default=60,
        ge=1,
        le=600,
        alias="CODESCOUT_TOOL_TIMEOUT_SECONDS",
    )
    codescout_http_timeout_seconds: int = Field(
        default=30,
        ge=1,
        le=300,
        alias="CODESCOUT_HTTP_TIMEOUT_SECONDS",
    )
    codescout_workspace_dir: Path = Field(
        default=Path(".codescout_tmp"),
        alias="CODESCOUT_WORKSPACE_DIR",
    )

    # Hosted web & rate-limiting controls (backward-compatible; local mode by default)
    codescout_mode: Literal["local", "hosted"] = Field(
        default="local",
        alias="CODESCOUT_MODE",
    )
    max_concurrent_runs: int = Field(
        default=1,
        ge=1,
        le=20,
        alias="MAX_CONCURRENT_RUNS",
    )
    runs_per_ip_per_hour: int = Field(
        default=10,
        ge=1,
        le=1000,
        alias="RUNS_PER_IP_PER_HOUR",
    )
    max_archive_mb: int = Field(
        default=50,
        ge=1,
        le=200,
        alias="MAX_ARCHIVE_MB",
    )
    max_files: int = Field(
        default=5000,
        ge=50,
        le=50000,
        alias="MAX_FILES",
    )
    max_wall_seconds: float = Field(
        default=300.0,
        gt=5.0,
        le=3600.0,
        alias="MAX_WALL_SECONDS",
    )
    trust_proxy_headers: bool = Field(
        default=False,
        alias="CODESCOUT_TRUST_PROXY_HEADERS",
    )
    trusted_proxy_cidrs: str = Field(
        default="",
        alias="CODESCOUT_TRUSTED_PROXY_CIDRS",
    )
    codescout_trace_dir: Path = Field(
        default=Path(".codescout_tmp/runs"),
        alias="CODESCOUT_TRACE_DIR",
    )

    @property
    def is_hosted(self) -> bool:
        """Whether hosted-mode concurrency, rate, and resource guardrails are active."""
        return self.codescout_mode == "hosted"

    def effective_max_archive_bytes(self) -> int:
        """Return archive download cap in bytes, tightened in hosted mode unless overridden."""
        if self.is_hosted and "max_archive_mb" not in self.model_fields_set:
            return 15 * 1024 * 1024
        return self.max_archive_mb * 1024 * 1024

    def effective_max_files(self) -> int:
        """Return repository file limit, tightened in hosted mode unless overridden."""
        if self.is_hosted and "max_files" not in self.model_fields_set:
            return 1500
        return self.max_files

    def effective_max_wall_seconds(self) -> float:
        """Return wall-clock deadline in seconds, tightened in hosted mode unless overridden."""
        if self.is_hosted and "max_wall_seconds" not in self.model_fields_set:
            return 180.0
        return self.max_wall_seconds

    def configured_secret_values(self) -> list[str]:
        """Return non-empty raw secret values for log redaction only."""
        secrets: list[str] = []
        for field in (self.gemini_api_key, self.groq_api_key, self.github_token):
            if field is not None:
                value = field.get_secret_value().strip()
                if value:
                    secrets.append(value)
        return secrets


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
