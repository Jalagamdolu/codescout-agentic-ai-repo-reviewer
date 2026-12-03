"""Tests for application settings and structured secret-redacting logging."""

from __future__ import annotations

import json
import logging

import pytest

from codescout.config import Settings, get_settings
from codescout.logging import SecretRedactionFilter, configure_logging, get_logger


def test_settings_defaults_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "GITHUB_TOKEN",
        "CODESCOUT_ENV",
        "CODESCOUT_LOG_LEVEL",
        "CODESCOUT_LOG_FORMAT",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)
    assert settings.gemini_api_key is None
    assert settings.groq_api_key is None
    assert settings.github_token is None
    assert settings.codescout_env == "development"
    assert settings.codescout_log_level == "INFO"
    assert settings.codescout_max_retries == 2
    assert settings.configured_secret_values() == []


def test_settings_masks_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_gemini = "AIza" + "X" * 28
    fake_groq = "gsk_" + "Y" * 28
    fake_github = "ghp_" + "Z" * 28
    monkeypatch.setenv("GEMINI_API_KEY", fake_gemini)
    monkeypatch.setenv("GROQ_API_KEY", fake_groq)
    monkeypatch.setenv("GITHUB_TOKEN", fake_github)
    get_settings.cache_clear()

    settings = Settings(_env_file=None)
    assert fake_gemini not in repr(settings)
    assert fake_groq not in str(settings)
    assert fake_github not in settings.model_dump_json()
    assert len(settings.configured_secret_values()) == 3


def test_secret_redaction_filter_scrubs_known_and_pattern_secrets() -> None:
    fake_google = "AIza" + "Z" * 30
    fake_groq = "gsk_" + "Q" * 28
    fake_github = "ghp_" + "R" * 28
    fake_bearer = "Bearer " + "T" * 24

    redactor = SecretRedactionFilter(secrets=["super-secret-token"])
    record = logging.LogRecord(
        name="codescout.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=f"Tokens: %s {fake_google} {fake_groq} {fake_github} {fake_bearer}",
        args=("super-secret-token",),
        exc_info=None,
    )
    assert redactor.filter(record) is True
    rendered = record.getMessage()
    for secret in ("super-secret-token", fake_google, fake_groq, fake_github, "T" * 24):
        assert secret not in rendered
    assert "Bearer [REDACTED]" in rendered
    assert rendered.count("[REDACTED]") == 5


def test_configure_logging_json_and_no_duplicate_handlers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(level="DEBUG", log_format="json", secrets=["my-secret-xyz"])
    configure_logging(level="DEBUG", log_format="json", secrets=["my-secret-xyz"])

    root_pkg_logger = logging.getLogger("codescout")
    assert len(root_pkg_logger.handlers) == 1

    child = get_logger("tests.sample")
    child.info("Running step with my-secret-xyz", extra={"run_id": "run-1", "step_id": "s1"})

    captured = capsys.readouterr().out.strip()
    payload = json.loads(captured)
    assert payload["level"] == "INFO"
    assert payload["logger"] == "codescout.tests.sample"
    assert payload["run_id"] == "run-1"
    assert payload["step_id"] == "s1"
    assert "my-secret-xyz" not in payload["message"]
    assert "[REDACTED]" in payload["message"]


def test_logging_redacts_exceptions_and_extra_fields(
    capsys: pytest.CaptureFixture[str],
) -> None:
    explicit_secret = "custom-secret-value-999"
    pattern_secret = "AIza" + "M" * 28
    configure_logging(level="ERROR", log_format="json", secrets=[explicit_secret])

    child = get_logger("tests.exceptions")
    try:
        raise RuntimeError(f"Auth failed for {explicit_secret} and {pattern_secret}")
    except RuntimeError:
        child.exception(
            "Request failed",
            extra={"run_id": f"run-{explicit_secret}", "step_id": f"step-{pattern_secret}"},
        )

    captured = capsys.readouterr().out.strip()
    payload = json.loads(captured)
    assert explicit_secret not in captured
    assert pattern_secret not in captured
    assert "[REDACTED]" in payload["exception"]
    assert "[REDACTED]" in payload["run_id"]
    assert "[REDACTED]" in payload["step_id"]


def test_hosted_mode_settings_and_effective_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "CODESCOUT_MODE",
        "MAX_CONCURRENT_RUNS",
        "RUNS_PER_IP_PER_HOUR",
        "MAX_ARCHIVE_MB",
        "MAX_FILES",
        "MAX_WALL_SECONDS",
        "CODESCOUT_TRUST_PROXY_HEADERS",
    ):
        monkeypatch.delenv(var, raising=False)

    local_cfg = Settings(_env_file=None)
    assert local_cfg.codescout_mode == "local"
    assert local_cfg.is_hosted is False
    assert local_cfg.effective_max_archive_bytes() == 50 * 1024 * 1024
    assert local_cfg.effective_max_files() == 5000
    assert local_cfg.effective_max_wall_seconds() == 300.0

    hosted_cfg = Settings(_env_file=None, codescout_mode="hosted")
    assert hosted_cfg.is_hosted is True
    assert hosted_cfg.max_concurrent_runs == 1
    assert hosted_cfg.runs_per_ip_per_hour == 10
    assert hosted_cfg.effective_max_archive_bytes() == 15 * 1024 * 1024
    assert hosted_cfg.effective_max_files() == 1500
    assert hosted_cfg.effective_max_wall_seconds() == 180.0

    # Explicit hosted overrides take precedence over automatic hosted defaults.
    custom_hosted = Settings(
        _env_file=None,
        codescout_mode="hosted",
        max_archive_mb=25,
        max_files=2500,
        max_wall_seconds=240.0,
    )
    assert custom_hosted.effective_max_archive_bytes() == 25 * 1024 * 1024
    assert custom_hosted.effective_max_files() == 2500
    assert custom_hosted.effective_max_wall_seconds() == 240.0


def test_shared_redaction_logging_handles_urls_headers_and_case(
    capsys: pytest.CaptureFixture[str],
) -> None:
    custom_secret = "SharedMixedCaseSecret77"
    configure_logging(level="ERROR", log_format="json", secrets=[custom_secret])
    child = get_logger("tests.shared_redaction")

    try:
        raise ValueError(
            "HTTP error https://svc.example/v1?api_key=qsSecret123&access_token=atSecret456 "
            f"x-api-key: hdrKey789 {custom_secret.lower()}"
        )
    except ValueError:
        child.exception("Call failed with X-GOOG-API-KEY=googKey987")

    captured = capsys.readouterr().out.strip()
    for secret in ("qsSecret123", "atSecret456", "hdrKey789", "googKey987", custom_secret.lower()):
        assert secret not in captured
    assert "[REDACTED]" in captured
