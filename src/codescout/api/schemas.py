"""Typed FastAPI and RunManager request/response schemas for CodeScout Phase 6.3."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from codescout.models.enums import AgentState
from codescout.models.report import ReviewReport

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


class InvalidRunIdError(ValueError):
    """Raised when a caller-supplied run ID violates format or safety constraints."""


def validate_run_id(run_id: str) -> str:
    """Validate and return a safe `run_id`, rejecting path traversal or control chars."""
    if not isinstance(run_id, str):
        raise InvalidRunIdError("run_id must be a string")
    cleaned = run_id.strip()
    if not RUN_ID_PATTERN.fullmatch(cleaned):
        raise InvalidRunIdError(
            "run_id must be 4-64 characters using only letters, digits, '-' or '_'"
        )
    return cleaned


class CreateRunRequest(BaseModel):
    """Request body for `POST /runs`. Rejects unknown fields including base URLs."""

    model_config = ConfigDict(extra="forbid")

    goal: str = Field(..., min_length=3, max_length=4000)
    gemini_api_key: SecretStr | None = Field(default=None)
    groq_api_key: SecretStr | None = Field(default=None)
    inject_faults: list[str] = Field(default_factory=list, max_length=5)
    user_input_timeout_seconds: float | None = Field(default=60.0, gt=0.0, le=300.0)

    @field_validator("goal")
    @classmethod
    def _strip_goal(cls, value: str) -> str:
        stripped = " ".join(value.strip().split())
        if len(stripped) < 3:
            raise ValueError("goal must contain at least 3 non-whitespace characters")
        return stripped


class CreateRunResponse(BaseModel):
    """Response returned cleanly upon starting a run (`202 Accepted`)."""

    run_id: str
    status: AgentState
    events_url: str
    report_url: str
    answer_url: str
    cancel_url: str


class HealthResponse(BaseModel):
    """Response returned by `GET /healthz`."""

    status: Literal["ok"] = "ok"
    mode: Literal["local", "hosted"]
    active_runs: int = Field(..., ge=0)
    max_concurrent_runs: int = Field(..., ge=1)
    timestamp: datetime


class RunStatusSnapshot(BaseModel):
    """Sanitized non-secret status snapshot for a managed run."""

    run_id: str
    status: AgentState
    created_at: datetime
    updated_at: datetime
    is_terminal: bool
    has_report: bool
    awaiting_user_input: bool
    pending_question_id: str | None = None
    clarification_question: str | None = None
    paused_step_id: str | None = None
    error: str | None = None


class AnswerRequest(BaseModel):
    """Request body for `POST /runs/{run_id}/answer`."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(..., min_length=1, max_length=2000)
    question_id: str | None = Field(default=None, min_length=1, max_length=64)


class AnswerResponse(BaseModel):
    """Response returned when clarification input is accepted for a waiting run."""

    run_id: str
    accepted: bool = True
    status: AgentState
    question_id: str | None = None


class CancelResponse(BaseModel):
    """Response returned by `POST /runs/{run_id}/cancel`."""

    run_id: str
    status: AgentState
    cancelled: bool
    message: str


class ReportResponse(BaseModel):
    """Validated final report payload returned by `GET /runs/{run_id}/report`."""

    run_id: str
    status: AgentState
    report: ReviewReport
    markdown_report: str
    clarification_question: str | None = None
    assumptions: list[str] = Field(default_factory=list)
    error: str | None = None
    duration_ms: float = Field(default=0.0, ge=0.0)
    provider_calls: list[dict[str, Any]] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Sanitized JSON error body returned by the FastAPI API layer."""

    detail: str
    code: str | None = None
    retry_after_seconds: int | None = None


class RecordedRunMetadata(BaseModel):
    """On-disk metadata describing a shipped deterministic recorded sample run."""

    run_id: str
    title: str
    description: str
    goal: str
    status: AgentState
    recorded_at: str
    model: str
    provider: str
    event_count: int = Field(..., ge=0)
    finding_count: int = Field(..., ge=0)
    is_recorded: Literal[True] = True


class RecordedRunSummary(RecordedRunMetadata):
    """API listing item returned by `GET /recorded`."""

    events_url: str
    report_url: str
    trace_download_url: str
    report_download_url: str


class RecordedRunsListResponse(BaseModel):
    """Response body returned by `GET /recorded`."""

    runs: list[RecordedRunSummary] = Field(default_factory=list)
