"""Tool execution context and result models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

from codescout.models.report import Finding


class ToolExecutionContext(BaseModel):
    """Runtime context passed to every tool invocation."""

    run_id: str = Field(..., min_length=1)
    workspace_path: str | None = None
    repository_url: str | None = None
    timeout_seconds: int = Field(default=60, ge=1, le=600)
    max_archive_bytes: int | None = Field(default=None, ge=1024)
    max_files: int | None = Field(default=None, ge=1)


class ToolResult(BaseModel):
    """Normalized output returned by every CodeScout tool."""

    tool_name: str = Field(..., min_length=1)
    success: bool
    summary: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    findings: list[Finding] = Field(default_factory=list)
    error: str | None = None
    duration_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_error_contract(self) -> ToolResult:
        """Ensure failed results always carry a non-empty error description."""
        if not self.success and (self.error is None or not self.error.strip()):
            raise ValueError("Failed ToolResult must include a non-empty 'error' message")
        return self
