"""Typed event models for internal EventBus and SSE streaming."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from codescout.models.enums import AgentState, EventType


class AgentEvent(BaseModel):
    """Structured event emitted during planning, execution, recovery, and reporting."""

    event_id: str = Field(default_factory=lambda: uuid4().hex)
    sequence: int = Field(default=0, ge=0)
    schema_version: str = Field(default="1.0", min_length=1)
    event_type: EventType
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_id: str = Field(..., min_length=1)
    state: AgentState | None = None
    step_id: str | None = None
    message: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)

    def to_sse_frame(self) -> str:
        """Format this event as an RFC-compliant Server-Sent Events frame."""
        return (
            f"id: {self.event_id}\n"
            f"event: {self.event_type.value}\n"
            f"data: {self.model_dump_json()}\n\n"
        )
