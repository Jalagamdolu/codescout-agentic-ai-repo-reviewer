"""API package providing RunManager and optional FastAPI web application."""

from codescout.api.recorded import (
    RecordedRunNotFoundError,
    list_recorded_runs,
    load_recorded_events,
    load_recorded_report,
    load_recorded_trace_text,
)
from codescout.api.run_manager import (
    ManagedRun,
    ReportNotReadyError,
    RunManager,
    RunNotFoundError,
)
from codescout.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    CancelResponse,
    CreateRunRequest,
    CreateRunResponse,
    ErrorResponse,
    HealthResponse,
    InvalidRunIdError,
    RecordedRunMetadata,
    RecordedRunsListResponse,
    RecordedRunSummary,
    ReportResponse,
    RunStatusSnapshot,
    validate_run_id,
)

try:
    from codescout.api.app import create_app
except ModuleNotFoundError as _exc:  # FastAPI is optional unless `codescout[web]` is installed.
    if _exc.name not in ("fastapi", "starlette"):
        raise
    create_app = None  # type: ignore[assignment]

__all__ = [
    "AnswerRequest",
    "AnswerResponse",
    "CancelResponse",
    "CreateRunRequest",
    "CreateRunResponse",
    "ErrorResponse",
    "HealthResponse",
    "InvalidRunIdError",
    "ManagedRun",
    "RecordedRunMetadata",
    "RecordedRunNotFoundError",
    "RecordedRunSummary",
    "RecordedRunsListResponse",
    "ReportNotReadyError",
    "ReportResponse",
    "RunManager",
    "RunNotFoundError",
    "RunStatusSnapshot",
    "create_app",
    "list_recorded_runs",
    "load_recorded_events",
    "load_recorded_report",
    "load_recorded_trace_text",
    "validate_run_id",
]
