"""Read-only loader for shipped deterministic recorded demo runs."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from codescout.api.schemas import (
    InvalidRunIdError,
    RecordedRunMetadata,
    RecordedRunSummary,
    ReportResponse,
    validate_run_id,
)
from codescout.events.bus import ReplayCursorError
from codescout.events.trace_writer import read_trace_jsonl
from codescout.models.events import AgentEvent

_RECORDED_DIR = Path(__file__).resolve().parent / "recorded"


class RecordedRunNotFoundError(KeyError):
    """Raised when a requested recorded demo sample ID does not exist."""


def _resolve_sample_dir(sample_id: str, base_dir: Path | None = None) -> Path:
    cleaned = validate_run_id(sample_id)
    root = (base_dir or _RECORDED_DIR).resolve()
    candidate = (root / cleaned).resolve()
    if candidate == root or not candidate.is_relative_to(root) or not candidate.is_dir():
        raise RecordedRunNotFoundError(f"Recorded run '{cleaned}' not found")
    return candidate


def list_recorded_runs(base_dir: Path | None = None) -> list[RecordedRunSummary]:
    """List shipped recorded sample runs with verified date/model metadata."""
    root = (base_dir or _RECORDED_DIR).resolve()
    if not root.is_dir():
        return []

    summaries: list[RecordedRunSummary] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        try:
            sample_id = validate_run_id(entry.name)
        except InvalidRunIdError:
            continue
        meta_path = entry / "metadata.json"
        trace_path = entry / "trace.jsonl"
        report_path = entry / "report.json"
        if not (meta_path.is_file() and trace_path.is_file() and report_path.is_file()):
            continue
        try:
            meta = RecordedRunMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            continue
        summaries.append(
            RecordedRunSummary(
                run_id=sample_id,
                title=meta.title,
                description=meta.description,
                goal=meta.goal,
                status=meta.status,
                recorded_at=meta.recorded_at,
                model=meta.model,
                provider=meta.provider,
                event_count=meta.event_count,
                finding_count=meta.finding_count,
                is_recorded=True,
                events_url=f"/recorded/{sample_id}/events",
                report_url=f"/recorded/{sample_id}/report",
                trace_download_url=f"/recorded/{sample_id}/trace",
                report_download_url=f"/recorded/{sample_id}/report?download=1",
            )
        )
    return summaries


def load_recorded_events(
    sample_id: str,
    *,
    last_event_id: str | None = None,
    base_dir: Path | None = None,
) -> list[AgentEvent]:
    """Load validated recorded `AgentEvent` records, optionally resuming after `last_event_id`."""
    sample_dir = _resolve_sample_dir(sample_id, base_dir=base_dir)
    trace_path = sample_dir / "trace.jsonl"
    if not trace_path.is_file():
        raise RecordedRunNotFoundError(f"Recorded trace missing for '{sample_id}'")

    events = [ev for ev in read_trace_jsonl(trace_path) if ev.run_id == sample_dir.name]
    raw_cursor = last_event_id.strip() if last_event_id is not None else ""
    if not raw_cursor:
        return events

    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw_cursor):
        raise ReplayCursorError("Malformed Last-Event-ID cursor.")

    for idx, ev in enumerate(events):
        if ev.event_id == raw_cursor:
            return events[idx + 1 :]

    raise ReplayCursorError(f"Cannot resolve Last-Event-ID cursor '{raw_cursor}' in recorded run.")


def load_recorded_trace_text(sample_id: str, *, base_dir: Path | None = None) -> str:
    """Return raw UTF-8 JSONL trace text for downloadable recorded trace endpoints."""
    sample_dir = _resolve_sample_dir(sample_id, base_dir=base_dir)
    trace_path = sample_dir / "trace.jsonl"
    if not trace_path.is_file():
        raise RecordedRunNotFoundError(f"Recorded trace missing for '{sample_id}'")
    return trace_path.read_text(encoding="utf-8")


def load_recorded_report(sample_id: str, *, base_dir: Path | None = None) -> ReportResponse:
    """Load and validate a shipped recorded run's final report."""
    sample_dir = _resolve_sample_dir(sample_id, base_dir=base_dir)
    report_path = sample_dir / "report.json"
    if not report_path.is_file():
        raise RecordedRunNotFoundError(f"Recorded report missing for '{sample_id}'")
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    return ReportResponse.model_validate(raw)
