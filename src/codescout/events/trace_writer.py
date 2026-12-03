"""JSONL event trace writer and reader with automatic secret redaction and lock safety."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from codescout.logging import get_logger
from codescout.models.events import AgentEvent
from codescout.redaction import DEFAULT_REDACTION_MAX_DEPTH, redact_secrets, scrub_json_value

logger = get_logger("events.trace_writer")


def sanitize_agent_event(
    event: AgentEvent,
    *,
    secrets: Iterable[str] = (),
    sequence: int | None = None,
    max_depth: int = DEFAULT_REDACTION_MAX_DEPTH,
) -> AgentEvent:
    """Return a redacted copy of `event` without mutating the caller's instance."""
    secret_tuple = tuple(s for s in secrets if s)
    safe_message = redact_secrets(event.message, secrets=secret_tuple)
    safe_step = redact_secrets(event.step_id, secrets=secret_tuple) if event.step_id else None
    safe_run_id = redact_secrets(event.run_id, secrets=secret_tuple) or event.run_id
    safe_payload = scrub_json_value(event.payload, secrets=secret_tuple, max_depth=max_depth)

    updates: dict[str, object] = {
        "run_id": safe_run_id,
        "step_id": safe_step,
        "message": safe_message,
        "payload": safe_payload,
    }
    if sequence is not None:
        updates["sequence"] = sequence
    return event.model_copy(update=updates)


class TraceWriter:
    """Appends secret-scrubbed AgentEvent JSON lines to a persistent `trace.jsonl` file.

    Design note / documented limitation:
    Writes and trace reads execute synchronously under an in-process ``threading.Lock``
    without a background daemon worker. Per-run JSONL files are intentionally unbounded
    for the duration of a single run so cursor-based ``Last-Event-ID`` recovery covers the
    entire run history. This keeps single-process asyncio execution deterministic and
    acceptable for typical CodeScout review runs emitting hundreds of events, assuming
    event payloads remain small.
    """

    def __init__(
        self,
        trace_path: Path,
        *,
        secrets: Iterable[str] = (),
    ) -> None:
        self._trace_path = trace_path
        self._secrets = tuple(s for s in secrets if s)
        self._io_lock = threading.Lock()

    @property
    def trace_path(self) -> Path:
        """Path to the persisted JSONL trace file."""
        return self._trace_path

    @property
    def secrets(self) -> tuple[str, ...]:
        """Configured explicit secrets scrubbed by this writer."""
        return self._secrets

    def sanitize_event(self, event: AgentEvent) -> AgentEvent:
        """Return a copy of `event` with secrets scrubbed from string fields and payload."""
        return sanitize_agent_event(event, secrets=self._secrets)

    def write_event(self, event: AgentEvent) -> None:
        """Sanitize and append one `AgentEvent` record as a single UTF-8 JSON line.

        Sanitization and JSON serialization run before touching disk so redaction
        failures fail closed and never write unredacted data.
        """
        safe_event = self.sanitize_event(event)
        line = redact_secrets(safe_event.model_dump_json(), secrets=self._secrets)
        with self._io_lock:
            self._trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self._trace_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()

    def read_events(self) -> list[AgentEvent]:
        """Read valid `AgentEvent` records under the writer's I/O lock."""
        with self._io_lock:
            return read_trace_jsonl(self._trace_path)


def read_trace_jsonl(trace_path: Path) -> list[AgentEvent]:
    """Load validated `AgentEvent` records from a JSONL file, ignoring blank/corrupt lines."""
    if not trace_path.is_file():
        return []
    events: list[AgentEvent] = []
    with trace_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                events.append(AgentEvent.model_validate_json(stripped))
            except (ValidationError, ValueError) as exc:
                logger.warning(
                    "Skipping invalid trace line %d in %s: %s",
                    line_no,
                    trace_path.name,
                    exc,
                )
    return events
