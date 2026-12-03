"""Async in-process event bus for agent trace and SSE streaming."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from pathlib import Path

from codescout.events.trace_writer import TraceWriter, read_trace_jsonl, sanitize_agent_event
from codescout.logging import get_logger
from codescout.models.events import AgentEvent
from codescout.redaction import sanitize_error_detail

logger = get_logger("events.bus")

EventListener = Callable[[AgentEvent], None]


class ReplayCursorError(ValueError):
    """Raised when a non-empty replay cursor is malformed or cannot be resolved."""


def _is_malformed_cursor(cursor: str) -> bool:
    return any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cursor)


class EventBus:
    """In-memory pub/sub bus supporting sequences, cursor replay, redaction, and trace sinks."""

    def __init__(
        self,
        max_history: int = 500,
        subscriber_queue_size: int = 0,
        *,
        trace_writer: TraceWriter | None = None,
        trace_path: Path | None = None,
        secrets: Iterable[str] = (),
    ) -> None:
        if subscriber_queue_size < 0:
            raise ValueError("subscriber_queue_size must be >= 0")
        self._history: deque[AgentEvent] = deque(maxlen=max_history if max_history > 0 else None)
        self._subscribers: set[asyncio.Queue[AgentEvent | None]] = set()
        self._subscriber_run_ids: dict[asyncio.Queue[AgentEvent | None], str] = {}
        self._subscriber_queue_size = subscriber_queue_size
        self._closed = False
        self._next_sequence = 1
        self._listeners: list[EventListener] = []
        self._trace_writer = trace_writer
        self._trace_path = trace_path or (trace_writer.trace_path if trace_writer else None)

        combined_secrets = [s for s in secrets if s]
        if trace_writer is not None:
            combined_secrets.extend(trace_writer.secrets)
            self._listeners.append(trace_writer.write_event)
        self._secrets: tuple[str, ...] = tuple(dict.fromkeys(combined_secrets))

    @property
    def closed(self) -> bool:
        """Whether the event bus has been closed."""
        return self._closed

    @property
    def subscriber_count(self) -> int:
        """Number of currently active subscriber queues."""
        return len(self._subscribers)

    @property
    def history(self) -> list[AgentEvent]:
        """Return a snapshot list of recorded events."""
        return list(self._history)

    @property
    def next_sequence(self) -> int:
        """Next sequence number that will be assigned on publish."""
        return self._next_sequence

    def add_listener(self, listener: EventListener) -> None:
        """Register a synchronous sidecar listener (e.g., JSONL TraceWriter)."""
        if listener not in self._listeners:
            self._listeners.append(listener)

    def remove_listener(self, listener: EventListener) -> None:
        """Unregister a synchronous listener."""
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _load_persisted_events(self) -> list[AgentEvent]:
        if self._trace_writer is not None and (
            self._trace_path is None or self._trace_path == self._trace_writer.trace_path
        ):
            return self._trace_writer.read_events()
        if self._trace_path is not None and self._trace_path.is_file():
            return read_trace_jsonl(self._trace_path)
        return []

    def _merged_timeline(self, *, run_id: str | None = None) -> list[AgentEvent]:
        persisted = self._load_persisted_events()
        history_list = list(self._history)

        merged: list[AgentEvent] = []
        seen_keys: set[tuple[str, int]] = set()
        for source_event in (*persisted, *history_list):
            if run_id is not None and source_event.run_id != run_id:
                continue
            dedup_key = (source_event.event_id, source_event.sequence)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            merged.append(source_event)

        # Preserve chronological ordering by monotonic sequence while keeping arrival order on ties.
        return [
            item
            for _, item in sorted(
                enumerate(merged),
                key=lambda pair: (pair[1].sequence, pair[0]),
            )
        ]

    def _events_after_cursor(
        self,
        last_event_id: str | None,
        *,
        run_id: str | None = None,
    ) -> list[AgentEvent]:
        """Resolve replay events after `last_event_id`, strictly isolated by `run_id`.

        - ``None`` or empty/whitespace cursor: returns complete available merged timeline
          (persisted trace + in-memory history, filtered by `run_id` if provided).
        - Non-empty malformed/unknown/unresolvable cursor: raises ``ReplayCursorError``
          rather than silently returning partial history.
        - Resolved cursor: returns events strictly after the cursor for that cursor's `run_id`
          (or explicit `run_id`), sorted chronologically without duplicates.
        """
        target_run_id = run_id.strip() if run_id and run_id.strip() else None
        raw_cursor = last_event_id.strip() if last_event_id is not None else ""
        if not raw_cursor:
            return self._merged_timeline(run_id=target_run_id)

        if _is_malformed_cursor(raw_cursor):
            raise ReplayCursorError("Malformed Last-Event-ID cursor.")

        timeline = self._merged_timeline(run_id=target_run_id)
        for idx, ev in enumerate(timeline):
            if ev.event_id == raw_cursor:
                isolated_run_id = target_run_id or ev.run_id
                return [item for item in timeline[idx + 1 :] if item.run_id == isolated_run_id]

        raise ReplayCursorError(
            f"Cannot resolve Last-Event-ID cursor '{raw_cursor}' in trace or memory."
        )

    def publish(self, event: AgentEvent) -> AgentEvent | None:
        """Sanitize, clone with a monotonic sequence, store, persist, and fan out.

        Never mutates the caller's ``AgentEvent`` instance and ignores any pre-existing
        ``event.sequence``. Fails closed if sanitization or serialization fails: no
        record is added to history, persisted to disk, or delivered to subscribers.
        """
        if self._closed:
            raise RuntimeError("Cannot publish events to a closed EventBus")

        assigned_seq = self._next_sequence
        try:
            published_event = sanitize_agent_event(
                event,
                secrets=self._secrets,
                sequence=assigned_seq,
            )
            _ = published_event.model_dump_json()
        except Exception as exc:
            logger.warning(
                "Event redaction failed for event %s (%s); event dropped fail-closed",
                event.event_id,
                type(exc).__name__,
            )
            return None

        self._next_sequence = assigned_seq + 1
        self._history.append(published_event)

        for listener in list(self._listeners):
            try:
                listener(published_event)
            except Exception as exc:
                safe_err = sanitize_error_detail(str(exc), secrets=self._secrets)
                logger.warning(
                    "Trace listener failed for event %s: %s",
                    published_event.event_id,
                    safe_err,
                    extra={"run_id": published_event.run_id, "step_id": published_event.step_id},
                )

        for queue in list(self._subscribers):
            expected_run_id = self._subscriber_run_ids.get(queue)
            if expected_run_id is not None and published_event.run_id != expected_run_id:
                continue
            try:
                queue.put_nowait(published_event)
            except asyncio.QueueFull:
                logger.warning(
                    "Dropping event %s for slow subscriber",
                    published_event.event_id,
                    extra={"run_id": published_event.run_id, "step_id": published_event.step_id},
                )
            except Exception as exc:
                safe_err = sanitize_error_detail(str(exc), secrets=self._secrets)
                logger.warning(
                    "Subscriber delivery failed for event %s: %s",
                    published_event.event_id,
                    safe_err,
                    extra={"run_id": published_event.run_id, "step_id": published_event.step_id},
                )

        return published_event

    def subscribe(
        self,
        *,
        replay_history: bool = False,
        last_event_id: str | None = None,
        run_id: str | None = None,
    ) -> asyncio.Queue[AgentEvent | None]:
        """Create and register a subscriber queue, optionally replaying from `last_event_id`."""
        events_to_replay: list[AgentEvent] = []
        if replay_history or last_event_id is not None:
            events_to_replay = self._events_after_cursor(last_event_id, run_id=run_id)
            if self._subscriber_queue_size > 0:
                events_to_replay = events_to_replay[-self._subscriber_queue_size :]

        queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue(maxsize=self._subscriber_queue_size)
        for event in events_to_replay:
            queue.put_nowait(event)

        if self._closed:
            try:
                queue.put_nowait(None)
            except asyncio.QueueFull:
                queue.get_nowait()
                queue.put_nowait(None)
        else:
            self._subscribers.add(queue)
            if run_id is not None and run_id.strip():
                self._subscriber_run_ids[queue] = run_id.strip()
        return queue

    def unsubscribe(self, queue: asyncio.Queue[AgentEvent | None]) -> None:
        """Remove a subscriber queue."""
        self._subscribers.discard(queue)
        self._subscriber_run_ids.pop(queue, None)

    @asynccontextmanager
    async def subscription(
        self,
        *,
        replay_history: bool = False,
        last_event_id: str | None = None,
        run_id: str | None = None,
    ) -> AsyncIterator[asyncio.Queue[AgentEvent | None]]:
        """Context manager that automatically unsubscribes on exit."""
        queue = self.subscribe(
            replay_history=replay_history,
            last_event_id=last_event_id,
            run_id=run_id,
        )
        try:
            yield queue
        finally:
            self.unsubscribe(queue)

    async def stream(
        self,
        *,
        replay_history: bool = False,
        last_event_id: str | None = None,
        run_id: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Yield events until the bus is closed, optionally resuming after `last_event_id`."""
        async with self.subscription(
            replay_history=replay_history,
            last_event_id=last_event_id,
            run_id=run_id,
        ) as queue:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item

    def close(self) -> None:
        """Close the bus and signal active subscribers to terminate."""
        if self._closed:
            return
        self._closed = True
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(None)
            except asyncio.QueueFull:
                try:
                    queue.get_nowait()
                    queue.put_nowait(None)
                except asyncio.QueueEmpty:
                    pass
            except Exception as exc:
                safe_err = sanitize_error_detail(str(exc), secrets=self._secrets)
                logger.warning("Failed to send shutdown sentinel to subscriber: %s", safe_err)
        self._subscribers.clear()
        self._subscriber_run_ids.clear()
