"""Tests for the async EventBus."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from codescout.events import EventBus, ReplayCursorError, TraceWriter, read_trace_jsonl
from codescout.models import AgentEvent, AgentState, EventType
from codescout.redaction import redact_secrets, scrub_json_value


async def test_event_bus_live_delivery_and_close() -> None:
    bus = EventBus()
    received: list[AgentEvent] = []

    async def consumer() -> None:
        async for event in bus.stream():
            received.append(event)

    task = asyncio.create_task(consumer())
    await asyncio.sleep(0)
    assert bus.subscriber_count == 1

    e1 = AgentEvent(event_type=EventType.STATE_CHANGED, run_id="r1", state=AgentState.PLANNING)
    e2 = AgentEvent(event_type=EventType.STEP_STARTED, run_id="r1", step_id="s1")
    bus.publish(e1)
    bus.publish(e2)
    bus.close()

    await task
    assert [e.event_id for e in received] == [e1.event_id, e2.event_id]
    assert bus.closed is True
    assert bus.subscriber_count == 0


async def test_event_bus_multiple_subscribers_and_order() -> None:
    bus = EventBus()
    first: list[str] = []
    second: list[str] = []

    async def consume(target: list[str]) -> None:
        async for event in bus.stream():
            target.append(event.message)

    t1 = asyncio.create_task(consume(first))
    t2 = asyncio.create_task(consume(second))
    await asyncio.sleep(0)
    assert bus.subscriber_count == 2

    for idx in range(5):
        bus.publish(AgentEvent(event_type=EventType.LOG, run_id="r1", message=f"m-{idx}"))
    bus.close()

    await asyncio.gather(t1, t2)
    expected = [f"m-{i}" for i in range(5)]
    assert first == expected
    assert second == expected


async def test_event_bus_subscriber_failure_does_not_block_others() -> None:
    bus = EventBus(subscriber_queue_size=1)
    healthy = bus.subscribe()
    slow = bus.subscribe()

    # Replace put_nowait on a third subscriber to simulate an unexpected queue failure.
    broken = bus.subscribe()

    def _boom(_item: object) -> None:
        raise RuntimeError("broken subscriber queue")

    broken.put_nowait = _boom  # type: ignore[method-assign]

    e1 = AgentEvent(event_type=EventType.LOG, run_id="r1", message="first")
    e2 = AgentEvent(event_type=EventType.LOG, run_id="r1", message="second")
    bus.publish(e1)
    # Drain healthy so it stays below queue capacity while slow overflows.
    assert healthy.get_nowait() is not None
    bus.publish(e2)

    assert healthy.get_nowait().message == "second"  # type: ignore[union-attr]
    assert slow.get_nowait().message == "first"  # type: ignore[union-attr]
    bus.close()


def test_event_bus_empty_subscribers_and_unsubscribe() -> None:
    bus = EventBus()
    event = AgentEvent(event_type=EventType.LOG, run_id="r1", message="nobody-listening")
    bus.publish(event)
    assert len(bus.history) == 1
    assert bus.subscriber_count == 0

    queue = bus.subscribe()
    assert bus.subscriber_count == 1
    bus.unsubscribe(queue)
    assert bus.subscriber_count == 0
    # Unsubscribing again is a safe no-op.
    bus.unsubscribe(queue)


async def test_event_bus_history_replay_and_max_history() -> None:
    bus = EventBus(max_history=2)
    events = [
        AgentEvent(event_type=EventType.LOG, run_id="r1", message=f"msg-{i}") for i in range(3)
    ]
    for event in events:
        bus.publish(event)

    assert [e.message for e in bus.history] == ["msg-1", "msg-2"]

    bus.close()
    replayed = [event async for event in bus.stream(replay_history=True)]
    assert [e.message for e in replayed] == ["msg-1", "msg-2"]


def test_event_bus_bounded_replay_does_not_overflow_subscriber() -> None:
    bus = EventBus(max_history=10, subscriber_queue_size=2)
    for i in range(5):
        bus.publish(AgentEvent(event_type=EventType.LOG, run_id="r1", message=f"msg-{i}"))

    queue = bus.subscribe(replay_history=True)
    replayed = [queue.get_nowait().message, queue.get_nowait().message]  # type: ignore[union-attr]
    assert replayed == ["msg-3", "msg-4"]
    assert queue.empty()


def test_event_bus_publish_after_close_raises() -> None:
    bus = EventBus()
    bus.close()
    with pytest.raises(RuntimeError, match="closed EventBus"):
        bus.publish(AgentEvent(event_type=EventType.LOG, run_id="r1", message="late"))


async def test_event_bus_monotonic_sequences_and_last_event_id_replay() -> None:
    bus = EventBus(max_history=20)
    published: list[AgentEvent] = []
    for idx in range(5):
        ev = AgentEvent(event_type=EventType.LOG, run_id="r-seq", message=f"ev-{idx}")
        bus.publish(ev)
        published.append(ev)

    assert [ev.sequence for ev in bus.history] == [1, 2, 3, 4, 5]
    assert all(ev.schema_version == "1.0" for ev in bus.history)

    # Reconnect after event #2 -> receives only events 3, 4, 5 (and later live event 6).
    q_resume = bus.subscribe(replay_history=True, last_event_id=published[1].event_id)
    resumed = [q_resume.get_nowait(), q_resume.get_nowait(), q_resume.get_nowait()]
    assert [e.sequence for e in resumed if e is not None] == [3, 4, 5]
    assert q_resume.empty()

    # Reconnect after last known event #5 -> receives zero duplicates.
    q_caught_up = bus.subscribe(replay_history=True, last_event_id=published[-1].event_id)
    assert q_caught_up.empty()

    ev6 = AgentEvent(event_type=EventType.LOG, run_id="r-seq", message="ev-5")
    published6 = bus.publish(ev6)
    assert published6 is not None and published6.sequence == 6
    assert ev6.sequence == 0
    assert q_resume.get_nowait().sequence == 6  # type: ignore[union-attr]
    assert q_caught_up.get_nowait().sequence == 6  # type: ignore[union-attr]
    bus.close()


async def test_trace_writer_jsonl_persistence_secret_redaction_and_evicted_replay(
    tmp_path: Path,
) -> None:
    trace_file = tmp_path / "runs" / "r-trace" / "trace.jsonl"
    secret_gem = "AIza" + "T" * 28
    secret_groq = "gsk_" + "U" * 28
    custom_secret = "visitor-secret-value-123"

    writer = TraceWriter(trace_file, secrets=[secret_gem, secret_groq, custom_secret])
    # Small max_history (2) forces early events out of RAM while trace.jsonl retains all 5.
    bus = EventBus(max_history=2, trace_writer=writer)

    events: list[AgentEvent] = []
    for idx in range(5):
        ev = AgentEvent(
            event_type=EventType.LOG,
            run_id="r-trace",
            step_id=f"step-{idx}",
            message=(
                f"Event {idx} leaked {secret_gem} and Bearer {secret_groq} and {custom_secret}"
            ),
            payload={"nested": [{"note": f"token={custom_secret}"}], "index": idx},
        )
        bus.publish(ev)
        events.append(ev)

    raw_text = trace_file.read_text(encoding="utf-8")
    for secret in (secret_gem, secret_groq, custom_secret):
        assert secret not in raw_text
    assert "[REDACTED]" in raw_text

    loaded = read_trace_jsonl(trace_file)
    assert [e.sequence for e in loaded] == [1, 2, 3, 4, 5]
    assert loaded[0].payload["nested"][0]["note"] == "token=[REDACTED]"

    # Reconnect with Last-Event-ID pointing to evicted event #2 -> replays #3..#5 from trace.
    bus.close()
    replayed = [
        ev async for ev in bus.stream(replay_history=True, last_event_id=events[1].event_id)
    ]
    assert [e.sequence for e in replayed] == [3, 4, 5]
    assert secret_gem not in replayed[0].message


def test_trace_listener_failure_does_not_break_live_subscribers() -> None:
    def _failing_listener(_ev: AgentEvent) -> None:
        raise OSError("disk full")

    bus = EventBus()
    bus.add_listener(_failing_listener)
    q = bus.subscribe()

    ev = AgentEvent(event_type=EventType.LOG, run_id="r-err", message="still delivered")
    bus.publish(ev)
    delivered = q.get_nowait()
    assert (
        delivered is not None and delivered.sequence == 1 and delivered.message == "still delivered"
    )


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import codescout.events",
        "from codescout.events import EventBus",
        "from codescout.events.trace_writer import TraceWriter",
        "import codescout.llm",
    ],
)
def test_independent_imports_without_circular_import(import_stmt: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", import_stmt],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_event_bus_sequence_non_mutation_reuse_and_two_buses() -> None:
    bus1 = EventBus()
    bus2 = EventBus()

    # 1. Publishing the same event object twice assigns distinct monotonic sequences.
    shared_ev = AgentEvent(
        event_type=EventType.LOG,
        run_id="r-reuse",
        message="hello",
        payload={"step": 1},
    )
    first_pub = bus1.publish(shared_ev)
    second_pub = bus1.publish(shared_ev)
    assert shared_ev.sequence == 0
    assert first_pub is not None and second_pub is not None
    assert first_pub.sequence == 1 and second_pub.sequence == 2
    assert first_pub.event_id == shared_ev.event_id == second_pub.event_id
    assert first_pub.payload == {"step": 1}

    # 2. Publishing an already-sequenced event ignores caller-supplied sequence.
    pre_sequenced = AgentEvent(
        event_type=EventType.LOG,
        run_id="r-reuse",
        sequence=99,
        message="pre-seq",
    )
    pub_pre = bus1.publish(pre_sequenced)
    assert pre_sequenced.sequence == 99
    assert pub_pre is not None and pub_pre.sequence == 3
    assert bus1.next_sequence == 4

    # 3. Publishing events through a second independent bus starts cleanly at sequence 1.
    q2 = bus2.subscribe()
    pub_on_bus2 = bus2.publish(pre_sequenced)
    pub_from_bus1 = bus2.publish(first_pub)
    assert pub_on_bus2 is not None and pub_on_bus2.sequence == 1
    assert pub_from_bus1 is not None and pub_from_bus1.sequence == 2
    assert [e.sequence for e in bus2.history] == [1, 2]
    assert q2.get_nowait().sequence == 1  # type: ignore[union-attr]
    assert q2.get_nowait().sequence == 2  # type: ignore[union-attr]


def test_replay_cursor_valid_unknown_evicted_empty_and_corrupted(tmp_path: Path) -> None:
    trace_file = tmp_path / "trace.jsonl"
    writer = TraceWriter(trace_file)
    bus = EventBus(max_history=2, trace_writer=writer)

    published: list[AgentEvent] = []
    for idx in range(5):
        pub = bus.publish(AgentEvent(event_type=EventType.LOG, run_id="r-cur", message=f"m-{idx}"))
        assert pub is not None
        published.append(pub)

    # Corrupt lines in JSONL are skipped without breaking replay.
    with trace_file.open("a", encoding="utf-8") as handle:
        handle.write("{corrupt-json-line\n")
        handle.write("\n")

    # Duplicate event record in trace matching an in-memory event does not duplicate output.
    with trace_file.open("a", encoding="utf-8") as handle:
        handle.write(published[-1].model_dump_json() + "\n")

    # 4. Valid in-memory cursor.
    q_valid = bus.subscribe(replay_history=True, last_event_id=published[3].event_id)
    assert [q_valid.get_nowait().sequence] == [5]  # type: ignore[union-attr]
    assert q_valid.empty()

    # 5. Unknown / malformed / stale cursors raise ReplayCursorError rather than partial history.
    with pytest.raises(ReplayCursorError, match="Cannot resolve"):
        bus.subscribe(replay_history=True, last_event_id="nonexistent-cursor")
    with pytest.raises(ReplayCursorError, match="Cannot resolve"):
        bus.subscribe(replay_history=True, last_event_id="0")
    with pytest.raises(ReplayCursorError, match="Malformed"):
        bus.subscribe(replay_history=True, last_event_id="bad cursor\nid")

    # 6. Evicted cursor resolves from trace + history without duplicates or gaps.
    q_evicted = bus.subscribe(replay_history=True, last_event_id=published[0].event_id)
    evicted_seqs: list[int] = []
    while not q_evicted.empty():
        item = q_evicted.get_nowait()
        assert item is not None
        evicted_seqs.append(item.sequence)
    assert evicted_seqs == [2, 3, 4, 5]

    # 7. Empty / whitespace / None cursor consistently replays full merged trace + memory timeline.
    for empty_cursor in ("", "   ", None):
        q_empty = bus.subscribe(replay_history=True, last_event_id=empty_cursor)
        seqs: list[int] = []
        while not q_empty.empty():
            item = q_empty.get_nowait()
            assert item is not None
            seqs.append(item.sequence)
        assert seqs == [1, 2, 3, 4, 5]


async def test_replay_run_isolation_and_events_published_around_subscribe(tmp_path: Path) -> None:
    trace_file = tmp_path / "shared_trace.jsonl"
    bus = EventBus(max_history=3, trace_writer=TraceWriter(trace_file))

    r1_a = bus.publish(AgentEvent(event_type=EventType.LOG, run_id="run-1", message="r1-1"))
    r2_a = bus.publish(AgentEvent(event_type=EventType.LOG, run_id="run-2", message="r2-1"))
    r1_b = bus.publish(AgentEvent(event_type=EventType.LOG, run_id="run-1", message="r1-2"))
    r2_b = bus.publish(AgentEvent(event_type=EventType.LOG, run_id="run-2", message="r2-2"))
    assert r1_a and r2_a and r1_b and r2_b

    # Replay from run-1 cursor never leaks run-2 events (even when r1_a was evicted from RAM).
    q_r1 = bus.subscribe(replay_history=True, last_event_id=r1_a.event_id, run_id="run-1")
    assert [q_r1.get_nowait().message] == ["r1-2"]  # type: ignore[union-attr]
    assert q_r1.empty()

    # Cross-run cursor (passing run-2 cursor while requesting run-1) must fail resolution.
    with pytest.raises(ReplayCursorError):
        bus.subscribe(replay_history=True, last_event_id=r2_a.event_id, run_id="run-1")

    # Events published immediately after subscriber registration arrive in order after replay.
    bus.publish(AgentEvent(event_type=EventType.LOG, run_id="run-2", message="r2-live-ignored"))
    bus.publish(AgentEvent(event_type=EventType.LOG, run_id="run-1", message="r1-live-3"))
    assert q_r1.get_nowait().message == "r1-live-3"  # type: ignore[union-attr]
    assert q_r1.empty()
    bus.close()


def test_live_subscriber_redaction_url_headers_case_and_non_mutation(tmp_path: Path) -> None:
    gem = "AIza" + "A" * 24
    groq = "gsk_" + "B" * 24
    custom = "MySyntheticSecret123"
    trace_file = tmp_path / "trace.jsonl"
    writer = TraceWriter(trace_file, secrets=[custom])
    bus = EventBus(trace_writer=writer)
    live_q = bus.subscribe()

    circ_payload: dict[str, object] = {
        "url": (
            f"https://example.test/api?key={gem}&API_KEY=alphaSecret123"
            f"&access_token=tok987654&token=tkn555555"
        ),
        "headers": [
            f"X-API-KEY: {groq}",
            "x-goog-api-key=googHdrSecret99",
            "Authorization: Bearer bearerTokValue999",
        ],
        "case_variant": f"matched={custom.upper()} and {custom.lower()}",
        f"secret_key_{custom}": "safe_normal_step_info",
        "nested": {"deep_list": [{"token": "nestedSecretVal1", "step_id": "step-1"}]},
        "normal_metrics": {"prompt_tokens": 120, "status": "ok"},
    }
    circ_payload["self"] = circ_payload

    raw_event = AgentEvent(
        event_type=EventType.LOG,
        run_id="run-sec",
        step_id=f"step-{custom.upper()}",
        message=f"URL https://x.test?api_key=urlSecret99 and x-api-key={groq}",
        payload=circ_payload,
    )
    published = bus.publish(raw_event)
    assert published is not None

    # Original caller-owned AgentEvent and nested circular dict are untouched.
    assert raw_event.sequence == 0
    assert gem in str(raw_event.payload["url"])
    assert raw_event.payload["self"] is circ_payload
    assert circ_payload["self"] is circ_payload

    # Live subscriber receives redacted event without circular payload errors.
    live_ev = live_q.get_nowait()
    assert live_ev is not None
    dumped = live_ev.model_dump_json()
    for leaked in (
        gem,
        groq,
        custom,
        custom.upper(),
        custom.lower(),
        "alphaSecret123",
        "tok987654",
        "tkn555555",
        "googHdrSecret99",
        "bearerTokValue999",
        "urlSecret99",
        "nestedSecretVal1",
    ):
        assert leaked not in dumped

    # Pydantic shallow-copies top-level dict, so cycle triggers at ["self"]["self"].
    assert live_ev.payload["self"]["self"] == "[REDACTED: cycle]"
    assert scrub_json_value(circ_payload, secrets=[custom])["self"] == "[REDACTED: cycle]"
    assert live_ev.payload["normal_metrics"] == {"prompt_tokens": 120, "status": "ok"}
    assert "safe_normal_step_info" in dumped
    assert live_ev.payload["nested"]["deep_list"][0]["step_id"] == "step-1"

    # Deep nesting past max_depth is truncated safely without RecursionError.
    deep: dict[str, object] = {"leaf": f"token={custom}"}
    for _ in range(40):
        deep = {"child": deep}
    scrubbed_deep = scrub_json_value(deep, secrets=[custom], max_depth=8)
    assert isinstance(scrubbed_deep, dict)
    assert "max_depth" in str(scrubbed_deep)


def test_redaction_failure_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    trace_file = tmp_path / "fail_closed.jsonl"
    writer = TraceWriter(trace_file, secrets=["TOP_SECRET_999"])
    bus = EventBus(trace_writer=writer)
    q = bus.subscribe()

    def _broken_redact(_text: str, **_kwargs: object) -> str:
        raise RuntimeError("redactor failure")

    monkeypatch.setattr("codescout.events.trace_writer.redact_secrets", _broken_redact)

    ev = AgentEvent(event_type=EventType.LOG, run_id="r-fail", message="leak TOP_SECRET_999")
    result = bus.publish(ev)
    assert result is None
    assert bus.history == []
    assert bus.next_sequence == 1
    assert q.empty()
    assert not trace_file.exists()

    with pytest.raises(RuntimeError, match="redactor failure"):
        writer.write_event(ev)
    assert not trace_file.exists()


def test_trace_writer_concurrent_writes_and_unwritable_path(tmp_path: Path) -> None:
    trace_file = tmp_path / "concurrent" / "trace.jsonl"
    writer = TraceWriter(trace_file, secrets=["CONCURRENT_SECRET_1"])

    def _write_idx(idx: int) -> None:
        ev = AgentEvent(
            event_type=EventType.LOG,
            run_id="r-conc",
            sequence=idx + 1,
            message=f"msg-{idx} CONCURRENT_SECRET_1",
        )
        writer.write_event(ev)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_write_idx, range(30)))

    raw = trace_file.read_text(encoding="utf-8")
    assert "CONCURRENT_SECRET_1" not in raw
    loaded = read_trace_jsonl(trace_file)
    assert len(loaded) == 30

    # Unwritable path (parent is an existing regular file) fails safely on EventBus without crash.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    bad_writer = TraceWriter(blocker / "trace.jsonl")
    bus = EventBus(trace_writer=bad_writer)
    q = bus.subscribe()
    pub = bus.publish(AgentEvent(event_type=EventType.LOG, run_id="r-io", message="ok"))
    assert pub is not None and pub.sequence == 1
    assert q.get_nowait().message == "ok"  # type: ignore[union-attr]
    assert redact_secrets("normal message") == "normal message"
