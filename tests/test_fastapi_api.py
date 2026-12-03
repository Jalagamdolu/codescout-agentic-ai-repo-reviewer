"""Focused integration tests for Phase 6.3 FastAPI endpoints, SSE, and security."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

pytest.importorskip("fastapi")

from codescout.agent import AgentOrchestrator
from codescout.api import RunManager, create_app
from codescout.config import Settings
from codescout.events import EventBus
from codescout.llm.base import PlannerProvider
from codescout.llm.types import VisitorCredentials
from codescout.models.agent import (
    ExecutionBudget,
    GoalIntake,
    PlannerDecision,
    ReflectionContext,
    ReflectionDecision,
    ReplanContext,
)
from codescout.models.plan import ExecutionPlan, PlanStep
from codescout.models.tool import ToolExecutionContext, ToolResult
from codescout.services.workspace import WorkspaceManager
from codescout.tools import AskUserTool, BaseTool, ToolRegistry


class _NoArgs(BaseModel):
    pass


class _ApiProbeTool(BaseTool):
    name = "api_probe"
    description = "Fast offline probe tool for API integration tests."
    input_schema = _NoArgs

    def __init__(self, *, workspace_manager: WorkspaceManager, delay: float = 0.0) -> None:
        self._workspace_manager = workspace_manager
        self._delay = delay

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        ws = self._workspace_manager.create(run_id=context.run_id)
        (ws.repo_root / "app.py").write_text("print('ok')\n", encoding="utf-8")
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary="API probe succeeded",
            data={"workspace_path": str(ws.repo_root)},
        )


class _ApiScriptedPlanner(PlannerProvider):
    provider_name = "scripted"

    def __init__(self, *, include_ask_user: bool = False) -> None:
        self._include_ask_user = include_ask_user
        self.call_records = []

    async def create_plan(
        self,
        intake: GoalIntake,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        steps = [
            PlanStep(id="step1", tool_name="api_probe", title="Probe repo", purpose="Scan repo"),
        ]
        if self._include_ask_user:
            steps.append(
                PlanStep(
                    id="step2",
                    tool_name="ask_user",
                    title="Ask user",
                    purpose="Clarify",
                    depends_on=["step1"],
                    arguments={"question": "Select focus?"},
                )
            )
            steps.append(
                PlanStep(
                    id="step3",
                    tool_name="api_probe",
                    title="Followup",
                    purpose="Finish",
                    depends_on=["step2"],
                )
            )
        return PlannerDecision(
            kind="plan",
            plan=ExecutionPlan(
                goal=intake.normalized_goal,
                repository_url=intake.repository_url,
                explanation="API scripted plan",
                steps=steps,
            ),
            rationale="Ready",
        )

    async def replan(
        self,
        context: ReplanContext,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        return PlannerDecision(kind="clarify", clarification_question="Help?", rationale="Fail")

    async def reflect(
        self,
        context: ReflectionContext,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> ReflectionDecision:
        return ReflectionDecision(should_add_steps=False, rationale="Sufficient")

    async def synthesize_report(self, prompt: str) -> str:
        return "{}"


def _make_test_app(
    tmp_path: Path,
    *,
    mode: str = "local",
    max_concurrent_runs: int = 3,
    runs_per_ip_per_hour: int = 10,
    delay: float = 0.0,
    include_ask_user: bool = False,
    max_request_bytes: int = 32_768,
    trust_proxy_headers: bool = False,
) -> tuple[Any, RunManager]:
    cfg = Settings(
        _env_file=None,
        CODESCOUT_MODE=mode,
        MAX_CONCURRENT_RUNS=max_concurrent_runs,
        RUNS_PER_IP_PER_HOUR=runs_per_ip_per_hour,
        CODESCOUT_TRUST_PROXY_HEADERS=trust_proxy_headers,
        CODESCOUT_WORKSPACE_DIR=tmp_path / "ws",
        CODESCOUT_TRACE_DIR=tmp_path / "traces",
        GEMINI_API_KEY="AIzaServerSideKeyShouldNeverLeak99",
    )
    ws_mgr = WorkspaceManager(base_dir=tmp_path / "ws" / "runs")

    def _orch_factory(
        settings: Settings,
        *,
        planner: PlannerProvider | None = None,
        event_bus: EventBus | None = None,
        fault_injector: Any = None,
        visitor_credentials: VisitorCredentials | None = None,
        workspace_manager: WorkspaceManager | None = None,
        **_: Any,
    ) -> AgentOrchestrator:
        reg = ToolRegistry()
        reg.register(_ApiProbeTool(workspace_manager=workspace_manager or ws_mgr, delay=delay))
        reg.register(AskUserTool())
        all_secrets = [
            *settings.configured_secret_values(),
            *(visitor_credentials.secret_values() if visitor_credentials else ()),
        ]
        return AgentOrchestrator(
            planner=planner or _ApiScriptedPlanner(include_ask_user=include_ask_user),
            registry=reg,
            event_bus=event_bus,
            budget=ExecutionBudget(max_run_seconds=settings.effective_max_wall_seconds()),
            fault_injector=fault_injector,
            secrets=all_secrets,
            workspace_manager=workspace_manager or ws_mgr,
        )

    manager = RunManager(
        settings=cfg,
        workspace_manager=ws_mgr,
        planner_factory=lambda _rid, _c, _b: _ApiScriptedPlanner(include_ask_user=include_ask_user),
        orchestrator_factory=_orch_factory,
    )
    app = create_app(run_manager=manager, max_request_bytes=max_request_bytes)
    return app, manager


def _parse_sse_frames(raw_text: str) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip() or block.lstrip().startswith(":"):
            continue
        frame: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("id: "):
                frame["id"] = line[4:]
            elif line.startswith("event: "):
                frame["event"] = line[7:]
            elif line.startswith("data: "):
                frame["data"] = json.loads(line[6:])
        if frame:
            frames.append(frame)
    return frames


@pytest.mark.asyncio
async def test_landing_healthz_security_headers_and_no_cors(tmp_path: Path) -> None:
    """GET / and GET /healthz return safe responses, security headers, and no permissive CORS."""
    app, manager = _make_test_app(tmp_path)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        root_resp = await client.get("/", headers={"Origin": "https://evil.example"})
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers["content-type"]
        assert "CodeScout Repository Reviewer API" in root_resp.text
        assert root_resp.headers.get("x-content-type-options") == "nosniff"
        assert root_resp.headers.get("x-frame-options") == "DENY"
        assert root_resp.headers.get("referrer-policy") == "no-referrer"
        assert "content-security-policy" in root_resp.headers
        assert "access-control-allow-origin" not in {k.lower() for k in root_resp.headers}

        health_resp = await client.get("/healthz")
        assert health_resp.status_code == 200
        body = health_resp.json()
        assert body["status"] == "ok"
        assert body["mode"] == "local"
        assert body["active_runs"] == 0
    await manager.shutdown()


@pytest.mark.asyncio
async def test_create_run_sse_replay_reconnect_isolation_and_report(tmp_path: Path) -> None:
    """POST /runs -> SSE live/replay with Last-Event-ID & isolation -> GET /report."""
    app, manager = _make_test_app(tmp_path, delay=0.02)
    transport = httpx.ASGITransport(app=app)
    visitor_key = "AIzaVisitorSecretKeyNeverEchoed123"

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        create1 = await client.post(
            "/runs",
            json={
                "goal": "Review https://github.com/octocat/Hello-World",
                "gemini_api_key": visitor_key,
            },
        )
        assert create1.status_code == 202
        r1 = create1.json()["run_id"]
        assert visitor_key not in create1.text

        create2 = await client.post(
            "/runs",
            json={"goal": "Review https://github.com/octocat/Spoon-Knife"},
        )
        assert create2.status_code == 202
        r2 = create2.json()["run_id"]
        assert r1 != r2

        # Report before finish returns 409 or 200 once done; wait deterministically via RunManager
        await manager.wait_for_run(r1)
        await manager.wait_for_run(r2)

        sse_full = await client.get(f"/runs/{r1}/events")
        assert sse_full.status_code == 200
        assert "text/event-stream" in sse_full.headers["content-type"]
        assert sse_full.headers.get("cache-control") == "no-cache"
        assert visitor_key not in sse_full.text

        frames = _parse_sse_frames(sse_full.text)
        assert len(frames) >= 4
        assert all(f["data"]["run_id"] == r1 for f in frames)
        sequences = [f["data"]["sequence"] for f in frames]
        assert sequences == sorted(sequences)
        assert len(set(sequences)) == len(sequences)
        assert frames[-1]["event"] == "run_completed"

        # Reconnect replay from 2nd event returns only strictly subsequent events, zero duplicates
        cursor = frames[1]["id"]
        sse_replay = await client.get(
            f"/runs/{r1}/events",
            headers={"Last-Event-ID": cursor},
        )
        assert sse_replay.status_code == 200
        replay_frames = _parse_sse_frames(sse_replay.text)
        assert [f["id"] for f in replay_frames] == [f["id"] for f in frames[2:]]

        # Cross-run Last-Event-ID fails closed cleanly
        bad_cursor = await client.get(
            f"/runs/{r2}/events",
            headers={"Last-Event-ID": cursor},
        )
        assert bad_cursor.status_code == 400

        # Validated report
        rep_resp = await client.get(f"/runs/{r1}/report")
        assert rep_resp.status_code == 200
        rep_data = rep_resp.json()
        assert rep_data["run_id"] == r1
        assert rep_data["status"] == "completed"
        assert "executive_summary" in rep_data["report"]
        assert visitor_key not in rep_resp.text
    await manager.shutdown()


@pytest.mark.asyncio
async def test_api_validation_rejects_base_url_oversize_and_never_echoes_byok(
    tmp_path: Path,
) -> None:
    """API rejects visitor base URLs, oversized payloads, invalid run IDs, and never echoes keys."""
    app, manager = _make_test_app(tmp_path, max_request_bytes=1500)
    transport = httpx.ASGITransport(app=app)
    secret_input = "AIzaValidationSecretMustNotEcho99999"

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Reject visitor base_url override (`extra="forbid"`)
        base_override = await client.post(
            "/runs",
            json={
                "goal": "Review https://github.com/octocat/Hello-World",
                "gemini_api_key": secret_input,
                "gemini_base_url": "https://attacker.example/v1",
            },
        )
        assert base_override.status_code == 422
        assert secret_input not in base_override.text

        # Never echo secret on validation error for bad goal
        bad_goal = await client.post(
            "/runs",
            json={
                "goal": "x",
                "gemini_api_key": secret_input,
            },
        )
        assert bad_goal.status_code == 422
        assert secret_input not in bad_goal.text

        # Request body size cap (413)
        huge = await client.post(
            "/runs",
            json={"goal": "a" * 2000},
        )
        assert huge.status_code == 413

        # Bad run ID and missing run checks
        assert (await client.get("/runs/ab/report")).status_code == 400
        assert (await client.get("/runs/nonexistent_run/report")).status_code == 404
        assert (await client.get("/runs/nonexistent_run/events")).status_code == 404
        assert (await client.post("/runs/nonexistent_run/cancel")).status_code == 404
    await manager.shutdown()


@pytest.mark.asyncio
async def test_api_answer_resume_report_conflict_and_cancel(tmp_path: Path) -> None:
    """POST /runs/{id}/answer unblocks waiting run; /report 409s while running; /cancel works."""
    app, manager = _make_test_app(tmp_path, include_ask_user=True)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1) Answer & resume path
        c1 = await client.post(
            "/runs",
            json={
                "goal": "Review https://github.com/octocat/Hello-World",
                "user_input_timeout_seconds": 10.0,
            },
        )
        run1 = c1.json()["run_id"]
        for _ in range(50):
            if manager.get_run_status(run1).awaiting_user_input:
                break
            await asyncio.sleep(0.01)

        not_ready = await client.get(f"/runs/{run1}/report")
        assert not_ready.status_code == 409

        wrong_qid = await client.post(
            f"/runs/{run1}/answer",
            json={"answer": "security", "question_id": "wrong-qid"},
        )
        assert wrong_qid.status_code == 409

        ok_ans = await client.post(
            f"/runs/{run1}/answer",
            json={"answer": "security"},
        )
        assert ok_ans.status_code == 200
        assert ok_ans.json()["accepted"] is True

        await manager.wait_for_run(run1)
        dup_ans = await client.post(
            f"/runs/{run1}/answer",
            json={"answer": "again"},
        )
        assert dup_ans.status_code == 409

        rep = await client.get(f"/runs/{run1}/report")
        assert rep.status_code == 200
        assert rep.json()["status"] == "completed"

        # 2) Cancel path
        c2 = await client.post(
            "/runs",
            json={
                "goal": "Review https://github.com/octocat/Spoon-Knife",
                "user_input_timeout_seconds": 10.0,
            },
        )
        run2 = c2.json()["run_id"]
        for _ in range(50):
            if manager.get_run_status(run2).awaiting_user_input:
                break
            await asyncio.sleep(0.01)

        cancel_resp = await client.post(f"/runs/{run2}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["cancelled"] is True
        assert cancel_resp.json()["status"] == "cancelled"

        idempotent_cancel = await client.post(f"/runs/{run2}/cancel")
        assert idempotent_cancel.status_code == 200
        assert idempotent_cancel.json()["cancelled"] is False
    await manager.shutdown()


@pytest.mark.asyncio
async def test_api_hosted_rate_limit_and_lifespan_shutdown(tmp_path: Path) -> None:
    """Hosted mode returns 429 on quota limit and lifespan closes active runs cleanly."""
    app, manager = _make_test_app(
        tmp_path,
        mode="hosted",
        max_concurrent_runs=2,
        runs_per_ip_per_hour=1,
        include_ask_user=True,
        trust_proxy_headers=False,
    )
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as client,
    ):
        r1 = await client.post(
            "/runs",
            json={"goal": "Review https://github.com/octocat/Hello-World"},
            headers={"X-Forwarded-For": "198.51.100.1"},
        )
        assert r1.status_code == 202
        run_id = r1.json()["run_id"]

        # Spoofing X-Forwarded-For does not bypass rate limit when trust_proxy_headers=False
        r2 = await client.post(
            "/runs",
            json={"goal": "Review https://github.com/octocat/Spoon-Knife"},
            headers={"X-Forwarded-For": "198.51.100.2"},
        )
        assert r2.status_code == 429
        assert "retry-after" in {k.lower() for k in r2.headers}

        for _ in range(50):
            if manager.get_run_status(run_id).awaiting_user_input:
                break
            await asyncio.sleep(0.01)

    # Exiting lifespan called manager.shutdown() cleanly
    assert manager.limiter.active_run_count == 0
    assert manager.get_event_bus(run_id).closed


@pytest.mark.asyncio
async def test_api_live_sse_streaming_and_unhandled_error_scrubbing(tmp_path: Path) -> None:
    """SSE streams events live as the run pauses/resumes and 500 errors hide secrets."""
    app, manager = _make_test_app(tmp_path, include_ask_user=True)

    @app.get("/_boom_test")
    async def _boom() -> None:
        raise RuntimeError("boom with AIzaServerSideKeyShouldNeverLeak99")

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        boom_resp = await client.get("/_boom_test")
        assert boom_resp.status_code == 500
        assert boom_resp.json()["detail"] == "Internal server error"
        assert "AIzaServerSideKeyShouldNeverLeak99" not in boom_resp.text

        create_resp = await client.post(
            "/runs",
            json={
                "goal": "Review https://github.com/octocat/Hello-World",
                "user_input_timeout_seconds": 10.0,
            },
        )
        assert create_resp.status_code == 202
        run_id = create_resp.json()["run_id"]

        # Drive real concurrent ASGI SSE streaming (non-buffering) alongside POST /answer
        send_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        recv_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": f"/runs/{run_id}/events",
            "raw_path": f"/runs/{run_id}/events".encode("ascii"),
            "query_string": b"",
            "headers": [(b"host", b"testserver")],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }

        async def _receive() -> dict[str, Any]:
            return await recv_queue.get()

        async def _send(message: dict[str, Any]) -> None:
            await send_queue.put(message)

        asgi_task = asyncio.create_task(app(scope, _receive, _send))
        seen_events: list[str] = []
        answered = False

        try:
            start_msg = await asyncio.wait_for(send_queue.get(), timeout=2.0)
            assert start_msg["type"] == "http.response.start"
            assert start_msg["status"] == 200

            while True:
                msg = await asyncio.wait_for(send_queue.get(), timeout=2.0)
                if msg["type"] != "http.response.body":
                    continue
                chunk = msg.get("body", b"").decode("utf-8", errors="replace")
                for line in chunk.splitlines():
                    if line.startswith("event: "):
                        ev_name = line[7:]
                        seen_events.append(ev_name)
                        if ev_name == "user_input_required" and not answered:
                            answered = True
                            ans_resp = await client.post(
                                f"/runs/{run_id}/answer",
                                json={"answer": "security"},
                            )
                            assert ans_resp.status_code == 200
                if not msg.get("more_body", False):
                    break
        finally:
            await recv_queue.put({"type": "http.disconnect"})
            await asgi_task

        assert answered
        assert "user_input_required" in seen_events
        assert "user_input_received" in seen_events
        assert seen_events[-1] == "run_completed"
        assert manager.get_event_bus(run_id).subscriber_count == 0
    await manager.shutdown()


@pytest.mark.asyncio
async def test_api_sse_disconnect_unsubscribes_cleanly(tmp_path: Path) -> None:
    """Client disconnect during an active SSE wait exits cleanly and drops subscriber."""
    app, manager = _make_test_app(tmp_path, include_ask_user=True)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        create_resp = await client.post(
            "/runs",
            json={
                "goal": "Review https://github.com/octocat/Hello-World",
                "user_input_timeout_seconds": 10.0,
            },
        )
        run_id = create_resp.json()["run_id"]

        for _ in range(50):
            if manager.get_run_status(run_id).awaiting_user_input:
                break
            await asyncio.sleep(0.01)

        send_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        recv_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": f"/runs/{run_id}/events",
            "raw_path": f"/runs/{run_id}/events".encode("ascii"),
            "query_string": b"",
            "headers": [(b"host", b"testserver")],
            "client": ("127.0.0.1", 50001),
            "server": ("testserver", 80),
        }

        asgi_task = asyncio.create_task(app(scope, recv_queue.get, send_queue.put))
        first = await asyncio.wait_for(send_queue.get(), timeout=2.0)
        assert first["status"] == 200

        # Trigger disconnect and cancel active SSE reader cleanly
        await recv_queue.put({"type": "http.disconnect"})
        asgi_task.cancel()
        await asyncio.gather(asgi_task, return_exceptions=True)
        assert manager.get_event_bus(run_id).subscriber_count == 0

    await manager.shutdown()
