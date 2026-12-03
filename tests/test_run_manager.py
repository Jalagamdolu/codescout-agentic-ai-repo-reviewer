"""Focused tests for Phase 6.3 RunManager lifecycle, isolation, BYOK, quotas, and shutdown."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, SecretStr

from codescout.agent import AgentOrchestrator
from codescout.agent.hosted_budget import (
    HostedBudgetExceededError,
    HostedBudgetPolicy,
    HostedRunLimiter,
)
from codescout.api import (
    CreateRunRequest,
    InvalidRunIdError,
    ReportNotReadyError,
    RunManager,
    RunNotFoundError,
)
from codescout.config import Settings
from codescout.events import EventBus, read_trace_jsonl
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
from codescout.models.enums import AgentState, EventType
from codescout.models.plan import ExecutionPlan, PlanStep
from codescout.models.tool import ToolExecutionContext, ToolResult
from codescout.services.workspace import WorkspaceManager
from codescout.tools import AskUserTool, BaseTool, ToolRegistry


class _EmptyArgs(BaseModel):
    pass


class _SlowOrQuickTool(BaseTool):
    name = "probe_tool"
    description = "Deterministic local probe tool."
    input_schema = _EmptyArgs

    def __init__(
        self,
        *,
        workspace_manager: WorkspaceManager,
        delay_seconds: float = 0.0,
    ) -> None:
        self._workspace_manager = workspace_manager
        self._delay_seconds = delay_seconds

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        ws = self._workspace_manager.create(run_id=context.run_id)
        (ws.repo_root / "sample.py").write_text("x = 1\n", encoding="utf-8")
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=f"Probe completed for {context.run_id}",
            data={"workspace_path": str(ws.repo_root)},
        )


class _ManagerTestPlanner(PlannerProvider):
    provider_name = "scripted"

    def __init__(
        self,
        run_id: str,
        visitor_creds: VisitorCredentials | None,
        *,
        ask_user_step: bool = False,
        observed_keys: dict[str, str | None] | None = None,
    ) -> None:
        self._run_id = run_id
        self._visitor_creds = visitor_creds
        self._ask_user_step = ask_user_step
        self.call_records = []
        if observed_keys is not None:
            observed_keys[run_id] = (
                visitor_creds.gemini_api_key.get_secret_value()
                if visitor_creds and visitor_creds.gemini_api_key
                else None
            )

    async def create_plan(
        self,
        intake: GoalIntake,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        steps = [
            PlanStep(
                id="s1",
                tool_name="probe_tool",
                title="Probe repo",
                purpose="Collect probe signal",
            )
        ]
        if self._ask_user_step:
            steps.append(
                PlanStep(
                    id="s2",
                    tool_name="ask_user",
                    title="Need clarification",
                    purpose="Clarify scope",
                    depends_on=["s1"],
                    arguments={"question": "Confirm scope?"},
                )
            )
        return PlannerDecision(
            kind="plan",
            plan=ExecutionPlan(
                goal=intake.normalized_goal,
                repository_url=intake.repository_url,
                explanation="Managed test plan",
                steps=steps,
            ),
            rationale="Scripted plan",
        )

    async def replan(
        self,
        context: ReplanContext,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        return PlannerDecision(kind="clarify", clarification_question="Need help", rationale="Fail")

    async def reflect(
        self,
        context: ReflectionContext,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> ReflectionDecision:
        return ReflectionDecision(should_add_steps=False, rationale="Done")

    async def synthesize_report(self, prompt: str) -> str:
        return "{}"


def _build_offline_manager(
    tmp_path: Path,
    *,
    mode: str = "local",
    max_concurrent_runs: int = 2,
    runs_per_ip_per_hour: int = 10,
    max_wall_seconds: float = 30.0,
    hosted_limiter: HostedRunLimiter | None = None,
    delay_seconds: float = 0.0,
    ask_user_step: bool = False,
    wait_for_user_input: bool = True,
    observed_keys: dict[str, str | None] | None = None,
) -> tuple[RunManager, WorkspaceManager]:
    settings = Settings(
        _env_file=None,
        CODESCOUT_MODE=mode,
        MAX_CONCURRENT_RUNS=max_concurrent_runs,
        RUNS_PER_IP_PER_HOUR=runs_per_ip_per_hour,
        MAX_WALL_SECONDS=max(6.0, max_wall_seconds),
        CODESCOUT_WORKSPACE_DIR=tmp_path / "ws",
        CODESCOUT_TRACE_DIR=tmp_path / "traces",
        GEMINI_API_KEY="AIzaServerConfiguredSecret123456",
    )
    ws_mgr = WorkspaceManager(base_dir=tmp_path / "ws" / "runs")

    def _orchestrator_factory(
        cfg: Settings,
        *,
        planner: PlannerProvider | None = None,
        event_bus: EventBus | None = None,
        fault_injector: Any = None,
        clock: Any = None,
        visitor_credentials: VisitorCredentials | None = None,
        workspace_manager: WorkspaceManager | None = None,
        hosted_limiter: Any = None,
        enforce_wall_timeout: bool = False,
        **_: Any,
    ) -> AgentOrchestrator:
        reg = ToolRegistry()
        reg.register(
            _SlowOrQuickTool(
                workspace_manager=workspace_manager or ws_mgr,
                delay_seconds=delay_seconds,
            )
        )
        reg.register(AskUserTool())
        all_secrets = [
            *cfg.configured_secret_values(),
            *(visitor_credentials.secret_values() if visitor_credentials else ()),
        ]
        return AgentOrchestrator(
            planner=planner
            or _ManagerTestPlanner(
                "unknown",
                visitor_credentials,
                ask_user_step=ask_user_step,
                observed_keys=observed_keys,
            ),
            registry=reg,
            event_bus=event_bus,
            budget=ExecutionBudget(max_run_seconds=cfg.effective_max_wall_seconds()),
            fault_injector=fault_injector,
            secrets=all_secrets,
            workspace_manager=workspace_manager or ws_mgr,
            hosted_limiter=hosted_limiter,
            enforce_wall_timeout=enforce_wall_timeout,
        )

    manager = RunManager(
        settings=settings,
        workspace_manager=ws_mgr,
        hosted_limiter=hosted_limiter,
        planner_factory=lambda run_id, creds, _bus: _ManagerTestPlanner(
            run_id,
            creds,
            ask_user_step=ask_user_step,
            observed_keys=observed_keys,
        ),
        orchestrator_factory=_orchestrator_factory,
        wait_for_user_input=wait_for_user_input,
    )
    return manager, ws_mgr


@pytest.mark.asyncio
async def test_run_manager_concurrent_isolation_byok_and_traces(tmp_path: Path) -> None:
    """Concurrent runs have isolated traces, BYOK credentials, reports, and cleaned workspaces."""
    observed_keys: dict[str, str | None] = {}
    manager, ws_mgr = _build_offline_manager(
        tmp_path,
        mode="local",
        delay_seconds=0.03,
        observed_keys=observed_keys,
    )

    k1 = "AIzaVisitorAlphaSecretKey99999"
    k2 = "AIzaVisitorBetaSecretKey88888"

    s1, _s2 = await asyncio.gather(
        manager.create_run(
            CreateRunRequest(
                goal="Review https://github.com/octocat/Hello-World",
                gemini_api_key=SecretStr(k1),
            ),
            run_id="run-alpha",
            client_ip="10.0.0.1",
        ),
        manager.create_run(
            CreateRunRequest(
                goal="Review https://github.com/octocat/Spoon-Knife",
                gemini_api_key=SecretStr(k2),
            ),
            run_id="run-beta",
            client_ip="10.0.0.2",
        ),
    )

    with pytest.raises(ReportNotReadyError):
        manager.get_report(s1.run_id)

    end1, end2 = await asyncio.gather(
        manager.wait_for_run("run-alpha"),
        manager.wait_for_run("run-beta"),
    )

    assert end1.status == AgentState.COMPLETED
    assert end2.status == AgentState.COMPLETED
    assert observed_keys == {"run-alpha": k1, "run-beta": k2}

    rep1 = manager.get_report("run-alpha")
    rep2 = manager.get_report("run-beta")
    assert rep1.run_id == "run-alpha"
    assert rep2.run_id == "run-beta"
    assert k1 not in rep1.model_dump_json()
    assert k2 not in rep2.model_dump_json()
    assert k1 not in repr(manager.get_run_status("run-alpha").model_dump())

    t1 = read_trace_jsonl(tmp_path / "traces" / "run-alpha" / "trace.jsonl")
    t2 = read_trace_jsonl(tmp_path / "traces" / "run-beta" / "trace.jsonl")
    assert t1 and all(ev.run_id == "run-alpha" for ev in t1)
    assert t2 and all(ev.run_id == "run-beta" for ev in t2)
    assert not list(ws_mgr.base_dir.iterdir())


@pytest.mark.asyncio
async def test_run_manager_hosted_concurrency_and_ip_rate_limits(tmp_path: Path) -> None:
    """Hosted mode enforces concurrency and per-IP hourly limits accurately."""
    manager, _ = _build_offline_manager(
        tmp_path,
        mode="hosted",
        max_concurrent_runs=1,
        runs_per_ip_per_hour=2,
        delay_seconds=0.05,
    )

    await manager.create_run(
        CreateRunRequest(goal="Review https://github.com/octocat/Hello-World"),
        run_id="hosted-1",
        client_ip="203.0.113.5",
    )
    with pytest.raises(HostedBudgetExceededError) as conc_exc:
        await manager.create_run(
            CreateRunRequest(goal="Review https://github.com/octocat/Spoon-Knife"),
            run_id="hosted-2",
            client_ip="203.0.113.9",
        )
    assert conc_exc.value.violation.code == "concurrency_limit_exceeded"

    await manager.wait_for_run("hosted-1")

    # Second run from same IP succeeds cleanly after first releases slot
    await manager.create_run(
        CreateRunRequest(goal="Review https://github.com/octocat/Spoon-Knife"),
        run_id="hosted-2",
        client_ip="203.0.113.5",
    )
    await manager.wait_for_run("hosted-2")

    # Third run from same IP hits per-IP hourly cap
    with pytest.raises(HostedBudgetExceededError) as rate_exc:
        await manager.create_run(
            CreateRunRequest(goal="Review https://github.com/octocat/Hello-World"),
            run_id="hosted-3",
            client_ip="203.0.113.5",
        )
    assert rate_exc.value.violation.code == "rate_limit_exceeded"


@pytest.mark.asyncio
async def test_run_manager_answer_cancel_timeout_and_shutdown(tmp_path: Path) -> None:
    """RunManager supports answer/resume, cancellation, wall-clock timeout, and shutdown."""
    manager, _ = _build_offline_manager(
        tmp_path,
        mode="local",
        ask_user_step=True,
        wait_for_user_input=True,
    )
    await manager.create_run(
        CreateRunRequest(
            goal="Review https://github.com/octocat/Hello-World",
            user_input_timeout_seconds=10.0,
        ),
        run_id="wait-run",
    )
    for _ in range(50):
        st = manager.get_run_status("wait-run")
        if st.awaiting_user_input:
            break
        await asyncio.sleep(0.01)
    assert manager.get_run_status("wait-run").awaiting_user_input

    ans = await manager.submit_answer("wait-run", "security focus")
    assert ans.accepted
    done = await manager.wait_for_run("wait-run")
    assert done.status == AgentState.COMPLETED
    assert manager.get_report("wait-run").status == AgentState.COMPLETED

    # Wall timeout test on slow run
    slow_mgr, _ = _build_offline_manager(
        tmp_path / "slow",
        mode="local",
        delay_seconds=0.5,
        hosted_limiter=HostedRunLimiter(HostedBudgetPolicy(is_hosted=False, max_wall_seconds=0.05)),
    )
    await slow_mgr.create_run(
        CreateRunRequest(goal="Review https://github.com/octocat/Hello-World"),
        run_id="slow-1",
    )
    slow_done = await slow_mgr.wait_for_run("slow-1")
    assert slow_done.status == AgentState.FAILED
    assert "wall-clock" in (slow_done.error or "").lower()
    assert slow_mgr.get_report("slow-1").status == AgentState.FAILED

    # Shutdown test cancels active waiting run cleanly
    shut_mgr, _ = _build_offline_manager(
        tmp_path / "shut",
        mode="local",
        ask_user_step=True,
        wait_for_user_input=True,
    )
    await shut_mgr.create_run(
        CreateRunRequest(
            goal="Review https://github.com/octocat/Hello-World",
            user_input_timeout_seconds=30.0,
        ),
        run_id="shut-run",
    )
    for _ in range(50):
        if shut_mgr.get_run_status("shut-run").awaiting_user_input:
            break
        await asyncio.sleep(0.01)

    await shut_mgr.shutdown(timeout_per_run=2.0)
    assert shut_mgr.get_event_bus("shut-run").closed
    assert shut_mgr.limiter.active_run_count == 0
    with pytest.raises(RuntimeError):
        await shut_mgr.create_run(
            CreateRunRequest(goal="Review https://github.com/octocat/Hello-World"),
            run_id="after-shut",
        )


def test_run_manager_rejects_invalid_and_missing_run_ids(tmp_path: Path) -> None:
    """RunManager strictly validates run IDs against traversal/invalid syntax."""
    manager, _ = _build_offline_manager(tmp_path)
    with pytest.raises(InvalidRunIdError):
        manager.get_run_status("../etc/passwd")
    with pytest.raises(RunNotFoundError):
        manager.get_run_status("missing-run-id")
    assert EventType.RUN_COMPLETED.value == "run_completed"
