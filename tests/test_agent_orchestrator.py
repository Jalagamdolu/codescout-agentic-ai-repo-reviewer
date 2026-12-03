"""Integration and fault tests for Phase 3 executor, recovery, replanning, and orchestrator."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel
from tests.test_github_and_workspace import _build_zip_bytes

from codescout.agent import (
    AgentOrchestrator,
    FaultInjector,
    PlanExecutor,
    PlanValidationError,
    PlanValidator,
)
from codescout.events import EventBus, TraceWriter
from codescout.llm import DeterministicFakePlanner, PlannerProvider, PlannerProviderError
from codescout.models import (
    AgentState,
    BudgetUsage,
    EventType,
    ExecutionBudget,
    ExecutionPlan,
    FailurePolicy,
    Finding,
    FindingCategory,
    FindingSeverity,
    GoalIntake,
    PlannerDecision,
    PlanStep,
    ReplanContext,
    StepStatus,
    ToolExecutionContext,
    ToolResult,
)
from codescout.models.tools_io import (
    BanditScanInput,
    GitHubAcquireInput,
    GitHubMetadataInput,
    OsvDependencyInput,
    RadonComplexityInput,
    RepoListFilesInput,
    RepoReadFileInput,
    RuffAnalyzeInput,
)
from codescout.services import GitHubClient, UnsafePathError, WorkspaceManager, run_subprocess
from codescout.tools import BaseTool, ToolRegistry, register_phase2_tools

SYNTHETIC_FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_repo"


def _build_mocked_phase2_registry(
    tmp_path: Path,
    *,
    valid_repos: set[str] | None = None,
) -> tuple[ToolRegistry, WorkspaceManager]:
    allowed = valid_repos or {"octocat/Hello-World"}
    zip_bytes = _build_zip_bytes(
        {
            "repo-main/README.md": (SYNTHETIC_FIXTURE / "README.md").read_bytes(),
            "repo-main/sample_app.py": (SYNTHETIC_FIXTURE / "sample_app.py").read_bytes(),
            "repo-main/requirements.txt": (SYNTHETIC_FIXTURE / "requirements.txt").read_bytes(),
        }
    )

    def gh_handler(request: httpx.Request) -> httpx.Response:
        for slug in allowed:
            owner, repo = slug.split("/", 1)
            if request.url.path == f"/repos/{owner}/{repo}":
                return httpx.Response(
                    200,
                    json={
                        "full_name": slug,
                        "default_branch": "main",
                        "html_url": f"https://github.com/{slug}",
                    },
                )
            if request.url.path == f"/repos/{owner}/{repo}/zipball/main":
                return httpx.Response(
                    302,
                    headers={"Location": f"https://codeload.github.com/{slug}/legacy.zip/main"},
                )
        if request.url.host == "codeload.github.com":
            return httpx.Response(200, content=zip_bytes)
        return httpx.Response(404, json={"message": "Not Found"})

    def osv_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/querybatch":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"vulns": []},
                        {"vulns": [{"id": "GHSA-q2q7-5pp4-w6pg", "summary": "Test CVE"}]},
                    ]
                },
            )
        return httpx.Response(404)

    ws_manager = WorkspaceManager(tmp_path / "ws")
    gh_client = GitHubClient(transport=httpx.MockTransport(gh_handler))
    registry = ToolRegistry()
    register_phase2_tools(
        registry,
        workspace_manager=ws_manager,
        github_client=gh_client,
        osv_transport=httpx.MockTransport(osv_handler),
    )
    return registry, ws_manager


class _DummyArgs(BaseModel):
    label: str = "x"


class _OrderRecordingTool(BaseTool):
    name = "record_step"
    description = "Records execution order"
    input_schema = _DummyArgs

    def __init__(self, log: list[str], fail_labels: set[str] | None = None) -> None:
        self.log = log
        self.fail_labels = fail_labels or set()

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        label = str(arguments.get("label", ""))
        self.log.append(label)
        if label in self.fail_labels:
            return ToolResult(tool_name=self.name, success=False, error=f"failed at {label}")
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=f"ran {label}",
            findings=[
                Finding(
                    title=f"Finding {label}",
                    description="synthetic",
                    severity=FindingSeverity.LOW,
                    category=FindingCategory.QUALITY,
                    tool=self.name,
                )
            ],
        )


class _FallbackTool(BaseTool):
    name = "fallback_ok"
    description = "Fallback tool that always succeeds"
    input_schema = _DummyArgs

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=f"fallback succeeded for {arguments.get('label')}",
        )


async def test_executor_dependency_and_independent_ordering() -> None:
    execution_order: list[str] = []
    registry = ToolRegistry()
    registry.register(_OrderRecordingTool(execution_order, fail_labels={"root_fail"}))

    # Independent steps (ind_1, ind_2, ind_3) run in declared order after root_ok.
    plan = ExecutionPlan(
        goal="Check ordering",
        steps=[
            PlanStep(
                id="ind_1",
                title="I1",
                tool_name="record_step",
                arguments={"label": "ind_1"},
                depends_on=["root_ok"],
            ),
            PlanStep(
                id="ind_2",
                title="I2",
                tool_name="record_step",
                arguments={"label": "ind_2"},
                depends_on=["root_ok"],
            ),
            PlanStep(
                id="root_ok", title="Root", tool_name="record_step", arguments={"label": "root_ok"}
            ),
            PlanStep(
                id="ind_3",
                title="I3",
                tool_name="record_step",
                arguments={"label": "ind_3"},
                depends_on=["root_ok"],
            ),
            PlanStep(
                id="root_fail",
                title="Fail",
                tool_name="record_step",
                arguments={"label": "root_fail"},
                failure_policy=FailurePolicy.RETRY_AND_SKIP,
                max_retries=0,
            ),
            PlanStep(
                id="child_of_fail",
                title="Skipped child",
                tool_name="record_step",
                arguments={"label": "child_of_fail"},
                depends_on=["root_fail"],
            ),
        ],
    )

    bus = EventBus()
    executor = PlanExecutor(registry, bus)
    records = {}
    outcome = await executor.execute_plan(
        run_id="run-order",
        plan=plan,
        budget=ExecutionBudget(),
        usage=BudgetUsage(),
        step_records=records,
        run_started=time.monotonic(),
    )

    assert outcome.status == "partial"
    assert execution_order == ["root_ok", "root_fail", "ind_1", "ind_2", "ind_3"]
    assert records["child_of_fail"].status == StepStatus.SKIPPED


async def test_orchestrator_successful_end_to_end_and_event_trace(tmp_path: Path) -> None:
    registry, _ = _build_mocked_phase2_registry(tmp_path)
    bus = EventBus()
    orchestrator = AgentOrchestrator(
        planner=DeterministicFakePlanner(),
        registry=registry,
        event_bus=bus,
    )

    result = await orchestrator.run(
        "Review https://github.com/octocat/Hello-World",
        run_id="run-ok",
    )

    assert result.final_state == AgentState.COMPLETED
    assert result.error is None
    assert len(result.step_records) == 7
    assert all(rec.status == StepStatus.SUCCEEDED for rec in result.step_records.values())
    assert len(result.findings) >= 4  # Ruff F401, Radon CC, Bandit B307/B324, OSV GHSA

    event_types = [e.event_type for e in bus.history]
    assert event_types[0] == EventType.STATE_CHANGED
    assert EventType.GOAL_RECEIVED in event_types
    assert EventType.PLANNING_STARTED in event_types
    assert EventType.PLAN_CREATED in event_types
    assert EventType.PLAN_VALIDATED in event_types
    assert EventType.TOOL_ATTEMPT in event_types
    assert EventType.STEP_COMPLETED in event_types
    assert event_types[-1] == EventType.RUN_COMPLETED

    # Workspace acquired during run is automatically cleaned up after completion.
    ws_path = result.step_records["acquire_repo"].result.data["workspace_path"]  # type: ignore[union-attr]
    assert not Path(ws_path).exists()


async def test_orchestrator_transient_failure_retry_and_recovery(tmp_path: Path) -> None:
    registry, _ = _build_mocked_phase2_registry(tmp_path)
    bus = EventBus()
    injector = FaultInjector.from_cli_specs(
        ["github_metadata:timeout:1", "repo_list_files:error:1"]
    )
    orchestrator = AgentOrchestrator(
        planner=DeterministicFakePlanner(),
        registry=registry,
        event_bus=bus,
        fault_injector=injector,
    )

    result = await orchestrator.run(
        "Review https://github.com/octocat/Hello-World",
        run_id="run-retry",
    )

    assert result.final_state == AgentState.COMPLETED
    assert len(result.step_records["fetch_metadata"].attempts) == 2
    assert result.step_records["fetch_metadata"].attempts[0].success is False
    assert result.step_records["fetch_metadata"].attempts[1].success is True
    assert len(result.step_records["list_files"].attempts) == 2
    retried_steps = [e.step_id for e in bus.history if e.event_type == EventType.STEP_RETRIED]
    assert retried_steps == ["fetch_metadata", "list_files"]


async def test_orchestrator_retry_exhaustion_and_fallback() -> None:
    exec_log: list[str] = []
    registry = ToolRegistry()
    registry.register(_OrderRecordingTool(exec_log, fail_labels={"always_fail"}))
    registry.register(_FallbackTool())

    class _FallbackPlanner(PlannerProvider):
        async def create_plan(
            self, goal: GoalIntake, tool_descriptors: list[dict[str, Any]], budget: ExecutionBudget
        ) -> PlannerDecision:
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=goal.raw_goal,
                    steps=[
                        PlanStep(
                            id="s_fb",
                            title="Step with fallback",
                            tool_name="record_step",
                            arguments={"label": "always_fail"},
                            max_retries=2,
                            fallback_tool="fallback_ok",
                            fallback_arguments={"label": "recovered"},
                            failure_policy=FailurePolicy.RETRY_AND_ABORT,
                        )
                    ],
                ),
            )

        async def replan(
            self,
            context: ReplanContext,
            tool_descriptors: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> PlannerDecision:
            raise AssertionError("Replan should not be called when fallback succeeds")

    bus = EventBus()
    orch = AgentOrchestrator(planner=_FallbackPlanner(), registry=registry, event_bus=bus)
    result = await orch.run("Review https://github.com/octocat/Hello-World")

    assert result.final_state == AgentState.COMPLETED
    # 1 initial + 2 retries + 1 fallback = 4 attempts
    assert len(result.step_records["s_fb"].attempts) == 4
    assert result.step_records["s_fb"].attempts[-1].used_fallback is True
    assert any(e.event_type == EventType.TOOL_FALLBACK for e in bus.history)


async def test_orchestrator_retry_exhaustion_without_recovery(tmp_path: Path) -> None:
    registry, _ = _build_mocked_phase2_registry(tmp_path)
    injector = FaultInjector.from_cli_specs(["github_acquire:error:5"])
    bus = EventBus()
    orch = AgentOrchestrator(
        planner=DeterministicFakePlanner(),
        registry=registry,
        event_bus=bus,
        fault_injector=injector,
    )

    result = await orch.run("Review https://github.com/octocat/Hello-World")
    assert result.final_state == AgentState.PARTIAL_COMPLETION
    assert result.step_records["fetch_metadata"].status == StepStatus.SUCCEEDED
    assert result.step_records["acquire_repo"].status == StepStatus.FAILED
    # max_retries=1 on acquire_repo -> 2 total attempts
    assert len(result.step_records["acquire_repo"].attempts) == 2


async def test_orchestrator_replanning_after_typo_failure(tmp_path: Path) -> None:
    # Only octocat/Hello-World exists; goal asks for octocat/Hello-Wrld (typo).
    registry, _ = _build_mocked_phase2_registry(tmp_path, valid_repos={"octocat/Hello-World"})
    bus = EventBus()
    orchestrator = AgentOrchestrator(
        planner=DeterministicFakePlanner(),
        registry=registry,
        event_bus=bus,
    )

    result = await orchestrator.run(
        "Review https://github.com/octocat/Hello-Wrld",
        run_id="run-replan",
    )

    assert result.final_state == AgentState.COMPLETED
    assert result.budget_usage.replans_used == 1
    assert any(e.event_type == EventType.REPLANNING for e in bus.history)
    assert any(e.event_type == EventType.PLAN_UPDATED for e in bus.history)
    assert result.step_records["fetch_metadata"].status == StepStatus.SUCCEEDED
    assert result.step_records["acquire_repo"].status == StepStatus.SUCCEEDED


async def test_orchestrator_rejects_invalid_initial_and_revised_plans_without_execution(
    tmp_path: Path,
) -> None:
    spy_log: list[str] = []
    registry = ToolRegistry()
    registry.register(_OrderRecordingTool(spy_log))

    # 1. Invalid initial plan: zero tools run
    bad_initial = DeterministicFakePlanner(mode="invalid_tool")
    orch1 = AgentOrchestrator(planner=bad_initial, registry=registry)
    res1 = await orch1.run("Review https://github.com/octocat/Hello-World")
    assert res1.final_state == AgentState.FAILED
    assert spy_log == []

    # 2. Invalid revised plan after a step fails
    registry2, _ = _build_mocked_phase2_registry(tmp_path, valid_repos={"octocat/Hello-World"})
    bus2 = EventBus()
    orch2 = AgentOrchestrator(
        planner=DeterministicFakePlanner(replan_mode="invalid_plan"),
        registry=registry2,
        event_bus=bus2,
    )
    res2 = await orch2.run("Review https://github.com/octocat/Hello-Wrld")
    assert res2.final_state == AgentState.FAILED
    assert "PlanValidator" in (res2.error or "")
    assert any(e.event_type == EventType.PLAN_VALIDATION_FAILED for e in bus2.history)


async def test_orchestrator_budget_exhaustions(tmp_path: Path) -> None:
    registry, _ = _build_mocked_phase2_registry(tmp_path, valid_repos=set())

    # 1. Replan budget exhaustion (max_replans=1, repo keeps failing)
    bus_replan = EventBus()
    orch_replan = AgentOrchestrator(
        planner=DeterministicFakePlanner(typo_corrections={"missing": "still-missing"}),
        registry=registry,
        event_bus=bus_replan,
        budget=ExecutionBudget(max_replans=1),
    )
    res_replan = await orch_replan.run("Review https://github.com/octocat/missing")
    assert res_replan.final_state == AgentState.FAILED
    assert res_replan.budget_usage.replans_used == 1
    assert any(
        e.event_type == EventType.BUDGET_EXHAUSTED and e.payload.get("budget_type") == "max_replans"
        for e in bus_replan.history
    )

    # 2. Step execution budget exhaustion (max_executed_steps=2 on 7-step plan)
    registry_ok, _ = _build_mocked_phase2_registry(tmp_path)
    bus_steps = EventBus()
    orch_steps = AgentOrchestrator(
        planner=DeterministicFakePlanner(),
        registry=registry_ok,
        event_bus=bus_steps,
        budget=ExecutionBudget(max_executed_steps=2),
    )
    res_steps = await orch_steps.run("Review https://github.com/octocat/Hello-World")
    assert res_steps.final_state == AgentState.PARTIAL_COMPLETION
    assert res_steps.budget_usage.executed_steps == 2
    assert any(
        e.event_type == EventType.BUDGET_EXHAUSTED
        and e.payload.get("budget_type") == "max_executed_steps"
        for e in bus_steps.history
    )

    # 3. Planner call budget exhaustion (1 initial call + 0 remaining for replan)
    bus_planner = EventBus()
    orch_planner = AgentOrchestrator(
        planner=DeterministicFakePlanner(),
        registry=registry,
        event_bus=bus_planner,
        budget=ExecutionBudget(max_planner_calls=1, max_replans=2),
    )
    res_planner = await orch_planner.run("Review https://github.com/octocat/Hello-Wrld")
    assert res_planner.final_state == AgentState.FAILED
    assert res_planner.budget_usage.planner_calls == 1
    assert any(
        e.event_type == EventType.BUDGET_EXHAUSTED
        and e.payload.get("budget_type") == "max_planner_calls"
        for e in bus_planner.history
    )


async def test_orchestrator_ambiguous_goal_and_partial_completion(tmp_path: Path) -> None:
    registry, _ = _build_mocked_phase2_registry(tmp_path)
    bus1 = EventBus()
    orch1 = AgentOrchestrator(
        planner=DeterministicFakePlanner(),
        registry=registry,
        event_bus=bus1,
    )
    amb_res = await orch1.run("Please review my code for security bugs")
    assert amb_res.final_state == AgentState.AWAITING_USER_INPUT
    assert amb_res.clarification_question is not None
    assert amb_res.budget_usage.executed_steps == 0
    assert any(e.event_type == EventType.USER_INPUT_REQUIRED for e in bus1.history)

    # Partial completion: bandit_scan fails permanently while other analyzers succeed.
    bus2 = EventBus()
    injector = FaultInjector.from_cli_specs(["bandit_scan:error:5"])
    orch2 = AgentOrchestrator(
        planner=DeterministicFakePlanner(),
        registry=registry,
        event_bus=bus2,
        fault_injector=injector,
    )
    partial_res = await orch2.run("Review https://github.com/octocat/Hello-World")
    assert partial_res.final_state == AgentState.PARTIAL_COMPLETION
    assert partial_res.step_records["analyze_ruff"].status == StepStatus.SUCCEEDED
    assert partial_res.step_records["analyze_radon"].status == StepStatus.SUCCEEDED
    assert partial_res.step_records["analyze_bandit"].status == StepStatus.FAILED
    assert len(partial_res.findings) >= 2
    assert any(e.event_type == EventType.RUN_PARTIAL for e in bus2.history)


def test_tool_input_models_referenced_consistency() -> None:
    # Ensure Phase 2 tool input schemas remain bound cleanly in the registry.
    registry = ToolRegistry()
    register_phase2_tools(registry)
    expected_schemas = {
        "github_metadata": GitHubMetadataInput,
        "github_acquire": GitHubAcquireInput,
        "repo_list_files": RepoListFilesInput,
        "repo_read_file": RepoReadFileInput,
        "ruff_analyze": RuffAnalyzeInput,
        "radon_complexity": RadonComplexityInput,
        "bandit_scan": BanditScanInput,
        "osv_dependency_scan": OsvDependencyInput,
    }
    for name, schema in expected_schemas.items():
        assert registry.get(name).input_schema is schema


async def test_orchestrator_deadline_enforcement_with_controlled_clock() -> None:
    exec_log: list[str] = []
    registry = ToolRegistry()
    registry.register(_OrderRecordingTool(exec_log, fail_labels={"fail_step"}))
    registry.register(_FallbackTool())

    # Controlled clock: advances past 300s after step_1 executes.
    now = {"t": 1000.0}

    def fake_clock() -> float:
        return now["t"]

    class _ClockAdvancingTool(BaseTool):
        name = "advance_clock"
        description = "Advances fake clock past 300s"
        input_schema = _DummyArgs

        async def execute(
            self, arguments: dict[str, Any], context: ToolExecutionContext
        ) -> ToolResult:
            exec_log.append(str(arguments["label"]))
            if arguments["label"] == "step_1":
                now["t"] = 1301.0  # Exceed 300.0s run deadline immediately
            return ToolResult(tool_name=self.name, success=True, summary="done")

    registry.register(_ClockAdvancingTool())

    replan_calls = {"count": 0}

    class _DeadlinePlanner(PlannerProvider):
        async def create_plan(
            self, goal: GoalIntake, tool_descriptors: list[dict[str, Any]], budget: ExecutionBudget
        ) -> PlannerDecision:
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=goal.raw_goal,
                    steps=[
                        PlanStep(
                            id="step_1",
                            title="First",
                            tool_name="advance_clock",
                            arguments={"label": "step_1"},
                        ),
                        PlanStep(
                            id="step_2",
                            title="Should never start",
                            tool_name="record_step",
                            arguments={"label": "step_2"},
                            depends_on=["step_1"],
                        ),
                    ],
                ),
            )

        async def replan(
            self,
            context: ReplanContext,
            tool_descriptors: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> PlannerDecision:
            replan_calls["count"] += 1
            raise AssertionError("Replan must not run after deadline exhaustion")

    bus = EventBus()
    orch = AgentOrchestrator(
        planner=_DeadlinePlanner(),
        registry=registry,
        event_bus=bus,
        budget=ExecutionBudget(max_run_seconds=300.0),
        clock=fake_clock,
    )
    res = await orch.run("Review https://github.com/octocat/Hello-World")
    assert res.final_state == AgentState.PARTIAL_COMPLETION
    assert exec_log == ["step_1"]
    assert res.step_records["step_2"].status == StepStatus.FAILED
    assert any(
        e.event_type == EventType.BUDGET_EXHAUSTED
        and e.payload.get("budget_type") == "max_run_seconds"
        for e in bus.history
    )

    # Case B: Clock expires right after a failing primary attempt, before fallback or replan.
    now["t"] = 2000.0
    exec_log.clear()

    class _FailAndExpireTool(BaseTool):
        name = "fail_and_expire"
        description = "Fails and pushes clock past 300s"
        input_schema = _DummyArgs

        async def execute(
            self, arguments: dict[str, Any], context: ToolExecutionContext
        ) -> ToolResult:
            exec_log.append("fail_and_expire")
            now["t"] = 2305.0
            return ToolResult(tool_name=self.name, success=False, error="boom")

    registry.register(_FailAndExpireTool())

    class _FallbackOrReplanPlanner(PlannerProvider):
        async def create_plan(
            self, goal: GoalIntake, tool_descriptors: list[dict[str, Any]], budget: ExecutionBudget
        ) -> PlannerDecision:
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=goal.raw_goal,
                    steps=[
                        PlanStep(
                            id="s_exp",
                            title="Expire before fallback/replan",
                            tool_name="fail_and_expire",
                            arguments={"label": "x"},
                            max_retries=0,
                            fallback_tool="fallback_ok",
                            fallback_arguments={"label": "fb"},
                            failure_policy=FailurePolicy.RETRY_AND_REPLAN,
                        )
                    ],
                ),
            )

        async def replan(
            self,
            context: ReplanContext,
            tool_descriptors: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> PlannerDecision:
            replan_calls["count"] += 1
            raise AssertionError("Replan must not run after deadline exhaustion")

    bus_b = EventBus()
    orch_b = AgentOrchestrator(
        planner=_FallbackOrReplanPlanner(),
        registry=registry,
        event_bus=bus_b,
        budget=ExecutionBudget(max_run_seconds=300.0),
        clock=fake_clock,
    )
    res_b = await orch_b.run("Review https://github.com/octocat/Hello-World")
    assert res_b.final_state == AgentState.FAILED
    assert exec_log == ["fail_and_expire"]
    assert replan_calls["count"] == 0
    assert not any(e.event_type == EventType.TOOL_FALLBACK for e in bus_b.history)


async def test_orchestrator_replan_depends_on_completed_step_and_does_not_repeat() -> None:
    exec_log: list[str] = []
    registry = ToolRegistry()
    registry.register(_OrderRecordingTool(exec_log, fail_labels={"step_b"}))

    class _DepPreservingPlanner(PlannerProvider):
        async def create_plan(
            self, goal: GoalIntake, tool_descriptors: list[dict[str, Any]], budget: ExecutionBudget
        ) -> PlannerDecision:
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=goal.raw_goal,
                    steps=[
                        PlanStep(
                            id="step_a",
                            title="Completed step A",
                            tool_name="record_step",
                            arguments={"label": "step_a"},
                        ),
                        PlanStep(
                            id="step_b",
                            title="Failing step B",
                            tool_name="record_step",
                            arguments={"label": "step_b"},
                            depends_on=["step_a"],
                            failure_policy=FailurePolicy.RETRY_AND_REPLAN,
                            max_retries=0,
                        ),
                    ],
                ),
            )

        async def replan(
            self,
            context: ReplanContext,
            tool_descriptors: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> PlannerDecision:
            assert "step_a" in context.completed_results
            # Revised plan explicitly depends on previously completed `step_a` without repeating it.
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=context.original_goal.raw_goal,
                    completed_step_ids=list(context.completed_results.keys()),
                    steps=[
                        PlanStep(
                            id="step_c",
                            title="Recovered step C depending on completed A",
                            tool_name="record_step",
                            arguments={"label": "step_c"},
                            depends_on=["step_a"],
                        )
                    ],
                ),
            )

    orch = AgentOrchestrator(planner=_DepPreservingPlanner(), registry=registry)
    res = await orch.run("Review https://github.com/octocat/Hello-World")
    assert res.final_state == AgentState.COMPLETED
    assert exec_log == ["step_a", "step_b", "step_c"]
    assert res.step_records["step_a"].status == StepStatus.SUCCEEDED
    assert res.step_records["step_c"].status == StepStatus.SUCCEEDED

    # Validator still rejects unknown dependencies not in completed_step_ids.
    validator = PlanValidator()
    bad_dep_plan = ExecutionPlan.model_construct(
        plan_id="bad-replan",
        goal="test",
        steps=[
            PlanStep(
                id="step_c",
                title="Bad dep",
                tool_name="record_step",
                arguments={"label": "step_c"},
                depends_on=["missing_step"],
            )
        ],
    )
    with pytest.raises(PlanValidationError, match="unknown step"):
        validator.validate(
            bad_dep_plan,
            registry,
            ExecutionBudget(),
            completed_step_ids={"step_a"},
        )


async def test_orchestrator_planner_call_budget_at_boundary_and_provider_failures() -> None:
    exec_log: list[str] = []
    registry = ToolRegistry()
    registry.register(_OrderRecordingTool(exec_log, fail_labels={"always_replan"}))

    class _CountingReplanPlanner(PlannerProvider):
        def __init__(self) -> None:
            self.total_calls = 0

        async def create_plan(
            self, goal: GoalIntake, tool_descriptors: list[dict[str, Any]], budget: ExecutionBudget
        ) -> PlannerDecision:
            self.total_calls += 1
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=goal.raw_goal,
                    steps=[
                        PlanStep(
                            id="init_fail",
                            title="Init fail",
                            tool_name="record_step",
                            arguments={"label": "always_replan"},
                            failure_policy=FailurePolicy.RETRY_AND_REPLAN,
                            max_retries=0,
                        )
                    ],
                ),
            )

        async def replan(
            self,
            context: ReplanContext,
            tool_descriptors: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> PlannerDecision:
            self.total_calls += 1
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=context.original_goal.raw_goal,
                    steps=[
                        PlanStep(
                            id=f"replan_{self.total_calls}",
                            title="Keep failing",
                            tool_name="record_step",
                            arguments={"label": "always_replan"},
                            failure_policy=FailurePolicy.RETRY_AND_REPLAN,
                            max_retries=0,
                        )
                    ],
                ),
            )

    planner = _CountingReplanPlanner()
    bus = EventBus()
    # Allow max_replans=15 so max_planner_calls=10 is the exact enforcing boundary.
    orch = AgentOrchestrator(
        planner=planner,
        registry=registry,
        event_bus=bus,
        budget=ExecutionBudget(max_planner_calls=10, max_replans=10),
    )
    res = await orch.run("Review https://github.com/octocat/Hello-World")
    assert res.final_state == AgentState.FAILED
    assert planner.total_calls == 10
    assert res.budget_usage.planner_calls == 10
    assert any(
        e.event_type == EventType.BUDGET_EXHAUSTED
        and e.payload.get("budget_type") == "max_planner_calls"
        for e in bus.history
    )

    # Failed provider calls are counted in budget_usage.planner_calls.
    class _FailingProvider(PlannerProvider):
        async def create_plan(
            self, goal: GoalIntake, tool_descriptors: list[dict[str, Any]], budget: ExecutionBudget
        ) -> PlannerDecision:
            raise PlannerProviderError("provider crashed")

        async def replan(
            self,
            context: ReplanContext,
            tool_descriptors: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> PlannerDecision:
            raise PlannerProviderError("provider crashed")

    orch_err = AgentOrchestrator(planner=_FailingProvider(), registry=registry)
    res_err = await orch_err.run("Review https://github.com/octocat/Hello-World")
    assert res_err.final_state == AgentState.FAILED
    assert res_err.budget_usage.planner_calls == 1


async def test_orchestrator_three_retries_then_failed_fallback_to_replan() -> None:
    exec_log: list[str] = []
    registry = ToolRegistry()
    registry.register(_OrderRecordingTool(exec_log, fail_labels={"primary_fail", "fb_fail"}))

    class _RetryFallbackReplanPlanner(PlannerProvider):
        async def create_plan(
            self, goal: GoalIntake, tool_descriptors: list[dict[str, Any]], budget: ExecutionBudget
        ) -> PlannerDecision:
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=goal.raw_goal,
                    steps=[
                        PlanStep(
                            id="step_retry3",
                            title="Retry 3 then fallback then replan",
                            tool_name="record_step",
                            arguments={"label": "primary_fail"},
                            max_retries=3,
                            fallback_tool="record_step",
                            fallback_arguments={"label": "fb_fail"},
                            failure_policy=FailurePolicy.RETRY_AND_REPLAN,
                        )
                    ],
                ),
            )

        async def replan(
            self,
            context: ReplanContext,
            tool_descriptors: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> PlannerDecision:
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=context.original_goal.raw_goal,
                    steps=[
                        PlanStep(
                            id="step_recovered",
                            title="Clean recovery step",
                            tool_name="record_step",
                            arguments={"label": "ok_after_replan"},
                        )
                    ],
                ),
            )

    bus = EventBus()
    orch = AgentOrchestrator(
        planner=_RetryFallbackReplanPlanner(), registry=registry, event_bus=bus
    )
    res = await orch.run("Review https://github.com/octocat/Hello-World")

    assert res.final_state == AgentState.COMPLETED
    # 1 initial + 3 retries + 1 failed fallback = 5 attempts on step_retry3
    attempts = res.step_records["step_retry3"].attempts
    assert len(attempts) == 5
    assert [a.used_fallback for a in attempts] == [False, False, False, False, True]
    assert res.step_records["step_recovered"].status == StepStatus.SUCCEEDED
    assert exec_log == [
        "primary_fail",
        "primary_fail",
        "primary_fail",
        "primary_fail",
        "fb_fail",
        "ok_after_replan",
    ]
    assert any(e.event_type == EventType.TOOL_FALLBACK for e in bus.history)
    assert any(e.event_type == EventType.REPLANNING for e in bus.history)


async def test_orchestrator_cleans_workspace_on_success_and_preserves_trace_and_fail(
    tmp_path: Path,
) -> None:
    # 1. Successful run cleans up workspace while preserving trace.jsonl and base_dir.
    registry, ws_manager = _build_mocked_phase2_registry(tmp_path)
    trace_path = tmp_path / "artifacts" / "run-clean" / "trace.jsonl"
    bus = EventBus(trace_writer=TraceWriter(trace_path))
    orch = AgentOrchestrator(
        planner=DeterministicFakePlanner(),
        registry=registry,
        event_bus=bus,
    )
    res_ok = await orch.run("Review https://github.com/octocat/Hello-World", run_id="run-clean")
    assert res_ok.final_state == AgentState.COMPLETED
    ws_ok_path = Path(res_ok.step_records["acquire_repo"].result.data["workspace_path"])  # type: ignore[union-attr]
    assert not ws_ok_path.exists()
    assert ws_manager.base_dir.is_dir()
    assert trace_path.is_file()

    # 2. Failed run (after workspace creation) cleans up its temporary workspace too.
    registry_fail, ws_fail_mgr = _build_mocked_phase2_registry(tmp_path / "fail_case")
    ws_fail_mgr.create(run_id="r-fail")

    class _BoomArgs(BaseModel):
        workspace_path: str | None = None

    class _FailingStepTool(BaseTool):
        name = "post_acquire_boom"
        description = "Always raises an unexpected failure."
        input_schema = _BoomArgs

        async def execute(
            self, _arguments: dict[str, Any], _context: ToolExecutionContext
        ) -> ToolResult:
            raise RuntimeError("boom after acquire")

    registry_fail.register(_FailingStepTool())

    class _FailImmediatelyPlanner(DeterministicFakePlanner):
        async def create_plan(
            self,
            goal: GoalIntake,
            _tools: list[dict[str, Any]],
            _budget: ExecutionBudget,
        ) -> PlannerDecision:
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=goal.raw_goal,
                    repository_url=goal.repository_url,
                    steps=[
                        PlanStep(
                            id="s_fail",
                            title="Fail critical step",
                            tool_name="post_acquire_boom",
                            arguments={},
                            failure_policy=FailurePolicy.ABORT,
                        ),
                    ],
                ),
            )

    orch_fail = AgentOrchestrator(planner=_FailImmediatelyPlanner(), registry=registry_fail)
    res_fail = await orch_fail.run("Review https://github.com/octocat/Hello-World", run_id="r-fail")
    assert res_fail.final_state == AgentState.FAILED
    assert list(ws_fail_mgr.base_dir.iterdir()) == []


async def test_orchestrator_cancellation_during_step_and_subprocess_and_no_orphans(
    tmp_path: Path,
) -> None:
    registry, ws_manager = _build_mocked_phase2_registry(tmp_path)
    pid_file = tmp_path / "child_pid.txt"
    started_event = asyncio.Event()

    class _SubprocessWaitArgs(BaseModel):
        workspace_path: str | None = None

    class _SubprocessSleepTool(BaseTool):
        name = "slow_subprocess_tool"
        description = "Starts a sleeping Python subprocess that waits until cancelled."
        input_schema = _SubprocessWaitArgs

        async def execute(
            self, arguments: dict[str, Any], context: ToolExecutionContext
        ) -> ToolResult:
            cwd_str = context.workspace_path or arguments.get("workspace_path")
            assert cwd_str is not None
            started_event.set()
            script = (
                "import os, pathlib, sys, time; "
                "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8'); "
                "time.sleep(30)"
            )
            await run_subprocess(
                [sys.executable, "-c", script, str(pid_file)],
                cwd=Path(cwd_str),
                timeout_seconds=30.0,
            )
            return ToolResult(tool_name=self.name, success=True, summary="done")

    registry.register(_SubprocessSleepTool())
    captured_plan: list[ExecutionPlan] = []

    class _CancelPlanPlanner(DeterministicFakePlanner):
        def __init__(self) -> None:
            self.calls = 0

        async def create_plan(
            self,
            goal: GoalIntake,
            _tools: list[dict[str, Any]],
            _budget: ExecutionBudget,
        ) -> PlannerDecision:
            self.calls += 1
            if self.calls == 1:
                plan = ExecutionPlan(
                    goal=goal.raw_goal,
                    repository_url=goal.repository_url,
                    steps=[
                        PlanStep(
                            id="s_acq",
                            title="Acquire repo",
                            tool_name="github_acquire",
                            arguments={"repository_url": "https://github.com/octocat/Hello-World"},
                        ),
                        PlanStep(
                            id="s_subproc",
                            title="Slow subprocess",
                            tool_name="slow_subprocess_tool",
                            depends_on=["s_acq"],
                            arguments={},
                            timeout_seconds=30,
                        ),
                    ],
                )
            else:
                plan = ExecutionPlan(
                    goal=goal.raw_goal,
                    repository_url=goal.repository_url,
                    steps=[
                        PlanStep(
                            id="s_meta",
                            title="Fetch repo metadata",
                            tool_name="github_metadata",
                            arguments={"repository_url": "https://github.com/octocat/Hello-World"},
                        )
                    ],
                )
            captured_plan.append(plan)
            return PlannerDecision(kind="plan", plan=plan)

    bus = EventBus()
    orch = AgentOrchestrator(planner=_CancelPlanPlanner(), registry=registry, event_bus=bus)
    baseline_tasks = set(asyncio.all_tasks())

    run_task = asyncio.create_task(
        orch.run("Review https://github.com/octocat/Hello-World", run_id="r-cancel-sub")
    )
    await asyncio.wait_for(started_event.wait(), timeout=5.0)
    # Give subprocess a moment to write its PID before cancelling.
    for _ in range(50):
        if pid_file.is_file():
            break
        await asyncio.sleep(0.05)

    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run_task

    # Give event loop a tick to settle transports; no orphaned tasks may remain.
    await asyncio.sleep(0.05)
    remaining_tasks = set(asyncio.all_tasks()) - baseline_tasks - {asyncio.current_task()}
    assert remaining_tasks == set()

    # Subprocess must have been terminated, workspace cleaned, and state marked CANCELLED.
    assert pid_file.is_file()
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert not _pid_is_alive(child_pid)
    assert list(ws_manager.base_dir.iterdir()) == []
    assert orch.get_run_state("r-cancel-sub") == AgentState.CANCELLED
    assert captured_plan[0].steps[1].status != StepStatus.RUNNING
    event_types = [e.event_type for e in bus.history]
    assert EventType.RUN_CANCELLED in event_types
    assert EventType.RUN_COMPLETED not in event_types

    # Subsequent run on the same orchestrator does not inherit stale state or paths.
    res_next = await orch.run("Review https://github.com/octocat/Hello-World", run_id="r-after")
    assert res_next.final_state == AgentState.COMPLETED
    assert orch.get_run_state("r-after") == AgentState.COMPLETED
    assert orch.get_run_state("r-cancel-sub") == AgentState.CANCELLED


def _pid_is_alive(pid: int) -> bool:
    import os

    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        process_query = 0x1000
        handle = kernel32.OpenProcess(process_query, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)) == 0:
                return False
            return exit_code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


async def test_cleanup_idempotency_failure_isolation_and_user_path_protection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. User-owned repository paths (via initial_workspace_path or outside base_dir) stay intact.
    user_repo = tmp_path / "user_owned_repo"
    user_repo.mkdir()
    important_file = user_repo / "keep_me.py"
    important_file.write_text("print('keep')\n", encoding="utf-8")

    ws_manager = WorkspaceManager(tmp_path / "managed_ws")
    with pytest.raises(UnsafePathError, match="outside managed workspace root"):
        ws_manager.cleanup_workspace(user_repo)
    assert important_file.is_file()

    # Run using initial_workspace_path and custom tool returning user_repo never deletes user_repo.
    reg = ToolRegistry()

    class _UserPathTool(BaseTool):
        name = "use_user_repo"
        description = "Reads from a user-owned directory."
        input_schema = _DummyArgs

        async def execute(
            self, _arguments: dict[str, Any], _context: ToolExecutionContext
        ) -> ToolResult:
            return ToolResult(
                tool_name=self.name,
                success=True,
                summary="Checked user repo",
                data={"workspace_path": str(user_repo)},
            )

    reg.register(_UserPathTool())

    class _UserPathPlanner(DeterministicFakePlanner):
        async def create_plan(
            self, goal: GoalIntake, _tools: list[dict[str, Any]], _budget: ExecutionBudget
        ) -> PlannerDecision:
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=goal.raw_goal,
                    steps=[PlanStep(id="s1", title="Use user repo", tool_name="use_user_repo")],
                ),
            )

    orch_user = AgentOrchestrator(
        planner=_UserPathPlanner(),
        registry=reg,
        workspace_manager=ws_manager,
    )
    res_user = await orch_user.run(
        "Review https://github.com/octocat/Hello-World",
        run_id="r-user-path",
        initial_workspace_path=str(user_repo),
    )
    assert res_user.final_state == AgentState.COMPLETED
    assert important_file.is_file()

    # 2. Cleanup happens exactly once and repeated calls are safe.
    ws = ws_manager.create(run_id="r-once")
    rm_calls: list[Path] = []
    real_rmtree = __import__("codescout.services.workspace", fromlist=["safe_rmtree"]).safe_rmtree

    def _counting_rmtree(path: Path) -> None:
        rm_calls.append(path)
        real_rmtree(path)

    monkeypatch.setattr("codescout.services.workspace.safe_rmtree", _counting_rmtree)
    ws.cleanup()
    ws.cleanup()
    assert ws_manager.cleanup_workspace(ws) is False
    assert rm_calls == [ws.root_path]

    # 3. Cleanup failure never hides original run exception or CancelledError, and bus failure
    #    on cancellation never prevents cleanup.
    reg_err, ws_err_mgr = _build_mocked_phase2_registry(tmp_path / "err_cleanup")
    ws_err_mgr.create(run_id="r-orig-exc")
    ws_err_mgr.create(run_id="r-cancel-bus")

    def _broken_rmtree(_path: Path) -> None:
        raise PermissionError("simulated locked file sk-secretValue123456789012")

    monkeypatch.setattr("codescout.services.workspace.safe_rmtree", _broken_rmtree)

    class _ExplodingPlanner(DeterministicFakePlanner):
        async def create_plan(
            self, _goal: GoalIntake, _tools: list[dict[str, Any]], _budget: ExecutionBudget
        ) -> PlannerDecision:
            raise RuntimeError("original planner explosion")

    orch_err = AgentOrchestrator(
        planner=_ExplodingPlanner(),
        registry=reg_err,
        secrets=["secretValue123456789012"],
        workspace_manager=ws_err_mgr,
    )
    with pytest.raises(RuntimeError, match="original planner explosion"):
        await orch_err.run("Review https://github.com/octocat/Hello-World", run_id="r-orig-exc")
    assert orch_err.get_run_state("r-orig-exc") == AgentState.FAILED

    # EventBus failure during cancellation still propagates CancelledError and cleans up workspace.
    monkeypatch.setattr("codescout.services.workspace.safe_rmtree", real_rmtree)
    bus_closed = EventBus()
    cancel_gate = asyncio.Event()

    class _BlockingPlanner(DeterministicFakePlanner):
        async def create_plan(
            self, _goal: GoalIntake, _tools: list[dict[str, Any]], _budget: ExecutionBudget
        ) -> PlannerDecision:
            bus_closed.close()
            cancel_gate.set()
            await asyncio.sleep(10)
            raise AssertionError("unreachable")

    orch_bus_fail = AgentOrchestrator(
        planner=_BlockingPlanner(),
        registry=reg_err,
        event_bus=bus_closed,
        workspace_manager=ws_err_mgr,
    )
    task = asyncio.create_task(
        orch_bus_fail.run("Review https://github.com/octocat/Hello-World", run_id="r-cancel-bus")
    )
    await asyncio.wait_for(cancel_gate.wait(), timeout=2.0)
    task.cancel()
    with contextlib.suppress(RuntimeError), pytest.raises(asyncio.CancelledError):
        await task
    assert orch_bus_fail.get_run_state("r-cancel-bus") == AgentState.CANCELLED
    assert not any(p.name.startswith("r-cancel-bus-") for p in ws_err_mgr.base_dir.iterdir())
