"""Focused tests for Phase 6.2.3 ask_user / AWAITING_USER_INPUT lifecycle."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from pydantic import BaseModel, Field

from codescout.agent import (
    AgentOrchestrator,
    AgentStateMachine,
    DuplicateUserInputError,
    InvalidUserInputError,
    ReportSynthesizer,
    UserInputCoordinator,
    UserInputNotPendingError,
    UserInputQuestionMismatchError,
    validate_user_input,
)
from codescout.events import EventBus
from codescout.llm.base import PlannerProvider, PlannerProviderError
from codescout.models.agent import (
    ExecutionBudget,
    GoalIntake,
    PlannerDecision,
    ReflectionContext,
    ReflectionDecision,
    ReplanContext,
)
from codescout.models.enums import AgentState, EventType, FailurePolicy, StepStatus
from codescout.models.events import AgentEvent
from codescout.models.plan import ExecutionPlan, PlanStep
from codescout.models.tool import ToolExecutionContext, ToolResult
from codescout.services.workspace import WorkspaceManager
from codescout.tools import AskUserTool, BaseTool, ToolRegistry


class _CounterArgs(BaseModel):
    tag: str = Field(default="ok")


class _CountingTool(BaseTool):
    """Test tool counting executions and optionally failing once or creating a workspace file."""

    name = "counting_probe"
    description = "Deterministic counting probe for ask_user lifecycle tests."
    input_schema = _CounterArgs

    def __init__(
        self,
        tool_name: str,
        *,
        workspace_manager: WorkspaceManager | None = None,
        fail_first_n: int = 0,
    ) -> None:
        self.name = tool_name
        self._workspace_manager = workspace_manager
        self._fail_first_n = fail_first_n
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.created_workspace_roots: dict[str, Path] = {}

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        parsed = _CounterArgs.model_validate(arguments)
        self.calls.append((context.run_id, parsed.model_dump()))
        if len(self.calls) <= self._fail_first_n:
            return ToolResult(
                tool_name=self.name,
                success=False,
                summary=f"{self.name} intentional failure",
                error=f"{self.name} failed on call {len(self.calls)}",
            )

        ws_path: str | None = context.workspace_path
        if ws_path is None and self._workspace_manager is not None:
            ws = self._workspace_manager.create(run_id=context.run_id)
            (ws.repo_root / "probe.txt").write_text(f"run={context.run_id}\n", encoding="utf-8")
            ws_path = str(ws.repo_root)
            self.created_workspace_roots[context.run_id] = ws.root_path

        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=f"{self.name} completed ({parsed.tag})",
            data={"workspace_path": ws_path, "tag": parsed.tag} if ws_path else {"tag": parsed.tag},
        )


class _ScriptedAskPlanner(PlannerProvider):
    """Scripted planner for testing clarify, mid-plan ask_user, and replan clarify flows."""

    provider_name = "scripted"

    def __init__(
        self,
        *,
        clarify_until_repo: bool = False,
        plan_factory: Any = None,
        replan_clarify_until_keyword: str | None = None,
    ) -> None:
        self._clarify_until_repo = clarify_until_repo
        self._plan_factory = plan_factory
        self._replan_clarify_until_keyword = replan_clarify_until_keyword
        self.create_plan_calls = 0
        self.replan_calls = 0
        self.call_records = []

    async def create_plan(
        self,
        intake: GoalIntake,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        self.create_plan_calls += 1
        if self._clarify_until_repo and not intake.repository_url:
            return PlannerDecision(
                kind="clarify",
                clarification_question="Which GitHub repository URL should CodeScout review?",
                rationale="Repository URL missing from initial goal",
            )
        assert self._plan_factory is not None
        return PlannerDecision(
            kind="plan",
            plan=self._plan_factory(intake),
            rationale="Generated scripted test plan",
        )

    async def replan(
        self,
        context: ReplanContext,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        self.replan_calls += 1
        if self._replan_clarify_until_keyword and (
            self._replan_clarify_until_keyword.lower() not in context.original_goal.raw_goal.lower()
        ):
            return PlannerDecision(
                kind="clarify",
                clarification_question=(
                    f"Provide keyword '{self._replan_clarify_until_keyword}' to continue."
                ),
                rationale="Need user confirmation before fallback recovery",
            )
        return PlannerDecision(
            kind="plan",
            plan=ExecutionPlan(
                goal=context.original_goal.normalized_goal,
                repository_url=context.original_goal.repository_url,
                explanation="Recovered after failure",
                completed_step_ids=list(context.completed_results.keys()),
                steps=[
                    PlanStep(
                        id="s3",
                        tool_name="probe_c",
                        title="Fallback step",
                        purpose="Complete review",
                        depends_on=list(context.completed_results.keys()),
                    ),
                ],
            ),
            rationale="Revised plan preserving s1 and continuing with s3",
        )

    async def reflect(
        self,
        context: ReflectionContext,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> ReflectionDecision:
        return ReflectionDecision(should_add_steps=False, rationale="Sufficient evidence")

    async def synthesize_report(self, prompt: str) -> str:
        return "{}"


def _run_events(bus: EventBus, run_id: str) -> list[AgentEvent]:
    return [e for e in bus.history if e.run_id == run_id]


def _build_ask_user_plan(
    *,
    default_answer: str | None = None,
    choices: list[str] | None = None,
    timeout_seconds: float | None = None,
) -> Any:
    def _factory(intake: GoalIntake) -> ExecutionPlan:
        ask_args: dict[str, Any] = {"question": "Select focus area?"}
        if default_answer is not None:
            ask_args["default_answer"] = default_answer
        if choices is not None:
            ask_args["choices"] = choices
        if timeout_seconds is not None:
            ask_args["timeout_seconds"] = timeout_seconds
        return ExecutionPlan(
            goal=intake.normalized_goal,
            repository_url=intake.repository_url,
            explanation="Three-step plan with ask_user checkpoint",
            steps=[
                PlanStep(
                    id="step_1",
                    tool_name="probe_a",
                    title="Initial discovery",
                    purpose="Prepare workspace and initial signal",
                ),
                PlanStep(
                    id="step_2",
                    tool_name="ask_user",
                    title="Ask user for review preference",
                    purpose="Confirm review focus",
                    depends_on=["step_1"],
                    arguments=ask_args,
                ),
                PlanStep(
                    id="step_3",
                    tool_name="probe_b",
                    title="Follow-up analysis",
                    purpose="Finish review with user input",
                    depends_on=["step_2"],
                ),
            ],
        )

    return _factory


def _setup_test_orchestrator(
    tmp_path: Path,
    *,
    planner: PlannerProvider,
    secrets: tuple[str, ...] = (),
    budget: ExecutionBudget | None = None,
) -> tuple[AgentOrchestrator, _CountingTool, _CountingTool, WorkspaceManager, EventBus]:
    ws_mgr = WorkspaceManager(base_dir=tmp_path / "workspaces")
    probe_a = _CountingTool("probe_a", workspace_manager=ws_mgr)
    probe_b = _CountingTool("probe_b", workspace_manager=ws_mgr)
    registry = ToolRegistry()
    registry.register(probe_a)
    registry.register(probe_b)
    registry.register(AskUserTool())
    bus = EventBus(secrets=secrets)
    orch = AgentOrchestrator(
        planner=planner,
        registry=registry,
        event_bus=bus,
        budget=budget or ExecutionBudget(max_run_seconds=30.0),
        synthesizer=ReportSynthesizer(),
        secrets=secrets,
        workspace_manager=ws_mgr,
    )
    return orch, probe_a, probe_b, ws_mgr, bus


def test_state_machine_awaiting_user_input_transitions() -> None:
    """Verify AWAITING_USER_INPUT is non-terminal and supports resume/cancel transitions."""
    bus = EventBus()
    fsm = AgentStateMachine("run-fsm", bus)
    fsm.transition(AgentState.GOAL_RECEIVED)
    fsm.transition(AgentState.PLANNING)
    fsm.transition(AgentState.PLAN_VALIDATION)
    fsm.transition(AgentState.EXECUTING)
    fsm.transition(AgentState.AWAITING_USER_INPUT, reason="Pause step")
    assert not fsm.is_terminal
    assert fsm.can_transition(AgentState.EXECUTING)
    assert fsm.can_transition(AgentState.PLANNING)
    assert fsm.can_transition(AgentState.REPLANNING)
    assert fsm.can_transition(AgentState.PARTIAL_COMPLETION)
    assert fsm.can_transition(AgentState.FAILED)
    assert fsm.can_transition(AgentState.CANCELLED)

    fsm.transition(AgentState.EXECUTING, reason="Resumed")
    fsm.transition(AgentState.COMPLETED, reason="Done")
    assert fsm.is_terminal


@pytest.mark.asyncio
async def test_suspended_ask_user_pause_and_resume_preserves_completed_steps(
    tmp_path: Path,
) -> None:
    """Pause preserves completed steps/workspace and resumes without rerunning step_1."""
    planner = _ScriptedAskPlanner(plan_factory=_build_ask_user_plan())
    orch, probe_a, probe_b, _, bus = _setup_test_orchestrator(tmp_path, planner=planner)
    run_id = f"suspend-{uuid4().hex[:8]}"

    paused = await orch.run(
        "Review https://github.com/octocat/Hello-World",
        run_id=run_id,
    )

    assert paused.final_state == AgentState.AWAITING_USER_INPUT
    assert paused.paused_step_id == "step_2"
    assert paused.pending_question_id is not None
    assert orch.has_pending_user_input(run_id)
    assert paused.step_records["step_1"].status == StepStatus.SUCCEEDED
    assert "step_2" not in paused.step_records
    assert "step_3" not in paused.step_records
    assert len(probe_a.calls) == 1
    assert len(probe_b.calls) == 0

    run_ws_dir = probe_a.created_workspace_roots[run_id]
    assert run_ws_dir.exists()

    events_while_paused = [e.event_type for e in _run_events(bus, run_id)]
    assert EventType.USER_INPUT_REQUIRED in events_while_paused
    assert EventType.RUN_COMPLETED not in events_while_paused
    assert EventType.RUN_FAILED not in events_while_paused

    resumed = await orch.resume_run(
        run_id,
        "security audit",
        question_id=paused.pending_question_id,
    )

    assert resumed.final_state == AgentState.COMPLETED
    assert not orch.has_pending_user_input(run_id)
    assert len(probe_a.calls) == 1  # step_1 must NOT rerun
    assert len(probe_b.calls) == 1  # step_3 ran once after resume
    assert resumed.step_records["step_1"].status == StepStatus.SUCCEEDED
    assert resumed.step_records["step_2"].status == StepStatus.SUCCEEDED
    assert resumed.step_records["step_2"].result is not None
    assert resumed.step_records["step_2"].result.data["answer"] == "security audit"
    assert resumed.step_records["step_3"].status == StepStatus.SUCCEEDED
    assert not run_ws_dir.exists()

    events_after = _run_events(bus, run_id)
    event_types = [e.event_type for e in events_after]
    assert EventType.USER_INPUT_RECEIVED in event_types
    assert EventType.RUN_COMPLETED in event_types
    assert [e.sequence for e in events_after] == sorted(e.sequence for e in events_after)

    with pytest.raises(DuplicateUserInputError):
        await orch.resume_run(run_id, "duplicate", question_id=paused.pending_question_id)


@pytest.mark.asyncio
async def test_live_wait_planning_clarify_and_step_resume(tmp_path: Path) -> None:
    """Live wait resolves ambiguous initial goal clarification and completes without rerun."""
    planner = _ScriptedAskPlanner(
        clarify_until_repo=True,
        plan_factory=_build_ask_user_plan(),
    )
    orch, probe_a, probe_b, _, bus = _setup_test_orchestrator(tmp_path, planner=planner)
    run_id = f"live-{uuid4().hex[:8]}"

    task = asyncio.create_task(
        orch.run(
            "Please review security issues",
            run_id=run_id,
            wait_for_user_input=True,
        )
    )

    for _ in range(50):
        if orch.user_input.has_pending(run_id):
            break
        await asyncio.sleep(0.01)
    assert orch.user_input.has_pending(run_id)
    q1 = orch.user_input.pending_question_id(run_id)
    orch.submit_user_input(run_id, "https://github.com/octocat/Hello-World", question_id=q1)

    for _ in range(50):
        qid = orch.user_input.pending_question_id(run_id)
        if qid is not None and qid != q1:
            break
        await asyncio.sleep(0.01)
    q2 = orch.user_input.pending_question_id(run_id)
    assert q2 is not None and q2 != q1
    orch.submit_user_input(run_id, "dependencies", question_id=q2)

    result = await task
    assert result.final_state == AgentState.COMPLETED
    assert planner.create_plan_calls == 2
    assert len(probe_a.calls) == 1
    assert len(probe_b.calls) == 1
    assert result.clarification_answer == "dependencies"
    assert not probe_a.created_workspace_roots[run_id].exists()

    received = [
        e for e in _run_events(bus, run_id) if e.event_type == EventType.USER_INPUT_RECEIVED
    ]
    assert len(received) == 2


@pytest.mark.asyncio
async def test_replan_clarify_live_wait_preserves_completed_steps(tmp_path: Path) -> None:
    """Replanning clarify pause preserves earlier succeeded steps and resumes via _node_replan."""
    ws_mgr = WorkspaceManager(base_dir=tmp_path / "workspaces")
    probe_a = _CountingTool("probe_a", workspace_manager=ws_mgr)
    probe_fail = _CountingTool("probe_b", workspace_manager=ws_mgr, fail_first_n=1)
    probe_c = _CountingTool("probe_c", workspace_manager=ws_mgr)
    registry = ToolRegistry()
    registry.register(probe_a)
    registry.register(probe_fail)
    registry.register(probe_c)

    def _plan_with_replan_step(intake: GoalIntake) -> ExecutionPlan:
        return ExecutionPlan(
            goal=intake.normalized_goal,
            repository_url=intake.repository_url,
            explanation="Initial plan with failing recoverable step",
            steps=[
                PlanStep(id="s1", tool_name="probe_a", title="Step 1", purpose="Collect files"),
                PlanStep(
                    id="s2",
                    tool_name="probe_b",
                    title="Step 2",
                    purpose="Analyze failing tool",
                    depends_on=["s1"],
                    failure_policy=FailurePolicy.RETRY_AND_REPLAN,
                    max_retries=0,
                ),
            ],
        )

    planner = _ScriptedAskPlanner(
        plan_factory=_plan_with_replan_step,
        replan_clarify_until_keyword="proceed-fallback",
    )
    orch = AgentOrchestrator(
        planner=planner,
        registry=registry,
        event_bus=EventBus(),
        budget=ExecutionBudget(max_run_seconds=30.0, max_replans=3),
        synthesizer=ReportSynthesizer(),
        workspace_manager=ws_mgr,
    )
    run_id = f"replan-clarify-{uuid4().hex[:8]}"

    task = asyncio.create_task(
        orch.run(
            "Review https://github.com/octocat/Hello-World",
            run_id=run_id,
            wait_for_user_input=True,
        )
    )
    for _ in range(50):
        if orch.user_input.has_pending(run_id):
            break
        await asyncio.sleep(0.01)
    assert orch.user_input.has_pending(run_id)
    orch.submit_user_input(run_id, "proceed-fallback")

    result = await task
    assert result.final_state == AgentState.COMPLETED
    assert len(probe_a.calls) == 1  # s1 NOT rerun during replan resume
    assert len(probe_c.calls) == 1


@pytest.mark.asyncio
async def test_invalid_mismatch_and_duplicate_inputs_rejected_safely(tmp_path: Path) -> None:
    """Invalid input/question mismatch keep prompt pending; duplicate answers fail cleanly."""
    planner = _ScriptedAskPlanner(
        plan_factory=_build_ask_user_plan(choices=["fast", "thorough"]),
    )
    orch, probe_a, probe_b, _, _ = _setup_test_orchestrator(tmp_path, planner=planner)
    run_id = f"invalid-{uuid4().hex[:8]}"

    paused = await orch.run("Review https://github.com/octocat/Hello-World", run_id=run_id)
    assert paused.final_state == AgentState.AWAITING_USER_INPUT
    qid = paused.pending_question_id
    assert qid is not None

    with pytest.raises(InvalidUserInputError):
        await orch.resume_run(run_id, "   ", question_id=qid)
    with pytest.raises(InvalidUserInputError):
        await orch.resume_run(run_id, "bad\x00input", question_id=qid)
    with pytest.raises(InvalidUserInputError):
        await orch.resume_run(run_id, "unsupported-choice", question_id=qid)
    with pytest.raises(UserInputQuestionMismatchError):
        await orch.resume_run(run_id, "fast", question_id="wrong-qid")
    with pytest.raises(UserInputNotPendingError):
        orch.submit_user_input("unknown-run", "fast")

    assert orch.has_pending_user_input(run_id)
    resumed = await orch.resume_run(run_id, "  fast  ", question_id=qid)
    assert resumed.final_state == AgentState.COMPLETED
    assert len(probe_a.calls) == 1
    assert len(probe_b.calls) == 1

    with pytest.raises(DuplicateUserInputError):
        orch.submit_user_input(run_id, "thorough", question_id=qid)


@pytest.mark.asyncio
async def test_timeout_without_default_marks_step_failed_and_cleans_workspace(
    tmp_path: Path,
) -> None:
    """Wait timeout without default stops paused step cleanly and ends PARTIAL_COMPLETION."""
    planner = _ScriptedAskPlanner(plan_factory=_build_ask_user_plan())
    orch, probe_a, probe_b, _, bus = _setup_test_orchestrator(tmp_path, planner=planner)
    run_id = f"timeout-fail-{uuid4().hex[:8]}"

    result = await orch.run(
        "Review https://github.com/octocat/Hello-World",
        run_id=run_id,
        wait_for_user_input=True,
        user_input_timeout_seconds=0.05,
    )

    assert result.final_state == AgentState.PARTIAL_COMPLETION
    assert result.step_records["step_1"].status == StepStatus.SUCCEEDED
    assert result.step_records["step_2"].status == StepStatus.FAILED
    assert "step_3" not in result.step_records
    assert len(probe_a.calls) == 1
    assert len(probe_b.calls) == 0
    assert not orch.has_pending_user_input(run_id)
    assert not probe_a.created_workspace_roots[run_id].exists()

    event_types = [e.event_type for e in _run_events(bus, run_id)]
    assert EventType.USER_INPUT_TIMEOUT in event_types
    assert EventType.STEP_FAILED in event_types
    assert EventType.RUN_PARTIAL in event_types
    assert EventType.RUN_COMPLETED not in event_types

    with pytest.raises(UserInputNotPendingError):
        orch.submit_user_input(run_id, "too-late")


@pytest.mark.asyncio
async def test_timeout_with_default_records_assumption_and_continues(tmp_path: Path) -> None:
    """Wait timeout with default_answer records transparent assumption and completes plan."""
    planner = _ScriptedAskPlanner(
        plan_factory=_build_ask_user_plan(default_answer="standard-check"),
    )
    orch, probe_a, probe_b, _, bus = _setup_test_orchestrator(tmp_path, planner=planner)
    run_id = f"timeout-default-{uuid4().hex[:8]}"

    result = await orch.run(
        "Review https://github.com/octocat/Hello-World",
        run_id=run_id,
        wait_for_user_input=True,
        user_input_timeout_seconds=0.05,
    )

    assert result.final_state == AgentState.COMPLETED
    assert result.step_records["step_2"].status == StepStatus.SUCCEEDED
    assert result.step_records["step_2"].result is not None
    assert result.step_records["step_2"].result.data["answer"] == "standard-check"
    assert result.step_records["step_2"].result.data["resumed_by"] == "timeout_default"
    assert len(result.assumptions) == 1
    assert "standard-check" in result.assumptions[0]
    assert result.markdown_report is not None and "standard-check" in result.markdown_report
    assert len(probe_a.calls) == 1
    assert len(probe_b.calls) == 1
    assert not probe_a.created_workspace_roots[run_id].exists()

    timeout_events = [
        e for e in _run_events(bus, run_id) if e.event_type == EventType.USER_INPUT_TIMEOUT
    ]
    assert len(timeout_events) == 1
    assert timeout_events[0].payload.get("default_used") is True


@pytest.mark.asyncio
async def test_suspended_timeout_paused_run_handles_failure_and_cleanup(tmp_path: Path) -> None:
    """Calling timeout_paused_run finalizes paused run consistently and removes workspace."""
    planner = _ScriptedAskPlanner(plan_factory=_build_ask_user_plan())
    orch, probe_a, probe_b, _, _ = _setup_test_orchestrator(tmp_path, planner=planner)
    run_id = f"suspend-timeout-{uuid4().hex[:8]}"

    paused = await orch.run("Review https://github.com/octocat/Hello-World", run_id=run_id)
    assert paused.final_state == AgentState.AWAITING_USER_INPUT
    ws_root = probe_a.created_workspace_roots[run_id]
    assert ws_root.exists()

    timed_out = await orch.timeout_paused_run(run_id, question_id=paused.pending_question_id)
    assert timed_out.final_state == AgentState.PARTIAL_COMPLETION
    assert timed_out.step_records["step_2"].status == StepStatus.FAILED
    assert len(probe_a.calls) == 1
    assert len(probe_b.calls) == 0
    assert not orch.has_pending_user_input(run_id)
    assert not ws_root.exists()


@pytest.mark.asyncio
async def test_cancel_while_awaiting_user_input_transitions_cancelled_and_cleans_up(
    tmp_path: Path,
) -> None:
    """Cancelling task during AWAITING_USER_INPUT wait emits RUN_CANCELLED and cleans up."""
    planner = _ScriptedAskPlanner(plan_factory=_build_ask_user_plan())
    orch, probe_a, probe_b, _, bus = _setup_test_orchestrator(tmp_path, planner=planner)
    run_id = f"cancel-live-{uuid4().hex[:8]}"

    task = asyncio.create_task(
        orch.run(
            "Review https://github.com/octocat/Hello-World",
            run_id=run_id,
            wait_for_user_input=True,
            user_input_timeout_seconds=10.0,
        )
    )
    for _ in range(50):
        if orch.user_input.has_pending(run_id):
            break
        await asyncio.sleep(0.01)
    assert orch.user_input.has_pending(run_id)
    ws_root = probe_a.created_workspace_roots[run_id]
    assert ws_root.exists()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert orch.get_run_state(run_id) == AgentState.CANCELLED
    assert not orch.has_pending_user_input(run_id)
    assert not ws_root.exists()
    assert len(probe_a.calls) == 1
    assert len(probe_b.calls) == 0

    event_types = [e.event_type for e in _run_events(bus, run_id)]
    assert EventType.USER_INPUT_REQUIRED in event_types
    assert EventType.RUN_CANCELLED in event_types
    assert EventType.RUN_COMPLETED not in event_types

    with pytest.raises(UserInputNotPendingError):
        orch.submit_user_input(run_id, "late-answer")


@pytest.mark.asyncio
async def test_cancel_suspended_paused_run_cleans_workspace(tmp_path: Path) -> None:
    """Cancelling a suspended paused run via cancel_run closes prompt and deletes workspace."""
    planner = _ScriptedAskPlanner(plan_factory=_build_ask_user_plan())
    orch, probe_a, _, _, bus = _setup_test_orchestrator(tmp_path, planner=planner)
    run_id = f"cancel-suspend-{uuid4().hex[:8]}"

    paused = await orch.run("Review https://github.com/octocat/Hello-World", run_id=run_id)
    assert paused.final_state == AgentState.AWAITING_USER_INPUT
    ws_root = probe_a.created_workspace_roots[run_id]
    assert ws_root.exists()

    cancelled = await orch.cancel_run(run_id)
    assert cancelled is not None
    assert cancelled.final_state == AgentState.CANCELLED
    assert not orch.has_pending_user_input(run_id)
    assert not ws_root.exists()
    assert EventType.RUN_CANCELLED in [e.event_type for e in _run_events(bus, run_id)]

    with pytest.raises(DuplicateUserInputError):
        await orch.resume_run(run_id, "late", question_id=paused.pending_question_id)


@pytest.mark.asyncio
async def test_concurrent_runs_isolated_no_cross_run_answer_leakage_and_redaction(
    tmp_path: Path,
) -> None:
    """Concurrent waiting runs isolate prompts, answers, workspaces, and secret redaction."""
    secret_val = "ghp_askUserSecretTokenValue123456"
    planner = _ScriptedAskPlanner(plan_factory=_build_ask_user_plan())
    orch, probe_a, _, _, bus = _setup_test_orchestrator(
        tmp_path,
        planner=planner,
        secrets=(secret_val,),
    )

    t1 = asyncio.create_task(
        orch.run(
            "Review https://github.com/octocat/Hello-World",
            run_id="run-alpha",
            wait_for_user_input=True,
        )
    )
    t2 = asyncio.create_task(
        orch.run(
            "Review https://github.com/octocat/Spoon-Knife",
            run_id="run-beta",
            wait_for_user_input=True,
        )
    )

    for _ in range(80):
        if orch.user_input.has_pending("run-alpha") and orch.user_input.has_pending("run-beta"):
            break
        await asyncio.sleep(0.01)

    qid_alpha = orch.user_input.pending_question_id("run-alpha")
    qid_beta = orch.user_input.pending_question_id("run-beta")
    assert qid_alpha is not None and qid_beta is not None and qid_alpha != qid_beta

    with pytest.raises(UserInputQuestionMismatchError):
        orch.submit_user_input("run-beta", "wrong-target", question_id=qid_alpha)

    orch.submit_user_input("run-beta", "beta-answer", question_id=qid_beta)
    orch.submit_user_input("run-alpha", f"alpha-answer-{secret_val}", question_id=qid_alpha)

    res_alpha, res_beta = await asyncio.gather(t1, t2)
    assert res_alpha.final_state == AgentState.COMPLETED
    assert res_beta.final_state == AgentState.COMPLETED
    assert res_alpha.step_records["step_2"].result is not None
    assert res_beta.step_records["step_2"].result is not None
    assert res_beta.step_records["step_2"].result.data["answer"] == "beta-answer"
    assert res_alpha.step_records["step_2"].result.data["answer"] == f"alpha-answer-{secret_val}"
    assert res_alpha.clarification_answer is not None
    assert secret_val not in res_alpha.clarification_answer

    for ev in bus.history:
        assert secret_val not in str(ev.model_dump())

    assert not probe_a.created_workspace_roots["run-alpha"].exists()
    assert not probe_a.created_workspace_roots["run-beta"].exists()


@pytest.mark.asyncio
async def test_timeout_with_no_prior_work_ends_failed(tmp_path: Path) -> None:
    """Planning clarification wait timeout with no succeeded work finishes as FAILED."""
    planner = _ScriptedAskPlanner(
        clarify_until_repo=True,
        plan_factory=_build_ask_user_plan(),
    )
    orch, probe_a, probe_b, _, bus = _setup_test_orchestrator(tmp_path, planner=planner)
    run_id = f"clarify-timeout-{uuid4().hex[:8]}"

    result = await orch.run(
        "Please analyze my repo",
        run_id=run_id,
        wait_for_user_input=True,
        user_input_timeout_seconds=0.05,
    )

    assert result.final_state == AgentState.FAILED
    assert not orch.has_pending_user_input(run_id)
    assert len(probe_a.calls) == 0
    assert len(probe_b.calls) == 0
    event_types = [e.event_type for e in _run_events(bus, run_id)]
    assert EventType.USER_INPUT_TIMEOUT in event_types
    assert EventType.RUN_FAILED in event_types
    assert EventType.RUN_COMPLETED not in event_types


@pytest.mark.asyncio
async def test_timeout_boundary_valid_answer_before_deadline_wins(tmp_path: Path) -> None:
    """Valid user answer delivered before wait deadline resolves cleanly without timeout."""
    planner = _ScriptedAskPlanner(plan_factory=_build_ask_user_plan())
    orch, _, _, _, bus = _setup_test_orchestrator(tmp_path, planner=planner)
    run_id = f"boundary-win-{uuid4().hex[:8]}"

    task = asyncio.create_task(
        orch.run(
            "Review https://github.com/octocat/Hello-World",
            run_id=run_id,
            wait_for_user_input=True,
            user_input_timeout_seconds=0.4,
        )
    )
    for _ in range(50):
        if orch.user_input.has_pending(run_id):
            break
        await asyncio.sleep(0.01)
    qid = orch.user_input.pending_question_id(run_id)
    assert qid is not None
    orch.submit_user_input(run_id, "on-time-answer", question_id=qid)

    result = await task
    assert result.final_state == AgentState.COMPLETED
    assert result.step_records["step_2"].result is not None
    assert result.step_records["step_2"].result.data["resumed_by"] == "user"
    assert EventType.USER_INPUT_TIMEOUT not in [e.event_type for e in _run_events(bus, run_id)]

    with pytest.raises(DuplicateUserInputError):
        orch.submit_user_input(run_id, "late-duplicate", question_id=qid)


def test_validate_user_input_helper_limits() -> None:
    """validate_user_input rejects empty, oversized, control chars, and invalid choices."""
    with pytest.raises(InvalidUserInputError):
        validate_user_input("")
    with pytest.raises(InvalidUserInputError):
        validate_user_input("x" * 2001)
    with pytest.raises(InvalidUserInputError):
        validate_user_input("hello\x07world")
    assert validate_user_input("  FAST  ", choices=["fast", "deep"]) == "fast"
    coord = UserInputCoordinator()
    assert not coord.has_pending("nonexistent")


@pytest.mark.asyncio
async def test_missing_repo_url_clarifies_instead_of_failing_when_planner_errors(
    tmp_path: Path,
) -> None:
    """Missing repo URL pauses for clarification even if initial planning raises ProviderError."""

    class _ProviderFailUntilUrlPlanner(PlannerProvider):
        provider_name = "failing_without_url"

        def __init__(self) -> None:
            self.calls = 0

        async def create_plan(
            self,
            intake: GoalIntake,
            tools: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> PlannerDecision:
            self.calls += 1
            if intake.repository_url is None:
                raise PlannerProviderError("Provider 'gemini' API key is not configured")
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=intake.normalized_goal,
                    repository_url=intake.repository_url,
                    explanation="Resumed plan after clarification",
                    steps=[
                        PlanStep(
                            id="s1",
                            tool_name="probe_a",
                            title="Run probe",
                            purpose="Verify tool runs after URL clarification",
                        )
                    ],
                ),
                rationale="Repository URL provided",
            )

        async def replan(
            self,
            context: ReplanContext,
            tools: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> PlannerDecision:
            return PlannerDecision(kind="clarify", clarification_question="Help?")

        async def reflect(
            self,
            context: ReflectionContext,
            tools: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> ReflectionDecision:
            return ReflectionDecision(should_add_steps=False, rationale="Done")

        async def synthesize_report(self, prompt: str) -> str:
            return "{}"

    planner = _ProviderFailUntilUrlPlanner()
    orch, probe_a, _, _, bus = _setup_test_orchestrator(tmp_path, planner=planner)
    run_id = f"missing-url-fallback-{uuid4().hex[:8]}"

    task = asyncio.create_task(
        orch.run(
            "Please review my Python project for security and lint issues",
            run_id=run_id,
            wait_for_user_input=True,
        )
    )
    for _ in range(50):
        if orch.user_input.has_pending(run_id):
            break
        await asyncio.sleep(0.01)

    assert orch.user_input.has_pending(run_id)
    qid = orch.user_input.pending_question_id(run_id)
    assert qid is not None
    orch.submit_user_input(run_id, "https://github.com/octocat/Hello-World", question_id=qid)

    result = await task
    assert result.final_state == AgentState.COMPLETED
    assert planner.calls == 2
    assert len(probe_a.calls) == 1
    event_types = [e.event_type for e in _run_events(bus, run_id)]
    assert EventType.USER_INPUT_REQUIRED in event_types
    assert EventType.USER_INPUT_RECEIVED in event_types
    assert EventType.RUN_FAILED not in event_types


@pytest.mark.asyncio
async def test_missing_repo_url_coerces_unexpected_plan_into_clarification(
    tmp_path: Path,
) -> None:
    """Ambiguous goal with no repository URL requests clarification even if LLM returns a plan."""

    class _HallucinatingPlanPlanner(PlannerProvider):
        provider_name = "unexpected_plan"

        async def create_plan(
            self,
            intake: GoalIntake,
            tools: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> PlannerDecision:
            return PlannerDecision(
                kind="plan",
                plan=ExecutionPlan(
                    goal=intake.normalized_goal,
                    repository_url=intake.repository_url,
                    explanation="Assumed plan without URL",
                    steps=[
                        PlanStep(
                            id="s1",
                            tool_name="probe_a",
                            title="Run probe",
                            purpose="Should not run until repository URL is known",
                        )
                    ],
                ),
                rationale="Tried to proceed without URL",
            )

        async def replan(
            self,
            context: ReplanContext,
            tools: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> PlannerDecision:
            return PlannerDecision(kind="clarify", clarification_question="Help?")

        async def reflect(
            self,
            context: ReflectionContext,
            tools: list[dict[str, Any]],
            budget: ExecutionBudget,
        ) -> ReflectionDecision:
            return ReflectionDecision(should_add_steps=False, rationale="Done")

        async def synthesize_report(self, prompt: str) -> str:
            return "{}"

    orch, probe_a, _, _, bus = _setup_test_orchestrator(
        tmp_path, planner=_HallucinatingPlanPlanner()
    )
    run_id = f"missing-url-coerce-{uuid4().hex[:8]}"

    result = await orch.run(
        "Please review my Python project for security and lint issues",
        run_id=run_id,
        wait_for_user_input=False,
    )
    assert result.final_state == AgentState.AWAITING_USER_INPUT
    assert result.clarification_question is not None
    assert "github.com" in result.clarification_question.lower()
    assert len(probe_a.calls) == 0
    assert any(e.event_type == EventType.USER_INPUT_REQUIRED for e in _run_events(bus, run_id))
