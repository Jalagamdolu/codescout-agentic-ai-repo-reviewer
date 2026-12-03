"""Unit tests for goal intake, fake planner, plan validator, state machine, and fault injection."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, Field

from codescout.agent import (
    AgentStateMachine,
    FaultInjector,
    GoalIntakeError,
    InvalidStateTransitionError,
    PlanValidationError,
    PlanValidator,
    parse_fault_spec,
    parse_goal_intake,
)
from codescout.events import EventBus
from codescout.llm import DeterministicFakePlanner
from codescout.models import (
    AgentState,
    EventType,
    ExecutionBudget,
    ExecutionPlan,
    PlanStep,
    ReviewScope,
    ToolExecutionContext,
    ToolResult,
)
from codescout.tools import BaseTool, ToolRegistry, register_phase2_tools


class _StrictArgs(BaseModel):
    target: str = Field(..., min_length=1)


class _SpyTool(BaseTool):
    name = "spy_tool"
    description = "Spy tool recording invocation counts"
    input_schema = _StrictArgs

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        self.calls.append(arguments)
        return ToolResult(tool_name=self.name, success=True, summary="ok")


def test_goal_intake_normal_security_and_ambiguous() -> None:
    normal = parse_goal_intake("  Review   https://github.com/octocat/Hello-World  for issues  ")
    assert normal.repository_url == "https://github.com/octocat/Hello-World"
    assert normal.scopes == [ReviewScope.FULL]
    assert normal.is_ambiguous is False

    sec = parse_goal_intake(
        "Perform a security and dependency audit on https://github.com/octocat/Hello-World/tree/main."
    )
    assert sec.repository_url == "https://github.com/octocat/Hello-World"
    assert sec.target_ref == "main"
    assert ReviewScope.SECURITY in sec.scopes
    assert ReviewScope.DEPENDENCIES in sec.scopes
    assert sec.is_ambiguous is False

    ambiguous = parse_goal_intake("Please check security issues in my codebase")
    assert ambiguous.repository_url is None
    assert ambiguous.is_ambiguous is True
    assert ambiguous.clarification_reason is not None


@pytest.mark.parametrize("bad_goal", ["", "   ", "ab", "!!!???", 123])
def test_goal_intake_rejects_empty_and_invalid_goals(bad_goal: object) -> None:
    with pytest.raises(GoalIntakeError):
        parse_goal_intake(bad_goal)  # type: ignore[arg-type]


async def test_fake_planner_normal_security_and_ambiguous_plans() -> None:
    registry = ToolRegistry()
    register_phase2_tools(registry)
    planner = DeterministicFakePlanner()
    budget = ExecutionBudget()

    normal_intake = parse_goal_intake("Review https://github.com/octocat/Hello-World")
    normal_dec = await planner.create_plan(normal_intake, registry.describe_all(), budget)
    assert normal_dec.kind == "plan"
    assert normal_dec.plan is not None
    assert [s.tool_name for s in normal_dec.plan.steps] == [
        "github_metadata",
        "github_acquire",
        "repo_list_files",
        "ruff_analyze",
        "radon_complexity",
        "bandit_scan",
        "osv_dependency_scan",
    ]

    sec_intake = parse_goal_intake(
        "Check security vulnerabilities in https://github.com/octocat/Hello-World"
    )
    sec_dec = await planner.create_plan(sec_intake, registry.describe_all(), budget)
    assert sec_dec.kind == "plan"
    assert sec_dec.plan is not None
    tool_names = [s.tool_name for s in sec_dec.plan.steps]
    assert "bandit_scan" in tool_names
    assert "osv_dependency_scan" in tool_names
    assert "ruff_analyze" not in tool_names

    amb_intake = parse_goal_intake("Review my project")
    amb_dec = await planner.create_plan(amb_intake, registry.describe_all(), budget)
    assert amb_dec.kind == "clarify"
    assert amb_dec.clarification_question is not None


def test_plan_validator_rejects_invalid_tools_args_dag_and_budgets() -> None:
    registry = ToolRegistry()
    spy = _SpyTool()
    registry.register(spy)
    validator = PlanValidator()
    budget = ExecutionBudget(max_plan_steps=4, max_retries_per_step=3)

    # 1. Unknown tool
    bad_tool = ExecutionPlan(
        goal="test",
        steps=[PlanStep(id="s1", title="Bad", tool_name="unknown_tool", arguments={})],
    )
    with pytest.raises(PlanValidationError, match="not registered"):
        validator.validate(bad_tool, registry, budget)

    # 2. Unsupported/invalid tool arguments
    extra_arg = ExecutionPlan(
        goal="test",
        steps=[
            PlanStep(
                id="s1",
                title="Bad args",
                tool_name="spy_tool",
                arguments={"target": "ok", "evil": 1},
            )
        ],
    )
    with pytest.raises(PlanValidationError, match="unsupported argument"):
        validator.validate(extra_arg, registry, budget)

    invalid_val = ExecutionPlan(
        goal="test",
        steps=[
            PlanStep(id="s1", title="Empty target", tool_name="spy_tool", arguments={"target": ""})
        ],
    )
    with pytest.raises(PlanValidationError, match="invalid arguments"):
        validator.validate(invalid_val, registry, budget)

    # 3. Duplicate step IDs (bypassing ExecutionPlan validator via model_construct)
    dup_plan = ExecutionPlan.model_construct(
        plan_id="p1",
        goal="test",
        steps=[
            PlanStep(id="dup", title="One", tool_name="spy_tool", arguments={"target": "a"}),
            PlanStep(id="dup", title="Two", tool_name="spy_tool", arguments={"target": "b"}),
        ],
    )
    with pytest.raises(PlanValidationError, match="Duplicate step id"):
        validator.validate(dup_plan, registry, budget)

    # 4. Missing dependency
    missing_dep = ExecutionPlan.model_construct(
        plan_id="p2",
        goal="test",
        steps=[
            PlanStep(
                id="s1",
                title="Missing dep",
                tool_name="spy_tool",
                arguments={"target": "a"},
                depends_on=["ghost"],
            )
        ],
    )
    with pytest.raises(PlanValidationError, match="unknown step"):
        validator.validate(missing_dep, registry, budget)

    # 5. Circular dependency
    cycle_plan = ExecutionPlan.model_construct(
        plan_id="p3",
        goal="test",
        steps=[
            PlanStep(
                id="a",
                title="A",
                tool_name="spy_tool",
                arguments={"target": "a"},
                depends_on=["b"],
            ),
            PlanStep(
                id="b",
                title="B",
                tool_name="spy_tool",
                arguments={"target": "b"},
                depends_on=["a"],
            ),
        ],
    )
    with pytest.raises(PlanValidationError, match="dependency cycle"):
        validator.validate(cycle_plan, registry, budget)

    # 6. Exceeds step budget
    too_many = ExecutionPlan(
        goal="test",
        steps=[
            PlanStep(id=f"s{i}", title=f"Step {i}", tool_name="spy_tool", arguments={"target": "a"})
            for i in range(5)
        ],
    )
    with pytest.raises(PlanValidationError, match="exceeds allowed maximum"):
        validator.validate(too_many, registry, budget)

    # Spy tool was never invoked during any invalid plan validation
    assert spy.calls == []


def test_state_machine_transitions_and_events() -> None:
    bus = EventBus()
    fsm = AgentStateMachine("run-fsm", bus)
    assert fsm.state == AgentState.IDLE

    fsm.transition(AgentState.GOAL_RECEIVED, reason="parsed")
    fsm.transition(AgentState.PLANNING, reason="planning")
    assert fsm.history == [
        (AgentState.IDLE, AgentState.GOAL_RECEIVED),
        (AgentState.GOAL_RECEIVED, AgentState.PLANNING),
    ]
    assert [e.event_type for e in bus.history] == [EventType.STATE_CHANGED, EventType.STATE_CHANGED]

    with pytest.raises(InvalidStateTransitionError):
        fsm.transition(AgentState.COMPLETED)


def test_fault_injector_parsing_default_disabled_and_counts() -> None:
    disabled = FaultInjector()
    assert disabled.enabled is False
    assert disabled.apply("github_metadata") is None

    spec = parse_fault_spec("github_metadata:timeout:2")
    assert spec.tool_name == "github_metadata"
    assert spec.failure_type == "timeout"
    assert spec.count == 2

    injector = FaultInjector.from_cli_specs(
        ["github_metadata:timeout:1", "repo_list_files:error:2"]
    )
    assert injector.enabled is True
    with pytest.raises(TimeoutError, match="Injected timeout"):
        injector.apply("github_metadata")
    # Exhausted after count=1
    assert injector.apply("github_metadata") is None

    r1 = injector.apply("repo_list_files")
    r2 = injector.apply("repo_list_files")
    assert r1 is not None and r1.success is False
    assert r2 is not None and r2.success is False
    assert injector.apply("repo_list_files") is None
