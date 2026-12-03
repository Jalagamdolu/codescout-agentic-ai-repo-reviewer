"""Typed Phase 3 agent intake, budget, planner, and execution trace models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from codescout.models.enums import AgentState, ReviewScope, StepStatus
from codescout.models.plan import ExecutionPlan, PlanStep
from codescout.models.report import Finding, ReviewReport
from codescout.models.tool import ToolResult


class GoalIntake(BaseModel):
    """Normalized natural-language review goal passed to the planner."""

    raw_goal: str = Field(..., min_length=1)
    normalized_goal: str = Field(..., min_length=1)
    repository_url: str | None = None
    target_ref: str | None = None
    scopes: list[ReviewScope] = Field(default_factory=lambda: [ReviewScope.FULL])
    is_ambiguous: bool = False
    clarification_reason: str | None = None


class ExecutionBudget(BaseModel):
    """Hard resource limits enforced across a single agent run.

    `max_retries_per_step` specifies additional retries after the initial attempt
    (max_retries_per_step=3 allows up to 4 total attempts per step).
    """

    max_executed_steps: int = Field(default=25, ge=1, le=100)
    max_replans: int = Field(default=2, ge=0, le=10)
    max_planner_calls: int = Field(default=10, ge=1, le=50)
    max_run_seconds: float = Field(default=300.0, gt=0.0, le=3600.0)
    max_retries_per_step: int = Field(default=3, ge=0, le=5)
    max_plan_steps: int = Field(default=12, ge=1, le=50)
    max_reflection_cycles: int = Field(default=1, ge=0, le=3)
    max_reflection_steps: int = Field(default=4, ge=0, le=8)
    max_archive_bytes: int | None = Field(default=None, ge=1024)
    max_files: int | None = Field(default=None, ge=1)


class BudgetUsage(BaseModel):
    """Live counters tracking resource consumption within an ExecutionBudget."""

    executed_steps: int = Field(default=0, ge=0)
    replans_used: int = Field(default=0, ge=0)
    planner_calls: int = Field(default=0, ge=0)
    reflection_cycles_used: int = Field(default=0, ge=0)
    reflection_steps_added: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)


class StepAttemptRecord(BaseModel):
    """Audit record for a single tool invocation attempt."""

    attempt_number: int = Field(..., ge=1)
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool
    error: str | None = None
    error_type: str | None = None
    duration_ms: float = Field(default=0.0, ge=0.0)
    used_fallback: bool = False


class StepExecutionRecord(BaseModel):
    """Aggregated execution record for a DAG step across attempts."""

    step_id: str
    tool_name: str
    status: StepStatus
    attempts: list[StepAttemptRecord] = Field(default_factory=list)
    result: ToolResult | None = None
    total_duration_ms: float = Field(default=0.0, ge=0.0)


class ReplanContext(BaseModel):
    """Structured context sent to the planner when requesting a revised plan."""

    original_goal: GoalIntake
    failed_step: PlanStep
    error: str
    error_type: str
    completed_results: dict[str, ToolResult] = Field(default_factory=dict)
    remaining_step_budget: int = Field(..., ge=0)
    remaining_replans: int = Field(..., ge=0)
    attempt_number: int = Field(..., ge=1)


class ReflectionContext(BaseModel):
    """Bounded context sent to the planner to identify missing analysis steps."""

    original_goal: GoalIntake
    completed_results: dict[str, ToolResult] = Field(default_factory=dict)
    failed_steps: dict[str, str] = Field(default_factory=dict)
    repository_summary: dict[str, Any] = Field(default_factory=dict)
    remaining_step_budget: int = Field(..., ge=0)
    max_additional_steps: int = Field(default=4, ge=0, le=8)


class ReflectionDecision(BaseModel):
    """Bounded reflection output proposing at most 4 verified additional steps."""

    needs_more_analysis: bool = False
    rationale: str = ""
    missing_areas: list[str] = Field(default_factory=list)
    additional_steps: list[PlanStep] = Field(default_factory=list)


class PlannerDecision(BaseModel):
    """Typed output produced by any PlannerProvider (fake or real LLM)."""

    kind: Literal["plan", "clarify"]
    plan: ExecutionPlan | None = None
    clarification_question: str | None = None
    rationale: str = ""


class AgentRunResult(BaseModel):
    """Complete result returned by AgentOrchestrator.run()."""

    run_id: str
    goal_intake: GoalIntake
    final_state: AgentState
    plan: ExecutionPlan | None = None
    step_records: dict[str, StepExecutionRecord] = Field(default_factory=dict)
    findings: list[Finding] = Field(default_factory=list)
    report: ReviewReport | None = None
    markdown_report: str | None = None
    budget_usage: BudgetUsage = Field(default_factory=BudgetUsage)
    provider_calls: list[dict[str, Any]] = Field(default_factory=list)
    clarification_question: str | None = None
    clarification_answer: str | None = None
    paused_step_id: str | None = None
    pending_question_id: str | None = None
    assumptions: list[str] = Field(default_factory=list)
    error: str | None = None
    duration_ms: float = Field(default=0.0, ge=0.0)
