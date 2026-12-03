"""Typed DAG planning models for CodeScout."""

from __future__ import annotations

from collections import deque
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from codescout.models.enums import FailurePolicy, StepStatus


class PlanStep(BaseModel):
    """A single node in the agent's typed execution DAG.

    `max_retries` denotes additional retry attempts allowed after the initial
    attempt (e.g., `max_retries=2` permits up to 3 total attempts).
    """

    id: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    title: str = Field(..., min_length=1, max_length=200)
    purpose: str = ""
    tool_name: str = Field(..., min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    status: StepStatus = StepStatus.PENDING
    failure_policy: FailurePolicy = FailurePolicy.RETRY_AND_SKIP
    max_retries: int = Field(default=1, ge=0, le=5)
    retry_count: int = Field(default=0, ge=0)
    timeout_seconds: int = Field(default=60, ge=1, le=300)
    fallback_tool: str | None = None
    fallback_arguments: dict[str, Any] | None = None
    critical: bool = False
    error: str | None = None


class ExecutionPlan(BaseModel):
    """Directed acyclic graph of steps decomposing a review goal."""

    plan_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    goal: str = Field(..., min_length=1)
    repository_url: str | None = None
    explanation: str = ""
    expected_output: str = ""
    validation_status: Literal["pending", "valid", "invalid"] = "pending"
    validation_errors: list[str] = Field(default_factory=list)
    completed_step_ids: list[str] = Field(default_factory=list)
    steps: list[PlanStep] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _validate_dag(self) -> ExecutionPlan:
        """Verify unique step IDs, valid dependency references, and acyclicity."""
        seen_ids: set[str] = set()
        for step in self.steps:
            if step.id in seen_ids:
                raise ValueError(f"Duplicate step id detected: '{step.id}'")
            seen_ids.add(step.id)

        prior_completed = set(self.completed_step_ids)
        indegree: dict[str, int] = {step.id: 0 for step in self.steps}
        dependents: dict[str, list[str]] = {step.id: [] for step in self.steps}

        for step in self.steps:
            for dep in step.depends_on:
                if dep == step.id:
                    raise ValueError(f"Step '{step.id}' cannot depend on itself")
                if dep in seen_ids:
                    indegree[step.id] += 1
                    dependents[dep].append(step.id)
                elif dep not in prior_completed:
                    raise ValueError(f"Step '{step.id}' depends on unknown step '{dep}'")

        # Kahn's algorithm confirms the dependency graph has no cycles.
        queue: deque[str] = deque(sid for sid, deg in indegree.items() if deg == 0)
        visited = 0
        while queue:
            current = queue.popleft()
            visited += 1
            for nxt in dependents[current]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)

        if visited != len(self.steps):
            raise ValueError("ExecutionPlan contains a dependency cycle")

        return self

    def topological_order(self) -> list[PlanStep]:
        """Return steps sorted in deterministic topological execution order."""
        by_id = {step.id: step for step in self.steps}
        indegree = {step.id: 0 for step in self.steps}
        dependents: dict[str, list[str]] = {step.id: [] for step in self.steps}
        for step in self.steps:
            for dep in step.depends_on:
                if dep in by_id:
                    indegree[step.id] += 1
                    dependents[dep].append(step.id)

        queue: deque[str] = deque(step.id for step in self.steps if indegree[step.id] == 0)
        ordered: list[PlanStep] = []
        while queue:
            current = queue.popleft()
            ordered.append(by_id[current])
            for nxt in dependents[current]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        return ordered

    def get_step(self, step_id: str) -> PlanStep | None:
        """Return a step by ID, or None if not present."""
        for step in self.steps:
            if step.id == step_id:
                return step
        return None
