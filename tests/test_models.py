"""Tests for Phase 1 Pydantic v2 DAG, event, and report models."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from codescout.models import (
    AgentEvent,
    AgentState,
    EventType,
    ExecutionPlan,
    Finding,
    FindingCategory,
    FindingSeverity,
    PlanStep,
    ReviewMetrics,
    ReviewReport,
    StepExecutionSummary,
    StepStatus,
)


def test_execution_plan_topological_order() -> None:
    plan = ExecutionPlan(
        goal="Review repository security and quality",
        repository_url="https://github.com/example/repo",
        steps=[
            PlanStep(
                id="analyze-bandit",
                title="Run Bandit security scan",
                tool_name="bandit",
                depends_on=["fetch-repo"],
            ),
            PlanStep(
                id="fetch-repo",
                title="Fetch target repository",
                tool_name="github_fetch",
                critical=True,
            ),
            PlanStep(
                id="analyze-ruff",
                title="Run Ruff lint scan",
                tool_name="ruff",
                depends_on=["fetch-repo"],
            ),
        ],
    )

    ordered_ids = [step.id for step in plan.topological_order()]
    assert ordered_ids[0] == "fetch-repo"
    assert set(ordered_ids[1:]) == {"analyze-bandit", "analyze-ruff"}
    assert plan.get_step("fetch-repo") is not None
    assert plan.get_step("missing") is None


@pytest.mark.parametrize(
    ("steps", "expected_msg"),
    [
        (
            [
                PlanStep(id="dup", title="First", tool_name="t1"),
                PlanStep(id="dup", title="Second", tool_name="t2"),
            ],
            "Duplicate step id",
        ),
        (
            [PlanStep(id="s1", title="Self", tool_name="t1", depends_on=["s1"])],
            "cannot depend on itself",
        ),
        (
            [PlanStep(id="s1", title="Missing dep", tool_name="t1", depends_on=["nope"])],
            "unknown step",
        ),
        (
            [
                PlanStep(id="a", title="A", tool_name="t1", depends_on=["b"]),
                PlanStep(id="b", title="B", tool_name="t2", depends_on=["a"]),
            ],
            "dependency cycle",
        ),
    ],
)
def test_execution_plan_rejects_invalid_dags(steps: list[PlanStep], expected_msg: str) -> None:
    with pytest.raises(ValidationError, match=expected_msg):
        ExecutionPlan(goal="Invalid plan", steps=steps)


def test_agent_event_to_sse_frame() -> None:
    event = AgentEvent(
        event_type=EventType.STATE_CHANGED,
        run_id="run-42",
        state=AgentState.PLANNING,
        message="Generating execution DAG",
        payload={"step_count": 3},
    )
    frame = event.to_sse_frame()
    assert f"id: {event.event_id}\n" in frame
    assert "event: state_changed\n" in frame
    assert frame.endswith("\n\n")

    data_line = next(line for line in frame.splitlines() if line.startswith("data: "))
    parsed = json.loads(data_line.removeprefix("data: "))
    assert parsed["run_id"] == "run-42"
    assert parsed["state"] == "planning"
    assert parsed["sequence"] == 0
    assert parsed["schema_version"] == "1.0"
    assert parsed["payload"] == {"step_count": 3}


def test_review_report_metrics_and_serialization() -> None:
    findings = [
        Finding(
            title="Hardcoded password",
            description="Potential secret detected",
            severity=FindingSeverity.HIGH,
            category=FindingCategory.SECURITY,
            tool="bandit",
            file_path="app/auth.py",
            line=14,
        ),
        Finding(
            title="Unused import",
            description="F401 unused import",
            severity=FindingSeverity.LOW,
            category=FindingCategory.QUALITY,
            tool="ruff",
            file_path="app/main.py",
            line=2,
        ),
    ]
    metrics = ReviewMetrics.from_findings(findings)
    assert metrics.total_findings == 2
    assert metrics.by_severity == {FindingSeverity.HIGH: 1, FindingSeverity.LOW: 1}
    assert metrics.by_category == {FindingCategory.SECURITY: 1, FindingCategory.QUALITY: 1}

    report = ReviewReport(
        run_id="run-99",
        goal="Audit repo",
        status=AgentState.COMPLETED,
        executive_summary="Completed with 2 findings.",
        findings=findings,
        step_summaries=[
            StepExecutionSummary(
                step_id="s1",
                tool_name="bandit",
                status=StepStatus.SUCCEEDED,
                attempts=1,
                duration_ms=42.5,
            )
        ],
        metrics=metrics,
    )
    restored = ReviewReport.model_validate_json(report.model_dump_json())
    assert restored.run_id == "run-99"
    assert restored.metrics.total_findings == 2
