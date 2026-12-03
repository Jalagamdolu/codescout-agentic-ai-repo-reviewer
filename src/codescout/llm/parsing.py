"""Strict JSON extraction and Pydantic validation for LLM planner responses."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from codescout.llm.types import ProviderError, TokenUsage
from codescout.models.agent import GoalIntake, PlannerDecision, ReflectionDecision
from codescout.models.enums import (
    FailurePolicy,
    FindingSeverity,
    ProviderFailureCategory,
)
from codescout.models.plan import ExecutionPlan, PlanStep


class _LLMStepPayload(BaseModel):
    """Strict wire schema for an LLM-proposed plan step (forbids extra/execution fields)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    title: str = Field(..., min_length=1, max_length=200)
    purpose: str = ""
    tool_name: str = Field(..., min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    failure_policy: FailurePolicy = FailurePolicy.RETRY_AND_SKIP
    max_retries: int = Field(default=1, ge=0, le=3)
    timeout_seconds: int = Field(default=60, ge=1, le=300)
    fallback_tool: str | None = None
    fallback_arguments: dict[str, Any] | None = None
    critical: bool = False


class _LLMPlannerPayload(BaseModel):
    """Strict wire schema expected from real LLM providers."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["plan", "clarify"]
    clarification_question: str | None = None
    rationale: str = ""
    explanation: str = ""
    expected_output: str = ""
    steps: list[_LLMStepPayload] = Field(default_factory=list)


def _unwrap_single_fence(raw_text: str) -> str:
    """Strip an outer markdown code fence only when the entire payload is one fenced block."""
    stripped = raw_text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def parse_planner_json(
    raw_text: str,
    goal: GoalIntake,
    *,
    provider: str,
    model: str,
    completed_step_ids: list[str] | None = None,
    token_usage: TokenUsage | None = None,
) -> PlannerDecision:
    """Strictly parse and validate raw LLM text into a PlannerDecision."""
    cleaned = _unwrap_single_fence(raw_text)
    if not cleaned:
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.EMPTY_RESPONSE,
            message="Model returned an empty response",
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        )

    try:
        decoded = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.MALFORMED_JSON,
            message=f"Response is not valid JSON: {exc.msg}",
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        ) from exc

    if not isinstance(decoded, dict):
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.SCHEMA_VALIDATION,
            message="Planner JSON root must be an object",
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        )

    try:
        payload = _LLMPlannerPayload.model_validate(decoded)
    except ValidationError as exc:
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.SCHEMA_VALIDATION,
            message=f"Planner JSON failed schema validation ({exc.error_count()} error(s))",
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        ) from exc

    if payload.kind == "clarify":
        question = (payload.clarification_question or "").strip()
        if not question:
            raise ProviderError(
                provider=provider,
                model=model,
                category=ProviderFailureCategory.SCHEMA_VALIDATION,
                message="Clarify decision must include a non-empty 'clarification_question'",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )
        return PlannerDecision(
            kind="clarify",
            plan=None,
            clarification_question=question,
            rationale=payload.rationale,
        )

    if not payload.steps:
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.SCHEMA_VALIDATION,
            message="Plan decision must include at least one step",
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        )

    try:
        plan_steps = [PlanStep.model_validate(s.model_dump()) for s in payload.steps]
        plan = ExecutionPlan(
            goal=goal.raw_goal,
            repository_url=goal.repository_url,
            explanation=payload.explanation,
            expected_output=payload.expected_output,
            completed_step_ids=list(completed_step_ids or []),
            steps=plan_steps,
        )
    except ValidationError as exc:
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.SCHEMA_VALIDATION,
            message=f"Returned plan violated DAG constraints ({exc.error_count()} error(s))",
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        ) from exc

    return PlannerDecision(
        kind="plan",
        plan=plan,
        clarification_question=None,
        rationale=payload.rationale,
    )


class _LLMReflectionPayload(BaseModel):
    """Strict wire schema expected from an LLM reflection call."""

    model_config = ConfigDict(extra="forbid")

    needs_more_analysis: bool
    rationale: str = ""
    missing_areas: list[str] = Field(default_factory=list)
    additional_steps: list[_LLMStepPayload] = Field(default_factory=list)


class LLMSynthesisAnalysisItem(BaseModel):
    """Strict wire item for LLM finding explanation + impact."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str = Field(..., min_length=1, max_length=120)
    explanation: str = Field(..., min_length=1)
    impact: str = Field(..., min_length=1)


class LLMSynthesisRecommendationItem(BaseModel):
    """Strict wire item for an LLM-proposed recommendation."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1, max_length=200)
    action: str = Field(..., min_length=1)
    rationale: str = ""
    priority: FindingSeverity = FindingSeverity.MEDIUM
    finding_ids: list[str] = Field(default_factory=list)


class LLMSynthesisOutput(BaseModel):
    """Strict wire schema expected from an LLM report synthesis call."""

    model_config = ConfigDict(extra="forbid")

    executive_summary: str = Field(..., min_length=1)
    finding_analyses: list[LLMSynthesisAnalysisItem] = Field(default_factory=list)
    recommendations: list[LLMSynthesisRecommendationItem] = Field(default_factory=list)
    additional_limitations: list[str] = Field(default_factory=list)


def _decode_json_object(
    raw_text: str,
    *,
    provider: str,
    model: str,
    token_usage: TokenUsage | None,
) -> dict[str, Any]:
    cleaned = _unwrap_single_fence(raw_text)
    if not cleaned:
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.EMPTY_RESPONSE,
            message="Model returned an empty response",
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        )
    try:
        decoded = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.MALFORMED_JSON,
            message=f"Response is not valid JSON: {exc.msg}",
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        ) from exc
    if not isinstance(decoded, dict):
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.SCHEMA_VALIDATION,
            message="JSON root must be an object",
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        )
    return decoded


def parse_reflection_json(
    raw_text: str,
    *,
    max_additional_steps: int,
    provider: str,
    model: str,
    token_usage: TokenUsage | None = None,
) -> ReflectionDecision:
    """Strictly parse and validate bounded reflection JSON into a ReflectionDecision."""
    decoded = _decode_json_object(raw_text, provider=provider, model=model, token_usage=token_usage)
    try:
        payload = _LLMReflectionPayload.model_validate(decoded)
    except ValidationError as exc:
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.SCHEMA_VALIDATION,
            message=f"Reflection JSON failed schema validation ({exc.error_count()} error(s))",
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        ) from exc

    if not payload.needs_more_analysis or not payload.additional_steps:
        return ReflectionDecision(
            needs_more_analysis=False,
            rationale=payload.rationale,
            missing_areas=[a.strip() for a in payload.missing_areas if a.strip()],
            additional_steps=[],
        )

    if len(payload.additional_steps) > max_additional_steps:
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.SCHEMA_VALIDATION,
            message=(
                f"Reflection proposed {len(payload.additional_steps)} step(s), "
                f"exceeding bound of {max_additional_steps}"
            ),
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        )

    steps = [PlanStep.model_validate(s.model_dump()) for s in payload.additional_steps]
    return ReflectionDecision(
        needs_more_analysis=True,
        rationale=payload.rationale,
        missing_areas=[a.strip() for a in payload.missing_areas if a.strip()],
        additional_steps=steps,
    )


def parse_synthesis_json(
    raw_text: str,
    *,
    provider: str,
    model: str,
    token_usage: TokenUsage | None = None,
) -> LLMSynthesisOutput:
    """Strictly parse LLM report synthesis JSON before evidence-grounding validation."""
    decoded = _decode_json_object(raw_text, provider=provider, model=model, token_usage=token_usage)
    try:
        parsed = LLMSynthesisOutput.model_validate(decoded)
    except ValidationError as exc:
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.SCHEMA_VALIDATION,
            message=f"Synthesis JSON failed schema validation ({exc.error_count()} error(s))",
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        ) from exc

    if not parsed.executive_summary.strip():
        raise ProviderError(
            provider=provider,
            model=model,
            category=ProviderFailureCategory.SCHEMA_VALIDATION,
            message="Synthesis executive_summary must be non-empty",
            retryable=False,
            fallback_eligible=True,
            token_usage=token_usage,
        )
    return parsed
