"""Abstract planner provider contract for CodeScout (real or deterministic fake LLM)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from codescout.models.agent import (
    ExecutionBudget,
    GoalIntake,
    PlannerDecision,
    ReflectionContext,
    ReflectionDecision,
    ReplanContext,
)
from codescout.models.report import EvidenceBundle


class PlannerProviderError(RuntimeError):
    """Raised when a planner provider fails to return a valid planning decision."""


class PlannerProvider(ABC):
    """Interface implemented by both DeterministicFakePlanner and future LLM planners."""

    provider_name: str = "base"

    @abstractmethod
    async def create_plan(
        self,
        goal: GoalIntake,
        tool_descriptors: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        """Decompose a normalized review goal into a typed ExecutionPlan or clarification."""

    @abstractmethod
    async def replan(
        self,
        context: ReplanContext,
        tool_descriptors: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        """Produce a revised plan given failure context and remaining execution budget."""

    async def reflect(
        self,
        context: ReflectionContext,
        tool_descriptors: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> ReflectionDecision:
        """Perform bounded post-execution reflection (default: no additional steps)."""
        _ = (context, tool_descriptors, budget)
        return ReflectionDecision(needs_more_analysis=False, rationale="Reflection not requested.")

    async def synthesize_report(
        self,
        evidence: EvidenceBundle,
        budget: ExecutionBudget,
    ) -> str:
        """Optionally produce raw JSON synthesis text (override for LLM-backed providers)."""
        _ = (evidence, budget)
        raise PlannerProviderError(
            f"Provider '{self.provider_name}' does not support LLM report synthesis."
        )
