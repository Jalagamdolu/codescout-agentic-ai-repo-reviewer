"""Groq fallback PlannerProvider implementation using OpenAI-compatible HTTPX client."""

from __future__ import annotations

from typing import Any

import httpx

from codescout.config import Settings
from codescout.llm.base import PlannerProvider
from codescout.llm.openai_compatible import OpenAICompatibleClient
from codescout.llm.parsing import parse_planner_json
from codescout.llm.prompts import (
    build_initial_plan_prompt,
    build_json_repair_prompt,
    build_replan_prompt,
)
from codescout.llm.types import LLMProviderConfig, ProviderError, TokenUsage
from codescout.models.agent import (
    ExecutionBudget,
    GoalIntake,
    PlannerDecision,
    ReplanContext,
)
from codescout.models.enums import ProviderFailureCategory


class GroqPlannerProvider(PlannerProvider):
    """Fallback planner backed by Groq's OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        config: LLMProviderConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        max_json_repairs: int = 1,
    ) -> None:
        self.config = config
        self.provider_name = config.provider_name
        self._client = OpenAICompatibleClient(config, transport=transport)
        self._max_json_repairs = max_json_repairs

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> GroqPlannerProvider:
        """Build a GroqPlannerProvider from validated application Settings."""
        return cls(
            LLMProviderConfig(
                provider_name="groq",
                model_name=settings.groq_model,
                api_key=settings.groq_api_key,
                base_url=settings.groq_base_url,
                timeout_seconds=settings.llm_request_timeout_seconds,
                max_retries=settings.llm_max_retries,
            ),
            transport=transport,
            max_json_repairs=settings.llm_max_json_repairs,
        )

    def is_configured(self) -> bool:
        """Return True when a non-empty API key and model name are configured."""
        return bool(
            self.config.api_key is not None
            and self.config.api_key.get_secret_value().strip()
            and self.config.model_name.strip()
        )

    async def generate_raw(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> tuple[str, TokenUsage | None]:
        """Execute a single Groq chat completion request using `json_object` mode."""
        return await self._client.chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_format={"type": "json_object"},
            temperature=temperature,
        )

    async def _run_and_parse(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        goal: GoalIntake,
        completed_step_ids: list[str] | None = None,
    ) -> PlannerDecision:
        raw_text, usage = await self.generate_raw(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        try:
            return parse_planner_json(
                raw_text,
                goal,
                provider=self.config.provider_name,
                model=self.config.model_name,
                completed_step_ids=completed_step_ids,
                token_usage=usage,
            )
        except ProviderError as exc:
            if (
                exc.category == ProviderFailureCategory.MALFORMED_JSON
                and self._max_json_repairs > 0
            ):
                rep_sys, rep_usr = build_json_repair_prompt(raw_text, str(exc))
                repaired_text, rep_usage = await self.generate_raw(
                    system_prompt=rep_sys,
                    user_prompt=rep_usr,
                )
                return parse_planner_json(
                    repaired_text,
                    goal,
                    provider=self.config.provider_name,
                    model=self.config.model_name,
                    completed_step_ids=completed_step_ids,
                    token_usage=rep_usage,
                )
            raise

    async def create_plan(
        self,
        goal: GoalIntake,
        tool_descriptors: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        sys_prompt, usr_prompt = build_initial_plan_prompt(goal, tool_descriptors, budget)
        return await self._run_and_parse(
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            goal=goal,
        )

    async def replan(
        self,
        context: ReplanContext,
        tool_descriptors: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        sys_prompt, usr_prompt = build_replan_prompt(context, tool_descriptors, budget)
        return await self._run_and_parse(
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            goal=context.original_goal,
            completed_step_ids=sorted(context.completed_results.keys()),
        )
