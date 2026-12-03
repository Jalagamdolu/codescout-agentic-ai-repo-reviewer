"""Google Gemini primary PlannerProvider implementation over HTTPX."""

from __future__ import annotations

from typing import Any

import httpx

from codescout.config import Settings
from codescout.llm.base import PlannerProvider
from codescout.llm.parsing import parse_planner_json
from codescout.llm.prompts import (
    build_initial_plan_prompt,
    build_json_repair_prompt,
    build_replan_prompt,
)
from codescout.llm.types import (
    LLMProviderConfig,
    ProviderError,
    TokenUsage,
    extract_sanitized_provider_error,
    validate_provider_base_url,
)
from codescout.models.agent import (
    ExecutionBudget,
    GoalIntake,
    PlannerDecision,
    ReplanContext,
)
from codescout.models.enums import ProviderFailureCategory

_GEMINI_REFUSAL_REASONS = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}
)


def _extract_gemini_usage(raw_usage: Any) -> TokenUsage | None:
    if not isinstance(raw_usage, dict):
        return None
    prompt = raw_usage.get("promptTokenCount")
    completion = raw_usage.get("candidatesTokenCount")
    total = raw_usage.get("totalTokenCount")
    if not any(isinstance(v, int) for v in (prompt, completion, total)):
        return None
    return TokenUsage(
        prompt_tokens=prompt if isinstance(prompt, int) else None,
        completion_tokens=completion if isinstance(completion, int) else None,
        total_tokens=total if isinstance(total, int) else None,
    )


class GeminiPlannerProvider(PlannerProvider):
    """Primary planner backed by Google Gemini `generateContent` REST API."""

    def __init__(
        self,
        config: LLMProviderConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        max_json_repairs: int = 1,
    ) -> None:
        self.config = config
        self.provider_name = config.provider_name
        self._transport = transport
        self._max_json_repairs = max_json_repairs

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> GeminiPlannerProvider:
        """Build a GeminiPlannerProvider from validated application Settings."""
        return cls(
            LLMProviderConfig(
                provider_name="gemini",
                model_name=settings.gemini_model,
                api_key=settings.gemini_api_key,
                base_url=settings.gemini_base_url,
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

    def _require_api_key(self) -> str:
        if self.config.api_key is None or not self.config.api_key.get_secret_value().strip():
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.CONFIGURATION,
                message="GEMINI_API_KEY is not configured",
                retryable=False,
                fallback_eligible=False,
            )
        return self.config.api_key.get_secret_value().strip()

    async def generate_raw(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> tuple[str, TokenUsage | None]:
        """Execute a single Gemini `generateContent` call and return `(text, token_usage)`."""
        api_key = self._require_api_key()
        base_url = validate_provider_base_url(
            self.config.provider_name,
            self.config.base_url,
            model_name=self.config.model_name,
        )
        url = f"{base_url}/models/{self.config.model_name}:generateContent"
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "User-Agent": "CodeScout/0.1.0",
        }
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": temperature,
            },
        }

        timeout = httpx.Timeout(self.config.timeout_seconds, connect=10.0)
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
                transport=self._transport,
            ) as client:
                response = await client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.TIMEOUT,
                message=f"Gemini request timed out after {self.config.timeout_seconds}s",
                retryable=True,
                fallback_eligible=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.NETWORK,
                message=f"Network error calling Gemini: {type(exc).__name__}",
                retryable=True,
                fallback_eligible=True,
            ) from exc

        status = response.status_code
        if status >= 400:
            detail = extract_sanitized_provider_error(response, secrets=(api_key,))
            suffix = f" — {detail}" if detail else ""
            if status in (401, 403):
                raise ProviderError(
                    provider=self.config.provider_name,
                    model=self.config.model_name,
                    category=ProviderFailureCategory.AUTH,
                    message=f"Gemini authentication failed (HTTP {status}){suffix}",
                    status_code=status,
                    retryable=False,
                    fallback_eligible=False,
                )
            if status == 429:
                raise ProviderError(
                    provider=self.config.provider_name,
                    model=self.config.model_name,
                    category=ProviderFailureCategory.RATE_LIMIT,
                    message=f"Gemini rate limit exceeded (HTTP 429){suffix}",
                    status_code=status,
                    retryable=True,
                    fallback_eligible=True,
                )
            if status >= 500:
                raise ProviderError(
                    provider=self.config.provider_name,
                    model=self.config.model_name,
                    category=ProviderFailureCategory.SERVER_ERROR,
                    message=f"Gemini server error (HTTP {status}){suffix}",
                    status_code=status,
                    retryable=True,
                    fallback_eligible=True,
                )
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.UNKNOWN,
                message=f"Gemini rejected request with HTTP {status}{suffix}",
                status_code=status,
                retryable=False,
                fallback_eligible=True,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.MALFORMED_JSON,
                message="Gemini HTTP body was not valid JSON",
                retryable=False,
                fallback_eligible=True,
            ) from exc

        if not isinstance(payload, dict):
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.MALFORMED_JSON,
                message="Gemini response JSON root must be an object",
                retryable=False,
                fallback_eligible=True,
            )

        token_usage = _extract_gemini_usage(payload.get("usageMetadata"))

        feedback = payload.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.REFUSAL,
                message=f"Gemini blocked prompt ({feedback.get('blockReason')})",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )

        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.EMPTY_RESPONSE,
                message="Gemini returned no candidates",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )

        first = candidates[0]
        if not isinstance(first, dict):
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.EMPTY_RESPONSE,
                message="Malformed candidate object in Gemini response",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )

        finish_reason = str(first.get("finishReason") or "").upper()
        if finish_reason in _GEMINI_REFUSAL_REASONS:
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.REFUSAL,
                message=f"Gemini refused completion ({finish_reason})",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )
        if finish_reason == "MAX_TOKENS":
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.MALFORMED_JSON,
                message="Gemini response was truncated (MAX_TOKENS)",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )

        content = first.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.EMPTY_RESPONSE,
                message="Gemini candidate missing content parts",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )

        text_chunks = [
            p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)
        ]
        combined = "".join(text_chunks).strip()
        if not combined:
            raise ProviderError(
                provider=self.config.provider_name,
                model=self.config.model_name,
                category=ProviderFailureCategory.EMPTY_RESPONSE,
                message="Gemini returned empty text parts",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )

        return combined, token_usage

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
