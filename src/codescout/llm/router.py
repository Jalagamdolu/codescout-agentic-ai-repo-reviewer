"""Provider routing, fallback policy, bounded JSON repair, and observability."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Literal, Protocol, TypeVar

import httpx

from codescout.config import Settings
from codescout.events.bus import EventBus
from codescout.llm.base import PlannerProvider
from codescout.llm.fake_planner import DeterministicFakePlanner
from codescout.llm.gemini import GeminiPlannerProvider
from codescout.llm.groq import GroqPlannerProvider
from codescout.llm.parsing import (
    parse_planner_json,
    parse_reflection_json,
    parse_synthesis_json,
)
from codescout.llm.prompts import (
    build_initial_plan_prompt,
    build_json_repair_prompt,
    build_reflection_prompt,
    build_replan_prompt,
    build_synthesis_prompt,
)
from codescout.llm.types import (
    APPROVED_GEMINI_BASE_URL,
    APPROVED_GROQ_BASE_URL,
    LLMProviderConfig,
    ProviderCallRecord,
    ProviderError,
    TokenUsage,
    VisitorCredentials,
    sanitize_error_detail,
    validate_provider_base_url,
)
from codescout.logging import get_logger
from codescout.models.agent import (
    BudgetUsage,
    ExecutionBudget,
    GoalIntake,
    PlannerDecision,
    ReflectionContext,
    ReflectionDecision,
    ReplanContext,
)
from codescout.models.enums import EventType, ProviderFailureCategory
from codescout.models.events import AgentEvent
from codescout.models.report import EvidenceBundle

_T = TypeVar("_T")

logger = get_logger("llm.router")


class RawJSONProvider(Protocol):
    """Protocol implemented by HTTP-backed providers managed by ProviderRouter."""

    config: LLMProviderConfig
    provider_name: str

    def is_configured(self) -> bool: ...

    async def generate_raw(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> tuple[str, TokenUsage | None]: ...


class ProviderRouter(PlannerProvider):
    """Routes planning calls from primary to fallback while enforcing call budgets."""

    def __init__(
        self,
        *,
        primary: RawJSONProvider,
        fallback: RawJSONProvider | None = None,
        max_json_repairs: int = 1,
        event_bus: EventBus | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._max_json_repairs = max_json_repairs
        self._event_bus = event_bus
        self._run_id = "router"
        self._bound_usage: BudgetUsage | None = None
        self._call_records: list[ProviderCallRecord] = []
        self.provider_name = f"router({primary.provider_name})"

    @property
    def call_records(self) -> list[ProviderCallRecord]:
        """Return safe observability metadata for all recorded provider calls."""
        return list(self._call_records)

    def bind_run(
        self,
        *,
        run_id: str,
        usage: BudgetUsage,
        event_bus: EventBus | None = None,
    ) -> None:
        """Bind an orchestrator run's BudgetUsage and EventBus for exact call accounting."""
        self._run_id = run_id
        self._bound_usage = usage
        self._call_records.clear()
        if event_bus is not None:
            self._event_bus = event_bus

    def _emit(
        self,
        event_type: EventType,
        *,
        message: str,
        payload: dict[str, Any],
    ) -> None:
        if self._event_bus is None or self._event_bus.closed:
            return
        self._event_bus.publish(
            AgentEvent(
                event_type=event_type,
                run_id=self._run_id,
                message=message,
                payload=payload,
            )
        )

    def _record_call(self, record: ProviderCallRecord) -> None:
        self._call_records.append(record)
        logger.info(
            "Provider call %s/%s op=%s success=%s duration_ms=%.1f calls=%d%s",
            record.provider,
            record.model,
            record.operation,
            record.success,
            record.duration_ms,
            record.budget_calls_used,
            f" category={record.failure_category.value}" if record.failure_category else "",
            extra={"run_id": self._run_id},
        )
        status_label = "ok" if record.success else "failed"
        self._emit(
            EventType.PROVIDER_CALL,
            message=f"{record.provider}/{record.model} {record.operation} ({status_label})",
            payload=record.model_dump(mode="json"),
        )

    def _consume_budget(
        self, usage: BudgetUsage, budget: ExecutionBudget, provider: RawJSONProvider
    ) -> None:
        if usage.planner_calls >= budget.max_planner_calls:
            raise ProviderError(
                provider=provider.config.provider_name,
                model=provider.config.model_name,
                category=ProviderFailureCategory.CONFIGURATION,
                message=f"Planner call budget exhausted ({budget.max_planner_calls})",
                retryable=False,
                fallback_eligible=False,
            )
        usage.planner_calls += 1

    @staticmethod
    def _provider_secrets(provider: RawJSONProvider) -> tuple[str, ...]:
        key = provider.config.api_key
        if key is None:
            return ()
        raw = key.get_secret_value().strip()
        return (raw,) if raw else ()

    async def _attempt_provider(
        self,
        provider: RawJSONProvider,
        *,
        system_prompt: str,
        user_prompt: str,
        parse_fn: Callable[[str, str, str, TokenUsage | None], _T],
        operation: Literal["plan", "replan", "reflect", "synthesize"],
        is_fallback: bool,
        usage: BudgetUsage,
        budget: ExecutionBudget,
    ) -> _T:
        if not provider.is_configured():
            raise ProviderError(
                provider=provider.config.provider_name,
                model=provider.config.model_name,
                category=ProviderFailureCategory.CONFIGURATION,
                message=f"Provider '{provider.config.provider_name}' API key is not configured",
                retryable=False,
                fallback_eligible=False,
            )

        max_attempts = 1 + provider.config.max_retries
        last_error: ProviderError | None = None

        for attempt_idx in range(1, max_attempts + 1):
            self._consume_budget(usage, budget, provider)
            started = time.perf_counter()
            raw_text = ""
            token_usage: TokenUsage | None = None
            try:
                raw_text, token_usage = await provider.generate_raw(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
                decision = parse_fn(
                    raw_text,
                    provider.config.provider_name,
                    provider.config.model_name,
                    token_usage,
                )
                duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
                self._record_call(
                    ProviderCallRecord(
                        provider=provider.config.provider_name,
                        model=provider.config.model_name,
                        operation=operation,
                        duration_ms=duration_ms,
                        success=True,
                        token_usage=token_usage,
                        is_fallback=is_fallback,
                        budget_calls_used=usage.planner_calls,
                    )
                )
                return decision
            except ProviderError as exc:
                provider_secrets = self._provider_secrets(provider)
                safe_msg = sanitize_error_detail(str(exc), secrets=provider_secrets)
                duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
                self._record_call(
                    ProviderCallRecord(
                        provider=provider.config.provider_name,
                        model=provider.config.model_name,
                        operation=operation,
                        duration_ms=duration_ms,
                        success=False,
                        failure_category=exc.category,
                        error_message=safe_msg,
                        token_usage=exc.token_usage or token_usage,
                        is_fallback=is_fallback,
                        budget_calls_used=usage.planner_calls,
                    )
                )
                last_error = exc

                # Bounded JSON repair attempt if malformed JSON and budget remains.
                if (
                    exc.category == ProviderFailureCategory.MALFORMED_JSON
                    and self._max_json_repairs > 0
                    and raw_text
                    and usage.planner_calls < budget.max_planner_calls
                ):
                    rep_sys, rep_usr = build_json_repair_prompt(raw_text, safe_msg)
                    self._consume_budget(usage, budget, provider)
                    rep_started = time.perf_counter()
                    rep_usage: TokenUsage | None = None
                    try:
                        rep_raw, rep_usage = await provider.generate_raw(
                            system_prompt=rep_sys,
                            user_prompt=rep_usr,
                        )
                        repaired = parse_fn(
                            rep_raw,
                            provider.config.provider_name,
                            provider.config.model_name,
                            rep_usage,
                        )
                        rep_ms = round((time.perf_counter() - rep_started) * 1000.0, 3)
                        self._record_call(
                            ProviderCallRecord(
                                provider=provider.config.provider_name,
                                model=provider.config.model_name,
                                operation="repair",
                                duration_ms=rep_ms,
                                success=True,
                                token_usage=rep_usage,
                                is_fallback=is_fallback,
                                budget_calls_used=usage.planner_calls,
                            )
                        )
                        return repaired
                    except ProviderError as rep_exc:
                        safe_rep_msg = sanitize_error_detail(str(rep_exc), secrets=provider_secrets)
                        rep_ms = round((time.perf_counter() - rep_started) * 1000.0, 3)
                        self._record_call(
                            ProviderCallRecord(
                                provider=provider.config.provider_name,
                                model=provider.config.model_name,
                                operation="repair",
                                duration_ms=rep_ms,
                                success=False,
                                failure_category=rep_exc.category,
                                error_message=safe_rep_msg,
                                token_usage=rep_exc.token_usage or rep_usage,
                                is_fallback=is_fallback,
                                budget_calls_used=usage.planner_calls,
                            )
                        )
                        last_error = rep_exc
                        break

                if not exc.retryable or attempt_idx >= max_attempts:
                    break

        assert last_error is not None
        raise last_error

    async def _route(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        parse_fn: Callable[[str, str, str, TokenUsage | None], _T],
        operation: Literal["plan", "replan", "reflect", "synthesize"],
        budget: ExecutionBudget,
    ) -> _T:
        usage = self._bound_usage if self._bound_usage is not None else BudgetUsage()
        try:
            return await self._attempt_provider(
                self._primary,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                parse_fn=parse_fn,
                operation=operation,
                is_fallback=False,
                usage=usage,
                budget=budget,
            )
        except ProviderError as primary_err:
            if (
                not primary_err.fallback_eligible
                or self._fallback is None
                or not self._fallback.is_configured()
                or usage.planner_calls >= budget.max_planner_calls
            ):
                raise

            self._emit(
                EventType.PROVIDER_FALLBACK,
                message=(
                    f"Falling back from {self._primary.provider_name} "
                    f"to {self._fallback.provider_name} ({primary_err.category.value})"
                ),
                payload={
                    "from_provider": self._primary.provider_name,
                    "to_provider": self._fallback.provider_name,
                    "reason_category": primary_err.category.value,
                },
            )
            try:
                return await self._attempt_provider(
                    self._fallback,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    parse_fn=parse_fn,
                    operation=operation,
                    is_fallback=True,
                    usage=usage,
                    budget=budget,
                )
            except ProviderError as fallback_err:
                raise ProviderError(
                    provider=f"{self._primary.provider_name}->{self._fallback.provider_name}",
                    model=f"{self._primary.config.model_name}/{self._fallback.config.model_name}",
                    category=fallback_err.category,
                    message=(
                        f"Primary failed ({primary_err.category.value}); "
                        f"fallback failed: {fallback_err}"
                    ),
                    status_code=fallback_err.status_code,
                    retryable=False,
                    fallback_eligible=False,
                ) from fallback_err

    async def create_plan(
        self,
        goal: GoalIntake,
        tool_descriptors: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        sys_prompt, usr_prompt = build_initial_plan_prompt(goal, tool_descriptors, budget)
        return await self._route(
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            parse_fn=lambda raw, prov, mod, tok: parse_planner_json(
                raw, goal, provider=prov, model=mod, completed_step_ids=None, token_usage=tok
            ),
            operation="plan",
            budget=budget,
        )

    async def replan(
        self,
        context: ReplanContext,
        tool_descriptors: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        sys_prompt, usr_prompt = build_replan_prompt(context, tool_descriptors, budget)
        completed_ids = sorted(context.completed_results.keys())
        return await self._route(
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            parse_fn=lambda raw, prov, mod, tok: parse_planner_json(
                raw,
                context.original_goal,
                provider=prov,
                model=mod,
                completed_step_ids=completed_ids,
                token_usage=tok,
            ),
            operation="replan",
            budget=budget,
        )

    async def reflect(
        self,
        context: ReflectionContext,
        tool_descriptors: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> ReflectionDecision:
        """Perform bounded LLM reflection identifying missing analysis steps."""
        max_steps = min(
            context.max_additional_steps,
            budget.max_reflection_steps,
            context.remaining_step_budget,
        )
        if max_steps <= 0:
            return ReflectionDecision(
                needs_more_analysis=False,
                rationale="No remaining reflection step budget.",
            )
        sys_prompt, usr_prompt = build_reflection_prompt(context, tool_descriptors, budget)
        return await self._route(
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            parse_fn=lambda raw, prov, mod, tok: parse_reflection_json(
                raw,
                max_additional_steps=max_steps,
                provider=prov,
                model=mod,
                token_usage=tok,
            ),
            operation="reflect",
            budget=budget,
        )

    async def synthesize_report(
        self,
        evidence: EvidenceBundle,
        budget: ExecutionBudget,
    ) -> str:
        """Request validated JSON synthesis narrative from routed LLM providers."""
        sys_prompt, usr_prompt = build_synthesis_prompt(evidence)
        parsed = await self._route(
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            parse_fn=lambda raw, prov, mod, tok: parse_synthesis_json(
                raw,
                provider=prov,
                model=mod,
                token_usage=tok,
            ),
            operation="synthesize",
            budget=budget,
        )
        return parsed.model_dump_json()


def build_planner_from_settings(
    settings: Settings,
    *,
    event_bus: EventBus | None = None,
    gemini_transport: httpx.AsyncBaseTransport | None = None,
    groq_transport: httpx.AsyncBaseTransport | None = None,
    visitor_credentials: VisitorCredentials | None = None,
) -> PlannerProvider:
    """Instantiate a run-scoped PlannerProvider with optional ephemeral BYOK keys."""
    if visitor_credentials is not None and visitor_credentials.has_any_key():
        # Visitor BYOK runs strictly use approved provider endpoints and isolate credentials
        # to the run (never persisting keys or falling back onto host credentials).
        gemini_byok: GeminiPlannerProvider | None = None
        groq_byok: GroqPlannerProvider | None = None
        if visitor_credentials.gemini_api_key is not None:
            gemini_byok = GeminiPlannerProvider(
                LLMProviderConfig(
                    provider_name="gemini",
                    model_name=settings.gemini_model,
                    api_key=visitor_credentials.gemini_api_key,
                    base_url=APPROVED_GEMINI_BASE_URL,
                    timeout_seconds=settings.llm_request_timeout_seconds,
                    max_retries=settings.llm_max_retries,
                ),
                transport=gemini_transport,
                max_json_repairs=settings.llm_max_json_repairs,
            )
        if visitor_credentials.groq_api_key is not None:
            groq_byok = GroqPlannerProvider(
                LLMProviderConfig(
                    provider_name="groq",
                    model_name=settings.groq_model,
                    api_key=visitor_credentials.groq_api_key,
                    base_url=APPROVED_GROQ_BASE_URL,
                    timeout_seconds=settings.llm_request_timeout_seconds,
                    max_retries=settings.llm_max_retries,
                ),
                transport=groq_transport,
                max_json_repairs=settings.llm_max_json_repairs,
            )

        if (
            settings.llm_primary_provider == "groq" and groq_byok is not None
        ) or gemini_byok is None:
            assert groq_byok is not None
            return ProviderRouter(
                primary=groq_byok,
                fallback=gemini_byok,
                max_json_repairs=settings.llm_max_json_repairs,
                event_bus=event_bus,
            )

        return ProviderRouter(
            primary=gemini_byok,
            fallback=groq_byok,
            max_json_repairs=settings.llm_max_json_repairs,
            event_bus=event_bus,
        )

    if settings.llm_primary_provider == "fake":
        return DeterministicFakePlanner()

    validate_provider_base_url("gemini", settings.gemini_base_url, model_name=settings.gemini_model)
    validate_provider_base_url("groq", settings.groq_base_url, model_name=settings.groq_model)

    gemini = GeminiPlannerProvider.from_settings(settings, transport=gemini_transport)
    groq = GroqPlannerProvider.from_settings(settings, transport=groq_transport)

    if settings.llm_primary_provider == "groq":
        return ProviderRouter(
            primary=groq,
            fallback=gemini if gemini.is_configured() else None,
            max_json_repairs=settings.llm_max_json_repairs,
            event_bus=event_bus,
        )

    return ProviderRouter(
        primary=gemini,
        fallback=groq if groq.is_configured() else None,
        max_json_repairs=settings.llm_max_json_repairs,
        event_bus=event_bus,
    )
