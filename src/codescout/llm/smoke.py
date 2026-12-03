"""Optional live LLM smoke-test command (planning + validation only; no tool execution)."""

from __future__ import annotations

import asyncio
import json
import sys

from codescout.agent.intake import parse_goal_intake
from codescout.agent.validator import PlanValidationError, PlanValidator
from codescout.config import Settings, get_settings
from codescout.llm.base import PlannerProvider
from codescout.llm.router import ProviderRouter, build_planner_from_settings
from codescout.llm.types import ProviderCallRecord, ProviderError, sanitize_error_detail
from codescout.models.agent import ExecutionBudget
from codescout.tools import ToolRegistry, register_phase2_tools


def _format_call_history(
    records: list[ProviderCallRecord],
    *,
    secrets: list[str],
) -> list[dict[str, object]]:
    history: list[dict[str, object]] = []
    for idx, rec in enumerate(records, start=1):
        history.append(
            {
                "attempt": idx,
                "provider": rec.provider,
                "model": rec.model,
                "operation": rec.operation,
                "success": rec.success,
                "is_fallback": rec.is_fallback,
                "failure_category": rec.failure_category.value if rec.failure_category else None,
                "error_message": (
                    sanitize_error_detail(rec.error_message, secrets=secrets)
                    if rec.error_message
                    else None
                ),
                "duration_ms": rec.duration_ms,
                "token_usage": rec.token_usage.model_dump() if rec.token_usage else None,
                "budget_calls_used": rec.budget_calls_used,
            }
        )
    return history


async def run_live_smoke(
    goal_text: str = "Review https://github.com/octocat/Hello-World for quality and security",
    *,
    settings: Settings | None = None,
    planner: PlannerProvider | None = None,
) -> int:
    """Execute one minimal planning request and print sanitized complete call history."""
    cfg = settings or get_settings()
    secrets = cfg.configured_secret_values()

    if planner is None:
        if cfg.llm_primary_provider == "fake":
            print("LLM_PRIMARY_PROVIDER=fake; configure gemini or groq for a live smoke test.")
            return 1

        has_gemini = bool(cfg.gemini_api_key and cfg.gemini_api_key.get_secret_value().strip())
        has_groq = bool(cfg.groq_api_key and cfg.groq_api_key.get_secret_value().strip())
        if cfg.llm_primary_provider == "gemini" and not has_gemini:
            print("GEMINI_API_KEY is not configured locally. Skipping live smoke test.")
            return 1
        if cfg.llm_primary_provider == "groq" and not has_groq:
            print("GROQ_API_KEY is not configured locally. Skipping live smoke test.")
            return 1

    registry = ToolRegistry()
    register_phase2_tools(registry, settings=cfg)
    active_planner = planner or build_planner_from_settings(cfg)
    intake = parse_goal_intake(goal_text)
    budget = ExecutionBudget()

    call_history: list[dict[str, object]] = []
    try:
        decision = await active_planner.create_plan(intake, registry.describe_all(), budget)
    except ProviderError as exc:
        if isinstance(active_planner, ProviderRouter):
            call_history = _format_call_history(active_planner.call_records, secrets=secrets)
        failure_summary: dict[str, object] = {
            "decision_kind": "error",
            "validation_result": "failed",
            "error_category": exc.category.value,
            "error": sanitize_error_detail(str(exc), secrets=secrets),
            "call_history": call_history,
        }
        print(json.dumps(failure_summary, indent=2))
        return 1

    if isinstance(active_planner, ProviderRouter):
        call_history = _format_call_history(active_planner.call_records, secrets=secrets)

    validation_result = "skipped (clarify)"
    step_count = 0
    if decision.kind == "plan" and decision.plan is not None:
        step_count = len(decision.plan.steps)
        try:
            PlanValidator().validate(decision.plan, registry, budget)
            validation_result = "valid"
        except PlanValidationError as exc:
            validation_result = f"invalid: {exc}"

    summary: dict[str, object] = {
        "decision_kind": decision.kind,
        "step_count": step_count,
        "validation_result": validation_result,
        "call_history": call_history,
    }
    if isinstance(active_planner, ProviderRouter) and active_planner.call_records:
        last = active_planner.call_records[-1]
        summary.update(
            {
                "provider": last.provider,
                "model": last.model,
                "latency_ms": last.duration_ms,
                "token_usage": last.token_usage.model_dump() if last.token_usage else None,
            }
        )
    print(json.dumps(summary, indent=2))
    return 0 if validation_result == "valid" else 1


def main() -> int:
    goal = " ".join(sys.argv[1:]).strip()
    if goal:
        return asyncio.run(run_live_smoke(goal))
    return asyncio.run(run_live_smoke())


if __name__ == "__main__":
    raise SystemExit(main())
