"""Dependency-aware DAG plan executor with retry and fallback handling."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from codescout.agent.fault_injection import FaultInjector
from codescout.agent.user_input import UserInputResolution
from codescout.events.bus import EventBus
from codescout.logging import get_logger
from codescout.models.agent import (
    BudgetUsage,
    ExecutionBudget,
    StepAttemptRecord,
    StepExecutionRecord,
)
from codescout.models.enums import AgentState, EventType, FailurePolicy, StepStatus
from codescout.models.events import AgentEvent
from codescout.models.plan import ExecutionPlan, PlanStep
from codescout.models.tool import ToolExecutionContext, ToolResult
from codescout.tools.base import ToolExecutionError
from codescout.tools.registry import ToolRegistry

logger = get_logger("agent.executor")


@dataclass(slots=True)
class ExecutionOutcome:
    """Result of executing a single validated ExecutionPlan."""

    status: Literal[
        "completed",
        "partial",
        "replan_needed",
        "aborted",
        "budget_exhausted",
        "paused",
    ]
    workspace_path: str | None = None
    failed_step: PlanStep | None = None
    paused_step: PlanStep | None = None
    pause_request: dict[str, Any] | None = None
    error: str | None = None
    error_type: str | None = None


class PlanExecutor:
    """Executes validated DAG plans sequentially in deterministic topological order."""

    def __init__(
        self,
        registry: ToolRegistry,
        event_bus: EventBus,
        *,
        fault_injector: FaultInjector | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._registry = registry
        self._event_bus = event_bus
        self._fault_injector = fault_injector or FaultInjector(enabled=False)
        self._clock = clock

    async def _invoke_tool(
        self,
        run_id: str,
        step_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        timeout_seconds: float,
        context: ToolExecutionContext,
    ) -> tuple[ToolResult, str | None]:
        """Invoke a registered tool (or active injected fault) and normalize failures."""
        started = time.perf_counter()
        try:
            injected = self._fault_injector.apply(tool_name)
            if injected is not None:
                return injected, "InjectedError"

            tool = self._registry.get(tool_name)
            result = await asyncio.wait_for(
                tool.safe_execute(arguments, context),
                timeout=float(timeout_seconds),
            )
            error_type = None if result.success else "ToolError"
            return result, error_type
        except TimeoutError:
            elapsed = round((time.perf_counter() - started) * 1000.0, 3)
            return (
                ToolResult(
                    tool_name=tool_name,
                    success=False,
                    summary=f"Step '{step_id}' timed out",
                    error=f"Tool '{tool_name}' timed out after {timeout_seconds}s",
                    duration_ms=elapsed,
                ),
                "TimeoutError",
            )
        except ToolExecutionError as exc:
            elapsed = round((time.perf_counter() - started) * 1000.0, 3)
            return (
                ToolResult(
                    tool_name=tool_name,
                    success=False,
                    summary=f"Tool '{tool_name}' failed",
                    error=str(exc),
                    duration_ms=elapsed,
                ),
                "ToolExecutionError",
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - started) * 1000.0, 3)
            return (
                ToolResult(
                    tool_name=tool_name,
                    success=False,
                    summary=f"Unexpected error in '{tool_name}'",
                    error=f"{type(exc).__name__}: {exc}",
                    duration_ms=elapsed,
                ),
                type(exc).__name__,
            )

    def _emit(
        self,
        event_type: EventType,
        run_id: str,
        *,
        state: AgentState | None = None,
        step_id: str | None = None,
        message: str = "",
        payload: dict[str, Any] | None = None,
    ) -> None:
        self._event_bus.publish(
            AgentEvent(
                event_type=event_type,
                run_id=run_id,
                state=state,
                step_id=step_id,
                message=message,
                payload=payload or {},
            )
        )

    def _budget_remaining(
        self,
        run_id: str,
        step_id: str,
        budget: ExecutionBudget,
        usage: BudgetUsage,
        run_started: float,
    ) -> str | None:
        elapsed = self._clock() - run_started
        usage.elapsed_seconds = round(max(0.0, elapsed), 3)
        if elapsed >= budget.max_run_seconds:
            msg = f"Run wall-clock budget exhausted ({budget.max_run_seconds}s)"
            self._emit(
                EventType.BUDGET_EXHAUSTED,
                run_id,
                state=AgentState.EXECUTING,
                step_id=step_id,
                message=msg,
                payload={"budget_type": "max_run_seconds", "limit": budget.max_run_seconds},
            )
            return msg
        if usage.executed_steps >= budget.max_executed_steps:
            msg = f"Step execution budget exhausted ({budget.max_executed_steps})"
            self._emit(
                EventType.BUDGET_EXHAUSTED,
                run_id,
                state=AgentState.EXECUTING,
                step_id=step_id,
                message=msg,
                payload={
                    "budget_type": "max_executed_steps",
                    "limit": budget.max_executed_steps,
                },
            )
            return msg
        return None

    async def _run_step_attempts(
        self,
        *,
        run_id: str,
        plan: ExecutionPlan,
        step: PlanStep,
        budget: ExecutionBudget,
        usage: BudgetUsage,
        step_records: dict[str, StepExecutionRecord],
        run_started: float,
        workspace_path: str | None,
    ) -> tuple[
        list[StepAttemptRecord],
        ToolResult | None,
        str,
        str,
        float,
        ExecutionOutcome | None,
        bool,
    ]:
        attempts: list[StepAttemptRecord] = []
        max_additional_retries = (
            0
            if step.failure_policy == FailurePolicy.ABORT
            else min(step.max_retries, budget.max_retries_per_step)
        )
        final_result: ToolResult | None = None
        last_error = "Unknown tool failure"
        last_error_type = "ToolError"
        last_retryable = True
        last_allow_replan = True
        step_started = time.perf_counter()

        for attempt_idx in range(1, max_additional_retries + 2):
            budget_msg = self._budget_remaining(run_id, step.id, budget, usage, run_started)
            if budget_msg is not None:
                step.status = StepStatus.FAILED
                step.error = budget_msg
                step_records[step.id] = StepExecutionRecord(
                    step_id=step.id,
                    tool_name=step.tool_name,
                    status=StepStatus.FAILED,
                    attempts=attempts,
                    result=None,
                    total_duration_ms=round((time.perf_counter() - step_started) * 1000.0, 3),
                )
                return (
                    attempts,
                    final_result,
                    last_error,
                    last_error_type,
                    step_started,
                    ExecutionOutcome(
                        status="budget_exhausted",
                        workspace_path=workspace_path,
                        failed_step=step,
                        error=budget_msg,
                        error_type="BudgetExhausted",
                    ),
                    False,
                )

            usage.executed_steps += 1
            self._emit(
                EventType.TOOL_ATTEMPT,
                run_id,
                state=AgentState.EXECUTING,
                step_id=step.id,
                message=f"Attempt {attempt_idx} for '{step.tool_name}'",
                payload={"tool_name": step.tool_name, "attempt": attempt_idx},
            )

            remaining_run_seconds = max(
                0.001, budget.max_run_seconds - (self._clock() - run_started)
            )
            effective_timeout = min(float(step.timeout_seconds), remaining_run_seconds)
            ctx = ToolExecutionContext(
                run_id=run_id,
                workspace_path=workspace_path,
                repository_url=plan.repository_url,
                timeout_seconds=max(1, int(effective_timeout)),
                max_archive_bytes=budget.max_archive_bytes,
                max_files=budget.max_files,
            )
            result, err_type = await self._invoke_tool(
                run_id,
                step.id,
                step.tool_name,
                step.arguments,
                effective_timeout,
                ctx,
            )

            attempts.append(
                StepAttemptRecord(
                    attempt_number=attempt_idx,
                    tool_name=step.tool_name,
                    arguments=step.arguments,
                    success=result.success,
                    error=result.error,
                    error_type=err_type,
                    duration_ms=result.duration_ms,
                )
            )

            if result.success:
                final_result = result
                break

            last_error = result.error or "Tool returned failure without message"
            last_error_type = err_type or "ToolError"
            last_retryable = bool(result.data.get("_retryable", True))
            last_allow_replan = bool(result.data.get("_allow_replan", True))
            self._emit(
                EventType.STEP_FAILED,
                run_id,
                state=AgentState.EXECUTING,
                step_id=step.id,
                message=last_error,
                payload={
                    "tool_name": step.tool_name,
                    "attempt": attempt_idx,
                    "error_type": last_error_type,
                    "retryable": last_retryable,
                    "duration_ms": result.duration_ms,
                },
            )

            if not last_retryable:
                break

            if attempt_idx <= max_additional_retries:
                step.retry_count = attempt_idx
                self._emit(
                    EventType.STEP_RETRIED,
                    run_id,
                    state=AgentState.RECOVERING,
                    step_id=step.id,
                    message=f"Retrying step '{step.id}' ({attempt_idx}/{max_additional_retries})",
                    payload={
                        "tool_name": step.tool_name,
                        "retry_number": attempt_idx,
                        "max_retries": max_additional_retries,
                        "error_type": last_error_type,
                    },
                )

        if final_result is None and last_retryable and step.fallback_tool is not None:
            budget_msg = self._budget_remaining(run_id, step.id, budget, usage, run_started)
            if budget_msg is not None:
                step.status = StepStatus.FAILED
                step.error = budget_msg
                step_records[step.id] = StepExecutionRecord(
                    step_id=step.id,
                    tool_name=step.tool_name,
                    status=StepStatus.FAILED,
                    attempts=attempts,
                    result=None,
                    total_duration_ms=round((time.perf_counter() - step_started) * 1000.0, 3),
                )
                return (
                    attempts,
                    final_result,
                    last_error,
                    last_error_type,
                    step_started,
                    ExecutionOutcome(
                        status="budget_exhausted",
                        workspace_path=workspace_path,
                        failed_step=step,
                        error=budget_msg,
                        error_type="BudgetExhausted",
                    ),
                    False,
                )

            usage.executed_steps += 1
            fb_args = (
                step.fallback_arguments if step.fallback_arguments is not None else step.arguments
            )
            self._emit(
                EventType.TOOL_FALLBACK,
                run_id,
                state=AgentState.RECOVERING,
                step_id=step.id,
                message=f"Invoking fallback tool '{step.fallback_tool}' for step '{step.id}'",
                payload={
                    "primary_tool": step.tool_name,
                    "fallback_tool": step.fallback_tool,
                },
            )
            remaining_run_seconds = max(
                0.001, budget.max_run_seconds - (self._clock() - run_started)
            )
            effective_timeout = min(float(step.timeout_seconds), remaining_run_seconds)
            ctx = ToolExecutionContext(
                run_id=run_id,
                workspace_path=workspace_path,
                repository_url=plan.repository_url,
                timeout_seconds=max(1, int(effective_timeout)),
                max_archive_bytes=budget.max_archive_bytes,
                max_files=budget.max_files,
            )
            fb_result, fb_err_type = await self._invoke_tool(
                run_id,
                step.id,
                step.fallback_tool,
                fb_args,
                effective_timeout,
                ctx,
            )
            attempts.append(
                StepAttemptRecord(
                    attempt_number=len(attempts) + 1,
                    tool_name=step.fallback_tool,
                    arguments=fb_args,
                    success=fb_result.success,
                    error=fb_result.error,
                    error_type=fb_err_type,
                    duration_ms=fb_result.duration_ms,
                    used_fallback=True,
                )
            )
            if fb_result.success:
                final_result = fb_result
            else:
                last_error = fb_result.error or last_error
                last_error_type = fb_err_type or last_error_type
                last_allow_replan = bool(fb_result.data.get("_allow_replan", last_allow_replan))

        return (
            attempts,
            final_result,
            last_error,
            last_error_type,
            step_started,
            None,
            last_allow_replan,
        )

    async def execute_plan(
        self,
        *,
        run_id: str,
        plan: ExecutionPlan,
        budget: ExecutionBudget,
        usage: BudgetUsage,
        step_records: dict[str, StepExecutionRecord],
        run_started: float,
        workspace_path: str | None = None,
        user_input_handler: (
            Callable[[PlanStep, dict[str, Any]], Awaitable[UserInputResolution | None]] | None
        ) = None,
    ) -> ExecutionOutcome:
        """Execute all steps in `plan` obeying dependencies, retries, fallbacks, and budgets."""
        had_non_critical_failure = False

        for step in plan.topological_order():
            if step.id in step_records and step_records[step.id].status == StepStatus.SUCCEEDED:
                continue

            failed_deps = [
                dep
                for dep in step.depends_on
                if dep not in step_records or step_records[dep].status != StepStatus.SUCCEEDED
            ]
            if failed_deps:
                step.status = StepStatus.SKIPPED
                step.error = f"Skipped due to failed/skipped dependencies: {failed_deps}"
                step_records[step.id] = StepExecutionRecord(
                    step_id=step.id,
                    tool_name=step.tool_name,
                    status=StepStatus.SKIPPED,
                    attempts=[],
                    result=None,
                )
                self._emit(
                    EventType.STEP_FAILED,
                    run_id,
                    state=AgentState.EXECUTING,
                    step_id=step.id,
                    message=step.error,
                    payload={"skipped": True, "failed_dependencies": failed_deps},
                )
                had_non_critical_failure = True
                continue

            step.status = StepStatus.RUNNING
            self._emit(
                EventType.STEP_STARTED,
                run_id,
                state=AgentState.EXECUTING,
                step_id=step.id,
                message=f"Starting step '{step.id}' ({step.tool_name})",
                payload={"tool_name": step.tool_name, "purpose": step.purpose or step.title},
            )

            try:
                (
                    attempts,
                    final_result,
                    last_error,
                    last_error_type,
                    step_started,
                    budget_outcome,
                    allow_replan,
                ) = await self._run_step_attempts(
                    run_id=run_id,
                    plan=plan,
                    step=step,
                    budget=budget,
                    usage=usage,
                    step_records=step_records,
                    run_started=run_started,
                    workspace_path=workspace_path,
                )
            except asyncio.CancelledError:
                if step.status == StepStatus.RUNNING:
                    step.status = StepStatus.FAILED
                    step.error = "Step cancelled"
                raise

            if budget_outcome is not None:
                return budget_outcome

            total_step_ms = round((time.perf_counter() - step_started) * 1000.0, 3)

            if final_result is not None and final_result.success:
                if final_result.data.get("_ask_user_pause") is True:
                    pause_payload = dict(final_result.data)
                    if user_input_handler is None:
                        step.status = StepStatus.PENDING
                        step.error = None
                        return ExecutionOutcome(
                            status="paused",
                            workspace_path=workspace_path,
                            paused_step=step,
                            pause_request=pause_payload,
                        )
                    try:
                        resolution = await user_input_handler(step, pause_payload)
                    except asyncio.CancelledError:
                        step.status = StepStatus.FAILED
                        step.error = "Step cancelled"
                        raise

                    total_step_ms = round((time.perf_counter() - step_started) * 1000.0, 3)
                    if resolution is None:
                        step.status = StepStatus.PENDING
                        step.error = None
                        return ExecutionOutcome(
                            status="paused",
                            workspace_path=workspace_path,
                            paused_step=step,
                            pause_request=pause_payload,
                        )
                    if resolution.resumed_by == "timeout_failed" or resolution.answer is None:
                        timeout_msg = "User input timed out"
                        step.status = StepStatus.FAILED
                        step.error = timeout_msg
                        step_records[step.id] = StepExecutionRecord(
                            step_id=step.id,
                            tool_name=final_result.tool_name,
                            status=StepStatus.FAILED,
                            attempts=attempts,
                            result=None,
                            total_duration_ms=total_step_ms,
                        )
                        self._emit(
                            EventType.STEP_FAILED,
                            run_id,
                            state=AgentState.EXECUTING,
                            step_id=step.id,
                            message=timeout_msg,
                            payload={
                                "tool_name": final_result.tool_name,
                                "attempt": len(attempts),
                                "error_type": "UserInputTimeout",
                                "duration_ms": total_step_ms,
                            },
                        )
                        return ExecutionOutcome(
                            status="aborted",
                            workspace_path=workspace_path,
                            failed_step=step,
                            error=timeout_msg,
                            error_type="UserInputTimeout",
                        )
                    final_result = ToolResult(
                        tool_name=final_result.tool_name,
                        success=True,
                        summary=(
                            f"User input received for question '{resolution.question_id}'"
                            if resolution.resumed_by == "user"
                            else f"Default answer applied after timeout ({resolution.question_id})"
                        ),
                        data={
                            "question": pause_payload.get("question", final_result.summary),
                            "question_id": resolution.question_id,
                            "answer": resolution.answer,
                            "resumed_by": resolution.resumed_by,
                            "assumption": resolution.assumption,
                        },
                        duration_ms=total_step_ms,
                    )

                step.status = StepStatus.SUCCEEDED
                step.error = None
                if isinstance(final_result.data.get("workspace_path"), str):
                    workspace_path = final_result.data["workspace_path"]
                step_records[step.id] = StepExecutionRecord(
                    step_id=step.id,
                    tool_name=final_result.tool_name,
                    status=StepStatus.SUCCEEDED,
                    attempts=attempts,
                    result=final_result,
                    total_duration_ms=total_step_ms,
                )
                self._emit(
                    EventType.STEP_COMPLETED,
                    run_id,
                    state=AgentState.EXECUTING,
                    step_id=step.id,
                    message=final_result.summary or f"Step '{step.id}' succeeded",
                    payload={
                        "tool_name": final_result.tool_name,
                        "attempts": len(attempts),
                        "duration_ms": total_step_ms,
                        "findings_count": len(final_result.findings),
                    },
                )
                continue

            step.status = StepStatus.FAILED
            step.error = last_error
            step_records[step.id] = StepExecutionRecord(
                step_id=step.id,
                tool_name=step.tool_name,
                status=StepStatus.FAILED,
                attempts=attempts,
                result=None,
                total_duration_ms=total_step_ms,
            )

            if step.failure_policy == FailurePolicy.RETRY_AND_REPLAN and allow_replan:
                return ExecutionOutcome(
                    status="replan_needed",
                    workspace_path=workspace_path,
                    failed_step=step,
                    error=last_error,
                    error_type=last_error_type,
                )
            if (
                step.failure_policy in (FailurePolicy.RETRY_AND_ABORT, FailurePolicy.ABORT)
                or not allow_replan
            ):
                return ExecutionOutcome(
                    status="aborted",
                    workspace_path=workspace_path,
                    failed_step=step,
                    error=last_error,
                    error_type=last_error_type,
                )
            had_non_critical_failure = True

        return ExecutionOutcome(
            status="partial" if had_non_critical_failure else "completed",
            workspace_path=workspace_path,
        )
