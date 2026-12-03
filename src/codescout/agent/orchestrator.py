"""Single-agent plan-and-execute orchestrator driven by AgentStateMachine."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import httpx

from codescout.agent.evidence import normalize_evidence
from codescout.agent.executor import ExecutionOutcome, PlanExecutor
from codescout.agent.fault_injection import FaultInjector
from codescout.agent.hosted_budget import HostedRunLimiter
from codescout.agent.intake import GoalIntakeError, parse_goal_intake
from codescout.agent.state_machine import AgentStateMachine
from codescout.agent.synthesis import ReportSynthesizer
from codescout.agent.user_input import (
    UserInputCoordinator,
    UserInputNotPendingError,
    UserInputResolution,
)
from codescout.agent.validator import PlanValidationError, PlanValidator
from codescout.config import Settings, get_settings
from codescout.events.bus import EventBus
from codescout.llm.base import PlannerProvider, PlannerProviderError
from codescout.llm.router import build_planner_from_settings
from codescout.llm.types import VisitorCredentials, redact_secrets
from codescout.logging import get_logger
from codescout.models.agent import (
    AgentRunResult,
    BudgetUsage,
    ExecutionBudget,
    GoalIntake,
    PlannerDecision,
    ReflectionContext,
    ReplanContext,
    StepExecutionRecord,
)
from codescout.models.enums import AgentState, EventType, StepStatus
from codescout.models.events import AgentEvent
from codescout.models.plan import ExecutionPlan, PlanStep
from codescout.models.report import EvidenceBundle, ReviewReport
from codescout.models.tool import ToolResult
from codescout.redaction import push_active_run_secrets, reset_active_run_secrets
from codescout.services.github import GitHubClient
from codescout.services.workspace import WorkspaceManager
from codescout.tools.registration import register_phase2_tools
from codescout.tools.registry import ToolRegistry

logger = get_logger("agent.orchestrator")


def _apply_clarification_to_intake(intake: GoalIntake, answer: str) -> GoalIntake:
    """Merge a validated user clarification answer back into `GoalIntake`."""
    combined_raw = f"{intake.raw_goal}\nClarification: {answer}"
    combined_intake = parse_goal_intake(combined_raw)
    try:
        answer_intake = parse_goal_intake(answer)
    except GoalIntakeError:
        answer_intake = None

    use_answer_repo = answer_intake is not None and answer_intake.repository_url is not None
    repo_url = (
        answer_intake.repository_url
        if use_answer_repo and answer_intake is not None
        else (combined_intake.repository_url or intake.repository_url)
    )
    target_ref = (
        answer_intake.target_ref
        if use_answer_repo and answer_intake is not None
        else (combined_intake.target_ref or intake.target_ref)
    )
    is_ambiguous = combined_intake.is_ambiguous and repo_url is None
    clarification_reason = combined_intake.clarification_reason if is_ambiguous else None
    return GoalIntake(
        raw_goal=combined_raw,
        normalized_goal=combined_intake.normalized_goal,
        repository_url=repo_url,
        target_ref=target_ref,
        scopes=combined_intake.scopes,
        is_ambiguous=is_ambiguous,
        clarification_reason=clarification_reason,
    )


@dataclass
class _PausedRunState:
    """Isolated per-run snapshot preserved while awaiting suspended user input."""

    run_id: str
    phase: Literal["planning", "replanning", "executing_step"]
    question_id: str
    question: str
    default_answer: str | None
    choices: tuple[str, ...] | None
    fsm: AgentStateMachine
    intake: GoalIntake
    usage: BudgetUsage
    step_records: dict[str, StepExecutionRecord]
    active_plan: ExecutionPlan | None
    workspace_path: str | None
    tracked_workspace_paths: list[str]
    excluded_paths: set[Path]
    reflection_notes: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    any_partial: bool = False
    run_started: float = 0.0
    paused_step: PlanStep | None = None
    pause_request: dict[str, Any] | None = None
    replan_outcome: ExecutionOutcome | None = None
    client_ip: str | None = None
    last_answer: str | None = None


class AgentOrchestrator:
    """Coordinates intake, planning, validation, execution, recovery, and replanning."""

    def __init__(
        self,
        *,
        planner: PlannerProvider,
        registry: ToolRegistry,
        event_bus: EventBus | None = None,
        budget: ExecutionBudget | None = None,
        validator: PlanValidator | None = None,
        fault_injector: FaultInjector | None = None,
        clock: Callable[[], float] = time.monotonic,
        enable_reflection: bool = False,
        enable_llm_synthesis: bool = False,
        synthesizer: ReportSynthesizer | None = None,
        secrets: Iterable[str] = (),
        workspace_manager: WorkspaceManager | None = None,
        hosted_limiter: HostedRunLimiter | None = None,
        enforce_wall_timeout: bool = False,
        user_input_coordinator: UserInputCoordinator | None = None,
    ) -> None:
        self._planner = planner
        self._registry = registry
        self._event_bus = event_bus or EventBus()
        self._budget = budget or ExecutionBudget()
        self._validator = validator or PlanValidator()
        self._fault_injector = fault_injector or FaultInjector(enabled=False)
        self._clock = clock
        self._enable_reflection = enable_reflection
        self._enable_llm_synthesis = enable_llm_synthesis
        self._synthesizer = synthesizer or ReportSynthesizer()
        self._secrets = tuple(s for s in secrets if s)
        self._workspace_manager = workspace_manager
        self._hosted_limiter = hosted_limiter
        self._enforce_wall_timeout = enforce_wall_timeout
        self._user_input = user_input_coordinator or UserInputCoordinator()
        self._run_states: dict[str, AgentState] = {}
        self._paused_runs: dict[str, _PausedRunState] = {}

    @property
    def event_bus(self) -> EventBus:
        """Return the EventBus recording this orchestrator's events."""
        return self._event_bus

    @property
    def user_input(self) -> UserInputCoordinator:
        """Return the per-orchestrator UserInputCoordinator."""
        return self._user_input

    def get_run_state(self, run_id: str) -> AgentState | None:
        """Return the last recorded AgentState for `run_id`, if any."""
        return self._run_states.get(run_id)

    def has_pending_user_input(self, run_id: str) -> bool:
        """Return True when `run_id` is currently paused waiting for user input."""
        return self._user_input.has_pending(run_id) or run_id in self._paused_runs

    def submit_user_input(
        self,
        run_id: str,
        answer: str,
        *,
        question_id: str | None = None,
    ) -> str:
        """Validate and deliver a user answer to an actively awaiting run."""
        _, validated = self._user_input.submit_answer(run_id, answer, question_id=question_id)
        return validated

    def _resolve_wait_timeout(
        self,
        requested_timeout: float | None,
        step_timeout: float | None,
        run_started: float,
    ) -> float:
        remaining = max(0.0, self._budget.max_run_seconds - (self._clock() - run_started))
        candidates = [t for t in (requested_timeout, step_timeout) if t is not None]
        if candidates:
            return max(0.0, min(min(candidates), remaining))
        return remaining

    def _discover_workspace_managers(self) -> list[WorkspaceManager]:
        managers: list[WorkspaceManager] = []
        seen_ids: set[int] = set()

        def _add(candidate: object) -> None:
            if isinstance(candidate, WorkspaceManager) and id(candidate) not in seen_ids:
                seen_ids.add(id(candidate))
                managers.append(candidate)

        _add(self._workspace_manager)
        for name in self._registry.list_names():
            tool = self._registry.get(name)
            _add(getattr(tool, "_workspace_manager", None))
            _add(getattr(tool, "workspace_manager", None))
        return managers

    def _mark_cancelled(self, run_id: str, fsm: AgentStateMachine) -> None:
        """Record terminal CANCELLED state and emit RUN_CANCELLED without raising."""
        self._user_input.cancel_prompt(run_id)
        self._paused_runs.pop(run_id, None)
        try:
            if fsm.can_transition(AgentState.CANCELLED):
                fsm.transition(AgentState.CANCELLED, reason="Review run cancelled")
        except Exception as exc:
            safe_err = redact_secrets(str(exc), secrets=self._secrets)
            logger.warning(
                "Cancellation transition failed for %s: %s",
                run_id,
                safe_err,
                extra={"run_id": run_id},
            )
        finally:
            self._run_states[run_id] = fsm.state

        try:
            self._emit(
                EventType.RUN_CANCELLED,
                run_id,
                state=fsm.state,
                message="Review run cancelled",
            )
        except Exception as exc:
            safe_err = redact_secrets(str(exc), secrets=self._secrets)
            logger.warning(
                "RUN_CANCELLED emission failed for %s: %s",
                run_id,
                safe_err,
                extra={"run_id": run_id},
            )

    def _mark_unhandled_failure(self, run_id: str, fsm: AgentStateMachine, exc: Exception) -> None:
        """Record terminal FAILED state on unexpected exception without hiding `exc`."""
        safe_err = redact_secrets(str(exc), secrets=self._secrets)
        try:
            if fsm.can_transition(AgentState.FAILED):
                fsm.transition(AgentState.FAILED, reason=safe_err or type(exc).__name__)
        except Exception as trans_exc:
            logger.warning(
                "Failure transition error for %s: %s",
                run_id,
                redact_secrets(str(trans_exc), secrets=self._secrets),
                extra={"run_id": run_id},
            )
        finally:
            self._run_states[run_id] = fsm.state

        try:
            self._emit(
                EventType.RUN_FAILED,
                run_id,
                state=fsm.state,
                message=safe_err or type(exc).__name__,
                payload={"error_type": type(exc).__name__},
            )
        except Exception as emit_exc:
            logger.warning(
                "RUN_FAILED emission failed for %s: %s",
                run_id,
                redact_secrets(str(emit_exc), secrets=self._secrets),
                extra={"run_id": run_id},
            )

    def _cleanup_run_workspaces(
        self,
        run_id: str,
        candidate_paths: Iterable[str | Path],
        *,
        excluded_paths: set[Path] | None = None,
    ) -> None:
        """Clean up workspaces created by `run_id`, logging errors without masking run outcome."""
        managers = self._discover_workspace_managers()
        cleaned_paths: set[Path] = set()
        excluded = excluded_paths or set()

        for mgr in managers:
            try:
                mgr.cleanup_run(run_id, cleaned_paths=cleaned_paths)
            except Exception as exc:
                safe_err = redact_secrets(str(exc), secrets=self._secrets)
                logger.warning(
                    "Workspace cleanup_run failed for %s: %s",
                    run_id,
                    safe_err,
                    extra={"run_id": run_id},
                )

        for raw_path in candidate_paths:
            try:
                resolved = Path(raw_path).resolve()
            except OSError:
                continue
            if resolved in excluded or resolved in cleaned_paths:
                continue
            for mgr in managers:
                try:
                    if mgr.is_managed_workspace(resolved):
                        mgr.cleanup_workspace(resolved)
                        cleaned_paths.add(resolved)
                        break
                except Exception as exc:
                    safe_err = redact_secrets(str(exc), secrets=self._secrets)
                    logger.warning(
                        "Workspace cleanup failed for %s: %s",
                        run_id,
                        safe_err,
                        extra={"run_id": run_id},
                    )

    def _emit(
        self,
        event_type: EventType,
        run_id: str,
        *,
        state: AgentState,
        step_id: str | None = None,
        message: str = "",
        payload: dict[str, object] | None = None,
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

    @staticmethod
    def _serialize_plan_payload(plan: ExecutionPlan) -> dict[str, object]:
        return {
            "plan_id": plan.plan_id,
            "step_count": len(plan.steps),
            "steps": [
                {
                    "id": step.id,
                    "title": step.title,
                    "tool_name": step.tool_name,
                    "purpose": step.purpose,
                    "depends_on": list(step.depends_on),
                }
                for step in plan.steps
            ],
        }

    def _emit_user_input_required(
        self,
        run_id: str,
        *,
        state: AgentState,
        question: str,
        question_id: str,
        phase: str,
        step_id: str | None = None,
        default_answer: str | None = None,
        choices: tuple[str, ...] | list[str] | None = None,
        rationale: str | None = None,
    ) -> None:
        payload: dict[str, object] = {
            "question_id": question_id,
            "phase": phase,
        }
        if rationale:
            payload["rationale"] = rationale
        if default_answer is not None:
            payload["has_default"] = True
        if choices:
            payload["choices"] = list(choices)
        self._emit(
            EventType.USER_INPUT_REQUIRED,
            run_id,
            state=state,
            step_id=step_id,
            message=redact_secrets(question, secrets=self._secrets),
            payload=payload,
        )

    def _emit_user_input_received(
        self,
        run_id: str,
        *,
        state: AgentState,
        question_id: str,
        phase: str,
        answer_length: int,
        step_id: str | None = None,
    ) -> None:
        self._emit(
            EventType.USER_INPUT_RECEIVED,
            run_id,
            state=state,
            step_id=step_id,
            message=f"Valid user input received ({question_id})",
            payload={
                "question_id": question_id,
                "phase": phase,
                "answer_length": answer_length,
            },
        )

    def _emit_user_input_timeout(
        self,
        run_id: str,
        *,
        state: AgentState,
        question_id: str,
        phase: str,
        default_used: bool,
        assumption: str | None,
        step_id: str | None = None,
    ) -> None:
        safe_assumption = redact_secrets(assumption, secrets=self._secrets) if assumption else None
        msg = safe_assumption or f"Timed out awaiting user input for question '{question_id}'"
        payload: dict[str, object] = {
            "question_id": question_id,
            "phase": phase,
            "default_used": default_used,
        }
        if safe_assumption:
            payload["assumption"] = safe_assumption
        self._emit(
            EventType.USER_INPUT_TIMEOUT,
            run_id,
            state=state,
            step_id=step_id,
            message=msg,
            payload=payload,
        )

    @staticmethod
    def _has_succeeded_work(step_records: dict[str, StepExecutionRecord]) -> bool:
        return any(rec.status == StepStatus.SUCCEEDED for rec in step_records.values())

    async def _node_reflect(
        self,
        run_id: str,
        fsm: AgentStateMachine,
        intake: GoalIntake,
        step_records: dict[str, StepExecutionRecord],
        usage: BudgetUsage,
        run_started: float,
    ) -> tuple[ExecutionPlan | None, str | None]:
        max_cycles = min(1, self._budget.max_reflection_cycles)
        if not self._enable_reflection or usage.reflection_cycles_used >= max_cycles:
            return None, None

        remaining_steps = max(0, self._budget.max_executed_steps - usage.executed_steps)
        max_steps_allowed = min(4, self._budget.max_reflection_steps, remaining_steps)
        if max_steps_allowed <= 0:
            return None, "Reflection skipped: step budget exhausted."

        elapsed = self._clock() - run_started
        usage.elapsed_seconds = round(max(0.0, elapsed), 3)
        if elapsed >= self._budget.max_run_seconds:
            return (
                None,
                f"Reflection skipped: run deadline exhausted ({self._budget.max_run_seconds}s).",
            )

        if usage.planner_calls >= self._budget.max_planner_calls:
            return None, (
                "Reflection skipped: planner call budget exhausted "
                f"({self._budget.max_planner_calls})."
            )

        fsm.transition(
            AgentState.REPLANNING,
            reason="Performing bounded post-execution reflection",
        )
        usage.reflection_cycles_used += 1
        if not callable(getattr(self._planner, "bind_run", None)):
            usage.planner_calls += 1

        self._emit(
            EventType.REFLECTION_STARTED,
            run_id,
            state=fsm.state,
            message=f"Reflection cycle {usage.reflection_cycles_used}/{max_cycles}",
            payload={"max_additional_steps": max_steps_allowed},
        )

        completed_results: dict[str, ToolResult] = {
            sid: rec.result
            for sid, rec in step_records.items()
            if rec.status == StepStatus.SUCCEEDED and rec.result is not None
        }
        failed_steps: dict[str, str] = {
            sid: (rec.result.error if rec.result and rec.result.error else "failed")
            for sid, rec in step_records.items()
            if rec.status == StepStatus.FAILED
        }
        intermediate_evidence = normalize_evidence(
            run_id=run_id,
            goal=intake.normalized_goal,
            repository_url=intake.repository_url,
            status=fsm.state,
            step_records=step_records,
            secrets=self._secrets,
        )
        refl_ctx = ReflectionContext(
            original_goal=intake,
            completed_results=completed_results,
            failed_steps=failed_steps,
            repository_summary=intermediate_evidence.repository.model_dump(mode="json"),
            remaining_step_budget=remaining_steps,
            max_additional_steps=max_steps_allowed,
        )

        try:
            decision = await self._planner.reflect(
                refl_ctx,
                self._registry.describe_all(),
                self._budget,
            )
        except PlannerProviderError as exc:
            self._emit(
                EventType.REFLECTION_COMPLETED,
                run_id,
                state=fsm.state,
                message="Reflection skipped after provider error",
                payload={"added_steps": 0},
            )
            return None, f"Reflection unavailable ({type(exc).__name__}); continuing to synthesis."

        if not decision.needs_more_analysis or not decision.additional_steps:
            self._emit(
                EventType.REFLECTION_COMPLETED,
                run_id,
                state=fsm.state,
                message="Reflection found coverage sufficient",
                payload={"added_steps": 0},
            )
            return None, None

        if len(decision.additional_steps) > max_steps_allowed:
            self._emit(
                EventType.REFLECTION_COMPLETED,
                run_id,
                state=fsm.state,
                message="Reflection step count exceeded maximum allowed",
                payload={"proposed": len(decision.additional_steps), "limit": max_steps_allowed},
            )
            return None, (
                f"Reflection proposed {len(decision.additional_steps)} step(s), "
                f"exceeding maximum allowed ({max_steps_allowed})."
            )

        completed_ids = {
            sid for sid, rec in step_records.items() if rec.status == StepStatus.SUCCEEDED
        }
        refl_plan = ExecutionPlan(
            goal=intake.raw_goal,
            repository_url=intake.repository_url,
            completed_step_ids=sorted(completed_ids),
            explanation=decision.rationale or "Bounded reflection follow-up plan",
            expected_output="Additional coverage steps from reflection",
            steps=decision.additional_steps,
        )
        validated = self._node_validate_plan(
            run_id,
            fsm,
            refl_plan,
            max_steps_allowed=max_steps_allowed,
            completed_step_ids=completed_ids,
        )
        if validated is None:
            self._emit(
                EventType.REFLECTION_COMPLETED,
                run_id,
                state=fsm.state,
                message="Reflection plan rejected by PlanValidator",
                payload={"added_steps": 0},
            )
            return None, "Reflection plan rejected by PlanValidator."

        usage.reflection_steps_added += len(validated.steps)
        self._emit(
            EventType.PLAN_UPDATED,
            run_id,
            state=fsm.state,
            message=validated.explanation or "Reflection added follow-up steps",
            payload={**self._serialize_plan_payload(validated), "phase": "reflection"},
        )
        self._emit(
            EventType.REFLECTION_COMPLETED,
            run_id,
            state=fsm.state,
            message=f"Reflection added {len(validated.steps)} validated step(s)",
            payload={"added_steps": len(validated.steps), "missing_areas": decision.missing_areas},
        )
        return validated, None

    async def _finalize_with_synthesis(
        self,
        *,
        run_id: str,
        fsm: AgentStateMachine,
        intake: GoalIntake,
        target_state: AgentState,
        step_records: dict[str, StepExecutionRecord],
        usage: BudgetUsage,
        run_started: float,
        extra_limitations: list[str],
        terminal_error: str | None,
    ) -> tuple[EvidenceBundle, ReviewReport, str]:
        if fsm.can_transition(AgentState.SYNTHESIZING):
            fsm.transition(AgentState.SYNTHESIZING, reason="Synthesizing evidence-grounded report")

        limitations = list(extra_limitations)
        safe_terminal_error = (
            redact_secrets(terminal_error, secrets=self._secrets) if terminal_error else None
        )
        if safe_terminal_error and safe_terminal_error not in limitations:
            limitations.append(safe_terminal_error)

        evidence = normalize_evidence(
            run_id=run_id,
            goal=intake.normalized_goal,
            repository_url=intake.repository_url,
            status=target_state,
            step_records=step_records,
            extra_limitations=limitations,
            secrets=self._secrets,
        )

        allow_llm = self._enable_llm_synthesis
        if allow_llm:
            elapsed = self._clock() - run_started
            usage.elapsed_seconds = round(max(0.0, elapsed), 3)
            if elapsed >= self._budget.max_run_seconds:
                allow_llm = False
                evidence.limitations.append(
                    "Run wall-clock deadline reached; generated deterministic report "
                    "without LLM call."
                )
            elif usage.planner_calls >= self._budget.max_planner_calls:
                allow_llm = False
                evidence.limitations.append(
                    "Planner call budget exhausted; generated deterministic report "
                    "without LLM call."
                )

        if allow_llm and not callable(getattr(self._planner, "bind_run", None)):
            usage.planner_calls += 1

        report, markdown = await self._synthesizer.synthesize(
            evidence,
            planner=self._planner,
            budget=self._budget,
            use_llm=allow_llm,
            secrets=self._secrets,
            reflection_performed=usage.reflection_cycles_used > 0,
            reflection_added_steps=usage.reflection_steps_added,
        )

        self._emit(
            EventType.REPORT_READY,
            run_id,
            state=fsm.state,
            message=f"Review report synthesized ({report.metrics.total_findings} findings)",
            payload={
                "total_findings": report.metrics.total_findings,
                "synthesis_mode": report.synthesis_mode,
                "recommendation_count": len(report.recommendations),
            },
        )

        if fsm.state != target_state and fsm.can_transition(target_state):
            reason = safe_terminal_error or (
                "Review completed successfully"
                if target_state == AgentState.COMPLETED
                else "Review completed with partial results"
            )
            fsm.transition(target_state, reason=reason)

        terminal_event = {
            AgentState.COMPLETED: EventType.RUN_COMPLETED,
            AgentState.PARTIAL_COMPLETION: EventType.RUN_PARTIAL,
        }.get(target_state, EventType.RUN_FAILED)
        self._emit(
            terminal_event,
            run_id,
            state=fsm.state,
            message=safe_terminal_error or f"Review finished with status '{target_state.value}'",
        )
        return evidence, report, markdown

    async def _build_diagnostic_report(
        self,
        *,
        run_id: str,
        intake: GoalIntake,
        status: AgentState,
        step_records: dict[str, StepExecutionRecord],
        usage: BudgetUsage,
        extra_limitations: list[str],
    ) -> tuple[EvidenceBundle, ReviewReport, str]:
        evidence = normalize_evidence(
            run_id=run_id,
            goal=intake.normalized_goal,
            repository_url=intake.repository_url,
            status=status,
            step_records=step_records,
            extra_limitations=extra_limitations,
            secrets=self._secrets,
        )
        report, markdown = await self._synthesizer.synthesize(
            evidence,
            planner=None,
            budget=self._budget,
            use_llm=False,
            secrets=self._secrets,
            reflection_performed=usage.reflection_cycles_used > 0,
            reflection_added_steps=usage.reflection_steps_added,
        )
        return evidence, report, markdown

    def _check_deadline(
        self,
        run_id: str,
        fsm: AgentStateMachine,
        usage: BudgetUsage,
        run_started: float,
        *,
        step_id: str | None = None,
    ) -> str | None:
        elapsed = self._clock() - run_started
        usage.elapsed_seconds = round(max(0.0, elapsed), 3)
        if elapsed >= self._budget.max_run_seconds:
            msg = f"Run wall-clock budget exhausted ({self._budget.max_run_seconds}s)"
            self._emit(
                EventType.BUDGET_EXHAUSTED,
                run_id,
                state=fsm.state,
                step_id=step_id,
                message=msg,
                payload={"budget_type": "max_run_seconds", "limit": self._budget.max_run_seconds},
            )
            return msg
        return None

    async def _node_plan(
        self,
        run_id: str,
        fsm: AgentStateMachine,
        intake: GoalIntake,
        usage: BudgetUsage,
        run_started: float,
    ) -> tuple[PlannerDecision | None, str | None]:
        deadline_msg = self._check_deadline(run_id, fsm, usage, run_started)
        if deadline_msg is not None:
            fsm.transition(AgentState.FAILED, reason=deadline_msg)
            return None, deadline_msg

        if usage.planner_calls >= self._budget.max_planner_calls:
            msg = f"Planner call budget exhausted ({self._budget.max_planner_calls})"
            self._emit(
                EventType.BUDGET_EXHAUSTED,
                run_id,
                state=fsm.state,
                message=msg,
                payload={
                    "budget_type": "max_planner_calls",
                    "limit": self._budget.max_planner_calls,
                },
            )
            fsm.transition(AgentState.FAILED, reason=msg)
            return None, msg

        fsm.transition(AgentState.PLANNING, reason="Generating initial execution DAG")
        self._emit(
            EventType.PLANNING_STARTED,
            run_id,
            state=fsm.state,
            message="Planning started",
            payload={"provider": self._planner.provider_name},
        )
        if not callable(getattr(self._planner, "bind_run", None)):
            usage.planner_calls += 1
        decision = await self._planner.create_plan(
            intake,
            self._registry.describe_all(),
            self._budget,
        )
        self._emit(
            EventType.PLANNING_COMPLETED,
            run_id,
            state=fsm.state,
            message=f"Planner returned '{decision.kind}'",
            payload={"kind": decision.kind, "rationale": decision.rationale},
        )
        return decision, None

    def _node_validate_plan(
        self,
        run_id: str,
        fsm: AgentStateMachine,
        plan: ExecutionPlan,
        *,
        max_steps_allowed: int | None = None,
        completed_step_ids: set[str] | None = None,
    ) -> ExecutionPlan | None:
        fsm.transition(AgentState.PLAN_VALIDATION, reason="Validating execution plan")
        try:
            validated = self._validator.validate(
                plan,
                self._registry,
                self._budget,
                max_steps_allowed=max_steps_allowed,
                completed_step_ids=completed_step_ids,
            )
        except PlanValidationError as exc:
            self._emit(
                EventType.PLAN_VALIDATION_FAILED,
                run_id,
                state=fsm.state,
                message=str(exc),
                payload={"errors": exc.errors},
            )
            return None

        self._emit(
            EventType.PLAN_VALIDATED,
            run_id,
            state=fsm.state,
            message=f"Plan validated ({len(validated.steps)} steps)",
            payload={"plan_id": validated.plan_id, "step_count": len(validated.steps)},
        )
        return validated

    async def _node_replan(
        self,
        run_id: str,
        fsm: AgentStateMachine,
        intake: GoalIntake,
        outcome: ExecutionOutcome,
        step_records: dict[str, StepExecutionRecord],
        usage: BudgetUsage,
        run_started: float,
    ) -> tuple[PlannerDecision | None, str | None]:
        if fsm.state != AgentState.AWAITING_USER_INPUT:
            fsm.transition(AgentState.RECOVERING, reason=outcome.error or "Step failure recovery")

        deadline_msg = self._check_deadline(
            run_id,
            fsm,
            usage,
            run_started,
            step_id=outcome.failed_step.id if outcome.failed_step else None,
        )
        if deadline_msg is not None:
            return None, deadline_msg

        if usage.replans_used >= self._budget.max_replans:
            msg = f"Replan budget exhausted ({self._budget.max_replans})"
            self._emit(
                EventType.BUDGET_EXHAUSTED,
                run_id,
                state=fsm.state,
                step_id=outcome.failed_step.id if outcome.failed_step else None,
                message=msg,
                payload={"budget_type": "max_replans", "limit": self._budget.max_replans},
            )
            return None, msg

        if usage.planner_calls >= self._budget.max_planner_calls:
            msg = f"Planner call budget exhausted ({self._budget.max_planner_calls})"
            self._emit(
                EventType.BUDGET_EXHAUSTED,
                run_id,
                state=fsm.state,
                step_id=outcome.failed_step.id if outcome.failed_step else None,
                message=msg,
                payload={
                    "budget_type": "max_planner_calls",
                    "limit": self._budget.max_planner_calls,
                },
            )
            return None, msg

        fsm.transition(AgentState.REPLANNING, reason="Requesting revised plan after failure")
        usage.replans_used += 1
        if not callable(getattr(self._planner, "bind_run", None)):
            usage.planner_calls += 1

        completed_results: dict[str, ToolResult] = {
            sid: rec.result
            for sid, rec in step_records.items()
            if rec.status == StepStatus.SUCCEEDED and rec.result is not None
        }
        remaining_steps = max(0, self._budget.max_executed_steps - usage.executed_steps)

        assert outcome.failed_step is not None
        replan_ctx = ReplanContext(
            original_goal=intake,
            failed_step=outcome.failed_step,
            error=outcome.error or "Unknown failure",
            error_type=outcome.error_type or "ToolError",
            completed_results=completed_results,
            remaining_step_budget=remaining_steps,
            remaining_replans=self._budget.max_replans - usage.replans_used,
            attempt_number=usage.replans_used,
        )

        self._emit(
            EventType.REPLANNING,
            run_id,
            state=fsm.state,
            step_id=outcome.failed_step.id,
            message=f"Replanning attempt {usage.replans_used}/{self._budget.max_replans}",
            payload={
                "failed_step_id": outcome.failed_step.id,
                "error_type": replan_ctx.error_type,
                "remaining_step_budget": remaining_steps,
            },
        )
        decision = await self._planner.replan(
            replan_ctx,
            self._registry.describe_all(),
            self._budget,
        )
        return decision, None

    def _bind_planner_run(self, run_id: str, usage: BudgetUsage) -> None:
        bind_run = getattr(self._planner, "bind_run", None)
        if callable(bind_run):
            bind_run(run_id=run_id, usage=usage, event_bus=self._event_bus)

    def _cleanup_run_state_and_workspaces(
        self,
        run_id: str,
        step_records: dict[str, StepExecutionRecord],
        tracked_workspace_paths: list[str],
        *,
        excluded_paths: set[Path],
    ) -> None:
        paths = list(tracked_workspace_paths)
        for rec in step_records.values():
            if rec.result and isinstance(rec.result.data.get("workspace_path"), str):
                paths.append(rec.result.data["workspace_path"])
        self._cleanup_run_workspaces(run_id, paths, excluded_paths=excluded_paths)

    async def _finalize_failure_or_partial(
        self,
        *,
        run_id: str,
        fsm: AgentStateMachine,
        intake: GoalIntake,
        step_records: dict[str, StepExecutionRecord],
        usage: BudgetUsage,
        run_started: float,
        reflection_notes: list[str],
        terminal_error: str | None,
        error_type: str,
        any_partial: bool = False,
    ) -> tuple[EvidenceBundle | None, ReviewReport | None, str | None, bool]:
        safe_err = redact_secrets(terminal_error, secrets=self._secrets) if terminal_error else None
        target_state = (
            AgentState.PARTIAL_COMPLETION
            if (self._has_succeeded_work(step_records) or any_partial)
            else AgentState.FAILED
        )
        if target_state == AgentState.PARTIAL_COMPLETION:
            evidence, report, markdown = await self._finalize_with_synthesis(
                run_id=run_id,
                fsm=fsm,
                intake=intake,
                target_state=target_state,
                step_records=step_records,
                usage=usage,
                run_started=run_started,
                extra_limitations=reflection_notes,
                terminal_error=safe_err,
            )
            return evidence, report, markdown, True

        if fsm.state != AgentState.FAILED and fsm.can_transition(AgentState.FAILED):
            fsm.transition(AgentState.FAILED, reason=safe_err or error_type)
        self._emit(
            EventType.RUN_FAILED,
            run_id,
            state=fsm.state,
            message=safe_err or error_type,
            payload={"error_type": error_type},
        )
        return None, None, None, False

    def _build_run_result(
        self,
        *,
        run_id: str,
        intake: GoalIntake,
        fsm: AgentStateMachine,
        usage: BudgetUsage,
        step_records: dict[str, StepExecutionRecord],
        active_plan: ExecutionPlan | None,
        run_started: float,
        evidence: EvidenceBundle | None = None,
        report: ReviewReport | None = None,
        markdown: str | None = None,
        clarification_question: str | None = None,
        clarification_answer: str | None = None,
        paused_step_id: str | None = None,
        pending_question_id: str | None = None,
        assumptions: list[str] | None = None,
        error: str | None = None,
    ) -> AgentRunResult:
        usage.elapsed_seconds = round(max(0.0, self._clock() - run_started), 3)
        safe_err = redact_secrets(error, secrets=self._secrets) if error else None
        safe_answer = (
            redact_secrets(clarification_answer, secrets=self._secrets)
            if clarification_answer is not None
            else None
        )
        return AgentRunResult(
            run_id=run_id,
            goal_intake=intake,
            final_state=fsm.state,
            plan=active_plan,
            step_records=step_records,
            findings=evidence.findings if evidence is not None else [],
            report=report,
            markdown_report=markdown,
            budget_usage=usage,
            provider_calls=[
                r.model_dump(mode="json") for r in getattr(self._planner, "call_records", [])
            ],
            clarification_question=clarification_question,
            clarification_answer=safe_answer,
            paused_step_id=paused_step_id,
            pending_question_id=pending_question_id,
            assumptions=list(assumptions or ()),
            error=safe_err,
            duration_ms=round(usage.elapsed_seconds * 1000.0, 3),
        )

    async def _run_with_limits(
        self,
        run_id: str,
        coro_factory: Callable[[], object],
        *,
        client_ip: str | None,
        enforce_limiter_admission: bool = True,
    ) -> AgentRunResult:
        secret_token = push_active_run_secrets(self._secrets)
        try:
            if self._hosted_limiter is not None and enforce_limiter_admission:
                if self._enforce_wall_timeout:
                    return await self._hosted_limiter.execute_with_budget(
                        run_id,
                        coro_factory,  # type: ignore[arg-type]
                        client_ip=client_ip,
                        wall_seconds=self._budget.max_run_seconds,
                    )
                async with self._hosted_limiter.admit(run_id, client_ip=client_ip):
                    return await coro_factory()  # type: ignore[misc]

            if self._enforce_wall_timeout:
                limiter = HostedRunLimiter.from_settings(
                    Settings(_env_file=None), clock=self._clock
                )
                return await limiter.execute_with_budget(
                    run_id,
                    coro_factory,  # type: ignore[arg-type]
                    client_ip=client_ip,
                    wall_seconds=self._budget.max_run_seconds,
                )

            return await coro_factory()  # type: ignore[misc]
        finally:
            reset_active_run_secrets(secret_token)

    async def _execute_review_flow(
        self,
        *,
        run_id: str,
        fsm: AgentStateMachine,
        intake: GoalIntake,
        usage: BudgetUsage,
        step_records: dict[str, StepExecutionRecord],
        active_plan: ExecutionPlan | None,
        workspace_path: str | None,
        tracked_workspace_paths: list[str],
        excluded_paths: set[Path],
        reflection_notes: list[str],
        assumptions: list[str],
        any_partial: bool,
        run_started: float,
        wait_for_user_input: bool,
        user_input_timeout_seconds: float | None,
        client_ip: str | None,
        need_initial_plan: bool,
        pending_replan_outcome: ExecutionOutcome | None = None,
        last_question: str | None = None,
        last_answer: str | None = None,
    ) -> AgentRunResult:
        clarification_question = last_question
        clarification_answer = last_answer
        paused_step_id: str | None = None
        pending_question_id: str | None = None
        terminal_error: str | None = None
        ran_post_execution_synthesis = False
        final_evidence: EvidenceBundle | None = None
        final_report: ReviewReport | None = None
        final_markdown: str | None = None
        live_wait = wait_for_user_input or (user_input_timeout_seconds is not None)

        async def _clarify_wait_or_suspend(
            *,
            phase: Literal["planning", "replanning"],
            question: str,
            rationale: str,
            replan_outcome: ExecutionOutcome | None = None,
        ) -> tuple[UserInputResolution | None, str]:
            qid = self._user_input.open_prompt(run_id, question=question)
            fsm.transition(
                AgentState.AWAITING_USER_INPUT,
                reason=(
                    "Goal requires clarification"
                    if phase == "planning"
                    else "Replanning requested user clarification"
                ),
            )
            self._run_states[run_id] = fsm.state
            self._emit_user_input_required(
                run_id,
                state=fsm.state,
                question=question,
                question_id=qid,
                phase=phase,
                rationale=rationale,
            )
            if not live_wait:
                self._paused_runs[run_id] = _PausedRunState(
                    run_id=run_id,
                    phase=phase,
                    question_id=qid,
                    question=question,
                    default_answer=None,
                    choices=None,
                    fsm=fsm,
                    intake=intake,
                    usage=usage,
                    step_records=step_records,
                    active_plan=active_plan,
                    workspace_path=workspace_path,
                    tracked_workspace_paths=tracked_workspace_paths,
                    excluded_paths=excluded_paths,
                    reflection_notes=reflection_notes,
                    assumptions=assumptions,
                    any_partial=any_partial,
                    run_started=run_started,
                    replan_outcome=replan_outcome,
                    client_ip=client_ip,
                    last_answer=clarification_answer,
                )
                return None, qid

            effective_timeout = self._resolve_wait_timeout(
                user_input_timeout_seconds, None, run_started
            )
            try:
                resolution = await self._user_input.await_answer(
                    run_id,
                    question_id=qid,
                    timeout_seconds=effective_timeout,
                )
            except asyncio.CancelledError:
                self._user_input.cancel_prompt(run_id)
                raise

            if resolution.resumed_by == "user" and resolution.answer is not None:
                self._emit_user_input_received(
                    run_id,
                    state=fsm.state,
                    question_id=qid,
                    phase=phase,
                    answer_length=len(resolution.answer),
                )
            elif resolution.resumed_by == "timeout_default" and resolution.answer is not None:
                if resolution.assumption:
                    assumptions.append(resolution.assumption)
                    reflection_notes.append(resolution.assumption)
                self._emit_user_input_timeout(
                    run_id,
                    state=fsm.state,
                    question_id=qid,
                    phase=phase,
                    default_used=True,
                    assumption=resolution.assumption,
                )
            else:
                self._emit_user_input_timeout(
                    run_id,
                    state=fsm.state,
                    question_id=qid,
                    phase=phase,
                    default_used=False,
                    assumption=None,
                )
            return resolution, qid

        if need_initial_plan:
            while True:
                try:
                    decision, plan_budget_err = await self._node_plan(
                        run_id, fsm, intake, usage, run_started
                    )
                except PlannerProviderError as exc:
                    safe_exc = redact_secrets(str(exc), secrets=self._secrets)
                    if intake.is_ambiguous and intake.repository_url is None:
                        logger.warning(
                            "Planner failed on ambiguous goal without repository URL; "
                            "falling back to user clarification (%s)",
                            safe_exc,
                            extra={"run_id": run_id},
                        )
                        fallback_rationale = (
                            "Goal lacks a valid public GitHub repository URL; "
                            "requesting clarification after planner failure."
                        )
                        self._emit(
                            EventType.PLANNING_COMPLETED,
                            run_id,
                            state=fsm.state,
                            message="Planner returned 'clarify'",
                            payload={"kind": "clarify", "rationale": fallback_rationale},
                        )
                        decision = PlannerDecision(
                            kind="clarify",
                            clarification_question=intake.clarification_reason
                            or (
                                "No GitHub repository URL was found in your goal. "
                                "Please provide a public URL like https://github.com/<owner>/<repo>."
                            ),
                            rationale=fallback_rationale,
                        )
                        plan_budget_err = None
                    else:
                        terminal_error = safe_exc
                        fsm.transition(AgentState.FAILED, reason=terminal_error)
                        self._emit(
                            EventType.RUN_FAILED,
                            run_id,
                            state=AgentState.FAILED,
                            message=terminal_error,
                            payload={"error_type": type(exc).__name__},
                        )
                        diag_ev, diag_report, diag_md = await self._build_diagnostic_report(
                            run_id=run_id,
                            intake=intake,
                            status=AgentState.FAILED,
                            step_records=step_records,
                            usage=usage,
                            extra_limitations=[*reflection_notes, terminal_error],
                        )
                        return self._build_run_result(
                            run_id=run_id,
                            intake=intake,
                            fsm=fsm,
                            usage=usage,
                            step_records=step_records,
                            active_plan=active_plan,
                            run_started=run_started,
                            evidence=diag_ev,
                            report=diag_report,
                            markdown=diag_md,
                            clarification_question=clarification_question,
                            clarification_answer=clarification_answer,
                            assumptions=assumptions,
                            error=terminal_error,
                        )

                if (
                    decision is not None
                    and intake.is_ambiguous
                    and intake.repository_url is None
                    and decision.kind != "clarify"
                ):
                    decision = PlannerDecision(
                        kind="clarify",
                        clarification_question=intake.clarification_reason
                        or (
                            "No GitHub repository URL was found in your goal. "
                            "Please provide a public URL like https://github.com/<owner>/<repo>."
                        ),
                        rationale=(
                            "Goal lacks a valid public GitHub repository URL; "
                            "clarification required before execution planning."
                        ),
                    )

                if decision is None:
                    terminal_error = redact_secrets(
                        plan_budget_err or "Planner call budget exhausted",
                        secrets=self._secrets,
                    )
                    if fsm.state != AgentState.FAILED and fsm.can_transition(AgentState.FAILED):
                        fsm.transition(AgentState.FAILED, reason=terminal_error)
                    self._emit(
                        EventType.RUN_FAILED,
                        run_id,
                        state=fsm.state,
                        message=terminal_error,
                        payload={"error_type": "BudgetExhausted"},
                    )
                    diag_ev, diag_report, diag_md = await self._build_diagnostic_report(
                        run_id=run_id,
                        intake=intake,
                        status=fsm.state,
                        step_records=step_records,
                        usage=usage,
                        extra_limitations=[*reflection_notes, terminal_error],
                    )
                    return self._build_run_result(
                        run_id=run_id,
                        intake=intake,
                        fsm=fsm,
                        usage=usage,
                        step_records=step_records,
                        active_plan=active_plan,
                        run_started=run_started,
                        evidence=diag_ev,
                        report=diag_report,
                        markdown=diag_md,
                        clarification_question=clarification_question,
                        clarification_answer=clarification_answer,
                        assumptions=assumptions,
                        error=terminal_error,
                    )

                if decision.kind == "clarify" or decision.plan is None:
                    clarification_question = decision.clarification_question or (
                        "Please clarify the target repository URL or review scope."
                    )
                    resolution, qid = await _clarify_wait_or_suspend(
                        phase="planning",
                        question=clarification_question,
                        rationale=decision.rationale,
                    )
                    if resolution is None:
                        return self._build_run_result(
                            run_id=run_id,
                            intake=intake,
                            fsm=fsm,
                            usage=usage,
                            step_records=step_records,
                            active_plan=None,
                            run_started=run_started,
                            clarification_question=clarification_question,
                            clarification_answer=clarification_answer,
                            pending_question_id=qid,
                            assumptions=assumptions,
                        )
                    if resolution.resumed_by == "timeout_failed" or resolution.answer is None:
                        terminal_error = "User input timed out awaiting goal clarification"
                        fsm.transition(AgentState.FAILED, reason=terminal_error)
                        self._emit(
                            EventType.RUN_FAILED,
                            run_id,
                            state=fsm.state,
                            message=terminal_error,
                            payload={"error_type": "UserInputTimeout"},
                        )
                        diag_ev, diag_report, diag_md = await self._build_diagnostic_report(
                            run_id=run_id,
                            intake=intake,
                            status=fsm.state,
                            step_records=step_records,
                            usage=usage,
                            extra_limitations=[*reflection_notes, terminal_error],
                        )
                        return self._build_run_result(
                            run_id=run_id,
                            intake=intake,
                            fsm=fsm,
                            usage=usage,
                            step_records=step_records,
                            active_plan=None,
                            run_started=run_started,
                            evidence=diag_ev,
                            report=diag_report,
                            markdown=diag_md,
                            clarification_question=clarification_question,
                            assumptions=assumptions,
                            error=terminal_error,
                        )
                    clarification_answer = resolution.answer
                    intake = _apply_clarification_to_intake(intake, resolution.answer)
                    continue

                self._emit(
                    EventType.PLAN_CREATED,
                    run_id,
                    state=fsm.state,
                    message=decision.plan.explanation or "Initial plan created",
                    payload=self._serialize_plan_payload(decision.plan),
                )
                validated_plan = self._node_validate_plan(run_id, fsm, decision.plan)
                if validated_plan is None:
                    fsm.transition(AgentState.FAILED, reason="Initial plan failed validation")
                    terminal_error = "Initial plan rejected by PlanValidator"
                    self._emit(
                        EventType.RUN_FAILED,
                        run_id,
                        state=fsm.state,
                        message=terminal_error,
                        payload={"error_type": "PlanValidationError"},
                    )
                    diag_ev, diag_report, diag_md = await self._build_diagnostic_report(
                        run_id=run_id,
                        intake=intake,
                        status=fsm.state,
                        step_records=step_records,
                        usage=usage,
                        extra_limitations=[*reflection_notes, terminal_error],
                    )
                    return self._build_run_result(
                        run_id=run_id,
                        intake=intake,
                        fsm=fsm,
                        usage=usage,
                        step_records=step_records,
                        active_plan=decision.plan,
                        run_started=run_started,
                        evidence=diag_ev,
                        report=diag_report,
                        markdown=diag_md,
                        clarification_question=clarification_question,
                        clarification_answer=clarification_answer,
                        assumptions=assumptions,
                        error=terminal_error,
                    )
                active_plan = validated_plan
                break

        executor = PlanExecutor(
            self._registry,
            self._event_bus,
            fault_injector=self._fault_injector,
            clock=self._clock,
        )

        async def _handle_replan(replan_src: ExecutionOutcome) -> bool:
            """Run replan loop/clarify until a validated revised plan is set or terminal."""
            nonlocal active_plan, intake, terminal_error, ran_post_execution_synthesis
            nonlocal final_evidence, final_report, final_markdown, clarification_question
            nonlocal clarification_answer, pending_question_id
            while True:
                try:
                    replan_decision, budget_err = await self._node_replan(
                        run_id,
                        fsm,
                        intake,
                        replan_src,
                        step_records,
                        usage,
                        run_started,
                    )
                except PlannerProviderError as exc:
                    terminal_error = str(exc)
                    (
                        final_evidence,
                        final_report,
                        final_markdown,
                        ran_post_execution_synthesis,
                    ) = await self._finalize_failure_or_partial(
                        run_id=run_id,
                        fsm=fsm,
                        intake=intake,
                        step_records=step_records,
                        usage=usage,
                        run_started=run_started,
                        reflection_notes=reflection_notes,
                        terminal_error=terminal_error,
                        error_type=type(exc).__name__,
                        any_partial=any_partial,
                    )
                    return False

                if replan_decision is None:
                    terminal_error = budget_err or replan_src.error
                    (
                        final_evidence,
                        final_report,
                        final_markdown,
                        ran_post_execution_synthesis,
                    ) = await self._finalize_failure_or_partial(
                        run_id=run_id,
                        fsm=fsm,
                        intake=intake,
                        step_records=step_records,
                        usage=usage,
                        run_started=run_started,
                        reflection_notes=reflection_notes,
                        terminal_error=terminal_error or "Recovery exhausted",
                        error_type="BudgetExhausted",
                        any_partial=any_partial,
                    )
                    return False

                if replan_decision.kind == "clarify" or replan_decision.plan is None:
                    clarification_question = replan_decision.clarification_question or (
                        "Clarification required to continue after tool failure."
                    )
                    resolution, qid = await _clarify_wait_or_suspend(
                        phase="replanning",
                        question=clarification_question,
                        rationale=replan_decision.rationale,
                        replan_outcome=replan_src,
                    )
                    if resolution is None:
                        pending_question_id = qid
                        return False
                    if resolution.resumed_by == "timeout_failed" or resolution.answer is None:
                        terminal_error = "User input timed out awaiting replanning clarification"
                        (
                            final_evidence,
                            final_report,
                            final_markdown,
                            ran_post_execution_synthesis,
                        ) = await self._finalize_failure_or_partial(
                            run_id=run_id,
                            fsm=fsm,
                            intake=intake,
                            step_records=step_records,
                            usage=usage,
                            run_started=run_started,
                            reflection_notes=reflection_notes,
                            terminal_error=terminal_error,
                            error_type="UserInputTimeout",
                            any_partial=any_partial,
                        )
                        return False
                    clarification_answer = resolution.answer
                    intake = _apply_clarification_to_intake(intake, resolution.answer)
                    continue

                self._emit(
                    EventType.PLAN_UPDATED,
                    run_id,
                    state=fsm.state,
                    message=replan_decision.plan.explanation or "Revised plan generated",
                    payload={
                        **self._serialize_plan_payload(replan_decision.plan),
                        "phase": "replan",
                    },
                )
                completed_ids = {
                    sid for sid, rec in step_records.items() if rec.status == StepStatus.SUCCEEDED
                }
                remaining_step_cap = max(0, self._budget.max_executed_steps - usage.executed_steps)
                validated_revised = self._node_validate_plan(
                    run_id,
                    fsm,
                    replan_decision.plan,
                    max_steps_allowed=remaining_step_cap,
                    completed_step_ids=completed_ids,
                )
                if validated_revised is None:
                    terminal_error = "Revised plan rejected by PlanValidator"
                    (
                        final_evidence,
                        final_report,
                        final_markdown,
                        ran_post_execution_synthesis,
                    ) = await self._finalize_failure_or_partial(
                        run_id=run_id,
                        fsm=fsm,
                        intake=intake,
                        step_records=step_records,
                        usage=usage,
                        run_started=run_started,
                        reflection_notes=reflection_notes,
                        terminal_error=terminal_error,
                        error_type="PlanValidationError",
                        any_partial=any_partial,
                    )
                    return False

                active_plan = validated_revised
                return True

        suspended_pause_meta: dict[str, Any] = {}

        async def _on_step_user_input(
            step: PlanStep, pause_data: dict[str, Any]
        ) -> UserInputResolution | None:
            nonlocal clarification_question, clarification_answer
            nonlocal paused_step_id, pending_question_id
            question = str(pause_data.get("question") or step.purpose or step.title)
            default_answer = pause_data.get("default_answer")
            raw_choices = pause_data.get("choices")
            step_timeout = pause_data.get("timeout_seconds")
            clarification_question = question
            qid = self._user_input.open_prompt(
                run_id,
                question=question,
                default_answer=default_answer if isinstance(default_answer, str) else None,
                choices=raw_choices if isinstance(raw_choices, list | tuple) else None,
            )
            pending_question_id = qid
            paused_step_id = step.id
            fsm.transition(
                AgentState.AWAITING_USER_INPUT,
                reason=f"Step '{step.id}' requires user input",
            )
            self._run_states[run_id] = fsm.state
            self._emit_user_input_required(
                run_id,
                state=fsm.state,
                question=question,
                question_id=qid,
                phase="executing_step",
                step_id=step.id,
                default_answer=default_answer if isinstance(default_answer, str) else None,
                choices=raw_choices if isinstance(raw_choices, list | tuple) else None,
            )
            if not live_wait:
                suspended_pause_meta.clear()
                suspended_pause_meta.update(
                    {
                        "question_id": qid,
                        "question": question,
                        "default_answer": (
                            default_answer if isinstance(default_answer, str) else None
                        ),
                        "choices": (
                            tuple(c for c in raw_choices if isinstance(c, str))
                            if isinstance(raw_choices, list | tuple)
                            else None
                        ),
                    }
                )
                return None

            effective_timeout = self._resolve_wait_timeout(
                user_input_timeout_seconds,
                float(step_timeout) if isinstance(step_timeout, int | float) else None,
                run_started,
            )
            try:
                resolution = await self._user_input.await_answer(
                    run_id,
                    question_id=qid,
                    timeout_seconds=effective_timeout,
                )
            except asyncio.CancelledError:
                self._user_input.cancel_prompt(run_id)
                raise

            if resolution.resumed_by == "user" and resolution.answer is not None:
                clarification_answer = resolution.answer
                self._emit_user_input_received(
                    run_id,
                    state=fsm.state,
                    question_id=qid,
                    phase="executing_step",
                    step_id=step.id,
                    answer_length=len(resolution.answer),
                )
                fsm.transition(
                    AgentState.EXECUTING,
                    reason=f"User input received for step '{step.id}'",
                )
                self._run_states[run_id] = fsm.state
            elif resolution.resumed_by == "timeout_default" and resolution.answer is not None:
                clarification_answer = resolution.answer
                if resolution.assumption:
                    assumptions.append(resolution.assumption)
                    reflection_notes.append(resolution.assumption)
                self._emit_user_input_timeout(
                    run_id,
                    state=fsm.state,
                    question_id=qid,
                    phase="executing_step",
                    default_used=True,
                    assumption=resolution.assumption,
                    step_id=step.id,
                )
                fsm.transition(
                    AgentState.EXECUTING,
                    reason=f"Default answer applied on timeout for step '{step.id}'",
                )
                self._run_states[run_id] = fsm.state
            else:
                self._emit_user_input_timeout(
                    run_id,
                    state=fsm.state,
                    question_id=qid,
                    phase="executing_step",
                    default_used=False,
                    assumption=None,
                    step_id=step.id,
                )
            return resolution

        if pending_replan_outcome is not None:
            should_continue = await _handle_replan(pending_replan_outcome)
            if not should_continue:
                if not ran_post_execution_synthesis and fsm.state != AgentState.AWAITING_USER_INPUT:
                    (
                        final_evidence,
                        final_report,
                        final_markdown,
                    ) = await self._build_diagnostic_report(
                        run_id=run_id,
                        intake=intake,
                        status=fsm.state,
                        step_records=step_records,
                        usage=usage,
                        extra_limitations=(
                            reflection_notes + ([terminal_error] if terminal_error else [])
                        ),
                    )
                return self._build_run_result(
                    run_id=run_id,
                    intake=intake,
                    fsm=fsm,
                    usage=usage,
                    step_records=step_records,
                    active_plan=active_plan,
                    run_started=run_started,
                    evidence=final_evidence,
                    report=final_report,
                    markdown=final_markdown,
                    clarification_question=clarification_question,
                    clarification_answer=clarification_answer,
                    paused_step_id=paused_step_id,
                    pending_question_id=pending_question_id,
                    assumptions=assumptions,
                    error=terminal_error,
                )

        assert active_plan is not None
        while True:
            fsm.transition(AgentState.EXECUTING, reason="Executing validated plan")
            self._run_states[run_id] = fsm.state
            outcome = await executor.execute_plan(
                run_id=run_id,
                plan=active_plan,
                budget=self._budget,
                usage=usage,
                step_records=step_records,
                run_started=run_started,
                workspace_path=workspace_path,
                user_input_handler=_on_step_user_input,
            )
            workspace_path = outcome.workspace_path
            if workspace_path:
                tracked_workspace_paths.append(workspace_path)

            if outcome.status == "paused" and outcome.paused_step is not None:
                qid = str(suspended_pause_meta["question_id"])
                question = str(suspended_pause_meta["question"])
                self._paused_runs[run_id] = _PausedRunState(
                    run_id=run_id,
                    phase="executing_step",
                    question_id=qid,
                    question=question,
                    default_answer=suspended_pause_meta.get("default_answer"),
                    choices=suspended_pause_meta.get("choices"),
                    fsm=fsm,
                    intake=intake,
                    usage=usage,
                    step_records=step_records,
                    active_plan=active_plan,
                    workspace_path=workspace_path,
                    tracked_workspace_paths=tracked_workspace_paths,
                    excluded_paths=excluded_paths,
                    reflection_notes=reflection_notes,
                    assumptions=assumptions,
                    any_partial=any_partial,
                    run_started=run_started,
                    paused_step=outcome.paused_step,
                    pause_request=outcome.pause_request,
                    client_ip=client_ip,
                    last_answer=clarification_answer,
                )
                return self._build_run_result(
                    run_id=run_id,
                    intake=intake,
                    fsm=fsm,
                    usage=usage,
                    step_records=step_records,
                    active_plan=active_plan,
                    run_started=run_started,
                    clarification_question=question,
                    clarification_answer=clarification_answer,
                    paused_step_id=outcome.paused_step.id,
                    pending_question_id=qid,
                    assumptions=assumptions,
                )

            if outcome.status in ("completed", "partial"):
                if outcome.status == "partial":
                    any_partial = True
                refl_plan, refl_note = await self._node_reflect(
                    run_id,
                    fsm,
                    intake,
                    step_records,
                    usage,
                    run_started,
                )
                if refl_note:
                    reflection_notes.append(refl_note)
                if refl_plan is not None:
                    active_plan = refl_plan
                    continue

                target_state = (
                    AgentState.PARTIAL_COMPLETION if any_partial else AgentState.COMPLETED
                )
                (
                    final_evidence,
                    final_report,
                    final_markdown,
                ) = await self._finalize_with_synthesis(
                    run_id=run_id,
                    fsm=fsm,
                    intake=intake,
                    target_state=target_state,
                    step_records=step_records,
                    usage=usage,
                    run_started=run_started,
                    extra_limitations=reflection_notes,
                    terminal_error=None,
                )
                ran_post_execution_synthesis = True
                break

            if outcome.status in ("aborted", "budget_exhausted"):
                terminal_error = outcome.error
                (
                    final_evidence,
                    final_report,
                    final_markdown,
                    ran_post_execution_synthesis,
                ) = await self._finalize_failure_or_partial(
                    run_id=run_id,
                    fsm=fsm,
                    intake=intake,
                    step_records=step_records,
                    usage=usage,
                    run_started=run_started,
                    reflection_notes=reflection_notes,
                    terminal_error=terminal_error,
                    error_type=outcome.error_type or outcome.status,
                    any_partial=any_partial,
                )
                break

            # outcome.status == "replan_needed"
            should_continue = await _handle_replan(outcome)
            if not should_continue:
                break

        if not ran_post_execution_synthesis and fsm.state != AgentState.AWAITING_USER_INPUT:
            final_evidence, final_report, final_markdown = await self._build_diagnostic_report(
                run_id=run_id,
                intake=intake,
                status=fsm.state,
                step_records=step_records,
                usage=usage,
                extra_limitations=(reflection_notes + ([terminal_error] if terminal_error else [])),
            )

        return self._build_run_result(
            run_id=run_id,
            intake=intake,
            fsm=fsm,
            usage=usage,
            step_records=step_records,
            active_plan=active_plan,
            run_started=run_started,
            evidence=final_evidence,
            report=final_report,
            markdown=final_markdown,
            clarification_question=clarification_question,
            clarification_answer=clarification_answer,
            paused_step_id=paused_step_id if fsm.state == AgentState.AWAITING_USER_INPUT else None,
            pending_question_id=pending_question_id
            if fsm.state == AgentState.AWAITING_USER_INPUT
            else None,
            assumptions=assumptions,
            error=terminal_error,
        )

    async def run(
        self,
        raw_goal: str,
        *,
        run_id: str | None = None,
        initial_workspace_path: str | None = None,
        client_ip: str | None = None,
        wait_for_user_input: bool = False,
        user_input_timeout_seconds: float | None = None,
    ) -> AgentRunResult:
        """Execute a complete single-agent plan-and-execute review lifecycle."""
        effective_run_id = run_id or uuid4().hex[:12]
        self._user_input.clear_run(effective_run_id)
        self._paused_runs.pop(effective_run_id, None)
        run_started = self._clock()
        fsm = AgentStateMachine(effective_run_id, self._event_bus)
        usage = BudgetUsage()
        self._bind_planner_run(effective_run_id, usage)
        step_records: dict[str, StepExecutionRecord] = {}
        tracked_workspace_paths: list[str] = []
        excluded_paths: set[Path] = set()
        if initial_workspace_path:
            with contextlib.suppress(OSError):
                excluded_paths.add(Path(initial_workspace_path).resolve())
        self._run_states[effective_run_id] = fsm.state
        cleanup_executed = False

        def _cleanup_once() -> None:
            nonlocal cleanup_executed
            if cleanup_executed or effective_run_id in self._paused_runs:
                return
            cleanup_executed = True
            self._cleanup_run_state_and_workspaces(
                effective_run_id,
                step_records,
                tracked_workspace_paths,
                excluded_paths=excluded_paths,
            )

        async def _execute_lifecycle() -> AgentRunResult:
            try:
                intake = parse_goal_intake(raw_goal)
            except GoalIntakeError as exc:
                safe_exc = redact_secrets(str(exc), secrets=self._secrets)
                fsm.transition(AgentState.FAILED, reason=safe_exc)
                self._emit(
                    EventType.RUN_FAILED,
                    effective_run_id,
                    state=AgentState.FAILED,
                    message=safe_exc,
                    payload={"error_type": "GoalIntakeError"},
                )
                failed_intake = GoalIntake(
                    raw_goal=(
                        redact_secrets(raw_goal, secrets=self._secrets) if raw_goal else "<empty>"
                    ),
                    normalized_goal="<invalid>",
                    is_ambiguous=True,
                    clarification_reason=safe_exc,
                )
                _, diag_report, diag_md = await self._build_diagnostic_report(
                    run_id=effective_run_id,
                    intake=failed_intake,
                    status=AgentState.FAILED,
                    step_records=step_records,
                    usage=usage,
                    extra_limitations=[safe_exc],
                )
                return self._build_run_result(
                    run_id=effective_run_id,
                    intake=failed_intake,
                    fsm=fsm,
                    usage=usage,
                    step_records=step_records,
                    active_plan=None,
                    run_started=run_started,
                    report=diag_report,
                    markdown=diag_md,
                    error=safe_exc,
                )

            fsm.transition(AgentState.GOAL_RECEIVED, reason="Goal accepted")
            self._emit(
                EventType.GOAL_RECEIVED,
                effective_run_id,
                state=fsm.state,
                message=intake.normalized_goal,
                payload={
                    "repository_url": intake.repository_url,
                    "scopes": [s.value for s in intake.scopes],
                    "is_ambiguous": intake.is_ambiguous,
                },
            )
            return await self._execute_review_flow(
                run_id=effective_run_id,
                fsm=fsm,
                intake=intake,
                usage=usage,
                step_records=step_records,
                active_plan=None,
                workspace_path=initial_workspace_path,
                tracked_workspace_paths=tracked_workspace_paths,
                excluded_paths=excluded_paths,
                reflection_notes=[],
                assumptions=[],
                any_partial=False,
                run_started=run_started,
                wait_for_user_input=wait_for_user_input,
                user_input_timeout_seconds=user_input_timeout_seconds,
                client_ip=client_ip,
                need_initial_plan=True,
            )

        async def _run_protected() -> AgentRunResult:
            try:
                result = await _execute_lifecycle()
                self._run_states[effective_run_id] = result.final_state
                return result
            except asyncio.CancelledError:
                self._mark_cancelled(effective_run_id, fsm)
                raise
            except Exception as exc:
                self._mark_unhandled_failure(effective_run_id, fsm, exc)
                raise
            finally:
                _cleanup_once()

        return await self._run_with_limits(
            effective_run_id,
            _run_protected,
            client_ip=client_ip,
        )

    def _apply_step_answer(
        self,
        paused: _PausedRunState,
        *,
        question_id: str,
        answer: str,
        resumed_by: Literal["user", "timeout_default"],
        assumption: str | None = None,
    ) -> None:
        step = paused.paused_step
        assert step is not None
        result = ToolResult(
            tool_name=step.tool_name,
            success=True,
            summary=(
                f"User input received for question '{question_id}'"
                if resumed_by == "user"
                else f"Default answer applied after timeout ({question_id})"
            ),
            data={
                "question": paused.question,
                "question_id": question_id,
                "answer": answer,
                "resumed_by": resumed_by,
                "assumption": assumption,
            },
        )
        step.status = StepStatus.SUCCEEDED
        step.error = None
        paused.step_records[step.id] = StepExecutionRecord(
            step_id=step.id,
            tool_name=step.tool_name,
            status=StepStatus.SUCCEEDED,
            attempts=[],
            result=result,
        )
        if paused.active_plan is not None:
            for candidate in paused.active_plan.steps:
                if candidate.id == step.id:
                    candidate.status = StepStatus.SUCCEEDED
                    candidate.error = None
        self._emit(
            EventType.STEP_COMPLETED,
            paused.run_id,
            state=paused.fsm.state,
            step_id=step.id,
            message=result.summary,
            payload={"tool_name": step.tool_name, "attempts": 1, "duration_ms": 0.0},
        )

    async def _continue_paused_run(
        self,
        paused: _PausedRunState,
        *,
        wait_for_user_input: bool,
        user_input_timeout_seconds: float | None,
    ) -> AgentRunResult:
        run_id = paused.run_id
        self._bind_planner_run(run_id, paused.usage)
        cleanup_executed = False

        def _cleanup_once() -> None:
            nonlocal cleanup_executed
            if cleanup_executed or run_id in self._paused_runs:
                return
            cleanup_executed = True
            self._cleanup_run_state_and_workspaces(
                run_id,
                paused.step_records,
                paused.tracked_workspace_paths,
                excluded_paths=paused.excluded_paths,
            )

        async def _resume_protected() -> AgentRunResult:
            try:
                result = await self._execute_review_flow(
                    run_id=run_id,
                    fsm=paused.fsm,
                    intake=paused.intake,
                    usage=paused.usage,
                    step_records=paused.step_records,
                    active_plan=paused.active_plan,
                    workspace_path=paused.workspace_path,
                    tracked_workspace_paths=paused.tracked_workspace_paths,
                    excluded_paths=paused.excluded_paths,
                    reflection_notes=paused.reflection_notes,
                    assumptions=paused.assumptions,
                    any_partial=paused.any_partial,
                    run_started=paused.run_started,
                    wait_for_user_input=wait_for_user_input,
                    user_input_timeout_seconds=user_input_timeout_seconds,
                    client_ip=paused.client_ip,
                    need_initial_plan=(paused.phase == "planning"),
                    pending_replan_outcome=(
                        paused.replan_outcome if paused.phase == "replanning" else None
                    ),
                    last_question=paused.question,
                    last_answer=paused.last_answer,
                )
                self._run_states[run_id] = result.final_state
                return result
            except asyncio.CancelledError:
                self._mark_cancelled(run_id, paused.fsm)
                raise
            except Exception as exc:
                self._mark_unhandled_failure(run_id, paused.fsm, exc)
                raise
            finally:
                _cleanup_once()

        return await self._run_with_limits(
            run_id,
            _resume_protected,
            client_ip=paused.client_ip,
        )

    async def resume_run(
        self,
        run_id: str,
        user_input: str,
        *,
        question_id: str | None = None,
        wait_for_user_input: bool = False,
        user_input_timeout_seconds: float | None = None,
    ) -> AgentRunResult:
        """Resume a run suspended in AWAITING_USER_INPUT using validated `user_input`."""
        qid, validated_answer = self._user_input.submit_answer(
            run_id,
            user_input,
            question_id=question_id,
        )
        paused = self._paused_runs.get(run_id)
        if paused is None:
            raise UserInputNotPendingError(
                f"Run '{run_id}' does not have a suspended pause snapshot; "
                "use submit_user_input() for active live-wait runs."
            )
        self._user_input.complete_prompt(run_id, qid)
        self._paused_runs.pop(run_id, None)
        paused.last_answer = validated_answer

        self._emit_user_input_received(
            run_id,
            state=paused.fsm.state,
            question_id=qid,
            phase=paused.phase,
            answer_length=len(validated_answer),
            step_id=paused.paused_step.id if paused.paused_step else None,
        )

        if paused.phase in ("planning", "replanning"):
            paused.intake = _apply_clarification_to_intake(paused.intake, validated_answer)
        else:
            self._apply_step_answer(
                paused,
                question_id=qid,
                answer=validated_answer,
                resumed_by="user",
            )

        return await self._continue_paused_run(
            paused,
            wait_for_user_input=wait_for_user_input,
            user_input_timeout_seconds=user_input_timeout_seconds,
        )

    async def timeout_paused_run(
        self,
        run_id: str,
        *,
        question_id: str | None = None,
        wait_for_user_input: bool = False,
        user_input_timeout_seconds: float | None = None,
    ) -> AgentRunResult:
        """Apply wait timeout policy (default resume or failure) to a suspended paused run."""
        resolution = self._user_input.resolve_timeout_now(run_id, question_id=question_id)
        paused = self._paused_runs.pop(run_id, None)
        if paused is None:
            raise UserInputNotPendingError(f"Run '{run_id}' is not suspended.")

        step_id = paused.paused_step.id if paused.paused_step else None
        if resolution.resumed_by == "timeout_default" and resolution.answer is not None:
            if resolution.assumption:
                paused.assumptions.append(resolution.assumption)
                paused.reflection_notes.append(resolution.assumption)
            self._emit_user_input_timeout(
                run_id,
                state=paused.fsm.state,
                question_id=resolution.question_id,
                phase=paused.phase,
                default_used=True,
                assumption=resolution.assumption,
                step_id=step_id,
            )
            paused.last_answer = resolution.answer
            if paused.phase in ("planning", "replanning"):
                paused.intake = _apply_clarification_to_intake(paused.intake, resolution.answer)
            else:
                self._apply_step_answer(
                    paused,
                    question_id=resolution.question_id,
                    answer=resolution.answer,
                    resumed_by="timeout_default",
                    assumption=resolution.assumption,
                )
            return await self._continue_paused_run(
                paused,
                wait_for_user_input=wait_for_user_input,
                user_input_timeout_seconds=user_input_timeout_seconds,
            )

        self._emit_user_input_timeout(
            run_id,
            state=paused.fsm.state,
            question_id=resolution.question_id,
            phase=paused.phase,
            default_used=False,
            assumption=None,
            step_id=step_id,
        )
        timeout_msg = "User input timed out"
        try:
            if paused.phase == "executing_step" and paused.paused_step is not None:
                step = paused.paused_step
                step.status = StepStatus.FAILED
                step.error = timeout_msg
                paused.step_records[step.id] = StepExecutionRecord(
                    step_id=step.id,
                    tool_name=step.tool_name,
                    status=StepStatus.FAILED,
                    attempts=[],
                    result=None,
                )
                self._emit(
                    EventType.STEP_FAILED,
                    run_id,
                    state=paused.fsm.state,
                    step_id=step.id,
                    message=timeout_msg,
                    payload={"tool_name": step.tool_name, "error_type": "UserInputTimeout"},
                )
            ev, rpt, md, ran_synth = await self._finalize_failure_or_partial(
                run_id=run_id,
                fsm=paused.fsm,
                intake=paused.intake,
                step_records=paused.step_records,
                usage=paused.usage,
                run_started=paused.run_started,
                reflection_notes=paused.reflection_notes,
                terminal_error=timeout_msg,
                error_type="UserInputTimeout",
                any_partial=paused.any_partial,
            )
            if not ran_synth:
                ev, rpt, md = await self._build_diagnostic_report(
                    run_id=run_id,
                    intake=paused.intake,
                    status=paused.fsm.state,
                    step_records=paused.step_records,
                    usage=paused.usage,
                    extra_limitations=[*paused.reflection_notes, timeout_msg],
                )
            self._run_states[run_id] = paused.fsm.state
            return self._build_run_result(
                run_id=run_id,
                intake=paused.intake,
                fsm=paused.fsm,
                usage=paused.usage,
                step_records=paused.step_records,
                active_plan=paused.active_plan,
                run_started=paused.run_started,
                evidence=ev,
                report=rpt,
                markdown=md,
                clarification_question=paused.question,
                assumptions=paused.assumptions,
                error=timeout_msg,
            )
        finally:
            self._cleanup_run_state_and_workspaces(
                run_id,
                paused.step_records,
                paused.tracked_workspace_paths,
                excluded_paths=paused.excluded_paths,
            )

    async def cancel_run(
        self,
        run_id: str,
        *,
        reason: str = "Cancelled while awaiting user input",
    ) -> AgentRunResult | None:
        """Cancel an active or suspended waiting prompt and finalize workspace cleanup."""
        self._user_input.cancel_prompt(run_id)
        paused = self._paused_runs.pop(run_id, None)
        if paused is None:
            return None

        try:
            if paused.paused_step is not None and paused.paused_step.status == StepStatus.PENDING:
                paused.paused_step.status = StepStatus.FAILED
                paused.paused_step.error = reason
            if paused.fsm.can_transition(AgentState.CANCELLED):
                paused.fsm.transition(AgentState.CANCELLED, reason=reason)
            self._run_states[run_id] = paused.fsm.state
            self._emit(
                EventType.RUN_CANCELLED,
                run_id,
                state=paused.fsm.state,
                step_id=paused.paused_step.id if paused.paused_step else None,
                message=reason,
            )
            ev, rpt, md = await self._build_diagnostic_report(
                run_id=run_id,
                intake=paused.intake,
                status=paused.fsm.state,
                step_records=paused.step_records,
                usage=paused.usage,
                extra_limitations=[*paused.reflection_notes, reason],
            )
            return self._build_run_result(
                run_id=run_id,
                intake=paused.intake,
                fsm=paused.fsm,
                usage=paused.usage,
                step_records=paused.step_records,
                active_plan=paused.active_plan,
                run_started=paused.run_started,
                evidence=ev,
                report=rpt,
                markdown=md,
                clarification_question=paused.question,
                assumptions=paused.assumptions,
                error=reason,
            )
        finally:
            self._cleanup_run_state_and_workspaces(
                run_id,
                paused.step_records,
                paused.tracked_workspace_paths,
                excluded_paths=paused.excluded_paths,
            )


def build_orchestrator_from_settings(
    settings: Settings | None = None,
    *,
    registry: ToolRegistry | None = None,
    planner: PlannerProvider | None = None,
    event_bus: EventBus | None = None,
    budget: ExecutionBudget | None = None,
    validator: PlanValidator | None = None,
    fault_injector: FaultInjector | None = None,
    clock: Callable[[], float] = time.monotonic,
    enable_reflection: bool | None = None,
    enable_llm_synthesis: bool | None = None,
    synthesizer: ReportSynthesizer | None = None,
    gemini_transport: httpx.AsyncBaseTransport | None = None,
    groq_transport: httpx.AsyncBaseTransport | None = None,
    github_client: GitHubClient | None = None,
    workspace_manager: WorkspaceManager | None = None,
    osv_transport: httpx.AsyncBaseTransport | None = None,
    visitor_credentials: VisitorCredentials | None = None,
    hosted_limiter: HostedRunLimiter | None = None,
    enforce_wall_timeout: bool | None = None,
    user_input_coordinator: UserInputCoordinator | None = None,
) -> AgentOrchestrator:
    """Build an AgentOrchestrator wired with reflection, synthesis, BYOK, and hosted budgets."""
    cfg = settings or get_settings()
    visitor_secrets = visitor_credentials.secret_values() if visitor_credentials else ()
    secret_values = [*cfg.configured_secret_values(), *visitor_secrets]
    effective_bus = event_bus or EventBus(secrets=secret_values)
    effective_registry = registry or ToolRegistry()
    if registry is None:
        register_phase2_tools(
            effective_registry,
            settings=cfg,
            workspace_manager=workspace_manager,
            github_client=github_client,
            osv_transport=osv_transport,
        )

    effective_planner = planner or build_planner_from_settings(
        cfg,
        event_bus=effective_bus,
        gemini_transport=gemini_transport,
        groq_transport=groq_transport,
        visitor_credentials=visitor_credentials,
    )

    if budget is None:
        effective_budget = ExecutionBudget(
            max_run_seconds=cfg.effective_max_wall_seconds(),
            max_archive_bytes=cfg.effective_max_archive_bytes(),
            max_files=cfg.effective_max_files(),
        )
    elif cfg.is_hosted:
        effective_budget = budget.model_copy(
            update={
                "max_run_seconds": min(budget.max_run_seconds, cfg.effective_max_wall_seconds()),
                "max_archive_bytes": (
                    min(budget.max_archive_bytes, cfg.effective_max_archive_bytes())
                    if budget.max_archive_bytes is not None
                    else cfg.effective_max_archive_bytes()
                ),
                "max_files": (
                    min(budget.max_files, cfg.effective_max_files())
                    if budget.max_files is not None
                    else cfg.effective_max_files()
                ),
            }
        )
    else:
        effective_budget = budget

    effective_limiter = hosted_limiter or (
        HostedRunLimiter.from_settings(cfg, clock=clock) if cfg.is_hosted else None
    )
    effective_wall_enforce = cfg.is_hosted if enforce_wall_timeout is None else enforce_wall_timeout

    use_reflection = cfg.llm_enable_reflection if enable_reflection is None else enable_reflection
    use_synthesis = (
        cfg.llm_enable_synthesis if enable_llm_synthesis is None else enable_llm_synthesis
    )

    return AgentOrchestrator(
        planner=effective_planner,
        registry=effective_registry,
        event_bus=effective_bus,
        budget=effective_budget,
        validator=validator,
        fault_injector=fault_injector,
        clock=clock,
        enable_reflection=use_reflection,
        enable_llm_synthesis=use_synthesis,
        synthesizer=synthesizer,
        secrets=secret_values,
        workspace_manager=workspace_manager,
        hosted_limiter=effective_limiter,
        enforce_wall_timeout=effective_wall_enforce,
        user_input_coordinator=user_input_coordinator,
    )
