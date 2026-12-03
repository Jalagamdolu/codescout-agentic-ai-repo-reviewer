"""Isolated per-run lifecycle manager for concurrent agent executions and SSE streams."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx

from codescout.agent.evidence import normalize_evidence
from codescout.agent.fault_injection import FaultInjector, FaultSpec, parse_fault_spec
from codescout.agent.hosted_budget import HostedRunLimiter
from codescout.agent.intake import parse_goal_intake
from codescout.agent.orchestrator import AgentOrchestrator, build_orchestrator_from_settings
from codescout.agent.state_machine import TERMINAL_STATES
from codescout.agent.synthesis import build_deterministic_report, render_markdown_report
from codescout.agent.user_input import UserInputNotPendingError
from codescout.api.schemas import (
    AnswerResponse,
    CancelResponse,
    CreateRunRequest,
    InvalidRunIdError,
    ReportResponse,
    RunStatusSnapshot,
    validate_run_id,
)
from codescout.config import Settings, get_settings
from codescout.events.bus import EventBus
from codescout.events.trace_writer import TraceWriter
from codescout.llm.base import PlannerProvider
from codescout.llm.types import VisitorCredentials
from codescout.logging import get_logger
from codescout.models.agent import AgentRunResult
from codescout.models.enums import AgentState, EventType
from codescout.models.events import AgentEvent
from codescout.models.report import ReviewReport
from codescout.redaction import redact_secrets, sanitize_error_detail
from codescout.services.github import GitHubClient
from codescout.services.workspace import WorkspaceManager

logger = get_logger("api.run_manager")

PlannerFactory = Callable[[str, VisitorCredentials | None, EventBus], PlannerProvider]
OrchestratorFactory = Callable[..., AgentOrchestrator]


class RunNotFoundError(KeyError):
    """Raised when a requested `run_id` does not exist in the RunManager."""


class ReportNotReadyError(RuntimeError):
    """Raised when `GET /runs/{run_id}/report` is requested before the run terminates."""

    def __init__(self, run_id: str, status: AgentState) -> None:
        self.run_id = run_id
        self.status = status
        super().__init__(
            f"Report is not ready for run '{run_id}' (current state: '{status.value}')"
        )


@dataclass
class ManagedRun:
    """Isolated runtime record owned strictly by a single `run_id`."""

    run_id: str
    goal: str
    orchestrator: AgentOrchestrator
    event_bus: EventBus
    trace_writer: TraceWriter
    trace_path: Path
    client_ip: str | None
    created_at: datetime
    updated_at: datetime
    secret_values: tuple[str, ...]
    wait_for_user_input: bool
    user_input_timeout_seconds: float | None
    state: AgentState = AgentState.IDLE
    task: asyncio.Task[AgentRunResult | None] | None = None
    result: AgentRunResult | None = None
    fallback_report: ReviewReport | None = None
    fallback_markdown: str | None = None
    error: str | None = None
    cancel_requested: bool = False
    cleaned_up: bool = False
    terminal_event: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def is_terminal(self) -> bool:
        """Whether this managed run has reached a terminal lifecycle state."""
        return self.state in TERMINAL_STATES


class RunManager:
    """Coordinates isolated concurrent runs, quotas, BYOK scoping, and clean shutdown."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        workspace_manager: WorkspaceManager | None = None,
        hosted_limiter: HostedRunLimiter | None = None,
        clock: Callable[[], float] = time.monotonic,
        planner_factory: PlannerFactory | None = None,
        orchestrator_factory: OrchestratorFactory | None = None,
        gemini_transport: httpx.AsyncBaseTransport | None = None,
        groq_transport: httpx.AsyncBaseTransport | None = None,
        github_client: GitHubClient | None = None,
        osv_transport: httpx.AsyncBaseTransport | None = None,
        wait_for_user_input: bool = True,
        max_retained_runs: int = 200,
    ) -> None:
        self._settings = settings or get_settings()
        self._clock = clock
        self._workspace_manager = workspace_manager or WorkspaceManager(
            base_dir=self._settings.codescout_workspace_dir / "runs"
        )
        self._limiter = hosted_limiter or HostedRunLimiter.from_settings(
            self._settings,
            clock=clock,
        )
        self._planner_factory = planner_factory
        self._orchestrator_factory = orchestrator_factory or build_orchestrator_from_settings
        self._gemini_transport = gemini_transport
        self._groq_transport = groq_transport
        self._github_client = github_client
        self._osv_transport = osv_transport
        self._wait_for_user_input = wait_for_user_input
        self._max_retained_runs = max(10, max_retained_runs)

        self._runs: dict[str, ManagedRun] = {}
        self._run_order: list[str] = []
        self._shutting_down = False

    @property
    def settings(self) -> Settings:
        """Return effective configuration bound to this manager."""
        return self._settings

    @property
    def limiter(self) -> HostedRunLimiter:
        """Return the shared hosted concurrency and rate limiter."""
        return self._limiter

    @property
    def active_run_count(self) -> int:
        """Return count of active non-terminal runs currently tracked."""
        return sum(1 for rec in self._runs.values() if not rec.is_terminal)

    def _get_record(self, run_id: str) -> ManagedRun:
        cleaned = validate_run_id(run_id)
        rec = self._runs.get(cleaned)
        if rec is None:
            raise RunNotFoundError(f"Run '{cleaned}' not found")
        return rec

    @staticmethod
    def _build_fault_injector(raw_specs: list[str]) -> FaultInjector:
        if not raw_specs:
            return FaultInjector(enabled=False)
        specs: list[FaultSpec] = [parse_fault_spec(raw) for raw in raw_specs]
        return FaultInjector(specs=specs, enabled=True)

    @staticmethod
    def _build_visitor_credentials(request: CreateRunRequest) -> VisitorCredentials | None:
        if request.gemini_api_key is None and request.groq_api_key is None:
            return None
        return VisitorCredentials(
            gemini_api_key=request.gemini_api_key,
            groq_api_key=request.groq_api_key,
        )

    def _sync_record_state_from_event(self, rec: ManagedRun, event: AgentEvent) -> None:
        if event.state is not None:
            rec.state = event.state
            rec.updated_at = datetime.now(UTC)

    def _evict_oldest_terminal_if_needed(self) -> None:
        while len(self._run_order) >= self._max_retained_runs:
            evicted = False
            for idx, candidate_id in enumerate(self._run_order):
                rec = self._runs.get(candidate_id)
                if rec is None or rec.is_terminal:
                    self._run_order.pop(idx)
                    self._runs.pop(candidate_id, None)
                    evicted = True
                    break
            if not evicted:
                break

    def _finalize_fallback_diagnostic(
        self,
        rec: ManagedRun,
        *,
        status: AgentState,
        error_message: str,
    ) -> None:
        if rec.result is not None and rec.result.report is not None:
            return
        safe_err = sanitize_error_detail(error_message, secrets=rec.secret_values, max_len=400)
        try:
            intake = parse_goal_intake(rec.goal)
            repo_url = intake.repository_url
            normalized_goal = intake.normalized_goal
        except Exception:
            repo_url = None
            normalized_goal = redact_secrets(rec.goal, secrets=rec.secret_values)
        evidence = normalize_evidence(
            run_id=rec.run_id,
            goal=normalized_goal,
            repository_url=repo_url,
            status=status,
            step_records={},
            extra_limitations=[safe_err] if safe_err else [],
            secrets=rec.secret_values,
        )
        report = build_deterministic_report(evidence, secrets=rec.secret_values)
        markdown = render_markdown_report(report, secrets=rec.secret_values)
        rec.fallback_report = report
        rec.fallback_markdown = markdown
        rec.error = safe_err or None

    async def _run_background(self, rec: ManagedRun) -> AgentRunResult | None:
        wall_seconds = self._limiter.policy.max_wall_seconds
        run_started = self._clock()
        try:
            result = await asyncio.wait_for(
                rec.orchestrator.run(
                    rec.goal,
                    run_id=rec.run_id,
                    client_ip=rec.client_ip,
                    wait_for_user_input=rec.wait_for_user_input,
                    user_input_timeout_seconds=rec.user_input_timeout_seconds,
                ),
                timeout=wall_seconds,
            )
            rec.result = result
            rec.state = result.final_state
            rec.error = result.error
            rec.updated_at = datetime.now(UTC)
            if result.report is None and result.final_state in TERMINAL_STATES:
                self._finalize_fallback_diagnostic(
                    rec,
                    status=result.final_state,
                    error_message=result.error
                    or f"Run ended in state '{result.final_state.value}'",
                )
            return result
        except TimeoutError:
            timeout_msg = f"Run exceeded maximum wall-clock limit ({wall_seconds}s)"
            rec.state = AgentState.FAILED
            rec.error = timeout_msg
            rec.updated_at = datetime.now(UTC)
            if not rec.event_bus.closed:
                with contextlib.suppress(Exception):
                    rec.event_bus.publish(
                        AgentEvent(
                            event_type=EventType.BUDGET_EXHAUSTED,
                            run_id=rec.run_id,
                            state=AgentState.FAILED,
                            message=timeout_msg,
                            payload={"budget_type": "max_wall_seconds", "limit": wall_seconds},
                        )
                    )
                    rec.event_bus.publish(
                        AgentEvent(
                            event_type=EventType.RUN_FAILED,
                            run_id=rec.run_id,
                            state=AgentState.FAILED,
                            message=timeout_msg,
                            payload={"error_type": "WallClockTimeout"},
                        )
                    )
            self._finalize_fallback_diagnostic(
                rec,
                status=AgentState.FAILED,
                error_message=timeout_msg,
            )
            return None
        except asyncio.CancelledError:
            rec.cancel_requested = True
            rec.state = AgentState.CANCELLED
            rec.updated_at = datetime.now(UTC)
            if not rec.event_bus.closed:
                has_cancel_event = any(
                    ev.event_type == EventType.RUN_CANCELLED
                    for ev in rec.event_bus.history
                    if ev.run_id == rec.run_id
                )
                if not has_cancel_event:
                    with contextlib.suppress(Exception):
                        rec.event_bus.publish(
                            AgentEvent(
                                event_type=EventType.RUN_CANCELLED,
                                run_id=rec.run_id,
                                state=AgentState.CANCELLED,
                                message="Review run cancelled",
                            )
                        )
            self._finalize_fallback_diagnostic(
                rec,
                status=AgentState.CANCELLED,
                error_message="Review run cancelled",
            )
            return None
        except Exception as exc:
            safe_msg = sanitize_error_detail(
                str(exc) or type(exc).__name__, secrets=rec.secret_values
            )
            rec.state = AgentState.FAILED
            rec.error = safe_msg
            rec.updated_at = datetime.now(UTC)
            logger.warning(
                "Managed run %s failed unexpectedly: %s",
                rec.run_id,
                safe_msg,
                extra={"run_id": rec.run_id},
            )
            if not rec.event_bus.closed:
                has_failed_event = any(
                    ev.event_type == EventType.RUN_FAILED
                    for ev in rec.event_bus.history
                    if ev.run_id == rec.run_id
                )
                if not has_failed_event:
                    with contextlib.suppress(Exception):
                        rec.event_bus.publish(
                            AgentEvent(
                                event_type=EventType.RUN_FAILED,
                                run_id=rec.run_id,
                                state=AgentState.FAILED,
                                message=safe_msg or "Run execution failed",
                                payload={"error_type": type(exc).__name__},
                            )
                        )
            self._finalize_fallback_diagnostic(
                rec,
                status=AgentState.FAILED,
                error_message=safe_msg or "Run execution failed",
            )
            return None
        finally:
            if rec.state not in TERMINAL_STATES and not rec.orchestrator.has_pending_user_input(
                rec.run_id
            ):
                rec.state = AgentState.FAILED
            self._limiter.release(rec.run_id)
            if rec.result is not None and rec.result.duration_ms == 0.0:
                elapsed_ms = round(max(0.0, self._clock() - run_started) * 1000.0, 3)
                rec.result = rec.result.model_copy(update={"duration_ms": elapsed_ms})
            if rec.is_terminal:
                rec.cleaned_up = True
                rec.event_bus.close()
                rec.terminal_event.set()
            elif not rec.orchestrator.has_pending_user_input(rec.run_id):
                rec.terminal_event.set()

    async def create_run(
        self,
        request: CreateRunRequest,
        *,
        client_ip: str | None = None,
        run_id: str | None = None,
        wait_for_user_input: bool | None = None,
    ) -> RunStatusSnapshot:
        """Validate request, enforce quotas/BYOK isolation, and start an isolated run task."""
        if self._shutting_down:
            raise RuntimeError("RunManager is shutting down and cannot accept new runs")

        effective_run_id = validate_run_id(run_id) if run_id is not None else uuid4().hex[:12]
        if effective_run_id in self._runs:
            raise InvalidRunIdError(f"Run ID '{effective_run_id}' is already registered")

        # Validate goal intake, fault specs, and BYOK credentials before claiming quota.
        _ = parse_goal_intake(request.goal)
        fault_injector = self._build_fault_injector(request.inject_faults)
        visitor_credentials = self._build_visitor_credentials(request)

        effective_wait = (
            self._wait_for_user_input if wait_for_user_input is None else wait_for_user_input
        )

        # Acquire concurrency + hourly per-IP quota synchronously before launching task.
        self._limiter.acquire(
            effective_run_id,
            client_ip=client_ip,
        )

        try:
            self._evict_oldest_terminal_if_needed()

            visitor_secrets = visitor_credentials.secret_values() if visitor_credentials else ()
            all_secrets = tuple(
                dict.fromkeys([*self._settings.configured_secret_values(), *visitor_secrets])
            )
            trace_path = self._settings.codescout_trace_dir / effective_run_id / "trace.jsonl"
            trace_writer = TraceWriter(trace_path, secrets=all_secrets)
            event_bus = EventBus(trace_writer=trace_writer, secrets=all_secrets)

            custom_planner: PlannerProvider | None = None
            if self._planner_factory is not None:
                custom_planner = self._planner_factory(
                    effective_run_id,
                    visitor_credentials,
                    event_bus,
                )

            orchestrator = self._orchestrator_factory(
                self._settings,
                planner=custom_planner,
                event_bus=event_bus,
                fault_injector=fault_injector,
                clock=self._clock,
                gemini_transport=self._gemini_transport,
                groq_transport=self._groq_transport,
                github_client=self._github_client,
                workspace_manager=self._workspace_manager,
                osv_transport=self._osv_transport,
                visitor_credentials=visitor_credentials,
                hosted_limiter=None,
                enforce_wall_timeout=False,
            )

            now = datetime.now(UTC)
            record = ManagedRun(
                run_id=effective_run_id,
                goal=request.goal,
                orchestrator=orchestrator,
                event_bus=event_bus,
                trace_writer=trace_writer,
                trace_path=trace_path,
                client_ip=client_ip,
                created_at=now,
                updated_at=now,
                secret_values=all_secrets,
                wait_for_user_input=effective_wait,
                user_input_timeout_seconds=request.user_input_timeout_seconds,
            )
            event_bus.add_listener(lambda ev, r=record: self._sync_record_state_from_event(r, ev))

            self._runs[effective_run_id] = record
            self._run_order.append(effective_run_id)
            record.task = asyncio.create_task(
                self._run_background(record),
                name=f"codescout-run-{effective_run_id}",
            )
            return self.get_run_status(effective_run_id)
        except Exception:
            self._limiter.release(effective_run_id)
            raise

    def get_run_status(self, run_id: str) -> RunStatusSnapshot:
        """Return a sanitized status snapshot for `run_id`."""
        rec = self._get_record(run_id)
        awaiting = rec.state == AgentState.AWAITING_USER_INPUT or (
            rec.orchestrator.has_pending_user_input(rec.run_id)
        )
        pending_qid = rec.orchestrator.user_input.pending_question_id(rec.run_id)
        clarification_q = rec.result.clarification_question if rec.result is not None else None
        paused_step = rec.result.paused_step_id if rec.result is not None else None
        if awaiting and clarification_q is None:
            for ev in reversed(rec.event_bus.history):
                if ev.run_id == rec.run_id and ev.event_type == EventType.USER_INPUT_REQUIRED:
                    clarification_q = ev.message or None
                    if pending_qid is None and isinstance(ev.payload.get("question_id"), str):
                        pending_qid = ev.payload["question_id"]
                    if paused_step is None:
                        paused_step = ev.step_id
                    break

        has_report = (rec.result is not None and rec.result.report is not None) or (
            rec.fallback_report is not None
        )
        return RunStatusSnapshot(
            run_id=rec.run_id,
            status=rec.state,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
            is_terminal=rec.is_terminal,
            has_report=has_report,
            awaiting_user_input=awaiting,
            pending_question_id=pending_qid,
            clarification_question=clarification_q,
            paused_step_id=paused_step,
            error=rec.error,
        )

    def get_event_bus(self, run_id: str) -> EventBus:
        """Return the isolated EventBus owned by `run_id`."""
        return self._get_record(run_id).event_bus

    def is_run_terminal(self, run_id: str) -> bool:
        """Return True when `run_id` has finished and closed its event stream."""
        rec = self._get_record(run_id)
        return rec.is_terminal or rec.event_bus.closed

    def get_trace_jsonl(self, run_id: str) -> str:
        """Return serialized secret-redacted JSONL trace lines for `run_id`."""
        rec = self._get_record(run_id)
        events = rec.trace_writer.read_events()
        if not events:
            events = [ev for ev in rec.event_bus.history if ev.run_id == rec.run_id]
        if not events:
            return ""
        return "\n".join(ev.model_dump_json() for ev in events) + "\n"

    async def wait_for_run(self, run_id: str, *, timeout: float | None = None) -> RunStatusSnapshot:
        """Await background completion (or suspended pause) of `run_id`."""
        rec = self._get_record(run_id)
        if rec.task is not None and not rec.task.done():
            if timeout is not None:
                await asyncio.wait_for(asyncio.shield(rec.task), timeout=timeout)
            else:
                await asyncio.shield(rec.task)
        return self.get_run_status(run_id)

    async def submit_answer(
        self,
        run_id: str,
        answer: str,
        *,
        question_id: str | None = None,
    ) -> AnswerResponse:
        """Deliver clarification input to a waiting or paused run."""
        rec = self._get_record(run_id)
        if rec.is_terminal:
            raise UserInputNotPendingError(
                f"Run '{rec.run_id}' has already terminated in state '{rec.state.value}'."
            )

        # Case A: actively awaiting inside live background task.
        if rec.task is not None and not rec.task.done():
            rec.orchestrator.submit_user_input(rec.run_id, answer, question_id=question_id)
            rec.updated_at = datetime.now(UTC)
            return AnswerResponse(
                run_id=rec.run_id,
                accepted=True,
                status=rec.state,
                question_id=question_id,
            )

        # Case B: suspended pause snapshot (`wait_for_user_input=False`).
        if rec.orchestrator.has_pending_user_input(rec.run_id):
            validated_qid, _ = rec.orchestrator.user_input.preview_validate_answer(
                rec.run_id,
                answer,
                question_id=question_id,
            )

            async def _resume() -> AgentRunResult | None:
                try:
                    resumed = await rec.orchestrator.resume_run(
                        rec.run_id,
                        answer,
                        question_id=validated_qid,
                        wait_for_user_input=rec.wait_for_user_input,
                        user_input_timeout_seconds=rec.user_input_timeout_seconds,
                    )
                    rec.result = resumed
                    rec.state = resumed.final_state
                    rec.error = resumed.error
                    rec.updated_at = datetime.now(UTC)
                    return resumed
                except Exception as exc:
                    safe_msg = sanitize_error_detail(
                        str(exc) or type(exc).__name__,
                        secrets=rec.secret_values,
                    )
                    rec.state = AgentState.FAILED
                    rec.error = safe_msg
                    self._finalize_fallback_diagnostic(
                        rec,
                        status=AgentState.FAILED,
                        error_message=safe_msg,
                    )
                    return None
                finally:
                    if rec.is_terminal:
                        rec.event_bus.close()
                        rec.terminal_event.set()

            rec.task = asyncio.create_task(_resume(), name=f"codescout-resume-{rec.run_id}")
            return AnswerResponse(
                run_id=rec.run_id,
                accepted=True,
                status=AgentState.EXECUTING,
                question_id=validated_qid,
            )

        raise UserInputNotPendingError(f"Run '{rec.run_id}' is not awaiting user input.")

    async def cancel_run(
        self,
        run_id: str,
        *,
        reason: str = "Cancellation requested by client",
    ) -> CancelResponse:
        """Cancel an active or paused run cleanly and ensure resources are released."""
        rec = self._get_record(run_id)
        if rec.is_terminal:
            return CancelResponse(
                run_id=rec.run_id,
                status=rec.state,
                cancelled=False,
                message=f"Run already ended in state '{rec.state.value}'",
            )

        rec.cancel_requested = True
        rec.orchestrator.user_input.cancel_prompt(rec.run_id)

        if rec.task is not None and not rec.task.done():
            rec.task.cancel()
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(asyncio.shield(rec.task), timeout=5.0)
        elif rec.orchestrator.has_pending_user_input(rec.run_id):
            cancelled_res = await rec.orchestrator.cancel_run(rec.run_id, reason=reason)
            if cancelled_res is not None:
                rec.result = cancelled_res
                rec.state = cancelled_res.final_state
                rec.error = cancelled_res.error
            else:
                rec.state = AgentState.CANCELLED
            rec.event_bus.close()
            rec.terminal_event.set()

        if rec.state not in TERMINAL_STATES:
            rec.state = AgentState.CANCELLED
            self._finalize_fallback_diagnostic(
                rec,
                status=AgentState.CANCELLED,
                error_message=reason,
            )
            rec.event_bus.close()
            rec.terminal_event.set()

        self._limiter.release(rec.run_id)
        rec.updated_at = datetime.now(UTC)
        return CancelResponse(
            run_id=rec.run_id,
            status=rec.state,
            cancelled=True,
            message="Run cancelled",
        )

    def get_report(self, run_id: str) -> ReportResponse:
        """Return the validated final ReviewReport if the run has finished."""
        rec = self._get_record(run_id)
        if not rec.is_terminal:
            raise ReportNotReadyError(rec.run_id, rec.state)

        result = rec.result
        if result is not None and result.report is not None:
            markdown = result.markdown_report or render_markdown_report(
                result.report,
                secrets=rec.secret_values,
            )
            return ReportResponse(
                run_id=rec.run_id,
                status=rec.state,
                report=result.report,
                markdown_report=markdown,
                clarification_question=result.clarification_question,
                assumptions=list(result.assumptions),
                error=rec.error or result.error,
                duration_ms=result.duration_ms,
                provider_calls=list(result.provider_calls),
            )

        if rec.fallback_report is None:
            self._finalize_fallback_diagnostic(
                rec,
                status=rec.state,
                error_message=rec.error or f"Run ended in state '{rec.state.value}'",
            )
        assert rec.fallback_report is not None
        assert rec.fallback_markdown is not None
        return ReportResponse(
            run_id=rec.run_id,
            status=rec.state,
            report=rec.fallback_report,
            markdown_report=rec.fallback_markdown,
            error=rec.error,
        )

    def cleanup_run(self, run_id: str) -> bool:
        """Remove a completed/cancelled run record and its managed workspaces."""
        rec = self._get_record(run_id)
        if not rec.is_terminal:
            raise RuntimeError(f"Cannot clean up active run '{rec.run_id}' before cancellation")
        with contextlib.suppress(Exception):
            self._workspace_manager.cleanup_run(rec.run_id)
        self._limiter.release(rec.run_id)
        rec.event_bus.close()
        self._runs.pop(rec.run_id, None)
        if rec.run_id in self._run_order:
            self._run_order.remove(rec.run_id)
        return True

    async def shutdown(self, *, timeout_per_run: float = 5.0) -> None:
        """Gracefully cancel all active runs, close streams, and clean up resources."""
        self._shutting_down = True
        active_tasks: list[asyncio.Task[AgentRunResult | None]] = []

        for rec in list(self._runs.values()):
            rec.orchestrator.user_input.cancel_prompt(rec.run_id)
            if rec.task is not None and not rec.task.done():
                rec.cancel_requested = True
                rec.task.cancel()
                active_tasks.append(rec.task)
            elif not rec.is_terminal and rec.orchestrator.has_pending_user_input(rec.run_id):
                with contextlib.suppress(Exception):
                    await rec.orchestrator.cancel_run(
                        rec.run_id,
                        reason="Application shutdown",
                    )

        if active_tasks:
            _done, pending = await asyncio.wait(
                active_tasks,
                timeout=max(0.5, timeout_per_run),
            )
            for leftover in pending:
                leftover.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        for rec in list(self._runs.values()):
            with contextlib.suppress(Exception):
                self._workspace_manager.cleanup_run(rec.run_id)
            self._limiter.release(rec.run_id)
            rec.event_bus.close()
            rec.terminal_event.set()
