"""CodeScout Phase 3 single-agent core and orchestration exports."""

from codescout.agent.evidence import normalize_evidence
from codescout.agent.executor import ExecutionOutcome, PlanExecutor
from codescout.agent.fault_injection import FailureType, FaultInjector, FaultSpec, parse_fault_spec
from codescout.agent.hosted_budget import (
    HostedBudgetExceededError,
    HostedBudgetPolicy,
    HostedBudgetViolation,
    HostedRunLimiter,
)
from codescout.agent.intake import GoalIntakeError, parse_goal_intake
from codescout.agent.orchestrator import AgentOrchestrator, build_orchestrator_from_settings
from codescout.agent.state_machine import (
    ALLOWED_TRANSITIONS,
    AgentStateMachine,
    InvalidStateTransitionError,
)
from codescout.agent.synthesis import (
    ReportSynthesizer,
    apply_grounding_guardrails,
    build_deterministic_report,
    render_markdown_report,
)
from codescout.agent.user_input import (
    DuplicateUserInputError,
    InvalidUserInputError,
    UserInputCoordinator,
    UserInputNotPendingError,
    UserInputQuestionMismatchError,
    UserInputResolution,
    UserInputTimeoutError,
    validate_user_input,
)
from codescout.agent.validator import PlanValidationError, PlanValidator

__all__ = [
    "ALLOWED_TRANSITIONS",
    "AgentOrchestrator",
    "AgentStateMachine",
    "DuplicateUserInputError",
    "ExecutionOutcome",
    "FailureType",
    "FaultInjector",
    "FaultSpec",
    "GoalIntakeError",
    "HostedBudgetExceededError",
    "HostedBudgetPolicy",
    "HostedBudgetViolation",
    "HostedRunLimiter",
    "InvalidStateTransitionError",
    "InvalidUserInputError",
    "PlanExecutor",
    "PlanValidationError",
    "PlanValidator",
    "ReportSynthesizer",
    "UserInputCoordinator",
    "UserInputNotPendingError",
    "UserInputQuestionMismatchError",
    "UserInputResolution",
    "UserInputTimeoutError",
    "apply_grounding_guardrails",
    "build_deterministic_report",
    "build_orchestrator_from_settings",
    "normalize_evidence",
    "parse_fault_spec",
    "parse_goal_intake",
    "render_markdown_report",
    "validate_user_input",
]
