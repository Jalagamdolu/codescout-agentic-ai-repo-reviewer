"""Core enumerations for CodeScout state, execution steps, findings, and events."""

from __future__ import annotations

from enum import StrEnum


class AgentState(StrEnum):
    """Lifecycle states of the single-agent plan-and-execute state machine."""

    IDLE = "idle"
    GOAL_RECEIVED = "goal_received"
    PLANNING = "planning"
    PLAN_VALIDATION = "plan_validation"
    EXECUTING = "executing"
    RECOVERING = "recovering"
    REPLANNING = "replanning"
    SYNTHESIZING = "synthesizing"
    AWAITING_USER_INPUT = "awaiting_user_input"
    COMPLETED = "completed"
    PARTIAL_COMPLETION = "partial_completion"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StepStatus(StrEnum):
    """Execution status for an individual DAG step."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    RETRIED = "retried"


class FailurePolicy(StrEnum):
    """Recovery behavior when a plan step fails."""

    RETRY_AND_ABORT = "retry_and_abort"
    RETRY_AND_SKIP = "retry_and_skip"
    RETRY_AND_REPLAN = "retry_and_replan"
    ABORT = "abort"


class ReviewScope(StrEnum):
    """High-level review focus areas extracted from a user goal."""

    FULL = "full"
    SECURITY = "security"
    QUALITY = "quality"
    COMPLEXITY = "complexity"
    DEPENDENCIES = "dependencies"
    DISCOVERY = "discovery"


class ProviderFailureCategory(StrEnum):
    """Categorized LLM provider failure modes for routing and observability."""

    CONFIGURATION = "configuration"
    AUTH = "auth"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    NETWORK = "network"
    SERVER_ERROR = "server_error"
    EMPTY_RESPONSE = "empty_response"
    REFUSAL = "refusal"
    MALFORMED_JSON = "malformed_json"
    SCHEMA_VALIDATION = "schema_validation"
    UNKNOWN = "unknown"


class FindingSeverity(StrEnum):
    """Normalized severity levels across analysis tools."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class FindingCategory(StrEnum):
    """Normalized finding categories aligned with CodeScout review domains."""

    QUALITY = "quality"
    SECURITY = "security"
    DEPENDENCY = "dependency"
    COMPLEXITY = "complexity"
    MAINTAINABILITY = "maintainability"


class EventType(StrEnum):
    """Typed event identifiers emitted onto the EventBus and SSE stream."""

    STATE_CHANGED = "state_changed"
    GOAL_RECEIVED = "goal_received"
    PLANNING_STARTED = "planning_started"
    PLANNING_COMPLETED = "planning_completed"
    PROVIDER_CALL = "provider_call"
    PROVIDER_FALLBACK = "provider_fallback"
    PLAN_CREATED = "plan_created"
    PLAN_UPDATED = "plan_updated"
    PLAN_VALIDATED = "plan_validated"
    PLAN_VALIDATION_FAILED = "plan_validation_failed"
    STEP_STARTED = "step_started"
    TOOL_ATTEMPT = "tool_attempt"
    STEP_COMPLETED = "step_completed"
    STEP_FAILED = "step_failed"
    STEP_RETRIED = "step_retried"
    TOOL_FALLBACK = "tool_fallback"
    REPLANNING = "replanning"
    REFLECTION_STARTED = "reflection_started"
    REFLECTION_COMPLETED = "reflection_completed"
    USER_INPUT_REQUIRED = "user_input_required"
    USER_INPUT_RECEIVED = "user_input_received"
    USER_INPUT_TIMEOUT = "user_input_timeout"
    BUDGET_EXHAUSTED = "budget_exhausted"
    LOG = "log"
    REPORT_READY = "report_ready"
    RUN_COMPLETED = "run_completed"
    RUN_PARTIAL = "run_partial"
    RUN_FAILED = "run_failed"
    RUN_CANCELLED = "run_cancelled"
    ERROR = "error"
