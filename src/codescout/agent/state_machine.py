"""Explicit finite state machine governing the CodeScout single-agent lifecycle."""

from __future__ import annotations

from codescout.events.bus import EventBus
from codescout.logging import get_logger
from codescout.models.enums import AgentState, EventType
from codescout.models.events import AgentEvent

logger = get_logger("agent.state_machine")

ALLOWED_TRANSITIONS: dict[AgentState, frozenset[AgentState]] = {
    AgentState.IDLE: frozenset({AgentState.GOAL_RECEIVED, AgentState.FAILED, AgentState.CANCELLED}),
    AgentState.GOAL_RECEIVED: frozenset(
        {
            AgentState.PLANNING,
            AgentState.AWAITING_USER_INPUT,
            AgentState.FAILED,
            AgentState.CANCELLED,
        }
    ),
    AgentState.PLANNING: frozenset(
        {
            AgentState.PLAN_VALIDATION,
            AgentState.AWAITING_USER_INPUT,
            AgentState.FAILED,
            AgentState.CANCELLED,
        }
    ),
    AgentState.PLAN_VALIDATION: frozenset(
        {
            AgentState.EXECUTING,
            AgentState.SYNTHESIZING,
            AgentState.PARTIAL_COMPLETION,
            AgentState.FAILED,
            AgentState.CANCELLED,
        }
    ),
    AgentState.EXECUTING: frozenset(
        {
            AgentState.RECOVERING,
            AgentState.REPLANNING,
            AgentState.AWAITING_USER_INPUT,
            AgentState.SYNTHESIZING,
            AgentState.COMPLETED,
            AgentState.PARTIAL_COMPLETION,
            AgentState.FAILED,
            AgentState.CANCELLED,
        }
    ),
    AgentState.RECOVERING: frozenset(
        {
            AgentState.EXECUTING,
            AgentState.REPLANNING,
            AgentState.SYNTHESIZING,
            AgentState.PARTIAL_COMPLETION,
            AgentState.FAILED,
            AgentState.CANCELLED,
        }
    ),
    AgentState.REPLANNING: frozenset(
        {
            AgentState.PLAN_VALIDATION,
            AgentState.AWAITING_USER_INPUT,
            AgentState.SYNTHESIZING,
            AgentState.PARTIAL_COMPLETION,
            AgentState.FAILED,
            AgentState.CANCELLED,
        }
    ),
    AgentState.SYNTHESIZING: frozenset(
        {
            AgentState.COMPLETED,
            AgentState.PARTIAL_COMPLETION,
            AgentState.FAILED,
            AgentState.CANCELLED,
        }
    ),
    AgentState.AWAITING_USER_INPUT: frozenset(
        {
            AgentState.PLANNING,
            AgentState.EXECUTING,
            AgentState.REPLANNING,
            AgentState.PARTIAL_COMPLETION,
            AgentState.FAILED,
            AgentState.CANCELLED,
        }
    ),
    AgentState.COMPLETED: frozenset(),
    AgentState.PARTIAL_COMPLETION: frozenset(),
    AgentState.FAILED: frozenset(),
    AgentState.CANCELLED: frozenset(),
}

TERMINAL_STATES: frozenset[AgentState] = frozenset(
    {
        AgentState.COMPLETED,
        AgentState.PARTIAL_COMPLETION,
        AgentState.FAILED,
        AgentState.CANCELLED,
    }
)


class InvalidStateTransitionError(ValueError):
    """Raised when attempting an illegal transition in AgentStateMachine."""


class AgentStateMachine:
    """Deterministic state machine with transition validation and event emission."""

    def __init__(self, run_id: str, event_bus: EventBus) -> None:
        self._run_id = run_id
        self._event_bus = event_bus
        self._state = AgentState.IDLE
        self._history: list[tuple[AgentState, AgentState]] = []

    @property
    def state(self) -> AgentState:
        """Current lifecycle state."""
        return self._state

    @property
    def is_terminal(self) -> bool:
        """Whether the current state is terminal (not paused or running)."""
        return self._state in TERMINAL_STATES

    @property
    def history(self) -> list[tuple[AgentState, AgentState]]:
        """Ordered list of (from_state, to_state) transitions."""
        return list(self._history)

    def can_transition(self, to_state: AgentState) -> bool:
        """Check whether `to_state` is valid from the current state."""
        return to_state in ALLOWED_TRANSITIONS.get(self._state, frozenset())

    def transition(self, to_state: AgentState, *, reason: str = "") -> AgentState:
        """Transition to `to_state`, emitting a STATE_CHANGED event."""
        if not self.can_transition(to_state):
            raise InvalidStateTransitionError(
                f"Illegal transition from '{self._state.value}' to '{to_state.value}'"
            )

        previous = self._state
        self._state = to_state
        self._history.append((previous, to_state))
        logger.info(
            "State transition %s -> %s%s",
            previous.value,
            to_state.value,
            f" ({reason})" if reason else "",
            extra={"run_id": self._run_id},
        )
        self._event_bus.publish(
            AgentEvent(
                event_type=EventType.STATE_CHANGED,
                run_id=self._run_id,
                state=to_state,
                message=reason or f"{previous.value} -> {to_state.value}",
                payload={"from_state": previous.value, "to_state": to_state.value},
            )
        )
        return to_state
