"""Per-run isolated user-input wait, validation, timeout, and resume coordination."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from typing import Literal
from uuid import uuid4


class UserInputError(ValueError):
    """Base error for user-input validation and coordination failures."""


class InvalidUserInputError(UserInputError):
    """Raised when a submitted answer is empty, malformed, or disallowed."""


class DuplicateUserInputError(RuntimeError):
    """Raised when submitting an answer after a prompt was already resolved or closed."""


class UserInputNotPendingError(RuntimeError):
    """Raised when attempting to submit input for a run that is not awaiting input."""


class UserInputQuestionMismatchError(InvalidUserInputError):
    """Raised when `question_id` does not match the currently pending prompt for that run."""


class UserInputTimeoutError(TimeoutError):
    """Raised when waiting for user input expires without an answer or fallback default."""


_MAX_USER_INPUT_LENGTH = 2000


def validate_user_input(
    raw_answer: str,
    *,
    choices: tuple[str, ...] | list[str] | None = None,
) -> str:
    """Validate and normalize user-submitted clarification text without accepting control chars."""
    if not isinstance(raw_answer, str):
        raise InvalidUserInputError("User input must be a string.")
    if any((ord(ch) < 32 and ch not in ("\n", "\t")) or ord(ch) == 127 for ch in raw_answer):
        raise InvalidUserInputError("User input contains invalid control characters.")
    cleaned = raw_answer.strip()
    if not cleaned:
        raise InvalidUserInputError("User input must not be empty or whitespace-only.")
    if len(cleaned) > _MAX_USER_INPUT_LENGTH:
        raise InvalidUserInputError(
            f"User input exceeds maximum length ({_MAX_USER_INPUT_LENGTH} characters)."
        )
    if choices:
        normalized_map = {choice.strip().casefold(): choice for choice in choices if choice.strip()}
        matched = normalized_map.get(cleaned.casefold())
        if matched is None:
            raise InvalidUserInputError(
                f"User input must match one of the allowed choices: {list(normalized_map.values())}"
            )
        return matched
    return cleaned


@dataclass(slots=True)
class UserInputResolution:
    """Outcome of awaiting or resolving an ask-user pause."""

    question_id: str
    answer: str | None
    resumed_by: Literal["user", "timeout_default", "timeout_failed", "cancelled"]
    assumption: str | None = None


@dataclass(slots=True)
class _PendingPromptSession:
    run_id: str
    question_id: str
    question: str
    default_answer: str | None
    choices: tuple[str, ...] | None
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[str]
    resolved: bool = False
    resolution_reason: str | None = None
    _resolved_answer: str | None = field(default=None)


class UserInputCoordinator:
    """Thread- and task-safe per-run coordinator for `AWAITING_USER_INPUT` waits."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, _PendingPromptSession] = {}
        self._closed_questions: dict[str, set[str]] = {}

    def has_pending(self, run_id: str) -> bool:
        """Return True iff `run_id` currently has an unresolved pending user prompt."""
        with self._lock:
            session = self._pending.get(run_id)
            return session is not None and not session.resolved

    def pending_question_id(self, run_id: str) -> str | None:
        """Return active `question_id` for `run_id`, if pending."""
        with self._lock:
            session = self._pending.get(run_id)
            if session is not None and not session.resolved:
                return session.question_id
            return None

    def open_prompt(
        self,
        run_id: str,
        *,
        question: str,
        question_id: str | None = None,
        default_answer: str | None = None,
        choices: list[str] | tuple[str, ...] | None = None,
    ) -> str:
        """Register an exclusive pending input session for `run_id` and return `question_id`."""
        loop = asyncio.get_running_loop()
        qid = question_id or f"q-{uuid4().hex[:10]}"
        normalized_choices = (
            tuple(c.strip() for c in choices if isinstance(c, str) and c.strip())
            if choices
            else None
        )
        session = _PendingPromptSession(
            run_id=run_id,
            question_id=qid,
            question=question,
            default_answer=default_answer,
            choices=normalized_choices,
            loop=loop,
            future=loop.create_future(),
        )
        with self._lock:
            existing = self._pending.get(run_id)
            if existing is not None and not existing.resolved:
                raise RuntimeError(f"Run '{run_id}' already has an active user-input prompt")
            self._pending[run_id] = session
        return qid

    def preview_validate_answer(
        self,
        run_id: str,
        raw_answer: str,
        *,
        question_id: str | None = None,
    ) -> tuple[str, str]:
        """Validate `raw_answer` and `question_id` without consuming the pending prompt."""
        with self._lock:
            closed_qids = self._closed_questions.get(run_id, set())
            if question_id is not None and question_id in closed_qids:
                raise DuplicateUserInputError(
                    f"User input for run '{run_id}' question '{question_id}' was already resolved."
                )
            session = self._pending.get(run_id)
            if session is None:
                raise UserInputNotPendingError(f"Run '{run_id}' is not awaiting user input.")
            if question_id is not None and question_id != session.question_id:
                raise UserInputQuestionMismatchError(
                    f"Question ID '{question_id}' does not match pending prompt for run '{run_id}'."
                )
            if session.resolved or session.future.done():
                raise DuplicateUserInputError(
                    f"User input for run '{run_id}' was already resolved "
                    f"({session.resolution_reason or 'completed'})."
                )
            validated = validate_user_input(raw_answer, choices=session.choices)
            return session.question_id, validated

    def submit_answer(
        self,
        run_id: str,
        raw_answer: str,
        *,
        question_id: str | None = None,
    ) -> tuple[str, str]:
        """Validate and deliver a user answer to a waiting run. Returns `(qid, cleaned_answer)`."""
        with self._lock:
            closed_qids = self._closed_questions.get(run_id, set())
            if question_id is not None and question_id in closed_qids:
                raise DuplicateUserInputError(
                    f"User input for run '{run_id}' question '{question_id}' was already resolved."
                )

            session = self._pending.get(run_id)
            if session is None:
                raise UserInputNotPendingError(f"Run '{run_id}' is not awaiting user input.")
            if question_id is not None and question_id != session.question_id:
                raise UserInputQuestionMismatchError(
                    f"Question ID '{question_id}' does not match pending prompt for run '{run_id}'."
                )
            if session.resolved or session.future.done():
                raise DuplicateUserInputError(
                    f"User input for run '{run_id}' was already resolved "
                    f"({session.resolution_reason or 'completed'})."
                )

            validated = validate_user_input(raw_answer, choices=session.choices)
            session.resolved = True
            session.resolution_reason = "user"
            session._resolved_answer = validated
            self._closed_questions.setdefault(run_id, set()).add(session.question_id)

            def _resolve() -> None:
                if not session.future.done():
                    session.future.set_result(validated)

            session.loop.call_soon_threadsafe(_resolve)
            return session.question_id, validated

    def cancel_prompt(self, run_id: str) -> bool:
        """Close and cancel any pending wait for `run_id` safely."""
        with self._lock:
            session = self._pending.pop(run_id, None)
            if session is None:
                return False
            already_done = session.resolved
            session.resolved = True
            session.resolution_reason = session.resolution_reason or "cancelled"
            self._closed_questions.setdefault(run_id, set()).add(session.question_id)

            def _cancel() -> None:
                if not session.future.done():
                    session.future.cancel()

            session.loop.call_soon_threadsafe(_cancel)
            return not already_done

    async def await_answer(
        self,
        run_id: str,
        *,
        question_id: str,
        timeout_seconds: float | None,
    ) -> UserInputResolution:
        """Await valid user input up to `timeout_seconds`, closing cleanly on timeout/cancel."""
        with self._lock:
            session = self._pending.get(run_id)
            if session is None or session.question_id != question_id:
                raise UserInputNotPendingError(
                    f"No active prompt '{question_id}' for run '{run_id}'."
                )
            fut = session.future
            default_answer = session.default_answer

        try:
            if timeout_seconds is not None:
                answer = await asyncio.wait_for(asyncio.shield(fut), timeout=timeout_seconds)
            else:
                answer = await fut
            return UserInputResolution(
                question_id=question_id,
                answer=answer,
                resumed_by="user",
            )
        except TimeoutError:
            # Close atomically under lock; check whether a valid user answer won the boundary race.
            with self._lock:
                if session.resolved and session._resolved_answer is not None:
                    self._pending.pop(run_id, None)
                    return UserInputResolution(
                        question_id=question_id,
                        answer=session._resolved_answer,
                        resumed_by="user",
                    )
                session.resolved = True
                session.resolution_reason = "timeout"
                self._pending.pop(run_id, None)
                self._closed_questions.setdefault(run_id, set()).add(question_id)
                if not fut.done():
                    fut.cancel()

            if default_answer is not None:
                validated_default = validate_user_input(default_answer, choices=session.choices)
                return UserInputResolution(
                    question_id=question_id,
                    answer=validated_default,
                    resumed_by="timeout_default",
                    assumption=(
                        f"Timed out awaiting user input; used default answer '{validated_default}'."
                    ),
                )
            return UserInputResolution(
                question_id=question_id,
                answer=None,
                resumed_by="timeout_failed",
            )
        except asyncio.CancelledError:
            with self._lock:
                session.resolved = True
                session.resolution_reason = "cancelled"
                self._pending.pop(run_id, None)
                self._closed_questions.setdefault(run_id, set()).add(question_id)
                if not fut.done():
                    fut.cancel()
            raise
        finally:
            with self._lock:
                current = self._pending.get(run_id)
                if current is session and session.resolved:
                    self._pending.pop(run_id, None)

    def complete_prompt(self, run_id: str, question_id: str | None = None) -> None:
        """Detach a resolved pending prompt while preserving closed-question tracking."""
        with self._lock:
            session = self._pending.get(run_id)
            if session is None:
                return
            if question_id is not None and session.question_id != question_id:
                return
            if session.resolved:
                self._pending.pop(run_id, None)

    def resolve_timeout_now(
        self,
        run_id: str,
        *,
        question_id: str | None = None,
    ) -> UserInputResolution:
        """Atomically expire a suspended pending prompt as timed out."""
        with self._lock:
            session = self._pending.get(run_id)
            if session is None:
                raise UserInputNotPendingError(f"Run '{run_id}' is not awaiting user input.")
            if question_id is not None and question_id != session.question_id:
                raise UserInputQuestionMismatchError(
                    f"Question ID '{question_id}' does not match pending prompt for run '{run_id}'."
                )
            if session.resolved or session.future.done():
                raise DuplicateUserInputError(
                    f"User input for run '{run_id}' was already resolved "
                    f"({session.resolution_reason or 'completed'})."
                )
            session.resolved = True
            session.resolution_reason = "timeout"
            self._pending.pop(run_id, None)
            self._closed_questions.setdefault(run_id, set()).add(session.question_id)

            def _cancel() -> None:
                if not session.future.done():
                    session.future.cancel()

            session.loop.call_soon_threadsafe(_cancel)
            default_answer = session.default_answer
            choices = session.choices
            qid = session.question_id

        if default_answer is not None:
            validated_default = validate_user_input(default_answer, choices=choices)
            return UserInputResolution(
                question_id=qid,
                answer=validated_default,
                resumed_by="timeout_default",
                assumption=(
                    f"Timed out awaiting user input; used default answer '{validated_default}'."
                ),
            )
        return UserInputResolution(
            question_id=qid,
            answer=None,
            resumed_by="timeout_failed",
        )

    def clear_run(self, run_id: str) -> None:
        """Clear all user-input coordination state for `run_id`."""
        self.cancel_prompt(run_id)
        with self._lock:
            self._closed_questions.pop(run_id, None)
