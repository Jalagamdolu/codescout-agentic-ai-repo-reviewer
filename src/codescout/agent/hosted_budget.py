"""Hosted-mode execution budgets, concurrency limits, and per-IP rate guardrails."""

from __future__ import annotations

import asyncio
import math
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field

from codescout.config import Settings

_T = TypeVar("_T")
_RATE_WINDOW_SECONDS = 3600.0


class HostedBudgetViolation(BaseModel):
    """Structured non-secret error payload when a hosted quota or budget is exceeded."""

    code: Literal[
        "concurrency_limit_exceeded",
        "rate_limit_exceeded",
        "archive_size_exceeded",
        "file_count_exceeded",
        "wall_time_exceeded",
    ]
    limit_name: str
    limit_value: int | float
    observed_value: int | float | None = None
    message: str
    retry_after_seconds: int | None = None


class HostedBudgetExceededError(RuntimeError):
    """Raised when a run exceeds configured hosted-mode concurrency, rate, or resource limits."""

    def __init__(self, violation: HostedBudgetViolation) -> None:
        self.violation = violation
        super().__init__(violation.message)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the structured violation cleanly for callers without exposing secrets."""
        return self.violation.model_dump(mode="json")


class HostedBudgetPolicy(BaseModel):
    """Effective hosted or local execution limits derived from `Settings`."""

    is_hosted: bool = False
    max_concurrent_runs: int = Field(default=1, ge=1, le=20)
    runs_per_ip_per_hour: int = Field(default=10, ge=1, le=1000)
    max_archive_bytes: int = Field(default=50 * 1024 * 1024, ge=1024)
    max_files: int = Field(default=5000, ge=1)
    max_wall_seconds: float = Field(default=300.0, gt=0.0)

    @classmethod
    def from_settings(cls, settings: Settings) -> HostedBudgetPolicy:
        """Build effective hosted/local policy honoring hosted tightening defaults."""
        return cls(
            is_hosted=settings.is_hosted,
            max_concurrent_runs=settings.max_concurrent_runs,
            runs_per_ip_per_hour=settings.runs_per_ip_per_hour,
            max_archive_bytes=settings.effective_max_archive_bytes(),
            max_files=settings.effective_max_files(),
            max_wall_seconds=settings.effective_max_wall_seconds(),
        )

    def validate_request_limits(
        self,
        *,
        requested_archive_bytes: int | None = None,
        requested_files: int | None = None,
        requested_wall_seconds: float | None = None,
    ) -> None:
        """Validate optional run overrides against effective archive, file, and wall caps."""
        if requested_archive_bytes is not None and requested_archive_bytes > self.max_archive_bytes:
            raise HostedBudgetExceededError(
                HostedBudgetViolation(
                    code="archive_size_exceeded",
                    limit_name="max_archive_bytes",
                    limit_value=self.max_archive_bytes,
                    observed_value=requested_archive_bytes,
                    message=(
                        f"Requested archive size ({requested_archive_bytes} bytes) exceeds "
                        f"limit ({self.max_archive_bytes} bytes)."
                    ),
                )
            )
        if requested_files is not None and requested_files > self.max_files:
            raise HostedBudgetExceededError(
                HostedBudgetViolation(
                    code="file_count_exceeded",
                    limit_name="max_files",
                    limit_value=self.max_files,
                    observed_value=requested_files,
                    message=(
                        f"Requested file count ({requested_files}) exceeds limit "
                        f"({self.max_files})."
                    ),
                )
            )
        if requested_wall_seconds is not None and requested_wall_seconds > self.max_wall_seconds:
            raise HostedBudgetExceededError(
                HostedBudgetViolation(
                    code="wall_time_exceeded",
                    limit_name="max_wall_seconds",
                    limit_value=self.max_wall_seconds,
                    observed_value=requested_wall_seconds,
                    message=(
                        f"Requested wall time ({requested_wall_seconds}s) exceeds limit "
                        f"({self.max_wall_seconds}s)."
                    ),
                )
            )


class HostedRunLimiter:
    """In-process hosted concurrency, per-IP hourly rate, and wall-clock execution guard."""

    def __init__(
        self,
        policy: HostedBudgetPolicy,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._policy = policy
        self._clock = clock
        self._lock = threading.Lock()
        self._active_runs: set[str] = set()
        self._ip_timestamps: dict[str, deque[float]] = {}

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> HostedRunLimiter:
        """Construct a `HostedRunLimiter` configured from `Settings`."""
        return cls(HostedBudgetPolicy.from_settings(settings), clock=clock)

    @property
    def policy(self) -> HostedBudgetPolicy:
        """Return effective budget policy."""
        return self._policy

    @property
    def active_run_count(self) -> int:
        """Number of currently admitted active runs."""
        with self._lock:
            return len(self._active_runs)

    @staticmethod
    def _normalize_ip(client_ip: str | None) -> str:
        cleaned = (client_ip or "").strip()
        return cleaned if cleaned else "unknown"

    def _prune_window_locked(self, normalized_ip: str, now: float) -> deque[float]:
        timestamps = self._ip_timestamps.setdefault(normalized_ip, deque())
        cutoff = now - _RATE_WINDOW_SECONDS
        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()
        return timestamps

    def remaining_ip_quota(self, client_ip: str | None) -> int | None:
        """Return remaining hourly runs for `client_ip` in hosted mode (None in local mode)."""
        if not self._policy.is_hosted:
            return None
        normalized = self._normalize_ip(client_ip)
        now = self._clock()
        with self._lock:
            timestamps = self._prune_window_locked(normalized, now)
            return max(0, self._policy.runs_per_ip_per_hour - len(timestamps))

    def acquire(
        self,
        run_id: str,
        *,
        client_ip: str | None = None,
        requested_archive_bytes: int | None = None,
        requested_files: int | None = None,
        requested_wall_seconds: float | None = None,
    ) -> None:
        """Validate quotas and acquire an active run slot (no-op caps in local mode)."""
        self._policy.validate_request_limits(
            requested_archive_bytes=requested_archive_bytes,
            requested_files=requested_files,
            requested_wall_seconds=requested_wall_seconds,
        )
        now = self._clock()
        with self._lock:
            if not self._policy.is_hosted:
                self._active_runs.add(run_id)
                return

            if len(self._active_runs) >= self._policy.max_concurrent_runs:
                raise HostedBudgetExceededError(
                    HostedBudgetViolation(
                        code="concurrency_limit_exceeded",
                        limit_name="max_concurrent_runs",
                        limit_value=self._policy.max_concurrent_runs,
                        observed_value=len(self._active_runs),
                        message=(
                            "Maximum concurrent hosted runs reached "
                            f"({self._policy.max_concurrent_runs}). Please retry shortly."
                        ),
                        retry_after_seconds=5,
                    )
                )

            normalized_ip = self._normalize_ip(client_ip)
            timestamps = self._prune_window_locked(normalized_ip, now)
            if len(timestamps) >= self._policy.runs_per_ip_per_hour:
                oldest = timestamps[0]
                retry_after = max(1, math.ceil(_RATE_WINDOW_SECONDS - (now - oldest)))
                raise HostedBudgetExceededError(
                    HostedBudgetViolation(
                        code="rate_limit_exceeded",
                        limit_name="runs_per_ip_per_hour",
                        limit_value=self._policy.runs_per_ip_per_hour,
                        observed_value=len(timestamps),
                        message=(
                            "Hourly run limit exceeded for client "
                            f"({self._policy.runs_per_ip_per_hour} per hour)."
                        ),
                        retry_after_seconds=retry_after,
                    )
                )

            timestamps.append(now)
            self._active_runs.add(run_id)

    def release(self, run_id: str) -> None:
        """Idempotently release an active run slot."""
        with self._lock:
            self._active_runs.discard(run_id)

    @asynccontextmanager
    async def admit(
        self,
        run_id: str,
        *,
        client_ip: str | None = None,
        requested_archive_bytes: int | None = None,
        requested_files: int | None = None,
        requested_wall_seconds: float | None = None,
    ) -> AsyncIterator[None]:
        """Async context manager enforcing hosted admission and guaranteed slot release."""
        self.acquire(
            run_id,
            client_ip=client_ip,
            requested_archive_bytes=requested_archive_bytes,
            requested_files=requested_files,
            requested_wall_seconds=requested_wall_seconds,
        )
        try:
            yield
        finally:
            self.release(run_id)

    async def execute_with_budget(
        self,
        run_id: str,
        coro_factory: Callable[[], Coroutine[Any, Any, _T]],
        *,
        client_ip: str | None = None,
        wall_seconds: float | None = None,
    ) -> _T:
        """Execute a run coroutine under admission, wall-clock, and cancellation guarantees."""
        effective_wall = (
            min(wall_seconds, self._policy.max_wall_seconds)
            if wall_seconds is not None
            else self._policy.max_wall_seconds
        )
        self._policy.validate_request_limits(requested_wall_seconds=wall_seconds)
        async with self.admit(
            run_id,
            client_ip=client_ip,
            requested_wall_seconds=wall_seconds,
        ):
            task = asyncio.create_task(coro_factory())
            try:
                return await asyncio.wait_for(task, timeout=effective_wall)
            except TimeoutError as exc:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise HostedBudgetExceededError(
                    HostedBudgetViolation(
                        code="wall_time_exceeded",
                        limit_name="max_wall_seconds",
                        limit_value=effective_wall,
                        observed_value=effective_wall,
                        message=f"Run exceeded maximum wall-clock limit ({effective_wall}s).",
                    )
                ) from exc
            except BaseException:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                raise
