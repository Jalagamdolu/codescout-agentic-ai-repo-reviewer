"""Deterministic fault injection utility for testing retry and recovery behavior."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from codescout.models.tool import ToolResult
from codescout.tools.base import ToolExecutionError

FailureType = Literal["timeout", "error", "malformed"]


class FaultSpec(BaseModel):
    """Single deterministic fault injection rule targeting one tool."""

    tool_name: str = Field(..., min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    failure_type: FailureType
    count: int = Field(default=1, ge=1, le=20)


def parse_fault_spec(raw_spec: str) -> FaultSpec:
    """Parse CLI-style `<tool_name>:<failure_type>:<count>` specification."""
    parts = [part.strip() for part in raw_spec.split(":")]
    if len(parts) not in (2, 3):
        raise ValueError(
            f"Invalid fault spec '{raw_spec}'; "
            "expected '<tool_name>:<timeout|error|malformed>[:count]'"
        )
    tool_name = parts[0]
    failure_type = parts[1].lower()
    count = int(parts[2]) if len(parts) == 3 else 1
    return FaultSpec(
        tool_name=tool_name,
        failure_type=failure_type,  # type: ignore[arg-type]
        count=count,
    )


class FaultInjector:
    """Disabled-by-default fault injector used in tests and CLI demonstrations."""

    def __init__(
        self,
        specs: list[FaultSpec] | None = None,
        *,
        enabled: bool = False,
    ) -> None:
        self._enabled = enabled and bool(specs)
        self._remaining: dict[str, list[FaultSpec]] = {}
        if self._enabled and specs:
            for spec in specs:
                self._remaining.setdefault(spec.tool_name, []).append(spec.model_copy())

    @classmethod
    def from_cli_specs(cls, raw_specs: list[str] | None) -> FaultInjector:
        """Create an enabled FaultInjector from `--inject` strings, or disabled if empty."""
        if not raw_specs:
            return cls(enabled=False)
        parsed = [parse_fault_spec(item) for item in raw_specs]
        return cls(specs=parsed, enabled=True)

    @property
    def enabled(self) -> bool:
        """Whether fault injection is active."""
        return self._enabled

    def consume(self, tool_name: str) -> FaultSpec | None:
        """Consume and return the next active FaultSpec for `tool_name`, if any."""
        if not self._enabled:
            return None
        queue = self._remaining.get(tool_name)
        if not queue:
            return None
        head = queue[0]
        head.count -= 1
        if head.count <= 0:
            queue.pop(0)
        return head

    def apply(self, tool_name: str) -> ToolResult | None:
        """Apply an active injected fault by returning a failed ToolResult or raising."""
        spec = self.consume(tool_name)
        if spec is None:
            return None
        if spec.failure_type == "timeout":
            raise TimeoutError(f"Injected timeout failure for '{tool_name}'")
        if spec.failure_type == "malformed":
            raise ToolExecutionError(tool_name, f"Injected malformed output for '{tool_name}'")
        return ToolResult(
            tool_name=tool_name,
            success=False,
            summary=f"Injected failure in '{tool_name}'",
            error=f"Injected error failure for '{tool_name}'",
            duration_ms=0.0,
        )
