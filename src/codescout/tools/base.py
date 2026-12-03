"""Abstract base contract and error types for CodeScout analysis tools."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ValidationError

from codescout.models.tool import ToolExecutionContext, ToolResult


class ToolExecutionError(RuntimeError):
    """Raised when a tool encounters a recoverable or fatal execution failure."""

    def __init__(
        self,
        tool_name: str,
        message: str,
        *,
        retryable: bool = True,
        allow_replan: bool = True,
    ) -> None:
        self.tool_name = tool_name
        self.retryable = retryable
        self.allow_replan = allow_replan
        super().__init__(f"[{tool_name}] {message}")


class BaseTool(ABC):
    """Base interface that every Phase 2+ CodeScout tool must implement."""

    name: str
    description: str
    input_schema: type[BaseModel] | None = None

    @abstractmethod
    async def execute(
        self,
        arguments: dict[str, Any],
        context: ToolExecutionContext,
    ) -> ToolResult:
        """Run the tool asynchronously and return a normalized ToolResult."""

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate tool arguments against `input_schema` when defined."""
        if self.input_schema is None:
            return arguments
        validated = self.input_schema.model_validate(arguments)
        return validated.model_dump()

    async def safe_execute(
        self,
        arguments: dict[str, Any],
        context: ToolExecutionContext,
    ) -> ToolResult:
        """Execute the tool while enforcing argument validation and error normalization."""
        started = time.perf_counter()
        try:
            validated_args = self.validate_arguments(arguments)
            result = await self.execute(validated_args, context)
            if result.duration_ms == 0.0:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                return result.model_copy(update={"duration_ms": round(elapsed_ms, 3)})
            return result
        except ValidationError as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return ToolResult(
                tool_name=self.name,
                success=False,
                summary=f"Invalid arguments for tool '{self.name}'",
                error=f"Invalid tool arguments: {exc.error_count()} validation error(s)",
                duration_ms=round(elapsed_ms, 3),
            )
        except ToolExecutionError as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            failure_data: dict[str, Any] = {}
            if not exc.retryable:
                failure_data["_retryable"] = False
            if not exc.allow_replan:
                failure_data["_allow_replan"] = False
            return ToolResult(
                tool_name=self.name,
                success=False,
                summary=f"Tool '{self.name}' failed",
                data=failure_data,
                error=str(exc),
                duration_ms=round(elapsed_ms, 3),
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return ToolResult(
                tool_name=self.name,
                success=False,
                summary=f"Tool '{self.name}' raised an unexpected error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=round(elapsed_ms, 3),
            )

    def describe(self) -> dict[str, Any]:
        """Return a JSON-serializable descriptor for planner prompt injection."""
        descriptor: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
        }
        if self.input_schema is not None:
            descriptor["parameters"] = self.input_schema.model_json_schema()
        return descriptor
