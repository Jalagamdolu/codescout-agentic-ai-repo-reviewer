"""Tests for BaseTool contract, error normalization, and ToolRegistry."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, Field, ValidationError

from codescout.models import ToolExecutionContext, ToolResult
from codescout.tools import (
    BaseTool,
    ToolExecutionError,
    ToolNotFoundError,
    ToolRegistrationError,
    ToolRegistry,
)


class DummyArgs(BaseModel):
    target: str = Field(..., min_length=1, description="Target path")


class DummyTool(BaseTool):
    name = "dummy_lint"
    description = "Dummy Phase 1 test tool"
    input_schema = DummyArgs

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        parsed = DummyArgs.model_validate(arguments)
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=f"Scanned {parsed.target} for run {context.run_id}",
            data={"target": parsed.target},
        )


class FailingTool(BaseTool):
    name = "failing_tool"
    description = "Raises ToolExecutionError or RuntimeError for testing"

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        mode = arguments.get("mode", "domain")
        if mode == "domain":
            raise ToolExecutionError(self.name, "scanner binary exited with code 2")
        raise RuntimeError("unexpected boom")


def test_registry_register_lookup_and_describe() -> None:
    registry = ToolRegistry()
    tool = DummyTool()
    registry.register(tool)

    assert "dummy_lint" in registry
    assert len(registry) == 1
    assert registry.list_names() == ["dummy_lint"]
    assert registry.get("dummy_lint") is tool

    descriptors = registry.describe_all()
    assert len(descriptors) == 1
    assert descriptors[0]["name"] == "dummy_lint"
    assert "parameters" in descriptors[0]


def test_registry_list_names_is_deterministic() -> None:
    registry = ToolRegistry()

    class ZebraTool(DummyTool):
        name = "zebra"

    class AlphaTool(DummyTool):
        name = "alpha"

    registry.register(ZebraTool())
    registry.register(AlphaTool())
    registry.register(DummyTool())

    assert registry.list_names() == ["alpha", "dummy_lint", "zebra"]
    assert [d["name"] for d in registry.describe_all()] == ["alpha", "dummy_lint", "zebra"]


def test_registry_rejects_duplicates_and_invalid_tools() -> None:
    registry = ToolRegistry()
    registry.register(DummyTool())

    with pytest.raises(ToolRegistrationError, match="already registered"):
        registry.register(DummyTool())

    # replace=True allows intentional override
    replacement = DummyTool()
    registry.register(replacement, replace=True)
    assert registry.get("dummy_lint") is replacement

    class BlankNameTool(BaseTool):
        name = ""
        description = "Invalid"

        async def execute(
            self, arguments: dict[str, Any], context: ToolExecutionContext
        ) -> ToolResult:
            return ToolResult(tool_name="blank", success=True)

    with pytest.raises(ToolRegistrationError, match="non-empty 'name'"):
        registry.register(BlankNameTool())

    class BadCharsTool(BlankNameTool):
        name = "invalid name with spaces"

    with pytest.raises(ToolRegistrationError, match="invalid characters"):
        registry.register(BadCharsTool())

    with pytest.raises(ToolRegistrationError, match="inherit from BaseTool"):
        registry.register("not-a-tool")  # type: ignore[arg-type]


def test_registry_unregister_and_missing_lookup() -> None:
    registry = ToolRegistry()
    registry.register(DummyTool())
    registry.unregister("dummy_lint")
    assert "dummy_lint" not in registry

    with pytest.raises(ToolNotFoundError):
        registry.get("dummy_lint")

    with pytest.raises(ToolNotFoundError):
        registry.unregister("dummy_lint")


async def test_dummy_tool_execution_and_error_contract() -> None:
    tool = DummyTool()
    context = ToolExecutionContext(run_id="run-123")
    result = await tool.safe_execute({"target": "src/"}, context)
    assert result.success is True
    assert result.tool_name == "dummy_lint"
    assert result.data == {"target": "src/"}
    assert result.duration_ms >= 0.0

    # Invalid arguments are converted into a failed ToolResult with an error message.
    bad_args = await tool.safe_execute({"target": ""}, context)
    assert bad_args.success is False
    assert bad_args.error is not None
    assert "validation error" in bad_args.error

    # Domain and unexpected tool exceptions normalize cleanly via safe_execute.
    failing = FailingTool()
    domain_fail = await failing.safe_execute({"mode": "domain"}, context)
    assert domain_fail.success is False
    assert domain_fail.error == "[failing_tool] scanner binary exited with code 2"

    unexpected_fail = await failing.safe_execute({"mode": "other"}, context)
    assert unexpected_fail.success is False
    assert unexpected_fail.error == "RuntimeError: unexpected boom"


def test_tool_result_failed_requires_error_message() -> None:
    with pytest.raises(ValidationError, match="non-empty 'error'"):
        ToolResult(tool_name="dummy_lint", success=False, error=None)
