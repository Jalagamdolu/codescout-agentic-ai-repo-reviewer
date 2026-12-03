"""Interactive ask-user tool contract for pausing execution to gather clarification."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from codescout.models.tool import ToolExecutionContext, ToolResult
from codescout.tools.base import BaseTool


class AskUserInput(BaseModel):
    """Input arguments for pausing a run to request user clarification."""

    question: str = Field(..., min_length=1, max_length=1000)
    default_answer: str | None = Field(default=None, max_length=2000)
    choices: list[str] | None = None
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=3600.0)


class AskUserTool(BaseTool):
    """Requests clarifying input from the user while preserving completed execution steps."""

    name = "ask_user"
    description = (
        "Pause run execution to request clarification or missing parameters from the user, "
        "optionally falling back to a default answer upon timeout."
    )
    input_schema = AskUserInput

    async def execute(
        self,
        arguments: dict[str, Any],
        _context: ToolExecutionContext,
    ) -> ToolResult:
        parsed = AskUserInput.model_validate(arguments)
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=parsed.question,
            data={
                "_ask_user_pause": True,
                "question": parsed.question,
                "default_answer": parsed.default_answer,
                "choices": parsed.choices,
                "timeout_seconds": parsed.timeout_seconds,
            },
        )
