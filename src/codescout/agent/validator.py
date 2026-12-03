"""Strict pre-execution DAG, tool, argument, and budget validation."""

from __future__ import annotations

import re
from collections import deque
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, ValidationError

from codescout.models.agent import ExecutionBudget
from codescout.models.plan import ExecutionPlan
from codescout.tools.registry import ToolNotFoundError, ToolRegistry
from codescout.tools.repo_files import _is_sensitive_path

_STEP_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


class PlanValidationError(ValueError):
    """Raised when an ExecutionPlan fails structural, schema, or budget validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def _validate_tool_arguments(
    step_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    input_schema: type[BaseModel] | None,
    errors: list[str],
) -> None:
    if input_schema is None:
        if arguments:
            errors.append(
                f"Step '{step_id}': tool '{tool_name}' accepts no arguments, "
                f"got {sorted(arguments)}"
            )
        return

    allowed_keys = set(input_schema.model_fields.keys())
    for field_info in input_schema.model_fields.values():
        if field_info.alias:
            allowed_keys.add(field_info.alias)

    unknown = sorted(set(arguments.keys()) - allowed_keys)
    if unknown:
        errors.append(f"Step '{step_id}': unsupported argument(s) {unknown} for tool '{tool_name}'")
        return

    try:
        validated_args = input_schema.model_validate(arguments)
    except ValidationError as exc:
        errors.append(
            f"Step '{step_id}': invalid arguments for tool '{tool_name}' "
            f"({exc.error_count()} error(s))"
        )
        return

    if tool_name == "repo_read_file":
        if getattr(validated_args, "allow_sensitive", False):
            errors.append(
                f"Step '{step_id}': 'allow_sensitive=True' is disallowed in automated "
                f"plans for tool '{tool_name}'"
            )
        rel_path = getattr(validated_args, "relative_path", "")
        if isinstance(rel_path, str) and rel_path.strip():
            # Normalize backslashes so Windows-style '.env.local' or '.git\\HEAD' checks match.
            posix_parts = [p for p in rel_path.replace("\\", "/").split("/") if p not in ("", ".")]
            if posix_parts and _is_sensitive_path(Path(PurePosixPath(*posix_parts).as_posix())):
                errors.append(
                    f"Step '{step_id}': access to sensitive path '{rel_path}' is disallowed "
                    f"for tool '{tool_name}'"
                )


class PlanValidator:
    """Validates an ExecutionPlan strictly against ToolRegistry and ExecutionBudget."""

    def validate(
        self,
        plan: ExecutionPlan,
        registry: ToolRegistry,
        budget: ExecutionBudget,
        *,
        max_steps_allowed: int | None = None,
        completed_step_ids: set[str] | None = None,
    ) -> ExecutionPlan:
        """Validate plan structure, tools, schemas, and budgets before any tool executes."""
        errors: list[str] = []
        prior_completed = set(completed_step_ids or set()) | set(plan.completed_step_ids)

        if not plan.steps:
            errors.append("ExecutionPlan must contain at least 1 step")

        step_cap = budget.max_plan_steps
        if max_steps_allowed is not None:
            step_cap = min(step_cap, max_steps_allowed)
        if len(plan.steps) > step_cap:
            errors.append(
                f"Plan step count ({len(plan.steps)}) exceeds allowed maximum ({step_cap})"
            )

        # Validate step IDs and DAG topology (even if constructed via model_construct).
        seen_ids: set[str] = set()
        for step in plan.steps:
            if not _STEP_ID_RE.fullmatch(step.id):
                errors.append(f"Step '{step.id}' has invalid step ID characters")
            if step.id in seen_ids:
                errors.append(f"Duplicate step id detected: '{step.id}'")
            if step.id in prior_completed:
                errors.append(f"Revised plan repeats already completed step '{step.id}'")
            seen_ids.add(step.id)

        indegree: dict[str, int] = {step.id: 0 for step in plan.steps}
        dependents: dict[str, list[str]] = {step.id: [] for step in plan.steps}
        for step in plan.steps:
            for dep in step.depends_on:
                if dep == step.id:
                    errors.append(f"Step '{step.id}' cannot depend on itself")
                elif dep in seen_ids:
                    if step.id in indegree and dep in dependents:
                        indegree[step.id] += 1
                        dependents[dep].append(step.id)
                elif dep not in prior_completed:
                    errors.append(f"Step '{step.id}' depends on unknown step '{dep}'")

        queue: deque[str] = deque(sid for sid, deg in indegree.items() if deg == 0)
        visited = 0
        while queue:
            current = queue.popleft()
            visited += 1
            for nxt in dependents[current]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        if len(plan.steps) == len(seen_ids) and visited != len(plan.steps):
            errors.append("ExecutionPlan contains a dependency cycle")

        # Validate tool existence, input schemas, fallback compatibility, and retry limits.
        for step in plan.steps:
            if step.max_retries > budget.max_retries_per_step:
                errors.append(
                    f"Step '{step.id}' max_retries ({step.max_retries}) exceeds budget limit "
                    f"({budget.max_retries_per_step})"
                )

            try:
                tool = registry.get(step.tool_name)
                _validate_tool_arguments(
                    step.id,
                    step.tool_name,
                    step.arguments,
                    tool.input_schema,
                    errors,
                )
            except ToolNotFoundError:
                errors.append(
                    f"Step '{step.id}': tool '{step.tool_name}' is not registered in ToolRegistry"
                )

            if step.fallback_tool is not None:
                try:
                    fb_tool = registry.get(step.fallback_tool)
                    fb_args = (
                        step.fallback_arguments
                        if step.fallback_arguments is not None
                        else step.arguments
                    )
                    _validate_tool_arguments(
                        step.id,
                        step.fallback_tool,
                        fb_args,
                        fb_tool.input_schema,
                        errors,
                    )
                except ToolNotFoundError:
                    errors.append(
                        f"Step '{step.id}': fallback_tool '{step.fallback_tool}' is not registered"
                    )

        if errors:
            raise PlanValidationError(errors)

        validated_steps = [
            step.model_copy(update={"purpose": step.purpose or step.title}) for step in plan.steps
        ]
        return plan.model_copy(
            update={
                "steps": validated_steps,
                "completed_step_ids": sorted(prior_completed),
                "validation_status": "valid",
                "validation_errors": [],
            }
        )
