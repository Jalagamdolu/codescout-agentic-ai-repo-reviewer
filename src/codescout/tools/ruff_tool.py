"""Ruff static code quality analysis tool."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from codescout.logging import get_logger
from codescout.models.enums import FindingCategory, FindingSeverity
from codescout.models.report import Finding
from codescout.models.tool import ToolExecutionContext, ToolResult
from codescout.models.tools_io import RuffAnalyzeInput, RuffAnalyzeOutput, RuffIssue
from codescout.services.subprocess_runner import SubprocessResult, run_subprocess
from codescout.services.workspace import WorkspaceManager
from codescout.tools.base import BaseTool, ToolExecutionError
from codescout.tools.repo_files import _resolve_workspace

logger = get_logger("tools.ruff")

SubprocessRunner = Callable[..., Awaitable[SubprocessResult]]


def _normalize_rel_path(raw_filename: str, repo_root: Path) -> str:
    candidate = Path(raw_filename)
    try:
        return candidate.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return candidate.as_posix()


def _map_ruff_severity(code: str) -> FindingSeverity:
    upper = code.upper()
    if upper.startswith(("S", "B", "F")):
        return FindingSeverity.MEDIUM
    return FindingSeverity.LOW


def parse_ruff_json(raw_stdout: str, repo_root: Path) -> list[RuffIssue]:
    """Parse Ruff JSON output into validated RuffIssue objects."""
    text = raw_stdout.strip()
    if not text:
        return []
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ToolExecutionError("ruff_analyze", f"Malformed Ruff JSON output: {exc}") from exc

    if not isinstance(decoded, list):
        raise ToolExecutionError("ruff_analyze", "Unexpected Ruff JSON structure (expected list)")

    issues: list[RuffIssue] = []
    for item in decoded:
        if not isinstance(item, dict):
            continue
        loc = item.get("location") or {}
        end_loc = item.get("end_location") or {}
        code = str(item.get("code") or "RUFF")
        message = str(item.get("message") or "Lint violation")
        filename = str(item.get("filename") or "")
        line = int(loc.get("row") or 1)
        column = int(loc.get("column") or 1)
        issues.append(
            RuffIssue(
                code=code,
                message=message,
                file_path=_normalize_rel_path(filename, repo_root),
                line=max(1, line),
                column=max(1, column),
                end_line=end_loc.get("row"),
                end_column=end_loc.get("column"),
                fixable=item.get("fix") is not None,
            )
        )
    return issues


class RuffAnalyzeTool(BaseTool):
    """Runs Ruff static lint checks in isolated mode against the repository workspace."""

    name = "ruff_analyze"
    description = (
        "Run Ruff static lint analysis in isolated mode (`--isolated`) on the "
        "repository workspace without executing repository code."
    )
    input_schema = RuffAnalyzeInput

    def __init__(
        self,
        workspace_manager: WorkspaceManager,
        *,
        runner: SubprocessRunner = run_subprocess,
    ) -> None:
        self._workspace_manager = workspace_manager
        self._runner = runner

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        parsed = RuffAnalyzeInput.model_validate(arguments)
        workspace = _resolve_workspace(self._workspace_manager, parsed.workspace_path, context)
        repo_root = workspace.repo_root

        rule_pattern = re.compile(r"^[A-Za-z0-9_-]+$")
        cleaned_rules: list[str] = []
        for rule in parsed.select_rules:
            stripped = rule.strip()
            if not stripped:
                continue
            if stripped.startswith("-") or not rule_pattern.fullmatch(stripped):
                raise ToolExecutionError(self.name, f"Invalid Ruff rule selector: '{rule}'")
            cleaned_rules.append(stripped)
        if not cleaned_rules:
            raise ToolExecutionError(self.name, "At least one Ruff rule selector is required")

        rules = ",".join(cleaned_rules)
        cmd = [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--output-format",
            "json",
            "--no-fix",
            "--isolated",
            "--select",
            rules,
            ".",
        ]

        proc = await self._runner(
            cmd,
            cwd=repo_root,
            timeout_seconds=float(parsed.timeout_seconds),
        )
        if proc.timed_out:
            raise ToolExecutionError(
                self.name, f"Ruff analysis timed out after {parsed.timeout_seconds}s"
            )
        if proc.output_truncated:
            raise ToolExecutionError(self.name, "Ruff output exceeded maximum allowed size limit")
        if proc.exit_code not in (0, 1):
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.exit_code}"
            raise ToolExecutionError(self.name, f"Ruff execution failed: {detail}")

        issues = parse_ruff_json(proc.stdout, repo_root)
        findings = [
            Finding(
                title=f"Ruff {issue.code}: {issue.message}",
                description=issue.message,
                severity=_map_ruff_severity(issue.code),
                category=FindingCategory.QUALITY,
                tool=self.name,
                file_path=issue.file_path,
                line=issue.line,
                metadata={"code": issue.code, "column": issue.column, "fixable": issue.fixable},
            )
            for issue in issues
        ]

        output = RuffAnalyzeOutput(
            exit_code=proc.exit_code,
            duration_ms=proc.duration_ms,
            total_issues=len(issues),
            issues=issues,
        )
        logger.info(
            "Ruff found %d issue(s) in %s (exit=%d)",
            len(issues),
            repo_root.name,
            proc.exit_code,
            extra={"run_id": context.run_id},
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=f"Ruff completed with {len(issues)} lint finding(s)",
            data=output.model_dump(),
            findings=findings,
            duration_ms=proc.duration_ms,
        )
