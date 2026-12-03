"""Bandit static security analysis tool."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from codescout.logging import get_logger
from codescout.models.enums import FindingCategory, FindingSeverity
from codescout.models.report import Finding
from codescout.models.tool import ToolExecutionContext, ToolResult
from codescout.models.tools_io import BanditIssue, BanditScanInput, BanditScanOutput
from codescout.services.subprocess_runner import run_subprocess
from codescout.services.workspace import WorkspaceManager
from codescout.tools.base import BaseTool, ToolExecutionError
from codescout.tools.repo_files import _resolve_workspace
from codescout.tools.ruff_tool import SubprocessRunner, _normalize_rel_path

logger = get_logger("tools.bandit")

_ISOLATED_BANDIT_YAML = """exclude_dirs:
  - .git
  - .venv
  - venv
  - node_modules
  - __pycache__
  - .pytest_cache
  - .ruff_cache
  - dist
  - build
skips: []
"""


def _map_bandit_severity(severity: str) -> FindingSeverity:
    normalized = severity.strip().upper()
    if normalized == "HIGH":
        return FindingSeverity.HIGH
    if normalized == "MEDIUM":
        return FindingSeverity.MEDIUM
    if normalized == "LOW":
        return FindingSeverity.LOW
    return FindingSeverity.INFO


def parse_bandit_json(raw_stdout: str, repo_root: Path) -> list[BanditIssue]:
    """Parse Bandit JSON output into validated BanditIssue objects."""
    text = raw_stdout.strip()
    if not text:
        return []
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ToolExecutionError("bandit_scan", f"Malformed Bandit JSON output: {exc}") from exc

    if not isinstance(decoded, dict) or not isinstance(decoded.get("results"), list):
        raise ToolExecutionError(
            "bandit_scan", "Unexpected Bandit JSON structure (missing 'results' list)"
        )

    issues: list[BanditIssue] = []
    for item in decoded["results"]:
        if not isinstance(item, dict):
            continue
        cwe_raw = item.get("issue_cwe")
        cwe_id = cwe_raw.get("id") if isinstance(cwe_raw, dict) else None
        issues.append(
            BanditIssue(
                test_id=str(item.get("test_id") or "B000"),
                test_name=str(item.get("test_name") or "unknown"),
                severity=str(item.get("issue_severity") or "LOW").upper(),
                confidence=str(item.get("issue_confidence") or "MEDIUM").upper(),
                file_path=_normalize_rel_path(str(item.get("filename") or ""), repo_root),
                line=max(1, int(item.get("line_number") or 1)),
                issue_text=str(item.get("issue_text") or "Security issue detected"),
                code_snippet=str(item.get("code") or "").strip(),
                cwe_id=int(cwe_id) if isinstance(cwe_id, int) else None,
            )
        )
    return issues


class BanditScanTool(BaseTool):
    """Runs Bandit static security checks without executing target repository code."""

    name = "bandit_scan"
    description = (
        "Run Bandit security static analysis across Python files using CodeScout's "
        "isolated security config and parse structured findings."
    )
    input_schema = BanditScanInput

    def __init__(
        self,
        workspace_manager: WorkspaceManager,
        *,
        runner: SubprocessRunner = run_subprocess,
    ) -> None:
        self._workspace_manager = workspace_manager
        self._runner = runner

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        parsed = BanditScanInput.model_validate(arguments)
        workspace = _resolve_workspace(self._workspace_manager, parsed.workspace_path, context)
        repo_root = workspace.repo_root

        # Write CodeScout's own Bandit YAML + empty INI config outside repo_root so
        # target repos cannot disable checks via pyproject.toml or .bandit files.
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", encoding="utf-8", delete=False
        ) as cfg_file:
            cfg_file.write(_ISOLATED_BANDIT_YAML)
            cfg_path = Path(cfg_file.name)

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".ini", encoding="utf-8", delete=False
        ) as ini_file:
            ini_file.write("[bandit]\n")
            ini_path = Path(ini_file.name)

        try:
            cmd = [
                sys.executable,
                "-m",
                "bandit",
                "-r",
                ".",
                "-f",
                "json",
                "-q",
                "--ignore-nosec",
                "--ini",
                str(ini_path),
                "-c",
                str(cfg_path),
            ]
            proc = await self._runner(
                cmd,
                cwd=repo_root,
                timeout_seconds=float(parsed.timeout_seconds),
            )
        finally:
            cfg_path.unlink(missing_ok=True)
            ini_path.unlink(missing_ok=True)

        if proc.timed_out:
            raise ToolExecutionError(
                self.name, f"Bandit scan timed out after {parsed.timeout_seconds}s"
            )
        if proc.output_truncated:
            raise ToolExecutionError(self.name, "Bandit output exceeded maximum allowed size limit")
        if proc.exit_code not in (0, 1):
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.exit_code}"
            raise ToolExecutionError(self.name, f"Bandit execution failed: {detail}")

        issues = parse_bandit_json(proc.stdout, repo_root)
        findings = [
            Finding(
                title=f"Bandit {issue.test_id} ({issue.test_name}): {issue.issue_text}",
                description=issue.issue_text,
                severity=_map_bandit_severity(issue.severity),
                category=FindingCategory.SECURITY,
                tool=self.name,
                file_path=issue.file_path,
                line=issue.line,
                metadata={
                    "test_id": issue.test_id,
                    "test_name": issue.test_name,
                    "confidence": issue.confidence,
                    "cwe_id": issue.cwe_id,
                    "code_snippet": issue.code_snippet,
                },
            )
            for issue in issues
        ]

        output = BanditScanOutput(
            exit_code=proc.exit_code,
            duration_ms=proc.duration_ms,
            total_issues=len(issues),
            issues=issues,
        )
        logger.info(
            "Bandit found %d security issue(s) in %s (exit=%d)",
            len(issues),
            repo_root.name,
            proc.exit_code,
            extra={"run_id": context.run_id},
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=f"Bandit completed with {len(issues)} security finding(s)",
            data=output.model_dump(),
            findings=findings,
            duration_ms=proc.duration_ms,
        )
