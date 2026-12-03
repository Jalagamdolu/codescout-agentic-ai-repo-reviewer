"""Radon cyclomatic complexity and maintainability index analysis tool."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from pathlib import Path
from typing import Any

from radon.complexity import cc_rank, cc_visit
from radon.metrics import mi_rank, mi_visit
from radon.visitors import Class, Function

from codescout.logging import get_logger
from codescout.models.enums import FindingCategory, FindingSeverity
from codescout.models.report import Finding
from codescout.models.tool import ToolExecutionContext, ToolResult
from codescout.models.tools_io import (
    RadonBlockMetric,
    RadonComplexityInput,
    RadonComplexityOutput,
    RadonFileMaintainability,
    RadonSyntaxIssue,
)
from codescout.services.workspace import WorkspaceManager
from codescout.tools.base import BaseTool
from codescout.tools.repo_files import DEFAULT_IGNORED_DIRS, _resolve_workspace

logger = get_logger("tools.radon")

_RANK_ORDER = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}


def _complexity_severity(rank: str) -> FindingSeverity:
    if rank in ("E", "F"):
        return FindingSeverity.HIGH
    if rank in ("C", "D"):
        return FindingSeverity.MEDIUM
    return FindingSeverity.LOW


def analyze_python_source(
    source: str,
    rel_path: str,
) -> tuple[list[RadonBlockMetric], RadonFileMaintainability]:
    """Parse Python AST via Radon (no code execution) and extract CC + MI metrics."""
    blocks: list[RadonBlockMetric] = []
    for item in cc_visit(source):
        if isinstance(item, Class):
            block_type = "class"
            classname = None
        elif isinstance(item, Function):
            block_type = "method" if item.is_method else "function"
            classname = item.classname
        else:
            block_type = "function"
            classname = None

        blocks.append(
            RadonBlockMetric(
                file_path=rel_path,
                name=item.name,
                block_type=block_type,  # type: ignore[arg-type]
                classname=classname,
                line=max(1, int(item.lineno)),
                end_line=getattr(item, "endline", None),
                complexity=max(1, int(item.complexity)),
                rank=cc_rank(item.complexity),
            )
        )

    mi_score = round(float(mi_visit(source, multi=True)), 2)
    maintainability = RadonFileMaintainability(
        file_path=rel_path,
        mi_score=mi_score,
        rank=mi_rank(mi_score),
    )
    return blocks, maintainability


def _scan_workspace_sync(
    repo_root: Path,
    parsed: RadonComplexityInput,
    started: float,
    cancel_event: threading.Event | None = None,
) -> tuple[
    list[RadonBlockMetric],
    list[RadonFileMaintainability],
    list[RadonSyntaxIssue],
    int,
    bool,
]:
    """Walk and parse repository Python files synchronously in a worker thread."""
    py_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(repo_root, topdown=True, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if not (current / d).is_symlink()
            and d not in DEFAULT_IGNORED_DIRS
            and not d.endswith(".egg-info")
        ]
        for fname in sorted(filenames):
            candidate = current / fname
            if not candidate.is_symlink() and candidate.suffix.lower() == ".py":
                py_files.append(candidate)

    all_blocks: list[RadonBlockMetric] = []
    all_mi: list[RadonFileMaintainability] = []
    syntax_errors: list[RadonSyntaxIssue] = []
    files_analyzed = 0
    truncated = False

    for py_path in py_files:
        if cancel_event is not None and cancel_event.is_set():
            truncated = True
            break
        elapsed_so_far = time.perf_counter() - started
        if files_analyzed >= parsed.max_files or elapsed_so_far >= parsed.time_limit_seconds:
            truncated = True
            break

        rel_posix = py_path.relative_to(repo_root).as_posix()
        try:
            source = py_path.read_text(encoding="utf-8")
            blocks, mi_entry = analyze_python_source(source, rel_posix)
            all_blocks.extend(blocks)
            all_mi.append(mi_entry)
            files_analyzed += 1
        except (SyntaxError, UnicodeDecodeError, ValueError) as exc:
            syntax_errors.append(RadonSyntaxIssue(file_path=rel_posix, error=str(exc)))
            files_analyzed += 1

    return all_blocks, all_mi, syntax_errors, files_analyzed, truncated


class RadonComplexityTool(BaseTool):
    """Analyzes Python cyclomatic complexity and maintainability using Radon AST parsing."""

    name = "radon_complexity"
    description = (
        "Compute cyclomatic complexity and maintainability index across Python files "
        "using AST-only Radon analysis without executing repository code."
    )
    input_schema = RadonComplexityInput

    def __init__(self, workspace_manager: WorkspaceManager) -> None:
        self._workspace_manager = workspace_manager

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        started = time.perf_counter()
        parsed = RadonComplexityInput.model_validate(arguments)
        if context.max_files is not None and parsed.max_files > context.max_files:
            parsed = parsed.model_copy(update={"max_files": context.max_files})
        workspace = _resolve_workspace(self._workspace_manager, parsed.workspace_path, context)
        repo_root = workspace.repo_root

        cancel_event = threading.Event()
        try:
            (
                all_blocks,
                all_mi,
                syntax_errors,
                files_analyzed,
                truncated,
            ) = await asyncio.to_thread(
                _scan_workspace_sync, repo_root, parsed, started, cancel_event
            )
        except BaseException:
            cancel_event.set()
            raise

        min_rank_val = _RANK_ORDER[parsed.min_report_rank]
        findings: list[Finding] = []
        for block in all_blocks:
            if _RANK_ORDER.get(block.rank, 1) >= min_rank_val:
                qualified = f"{block.classname}.{block.name}" if block.classname else block.name
                findings.append(
                    Finding(
                        title=(
                            f"High cyclomatic complexity ({block.rank}: {block.complexity}) "
                            f"in {qualified}"
                        ),
                        description=(
                            f"{block.block_type.capitalize()} '{qualified}' has cyclomatic "
                            f"complexity {block.complexity} (rank {block.rank})."
                        ),
                        severity=_complexity_severity(block.rank),
                        category=FindingCategory.COMPLEXITY,
                        tool=self.name,
                        file_path=block.file_path,
                        line=block.line,
                        recommendation="Consider decomposing into smaller cohesive functions.",
                        metadata={
                            "complexity": block.complexity,
                            "rank": block.rank,
                            "block_type": block.block_type,
                        },
                    )
                )

        for mi_entry in all_mi:
            if mi_entry.rank == "C":
                findings.append(
                    Finding(
                        title=(
                            f"Low maintainability index ({mi_entry.mi_score}) "
                            f"in {mi_entry.file_path}"
                        ),
                        description=(
                            f"File '{mi_entry.file_path}' scored {mi_entry.mi_score} "
                            f"(maintainability rank {mi_entry.rank})."
                        ),
                        severity=FindingSeverity.MEDIUM,
                        category=FindingCategory.MAINTAINABILITY,
                        tool=self.name,
                        file_path=mi_entry.file_path,
                        metadata={"mi_score": mi_entry.mi_score, "rank": mi_entry.rank},
                    )
                )

        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        output = RadonComplexityOutput(
            files_analyzed=files_analyzed,
            blocks=all_blocks,
            maintainability=all_mi,
            syntax_errors=syntax_errors,
            truncated_by_limit=truncated,
            duration_ms=duration_ms,
        )
        logger.info(
            "Radon analyzed %d Python file(s), %d block(s), %d syntax error(s)",
            files_analyzed,
            len(all_blocks),
            len(syntax_errors),
            extra={"run_id": context.run_id},
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=(
                f"Radon analyzed {files_analyzed} Python file(s) and identified "
                f"{len(findings)} complexity/maintainability finding(s)"
            ),
            data=output.model_dump(),
            findings=findings,
            duration_ms=duration_ms,
        )
