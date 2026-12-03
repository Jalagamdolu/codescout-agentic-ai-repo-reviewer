"""Repository file listing and safe file reading tools."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from codescout.logging import get_logger
from codescout.models.tool import ToolExecutionContext, ToolResult
from codescout.models.tools_io import (
    RepoListFilesInput,
    RepoListFilesOutput,
    RepoReadFileInput,
    RepoReadFileOutput,
)
from codescout.services.workspace import UnsafePathError, Workspace, WorkspaceManager
from codescout.tools.base import BaseTool, ToolExecutionError

logger = get_logger("tools.repo_files")

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".tox",
        ".eggs",
        "dist",
        "build",
    }
)

_SENSITIVE_FILENAMES: frozenset[str] = frozenset(
    {".env", "id_rsa", "id_ed25519", "id_ecdsa", ".npmrc", ".pypirc", ".netrc"}
)
_SENSITIVE_SUFFIXES: frozenset[str] = frozenset({".pem", ".key", ".p12", ".pfx", ".jks"})
_ALLOWED_ENV_TEMPLATES: frozenset[str] = frozenset({".env.example", ".env.sample", ".env.template"})


def _resolve_workspace(
    workspace_manager: WorkspaceManager,
    explicit_path: str | None,
    context: ToolExecutionContext,
) -> Workspace:
    target = explicit_path or context.workspace_path
    if not target:
        raise ToolExecutionError(
            "workspace",
            "No workspace_path provided in arguments or ToolExecutionContext",
        )
    try:
        return workspace_manager.from_existing(target)
    except UnsafePathError as exc:
        raise ToolExecutionError("workspace", str(exc)) from exc


def _is_sensitive_path(relative_path: Path) -> bool:
    name_lower = relative_path.name.lower()
    if any(part.lower() in {".git", ".aws", ".ssh"} for part in relative_path.parts):
        return True
    if name_lower in _ALLOWED_ENV_TEMPLATES:
        return False
    if name_lower in _SENSITIVE_FILENAMES or name_lower.startswith(".env."):
        return True
    return relative_path.suffix.lower() in _SENSITIVE_SUFFIXES


class RepoListFilesTool(BaseTool):
    """Lists repository files recursively while ignoring caches, `.venv`, and symlinks."""

    name = "repo_list_files"
    description = (
        "List relative file paths inside the acquired repository workspace with "
        "extension filtering, symlink avoidance, and file-count limits."
    )
    input_schema = RepoListFilesInput

    def __init__(self, workspace_manager: WorkspaceManager) -> None:
        self._workspace_manager = workspace_manager

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        started = time.perf_counter()
        parsed = RepoListFilesInput.model_validate(arguments)
        if context.max_files is not None and parsed.max_files > context.max_files:
            parsed = parsed.model_copy(update={"max_files": context.max_files})
        workspace = _resolve_workspace(self._workspace_manager, parsed.workspace_path, context)
        repo_root = workspace.repo_root

        allowed_exts = {
            ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            for ext in parsed.extensions
            if ext.strip()
        }

        files: list[str] = []
        skipped_symlinks: list[str] = []
        ignored_hits: set[str] = set()
        truncated = False

        for dirpath, dirnames, filenames in os.walk(repo_root, topdown=True, followlinks=False):
            current_dir = Path(dirpath)
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                full_dir = current_dir / dname
                if full_dir.is_symlink():
                    skipped_symlinks.append(full_dir.relative_to(repo_root).as_posix())
                    continue
                if dname in DEFAULT_IGNORED_DIRS or dname.endswith(".egg-info"):
                    ignored_hits.add(dname)
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                full_file = current_dir / fname
                rel_posix = full_file.relative_to(repo_root).as_posix()
                if full_file.is_symlink():
                    skipped_symlinks.append(rel_posix)
                    continue
                if allowed_exts and full_file.suffix.lower() not in allowed_exts:
                    continue
                if len(files) >= parsed.max_files:
                    truncated = True
                    break
                files.append(rel_posix)

            if truncated:
                break

        output = RepoListFilesOutput(
            repo_root=str(repo_root),
            files=files,
            total_returned=len(files),
            truncated=truncated,
            skipped_symlinks=skipped_symlinks,
            ignored_directories_hit=sorted(ignored_hits),
        )
        elapsed = round((time.perf_counter() - started) * 1000.0, 3)
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=f"Listed {len(files)} file(s) in repository workspace",
            data=output.model_dump(),
            duration_ms=elapsed,
        )


class RepoReadFileTool(BaseTool):
    """Safely reads UTF-8 text files inside the repository workspace."""

    name = "repo_read_file"
    description = (
        "Read a UTF-8 text file inside the repository workspace while blocking "
        "path traversal, binary files, oversized files, and secret files by default."
    )
    input_schema = RepoReadFileInput

    def __init__(self, workspace_manager: WorkspaceManager) -> None:
        self._workspace_manager = workspace_manager

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        started = time.perf_counter()
        parsed = RepoReadFileInput.model_validate(arguments)
        workspace = _resolve_workspace(self._workspace_manager, parsed.workspace_path, context)

        try:
            resolved = workspace.resolve_safe_path(parsed.relative_path)
        except UnsafePathError as exc:
            raise ToolExecutionError(self.name, str(exc)) from exc

        if not resolved.exists() or not resolved.is_file():
            raise ToolExecutionError(self.name, f"File does not exist: '{parsed.relative_path}'")
        if resolved.is_symlink():
            raise ToolExecutionError(
                self.name, f"Symlink reading is blocked: '{parsed.relative_path}'"
            )

        rel_path = resolved.relative_to(workspace.repo_root)
        if not parsed.allow_sensitive and _is_sensitive_path(rel_path):
            raise ToolExecutionError(
                self.name,
                "Reading sensitive/environment file is blocked by default: "
                f"'{rel_path.as_posix()}'",
            )

        size_bytes = resolved.stat().st_size
        if size_bytes > parsed.max_bytes:
            raise ToolExecutionError(
                self.name,
                f"File '{rel_path.as_posix()}' ({size_bytes} bytes) exceeds max_bytes "
                f"({parsed.max_bytes})",
            )

        raw_bytes = resolved.read_bytes()
        if b"\x00" in raw_bytes:
            raise ToolExecutionError(
                self.name, f"Binary file cannot be read as text: '{rel_path.as_posix()}'"
            )

        try:
            content = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolExecutionError(
                self.name,
                f"File '{rel_path.as_posix()}' is not valid UTF-8: {exc}",
            ) from exc

        output = RepoReadFileOutput(
            relative_path=rel_path.as_posix(),
            size_bytes=size_bytes,
            line_count=len(content.splitlines()),
            encoding="utf-8",
            content=content,
        )
        elapsed = round((time.perf_counter() - started) * 1000.0, 3)
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=f"Read '{output.relative_path}' ({output.line_count} lines)",
            data=output.model_dump(),
            duration_ms=elapsed,
        )
