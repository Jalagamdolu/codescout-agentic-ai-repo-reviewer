"""GitHub repository metadata and archive acquisition tools."""

from __future__ import annotations

import time
from typing import Any

from codescout.logging import get_logger
from codescout.models.tool import ToolExecutionContext, ToolResult
from codescout.models.tools_io import (
    AcquiredWorkspaceInfo,
    GitHubAcquireInput,
    GitHubMetadataInput,
)
from codescout.services.github import GitHubClient, GitHubClientError, parse_github_url
from codescout.services.workspace import UnsafeArchiveError, WorkspaceManager
from codescout.tools.base import BaseTool, ToolExecutionError

logger = get_logger("tools.github")


class GitHubMetadataTool(BaseTool):
    """Validates a public GitHub repository URL and retrieves repository metadata."""

    name = "github_metadata"
    description = (
        "Validate a public GitHub repository URL and fetch metadata such as "
        "default branch, language, size, and visibility."
    )
    input_schema = GitHubMetadataInput

    def __init__(self, client: GitHubClient) -> None:
        self._client = client

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        started = time.perf_counter()
        parsed = GitHubMetadataInput.model_validate(arguments)
        try:
            metadata = await self._client.get_metadata(parsed.repository_url)
        except GitHubClientError as exc:
            raise ToolExecutionError(
                self.name,
                str(exc),
                retryable=exc.retryable,
                allow_replan=exc.allow_replan,
            ) from exc

        elapsed = round((time.perf_counter() - started) * 1000.0, 3)
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=(
                f"Fetched metadata for {metadata.full_name} "
                f"(default_branch={metadata.default_branch})"
            ),
            data=metadata.model_dump(),
            duration_ms=elapsed,
        )


class GitHubAcquireTool(BaseTool):
    """Downloads and safely extracts a public GitHub repository into an isolated workspace."""

    name = "github_acquire"
    description = (
        "Download a public GitHub repository ZIP archive and extract it safely "
        "into an isolated workspace without executing repository code."
    )
    input_schema = GitHubAcquireInput

    def __init__(self, client: GitHubClient, workspace_manager: WorkspaceManager) -> None:
        self._client = client
        self._workspace_manager = workspace_manager

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        started = time.perf_counter()
        parsed = GitHubAcquireInput.model_validate(arguments)
        effective_archive_bytes = (
            min(parsed.max_archive_bytes, context.max_archive_bytes)
            if context.max_archive_bytes is not None
            else parsed.max_archive_bytes
        )
        effective_max_files = (
            min(parsed.max_files, context.max_files)
            if context.max_files is not None
            else parsed.max_files
        )

        try:
            url_parts = parse_github_url(parsed.repository_url)
            ref = parsed.ref or url_parts.ref
            if not ref:
                metadata = await self._client.get_metadata(parsed.repository_url)
                ref = metadata.default_branch
        except GitHubClientError as exc:
            raise ToolExecutionError(
                self.name,
                str(exc),
                retryable=exc.retryable,
                allow_replan=exc.allow_replan,
            ) from exc

        workspace = self._workspace_manager.create(run_id=context.run_id)
        archive_path = workspace.root_path / "archive.zip"

        try:
            archive_bytes = await self._client.download_archive(
                owner=url_parts.owner,
                repo=url_parts.repo,
                ref=ref,
                destination_path=archive_path,
                max_archive_bytes=effective_archive_bytes,
            )
            stats = workspace.extract_zip(
                archive_path,
                max_files=effective_max_files,
                max_decompressed_bytes=parsed.max_decompressed_bytes,
            )
        except GitHubClientError as exc:
            workspace.cleanup()
            raise ToolExecutionError(
                self.name,
                str(exc),
                retryable=exc.retryable,
                allow_replan=exc.allow_replan,
            ) from exc
        except (UnsafeArchiveError, OSError) as exc:
            workspace.cleanup()
            raise ToolExecutionError(
                self.name,
                str(exc),
                retryable=False,
                allow_replan=False,
            ) from exc
        except BaseException:
            workspace.cleanup()
            raise
        finally:
            archive_path.unlink(missing_ok=True)

        info = AcquiredWorkspaceInfo(
            workspace_id=workspace.workspace_id,
            workspace_path=str(workspace.root_path),
            repo_root=str(workspace.repo_root),
            owner=url_parts.owner,
            repo=url_parts.repo,
            ref=ref,
            archive_bytes=archive_bytes,
            extracted_files=stats.extracted_files,
            extracted_bytes=stats.extracted_bytes,
            skipped_entries=stats.skipped_entries,
        )
        elapsed = round((time.perf_counter() - started) * 1000.0, 3)
        logger.info(
            "Acquired %s/%s@%s (%d files) into workspace %s",
            url_parts.owner,
            url_parts.repo,
            ref,
            stats.extracted_files,
            workspace.workspace_id,
            extra={"run_id": context.run_id},
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=(
                f"Acquired {url_parts.owner}/{url_parts.repo}@{ref} ({stats.extracted_files} files)"
            ),
            data=info.model_dump(),
            duration_ms=elapsed,
        )
