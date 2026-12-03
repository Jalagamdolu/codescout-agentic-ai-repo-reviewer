"""Registration helper for Phase 2 repository inspection and static analysis tools."""

from __future__ import annotations

import httpx

from codescout.config import Settings, get_settings
from codescout.services.github import GitHubClient
from codescout.services.workspace import WorkspaceManager
from codescout.tools.bandit_tool import BanditScanTool
from codescout.tools.github_repo import GitHubAcquireTool, GitHubMetadataTool
from codescout.tools.osv_tool import OsvDependencyScanTool
from codescout.tools.radon_tool import RadonComplexityTool
from codescout.tools.registry import ToolRegistry
from codescout.tools.repo_files import RepoListFilesTool, RepoReadFileTool
from codescout.tools.ruff_tool import RuffAnalyzeTool


def register_phase2_tools(
    registry: ToolRegistry,
    *,
    settings: Settings | None = None,
    workspace_manager: WorkspaceManager | None = None,
    github_client: GitHubClient | None = None,
    osv_transport: httpx.AsyncBaseTransport | None = None,
    replace: bool = False,
) -> ToolRegistry:
    """Instantiate and register all Phase 2 tools on the provided ToolRegistry."""
    cfg = settings or get_settings()
    ws_manager = workspace_manager or WorkspaceManager(cfg.codescout_workspace_dir)
    gh_token = cfg.github_token.get_secret_value() if cfg.github_token is not None else None
    gh_client = github_client or GitHubClient(
        token=gh_token,
        request_timeout=float(cfg.codescout_http_timeout_seconds),
    )

    tools = [
        GitHubMetadataTool(gh_client),
        GitHubAcquireTool(gh_client, ws_manager),
        RepoListFilesTool(ws_manager),
        RepoReadFileTool(ws_manager),
        RuffAnalyzeTool(ws_manager),
        RadonComplexityTool(ws_manager),
        BanditScanTool(ws_manager),
        OsvDependencyScanTool(ws_manager, transport=osv_transport),
    ]
    for tool in tools:
        registry.register(tool, replace=replace)
    return registry
