"""Phase 2 Pydantic v2 input and structured output models for repository analysis tools."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class GitHubUrlParts(BaseModel):
    """Validated GitHub repository coordinates."""

    owner: str
    repo: str
    canonical_url: str
    ref: str | None = None


class GitHubRepoMetadata(BaseModel):
    """Validated repository metadata returned by the GitHub REST API."""

    owner: str
    repo: str
    full_name: str
    default_branch: str
    html_url: str
    description: str | None = None
    private: bool = False
    archived: bool = False
    disabled: bool = False
    fork: bool = False
    language: str | None = None
    stargazers_count: int = 0
    forks_count: int = 0
    open_issues_count: int = 0
    size_kb: int = 0
    license_spdx: str | None = None


class GitHubMetadataInput(BaseModel):
    """Input arguments for the GitHub metadata tool."""

    repository_url: str = Field(..., min_length=1, description="Public GitHub repository URL")


class GitHubAcquireInput(BaseModel):
    """Input arguments for the GitHub archive acquisition tool."""

    repository_url: str = Field(..., min_length=1, description="Public GitHub repository URL")
    ref: str | None = Field(
        default=None,
        description="Branch, tag, or commit SHA; defaults to repository default_branch",
    )
    max_archive_bytes: int = Field(default=50 * 1024 * 1024, ge=1024, le=200 * 1024 * 1024)
    max_decompressed_bytes: int = Field(default=150 * 1024 * 1024, ge=1024, le=500 * 1024 * 1024)
    max_files: int = Field(default=5000, ge=1, le=50000)


class AcquiredWorkspaceInfo(BaseModel):
    """Structured output returned after safe archive acquisition."""

    workspace_id: str
    workspace_path: str
    repo_root: str
    owner: str
    repo: str
    ref: str
    archive_bytes: int
    extracted_files: int
    extracted_bytes: int
    skipped_entries: list[str] = Field(default_factory=list)


class RepoListFilesInput(BaseModel):
    """Input arguments for listing repository files."""

    workspace_path: str | None = Field(
        default=None, description="Optional override; defaults to context.workspace_path"
    )
    max_files: int = Field(default=1000, ge=1, le=20000)
    extensions: list[str] = Field(
        default_factory=list,
        description="Optional file extension filter (e.g. ['.py', '.toml'])",
    )


class RepoListFilesOutput(BaseModel):
    """Structured file listing returned by repo_list_files."""

    repo_root: str
    files: list[str]
    total_returned: int
    truncated: bool = False
    skipped_symlinks: list[str] = Field(default_factory=list)
    ignored_directories_hit: list[str] = Field(default_factory=list)


class RepoReadFileInput(BaseModel):
    """Input arguments for reading a single file inside the workspace."""

    relative_path: str = Field(..., min_length=1, description="Relative path inside repo_root")
    workspace_path: str | None = Field(
        default=None, description="Optional override; defaults to context.workspace_path"
    )
    max_bytes: int = Field(default=256 * 1024, ge=1, le=5 * 1024 * 1024)
    allow_sensitive: bool = Field(
        default=False,
        description="Explicit opt-in required to read sensitive/env files (disabled by default)",
    )


class RepoReadFileOutput(BaseModel):
    """Structured file content and metadata returned by repo_read_file."""

    relative_path: str
    size_bytes: int
    line_count: int
    encoding: str = "utf-8"
    content: str


class RuffAnalyzeInput(BaseModel):
    """Input arguments for Ruff static analysis."""

    workspace_path: str | None = None
    select_rules: list[str] = Field(
        default_factory=lambda: ["E", "F", "W", "B", "I", "UP", "SIM"],
        min_length=1,
        description="Ruff rule prefixes enforced independently of target repo config",
    )
    timeout_seconds: int = Field(default=60, ge=1, le=300)


class RuffIssue(BaseModel):
    """Single Ruff lint finding."""

    code: str
    message: str
    file_path: str
    line: int = Field(..., ge=1)
    column: int = Field(..., ge=1)
    end_line: int | None = None
    end_column: int | None = None
    fixable: bool = False


class RuffAnalyzeOutput(BaseModel):
    """Structured output for Ruff static analysis."""

    exit_code: int
    duration_ms: float
    total_issues: int
    issues: list[RuffIssue] = Field(default_factory=list)


class RadonComplexityInput(BaseModel):
    """Input arguments for Radon complexity and maintainability analysis."""

    workspace_path: str | None = None
    max_files: int = Field(default=1000, ge=1, le=10000)
    time_limit_seconds: float = Field(default=30.0, gt=0.1, le=300.0)
    min_report_rank: Literal["A", "B", "C", "D", "E", "F"] = "C"


class RadonBlockMetric(BaseModel):
    """Cyclomatic complexity metric for a function, method, or class."""

    file_path: str
    name: str
    block_type: Literal["function", "method", "class"]
    classname: str | None = None
    line: int = Field(..., ge=1)
    end_line: int | None = None
    complexity: int = Field(..., ge=1)
    rank: str


class RadonFileMaintainability(BaseModel):
    """Maintainability index for a single Python file."""

    file_path: str
    mi_score: float
    rank: str


class RadonSyntaxIssue(BaseModel):
    """File skipped due to a Python syntax or decoding error."""

    file_path: str
    error: str


class RadonComplexityOutput(BaseModel):
    """Structured output for Radon complexity and maintainability analysis."""

    files_analyzed: int
    blocks: list[RadonBlockMetric] = Field(default_factory=list)
    maintainability: list[RadonFileMaintainability] = Field(default_factory=list)
    syntax_errors: list[RadonSyntaxIssue] = Field(default_factory=list)
    truncated_by_limit: bool = False
    duration_ms: float = 0.0


class BanditScanInput(BaseModel):
    """Input arguments for Bandit security analysis."""

    workspace_path: str | None = None
    timeout_seconds: int = Field(default=60, ge=1, le=300)


class BanditIssue(BaseModel):
    """Single Bandit static security finding."""

    test_id: str
    test_name: str
    severity: str
    confidence: str
    file_path: str
    line: int = Field(..., ge=1)
    issue_text: str
    code_snippet: str = ""
    cwe_id: int | None = None


class BanditScanOutput(BaseModel):
    """Structured output for Bandit security analysis."""

    exit_code: int
    duration_ms: float
    total_issues: int
    issues: list[BanditIssue] = Field(default_factory=list)


class OsvDependencyInput(BaseModel):
    """Input arguments for OSV.dev dependency vulnerability lookup."""

    workspace_path: str | None = None
    batch_size: int = Field(default=100, ge=1, le=1000)
    timeout_seconds: int = Field(default=30, ge=1, le=120)


class ParsedDependency(BaseModel):
    """Normalized dependency entry extracted from a manifest or lockfile."""

    name: str
    version: str | None = None
    ecosystem: str = "PyPI"
    source_file: str
    pinned: bool = False
    raw_spec: str = ""


class OsvVulnerabilityRecord(BaseModel):
    """Structured vulnerability details returned by OSV.dev."""

    id: str
    package_name: str
    package_version: str
    ecosystem: str = "PyPI"
    summary: str = ""
    aliases: list[str] = Field(default_factory=list)
    affected_versions: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)


class OsvDependencyOutput(BaseModel):
    """Structured output for OSV.dev dependency vulnerability scan."""

    manifests_scanned: list[str] = Field(default_factory=list)
    pinned_dependencies: list[ParsedDependency] = Field(default_factory=list)
    unpinned_dependencies: list[ParsedDependency] = Field(default_factory=list)
    vulnerabilities: list[OsvVulnerabilityRecord] = Field(default_factory=list)
    duration_ms: float = 0.0
