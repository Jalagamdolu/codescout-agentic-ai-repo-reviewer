"""Structured finding, evidence provenance, and final review report models."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from codescout.models.enums import (
    AgentState,
    FindingCategory,
    FindingSeverity,
    StepStatus,
)


def compute_stable_finding_id(
    *,
    tool: str,
    category: FindingCategory,
    severity: FindingSeverity,
    file_path: str | None = None,
    line: int | None = None,
    rule_id: str | None = None,
    column: int | str | None = None,
    title: str = "",
    description: str = "",
) -> str:
    """Compute a deterministic content-addressed finding ID (`FND-<12 hex>`)."""
    canonical = "\x1f".join(
        [
            tool.strip(),
            category.value,
            severity.value,
            (file_path or "").strip(),
            str(line or 0),
            (rule_id or "").strip(),
            str(column or ""),
            " ".join(title.split()),
            " ".join(description.split()),
        ]
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"FND-{digest}"


class Finding(BaseModel):
    """A single normalized code quality, security, dependency, or complexity finding."""

    id: str = Field(default_factory=lambda: uuid4().hex[:10])
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    severity: FindingSeverity
    category: FindingCategory
    tool: str = Field(..., min_length=1)
    file_path: str | None = None
    line: int | None = Field(default=None, ge=1)
    recommendation: str | None = None
    evidence: list[str] = Field(default_factory=list)
    rule_id: str | None = None
    source_step_id: str | None = None
    is_verified_fact: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class RepositoryMetadataSummary(BaseModel):
    """Verified repository metadata collected from tool outputs."""

    full_name: str | None = None
    owner: str | None = None
    repo: str | None = None
    default_branch: str | None = None
    html_url: str | None = None
    description: str | None = None
    language: str | None = None
    stars: int | None = Field(default=None, ge=0)
    forks: int | None = Field(default=None, ge=0)
    open_issues: int | None = Field(default=None, ge=0)
    license_spdx: str | None = None
    archived: bool | None = None
    files_listed: int | None = Field(default=None, ge=0)
    python_files_analyzed: int | None = Field(default=None, ge=0)
    manifests_scanned: list[str] = Field(default_factory=list)


class VerifiedFact(BaseModel):
    """Explicit tool-observed fact anchored to an executed step or finding."""

    fact_id: str
    statement: str = Field(..., min_length=1)
    source_tool: str = Field(..., min_length=1)
    source_step_id: str | None = None
    finding_id: str | None = None
    file_path: str | None = None
    line: int | None = Field(default=None, ge=1)


class FindingAnalysis(BaseModel):
    """Inferred explanation and impact anchored to an existing verified Finding.id."""

    finding_id: str = Field(..., min_length=1)
    explanation: str = Field(..., min_length=1)
    impact: str = Field(..., min_length=1)
    grounding: Literal["llm_inferred", "deterministic"] = "deterministic"


class Recommendation(BaseModel):
    """Actionable remediation linked strictly to one or more verified finding IDs."""

    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    action: str = Field(..., min_length=1)
    rationale: str = ""
    priority: FindingSeverity
    finding_ids: list[str] = Field(..., min_length=1)
    grounding: Literal["llm_inferred", "deterministic"] = "deterministic"


class StepExecutionSummary(BaseModel):
    """Execution audit entry for one step in the review report."""

    step_id: str
    tool_name: str
    status: StepStatus
    attempts: int = Field(default=1, ge=0)
    duration_ms: float = Field(default=0.0, ge=0.0)
    error: str | None = None


class ReviewMetrics(BaseModel):
    """Aggregated counts across all normalized findings."""

    total_findings: int = Field(default=0, ge=0)
    by_severity: dict[FindingSeverity, int] = Field(default_factory=dict)
    by_category: dict[FindingCategory, int] = Field(default_factory=dict)

    @classmethod
    def from_findings(cls, findings: list[Finding]) -> ReviewMetrics:
        """Compute severity and category distributions from a list of findings."""
        by_severity: dict[FindingSeverity, int] = {}
        by_category: dict[FindingCategory, int] = {}
        for item in findings:
            by_severity[item.severity] = by_severity.get(item.severity, 0) + 1
            by_category[item.category] = by_category.get(item.category, 0) + 1
        return cls(
            total_findings=len(findings),
            by_severity=by_severity,
            by_category=by_category,
        )


class EvidenceBundle(BaseModel):
    """Normalized, sanitized evidence collected from tool executions prior to synthesis."""

    run_id: str
    goal: str
    repository_url: str | None = None
    status: AgentState
    repository: RepositoryMetadataSummary = Field(default_factory=RepositoryMetadataSummary)
    findings: list[Finding] = Field(default_factory=list)
    verified_facts: list[VerifiedFact] = Field(default_factory=list)
    step_summaries: list[StepExecutionSummary] = Field(default_factory=list)
    executed_tools: list[str] = Field(default_factory=list)
    failed_tools: list[str] = Field(default_factory=list)
    skipped_tools: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    discarded_evidence_count: int = Field(default=0, ge=0)


class ReviewReport(BaseModel):
    """Final structured report produced by a CodeScout review run."""

    run_id: str
    goal: str
    repository_url: str | None = None
    status: AgentState
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    repository: RepositoryMetadataSummary = Field(default_factory=RepositoryMetadataSummary)
    executive_summary: str
    findings: list[Finding] = Field(default_factory=list)
    verified_facts: list[VerifiedFact] = Field(default_factory=list)
    finding_analyses: list[FindingAnalysis] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    step_summaries: list[StepExecutionSummary] = Field(default_factory=list)
    metrics: ReviewMetrics = Field(default_factory=ReviewMetrics)
    limitations: list[str] = Field(default_factory=list)
    synthesis_mode: Literal["llm", "deterministic_fallback", "deterministic"] = "deterministic"
    reflection_performed: bool = False
    reflection_added_steps: int = Field(default=0, ge=0)
    discarded_evidence_count: int = Field(default=0, ge=0)
    discarded_recommendation_count: int = Field(default=0, ge=0)
    rejected_finding_references: list[str] = Field(default_factory=list)
