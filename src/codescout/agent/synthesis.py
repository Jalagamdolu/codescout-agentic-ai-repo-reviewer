"""Evidence-grounded Phase 5 report synthesis, guardrails, and Markdown rendering."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Literal

from codescout.llm.base import PlannerProvider, PlannerProviderError
from codescout.llm.fake_planner import DeterministicFakePlanner
from codescout.llm.parsing import LLMSynthesisOutput, parse_synthesis_json
from codescout.llm.types import redact_secrets, sanitize_error_detail
from codescout.models.agent import ExecutionBudget
from codescout.models.enums import FindingCategory, FindingSeverity
from codescout.models.report import (
    EvidenceBundle,
    Finding,
    FindingAnalysis,
    Recommendation,
    ReviewMetrics,
    ReviewReport,
)

_SEVERITY_ORDER: tuple[FindingSeverity, ...] = (
    FindingSeverity.CRITICAL,
    FindingSeverity.HIGH,
    FindingSeverity.MEDIUM,
    FindingSeverity.LOW,
    FindingSeverity.INFO,
)
_SEVERITY_RANK: dict[FindingSeverity, int] = {sev: idx for idx, sev in enumerate(_SEVERITY_ORDER)}

_CATEGORY_IMPACTS: dict[FindingCategory, str] = {
    FindingCategory.SECURITY: (
        "May expose the application to security vulnerabilities or unsafe execution paths."
    ),
    FindingCategory.DEPENDENCY: (
        "Known vulnerable dependency versions increase supply-chain and exploit risk."
    ),
    FindingCategory.COMPLEXITY: (
        "Elevated cyclomatic complexity increases defect likelihood and slows code reviews."
    ),
    FindingCategory.MAINTAINABILITY: (
        "Low maintainability raises onboarding friction and long-term change cost."
    ),
    FindingCategory.QUALITY: (
        "Code quality issues can hide subtle bugs and reduce codebase consistency."
    ),
}

_CATEGORY_ACTIONS: dict[FindingCategory, str] = {
    FindingCategory.SECURITY: (
        "Replace unsafe constructs with vetted standard-library or parameterized APIs."
    ),
    FindingCategory.DEPENDENCY: (
        "Upgrade affected package versions beyond vulnerable ranges and re-scan."
    ),
    FindingCategory.COMPLEXITY: "Decompose complex branches into smaller single-purpose functions.",
    FindingCategory.MAINTAINABILITY: (
        "Refactor overly dense modules and improve separation of concerns."
    ),
    FindingCategory.QUALITY: "Resolve static lint warnings and remove dead or error-prone code.",
}


def _safe_text(text: str, *, secrets: Iterable[str] = (), max_len: int = 800) -> str:
    return sanitize_error_detail(text, secrets=secrets, max_len=max_len)


def _deterministic_analysis_for_finding(
    finding: Finding,
    *,
    secrets: Iterable[str] = (),
) -> FindingAnalysis:
    loc = (
        f" at `{finding.file_path}:{finding.line}`"
        if finding.file_path and finding.line
        else (f" in `{finding.file_path}`" if finding.file_path else "")
    )
    rule_part = f" ({finding.rule_id})" if finding.rule_id else ""
    explanation = _safe_text(
        f"Verified by `{finding.tool}`{rule_part}{loc}: {finding.description}",
        secrets=secrets,
        max_len=800,
    )
    impact = _CATEGORY_IMPACTS.get(finding.category, "Impacts repository reliability or security.")
    return FindingAnalysis(
        finding_id=finding.id,
        explanation=explanation,
        impact=impact,
        grounding="deterministic",
    )


def _deterministic_recommendations(
    findings: list[Finding],
    *,
    secrets: Iterable[str] = (),
) -> list[Recommendation]:
    if not findings:
        return []

    grouped: dict[tuple[FindingCategory, str, str], list[Finding]] = defaultdict(list)
    for item in findings:
        key = (item.category, item.tool, item.rule_id or item.title)
        grouped[key].append(item)

    # Order groups by highest severity present, then number of findings, then key.
    ordered_groups = sorted(
        grouped.items(),
        key=lambda kv: (
            min(_SEVERITY_RANK.get(f.severity, 99) for f in kv[1]),
            -len(kv[1]),
            kv[0][0].value,
            kv[0][1],
            kv[0][2],
        ),
    )

    recommendations: list[Recommendation] = []
    for idx, ((category, tool_name, rule_key), items) in enumerate(ordered_groups[:10], start=1):
        highest = min(items, key=lambda f: _SEVERITY_RANK.get(f.severity, 99)).severity
        first_rec = next((f.recommendation for f in items if f.recommendation), None)
        action = first_rec or _CATEGORY_ACTIONS.get(
            category, "Inspect and remediate the flagged locations."
        )
        locations = sorted(
            {
                f"{f.file_path}:{f.line}"
                if f.file_path and f.line
                else (f.file_path or "repository")
                for f in items
            }
        )
        loc_preview = ", ".join(locations[:3]) + ("..." if len(locations) > 3 else "")
        recommendations.append(
            Recommendation(
                id=f"REC-{idx:02d}",
                title=_safe_text(
                    f"Remediate {category.value} finding(s): {rule_key}",
                    secrets=secrets,
                    max_len=200,
                ),
                action=_safe_text(
                    f"{action} Target location(s): {loc_preview}.",
                    secrets=secrets,
                    max_len=800,
                ),
                rationale=_safe_text(
                    f"{len(items)} verified `{tool_name}` finding(s) detected with highest "
                    f"severity `{highest.value}`.",
                    secrets=secrets,
                    max_len=500,
                ),
                priority=highest,
                finding_ids=[f.id for f in items],
                grounding="deterministic",
            )
        )
    return recommendations


def _build_deterministic_summary(
    evidence: EvidenceBundle,
    *,
    secrets: Iterable[str] = (),
) -> str:
    repo_label = evidence.repository.full_name or evidence.repository_url or "target repository"
    metrics = ReviewMetrics.from_findings(evidence.findings)
    sev_parts = [
        f"{metrics.by_severity[sev]} {sev.value}"
        for sev in _SEVERITY_ORDER
        if metrics.by_severity.get(sev, 0) > 0
    ]
    sev_text = ", ".join(sev_parts) if sev_parts else "0 issues"
    return _safe_text(
        f"Review for {repo_label} finished with status '{evidence.status.value}'. "
        f"Executed {len(evidence.executed_tools)} tool step(s) "
        f"({len(evidence.failed_tools)} failed, {len(evidence.skipped_tools)} skipped) "
        f"and recorded {metrics.total_findings} verified finding(s) ({sev_text}).",
        secrets=secrets,
        max_len=1500,
    )


def apply_grounding_guardrails(
    evidence: EvidenceBundle,
    llm_output: LLMSynthesisOutput,
    *,
    secrets: Iterable[str] = (),
    reflection_performed: bool = False,
    reflection_added_steps: int = 0,
    extra_limitations: list[str] | None = None,
) -> ReviewReport:
    """Validate LLM synthesis output strictly against verified Finding IDs."""
    valid_ids = {f.id for f in evidence.findings}
    rejected_refs: list[str] = []
    discarded_recs = 0
    limitations = list(evidence.limitations)
    if extra_limitations:
        for lim in extra_limitations:
            cleaned = _safe_text(lim, secrets=secrets, max_len=400)
            if cleaned and cleaned not in limitations:
                limitations.append(cleaned)

    # Filter FindingAnalysis entries to known finding IDs only.
    seen_analysis_ids: set[str] = set()
    grounded_analyses: list[FindingAnalysis] = []
    for item in llm_output.finding_analyses:
        fid = item.finding_id.strip()
        if fid not in valid_ids:
            if fid and fid not in rejected_refs:
                rejected_refs.append(fid)
            continue
        if fid in seen_analysis_ids:
            continue
        seen_analysis_ids.add(fid)
        grounded_analyses.append(
            FindingAnalysis(
                finding_id=fid,
                explanation=_safe_text(item.explanation, secrets=secrets, max_len=800),
                impact=_safe_text(item.impact, secrets=secrets, max_len=600),
                grounding="llm_inferred",
            )
        )

    # Ensure every verified finding still has an explanation anchored to verified facts.
    for finding in evidence.findings:
        if finding.id not in seen_analysis_ids:
            grounded_analyses.append(_deterministic_analysis_for_finding(finding, secrets=secrets))

    # Filter recommendations strictly: reject unknown finding IDs and discard empty recs.
    grounded_recs: list[Recommendation] = []
    for rec in llm_output.recommendations:
        kept_fids: list[str] = []
        for raw_fid in rec.finding_ids:
            fid = raw_fid.strip()
            if fid in valid_ids:
                if fid not in kept_fids:
                    kept_fids.append(fid)
            elif fid and fid not in rejected_refs:
                rejected_refs.append(fid)

        if not kept_fids:
            discarded_recs += 1
            continue

        grounded_recs.append(
            Recommendation(
                id=f"REC-{len(grounded_recs) + 1:02d}",
                title=_safe_text(rec.title, secrets=secrets, max_len=200),
                action=_safe_text(rec.action, secrets=secrets, max_len=800),
                rationale=_safe_text(rec.rationale, secrets=secrets, max_len=500),
                priority=rec.priority,
                finding_ids=kept_fids,
                grounding="llm_inferred",
            )
        )

    if discarded_recs > 0:
        limitations.append(
            f"Discarded {discarded_recs} ungrounded LLM recommendation(s) that referenced "
            "no valid finding IDs."
        )
    elif rejected_refs:
        limitations.append(
            "Filtered unknown finding ID reference(s) from LLM synthesis: "
            + ", ".join(_safe_text(r, secrets=secrets, max_len=80) for r in rejected_refs[:10])
        )

    for extra_lim in llm_output.additional_limitations:
        cleaned_lim = _safe_text(extra_lim, secrets=secrets, max_len=400)
        if cleaned_lim and cleaned_lim not in limitations:
            limitations.append(cleaned_lim)

    limitations = [_safe_text(lim, secrets=secrets, max_len=400) for lim in limitations]
    summary = _safe_text(llm_output.executive_summary, secrets=secrets, max_len=1500)
    if not summary:
        summary = _build_deterministic_summary(evidence, secrets=secrets)

    safe_rejected = [_safe_text(r, secrets=secrets, max_len=120) for r in rejected_refs]
    safe_steps = [
        s.model_copy(
            update={"error": redact_secrets(s.error, secrets=secrets) if s.error else None}
        )
        for s in evidence.step_summaries
    ]
    safe_goal = redact_secrets(evidence.goal, secrets=secrets)
    safe_url = (
        redact_secrets(evidence.repository_url, secrets=secrets)
        if evidence.repository_url
        else None
    )

    metrics = ReviewMetrics.from_findings(evidence.findings)
    return ReviewReport(
        run_id=evidence.run_id,
        goal=safe_goal,
        repository_url=safe_url,
        status=evidence.status,
        repository=evidence.repository,
        executive_summary=summary,
        findings=evidence.findings,
        verified_facts=evidence.verified_facts,
        finding_analyses=grounded_analyses,
        recommendations=grounded_recs,
        step_summaries=safe_steps,
        metrics=metrics,
        limitations=limitations,
        synthesis_mode="llm",
        reflection_performed=reflection_performed,
        reflection_added_steps=reflection_added_steps,
        discarded_evidence_count=evidence.discarded_evidence_count,
        discarded_recommendation_count=discarded_recs,
        rejected_finding_references=safe_rejected,
    )


def build_deterministic_report(
    evidence: EvidenceBundle,
    *,
    synthesis_mode: Literal["deterministic_fallback", "deterministic"] = "deterministic",
    reflection_performed: bool = False,
    reflection_added_steps: int = 0,
    extra_limitations: list[str] | None = None,
    secrets: Iterable[str] = (),
) -> ReviewReport:
    """Build a complete, evidence-grounded report without any LLM call."""
    secret_tuple = tuple(s for s in secrets if s)
    limitations: list[str] = []
    for raw_lim in list(evidence.limitations) + list(extra_limitations or []):
        cleaned = _safe_text(raw_lim, secrets=secret_tuple, max_len=400)
        if cleaned and cleaned not in limitations:
            limitations.append(cleaned)

    safe_steps = [
        s.model_copy(
            update={"error": redact_secrets(s.error, secrets=secret_tuple) if s.error else None}
        )
        for s in evidence.step_summaries
    ]
    safe_goal = redact_secrets(evidence.goal, secrets=secret_tuple)
    safe_url = (
        redact_secrets(evidence.repository_url, secrets=secret_tuple)
        if evidence.repository_url
        else None
    )

    metrics = ReviewMetrics.from_findings(evidence.findings)
    return ReviewReport(
        run_id=evidence.run_id,
        goal=safe_goal,
        repository_url=safe_url,
        status=evidence.status,
        repository=evidence.repository,
        executive_summary=_build_deterministic_summary(evidence, secrets=secret_tuple),
        findings=evidence.findings,
        verified_facts=evidence.verified_facts,
        finding_analyses=[
            _deterministic_analysis_for_finding(f, secrets=secret_tuple) for f in evidence.findings
        ],
        recommendations=_deterministic_recommendations(evidence.findings, secrets=secret_tuple),
        step_summaries=safe_steps,
        metrics=metrics,
        limitations=limitations,
        synthesis_mode=synthesis_mode,
        reflection_performed=reflection_performed,
        reflection_added_steps=reflection_added_steps,
        discarded_evidence_count=evidence.discarded_evidence_count,
    )


def render_markdown_report(report: ReviewReport, *, secrets: Iterable[str] = ()) -> str:
    """Render a validated ReviewReport into deterministic, structured Markdown."""
    repo = report.repository
    lines: list[str] = [
        "# CodeScout Repository Review Report",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Execution Status:** `{report.status.value}`",
        f"- **Goal:** {report.goal}",
        f"- **Repository URL:** {report.repository_url or 'N/A'}",
    ]
    if repo.full_name:
        lines.append(f"- **Repository Name:** `{repo.full_name}`")
    if repo.default_branch:
        lines.append(f"- **Default Branch:** `{repo.default_branch}`")
    if repo.language:
        lines.append(f"- **Primary Language:** {repo.language}")
    if repo.files_listed is not None:
        lines.append(f"- **Files Listed:** {repo.files_listed}")
    if repo.python_files_analyzed is not None:
        lines.append(f"- **Python Files Analyzed:** {repo.python_files_analyzed}")
    if repo.manifests_scanned:
        lines.append(
            "- **Dependency Manifests Scanned:** "
            + ", ".join(f"`{m}`" for m in repo.manifests_scanned)
        )
    lines.extend(
        [
            f"- **Synthesis Mode:** `{report.synthesis_mode}`",
            (
                f"- **Reflection:** {'performed' if report.reflection_performed else 'skipped'} "
                f"({report.reflection_added_steps} added step(s))"
            ),
            f"- **Generated At (UTC):** {report.generated_at.isoformat()}",
            "",
            "## Analysis Summary",
            "",
            report.executive_summary,
            "",
            "## Severity & Category Counts",
            "",
            f"- **Total Verified Findings:** {report.metrics.total_findings}",
            "",
            "| Severity | Count |",
            "| --- | ---: |",
        ]
    )
    for sev in _SEVERITY_ORDER:
        lines.append(f"| `{sev.value}` | {report.metrics.by_severity.get(sev, 0)} |")

    if report.metrics.by_category:
        lines.extend(["", "| Category | Count |", "| --- | ---: |"])
        for cat in FindingCategory:
            count = report.metrics.by_category.get(cat, 0)
            if count > 0:
                lines.append(f"| `{cat.value}` | {count} |")

    lines.extend(["", "## Verified Findings", ""])
    analysis_map = {a.finding_id: a for a in report.finding_analyses}
    if not report.findings:
        lines.append("No code quality, complexity, security, or dependency findings were reported.")
    else:
        for finding in report.findings:
            loc = (
                f"`{finding.file_path}:{finding.line}`"
                if finding.file_path and finding.line
                else (f"`{finding.file_path}`" if finding.file_path else "repository-wide")
            )
            lines.extend(
                [
                    f"### `{finding.id}` — {finding.title}",
                    (
                        f"- **Severity:** `{finding.severity.value}` | "
                        f"**Category:** `{finding.category.value}` | "
                        f"**Tool:** `{finding.tool}` | **Location:** {loc}"
                    ),
                    f"- **[Verified Fact] Description:** {finding.description}",
                ]
            )
            for ev in finding.evidence:
                lines.append(f"- **[Verified Evidence]:** `{ev}`")
            analysis = analysis_map.get(finding.id)
            if analysis is not None:
                label = "LLM Inferred" if analysis.grounding == "llm_inferred" else "Deterministic"
                lines.append(f"- **[{label}] Explanation:** {analysis.explanation}")
                lines.append(f"- **[{label}] Impact:** {analysis.impact}")
            lines.append("")

    lines.extend(["## Recommendations", ""])
    if not report.recommendations:
        lines.append("No grounded recommendations generated.")
    else:
        for rec in report.recommendations:
            refs = ", ".join(f"`{fid}`" for fid in rec.finding_ids)
            lines.extend(
                [
                    f"### `{rec.id}` ({rec.priority.value.upper()}) — {rec.title}",
                    f"- **Action:** {rec.action}",
                    f"- **Rationale:** {rec.rationale or 'Grounded in cited findings.'}",
                    f"- **Referenced Finding IDs:** {refs}",
                    f"- **Grounding:** `{rec.grounding}`",
                    "",
                ]
            )

    lines.extend(["## Execution Status & Tool Audit", ""])
    if not report.step_summaries:
        lines.append("No tool steps were executed.")
    else:
        lines.extend(
            [
                "| Step ID | Tool | Status | Attempts | Duration (ms) | Error |",
                "| --- | --- | --- | ---: | ---: | --- |",
            ]
        )
        for step in report.step_summaries:
            err = step.error.replace("|", "\\|") if step.error else "-"
            lines.append(
                f"| `{step.step_id}` | `{step.tool_name}` | `{step.status.value}` | "
                f"{step.attempts} | {step.duration_ms:.1f} | {err} |"
            )

    lines.extend(["", "## Limitations", ""])
    if not report.limitations:
        lines.append("None reported.")
    else:
        for lim in report.limitations:
            lines.append(f"- {lim}")

    return redact_secrets("\n".join(lines).rstrip() + "\n", secrets=secrets)


class ReportSynthesizer:
    """Produces consistent ReviewReport JSON and Markdown via LLM + deterministic fallback."""

    async def synthesize(
        self,
        evidence: EvidenceBundle,
        *,
        planner: PlannerProvider | None = None,
        budget: ExecutionBudget | None = None,
        use_llm: bool = True,
        secrets: Iterable[str] = (),
        reflection_performed: bool = False,
        reflection_added_steps: int = 0,
    ) -> tuple[ReviewReport, str]:
        """Synthesize a validated ReviewReport and rendered Markdown report."""
        effective_budget = budget or ExecutionBudget()
        if use_llm and planner is not None and not isinstance(planner, DeterministicFakePlanner):
            try:
                raw_json = await planner.synthesize_report(evidence, effective_budget)
                parsed = parse_synthesis_json(
                    raw_json,
                    provider=planner.provider_name,
                    model="synthesizer",
                )
                report = apply_grounding_guardrails(
                    evidence,
                    parsed,
                    secrets=secrets,
                    reflection_performed=reflection_performed,
                    reflection_added_steps=reflection_added_steps,
                )
                return report, render_markdown_report(report, secrets=secrets)
            except PlannerProviderError as exc:
                safe_err = _safe_text(str(exc), secrets=secrets, max_len=240)
                report = build_deterministic_report(
                    evidence,
                    synthesis_mode="deterministic_fallback",
                    reflection_performed=reflection_performed,
                    reflection_added_steps=reflection_added_steps,
                    extra_limitations=[
                        f"LLM synthesis unavailable ({safe_err}); produced deterministic "
                        "evidence-grounded fallback report."
                    ],
                    secrets=secrets,
                )
                return report, render_markdown_report(report, secrets=secrets)

        report = build_deterministic_report(
            evidence,
            synthesis_mode="deterministic",
            reflection_performed=reflection_performed,
            reflection_added_steps=reflection_added_steps,
            secrets=secrets,
        )
        return report, render_markdown_report(report, secrets=secrets)
