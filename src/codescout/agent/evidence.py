"""Evidence collection, validation, and deterministic normalization for Phase 5."""

from __future__ import annotations

import ntpath
import re
from collections.abc import Iterable
from pathlib import PurePosixPath
from typing import Any

from codescout.llm.types import redact_secrets
from codescout.models.agent import StepExecutionRecord
from codescout.models.enums import AgentState, FindingSeverity, StepStatus
from codescout.models.report import (
    EvidenceBundle,
    Finding,
    RepositoryMetadataSummary,
    StepExecutionSummary,
    VerifiedFact,
    compute_stable_finding_id,
)

_SEVERITY_RANK: dict[FindingSeverity, int] = {
    FindingSeverity.CRITICAL: 0,
    FindingSeverity.HIGH: 1,
    FindingSeverity.MEDIUM: 2,
    FindingSeverity.LOW: 3,
    FindingSeverity.INFO: 4,
}

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_STANDARD_ANALYZERS: tuple[str, ...] = (
    "ruff_analyze",
    "radon_complexity",
    "bandit_scan",
    "osv_dependency_scan",
)


def _normalize_safe_rel_path(raw_path: str | None) -> tuple[str | None, bool]:
    """Validate and normalize a repository-relative POSIX path.

    Returns `(normalized_path, is_valid)`. Missing (`None`) paths are valid for
    repository-wide findings; traversal, drive-letter, NUL, or absolute paths fail.
    """
    if raw_path is None:
        return None, True
    candidate = raw_path.strip()
    if not candidate:
        return None, True
    if "\x00" in candidate:
        return None, False
    if (
        _WINDOWS_DRIVE_RE.match(candidate)
        or ntpath.isabs(candidate)
        or candidate.startswith(("/", "\\"))
    ):
        return None, False

    posix_like = candidate.replace("\\", "/")
    parts = [p for p in posix_like.split("/") if p not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        return None, False

    normalized = PurePosixPath(*parts).as_posix()
    if normalized in ("", ".") or normalized.startswith("/"):
        return None, False
    return normalized, True


def _extract_rule_and_column(finding: Finding) -> tuple[str | None, int | str | None]:
    meta = finding.metadata or {}
    rule_id = finding.rule_id
    if not rule_id:
        for key in ("code", "test_id", "vuln_id", "rank"):
            val = meta.get(key)
            if isinstance(val, (str, int)) and str(val).strip():
                rule_id = str(val).strip()
                break
    col = meta.get("column")
    column: int | str | None = col if isinstance(col, (int, str)) and str(col).strip() else None
    return rule_id, column


def _build_verified_evidence(
    finding: Finding,
    *,
    rel_path: str | None,
    rule_id: str | None,
) -> list[str]:
    evidence: list[str] = []
    for item in finding.evidence:
        cleaned = " ".join(str(item).split())
        if cleaned and cleaned not in evidence:
            evidence.append(cleaned[:300])

    location = rel_path or "repository"
    if finding.line is not None and rel_path:
        location = f"{rel_path}:{finding.line}"
    header_parts = [f"tool={finding.tool}", f"location={location}"]
    if rule_id:
        header_parts.append(f"rule={rule_id}")
    header = " | ".join(header_parts)
    if header not in evidence:
        evidence.append(header)

    meta = finding.metadata or {}
    snippet = meta.get("code_snippet")
    if isinstance(snippet, str) and snippet.strip():
        snippet_clean = " ".join(snippet.split())[:240]
        entry = f"snippet: {snippet_clean}"
        if entry not in evidence:
            evidence.append(entry)

    cwe = meta.get("cwe_id")
    if isinstance(cwe, int):
        entry = f"CWE-{cwe}"
        if entry not in evidence:
            evidence.append(entry)

    if "complexity" in meta:
        entry = f"cyclomatic_complexity={meta['complexity']} (rank={meta.get('rank', '?')})"
        if entry not in evidence:
            evidence.append(entry)

    if "mi_score" in meta:
        entry = f"maintainability_index={meta['mi_score']} (rank={meta.get('rank', '?')})"
        if entry not in evidence:
            evidence.append(entry)

    aliases = meta.get("aliases")
    if isinstance(aliases, list) and aliases:
        alias_text = ", ".join(str(a) for a in aliases[:5] if str(a).strip())
        if alias_text:
            entry = f"aliases: {alias_text}"
            if entry not in evidence:
                evidence.append(entry)

    return evidence


def _extract_repo_metadata(
    step_records: dict[str, StepExecutionRecord],
    repository_url: str | None,
) -> tuple[RepositoryMetadataSummary, list[str]]:
    repo_meta = RepositoryMetadataSummary(html_url=repository_url)
    notes: list[str] = []

    for rec in step_records.values():
        if rec.status != StepStatus.SUCCEEDED or rec.result is None:
            continue
        data = rec.result.data or {}
        tool = rec.tool_name

        if tool == "github_metadata":
            repo_meta.full_name = _opt_str(data.get("full_name")) or repo_meta.full_name
            repo_meta.owner = _opt_str(data.get("owner")) or repo_meta.owner
            repo_meta.repo = _opt_str(data.get("repo")) or repo_meta.repo
            repo_meta.default_branch = (
                _opt_str(data.get("default_branch")) or repo_meta.default_branch
            )
            repo_meta.html_url = _opt_str(data.get("html_url")) or repo_meta.html_url
            repo_meta.description = _opt_str(data.get("description")) or repo_meta.description
            repo_meta.language = _opt_str(data.get("language")) or repo_meta.language
            repo_meta.license_spdx = _opt_str(data.get("license_spdx")) or repo_meta.license_spdx
            if isinstance(data.get("stargazers_count"), int):
                repo_meta.stars = max(0, data["stargazers_count"])
            if isinstance(data.get("forks_count"), int):
                repo_meta.forks = max(0, data["forks_count"])
            if isinstance(data.get("open_issues_count"), int):
                repo_meta.open_issues = max(0, data["open_issues_count"])
            if isinstance(data.get("archived"), bool):
                repo_meta.archived = data["archived"]

        elif tool == "github_acquire":
            repo_meta.owner = repo_meta.owner or _opt_str(data.get("owner"))
            repo_meta.repo = repo_meta.repo or _opt_str(data.get("repo"))
            if not repo_meta.full_name and repo_meta.owner and repo_meta.repo:
                repo_meta.full_name = f"{repo_meta.owner}/{repo_meta.repo}"
            repo_meta.default_branch = repo_meta.default_branch or _opt_str(data.get("ref"))
            skipped_entries = data.get("skipped_entries")
            if isinstance(skipped_entries, list) and skipped_entries:
                notes.append(
                    f"Archive extraction skipped {len(skipped_entries)} "
                    "unsafe/unsupported entry(ies)."
                )

        elif tool == "repo_list_files":
            total_ret = data.get("total_returned")
            if isinstance(total_ret, int):
                repo_meta.files_listed = max(0, total_ret)
            if data.get("truncated") is True:
                notes.append("Repository file listing reached the file limit and was truncated.")
            symlinks = data.get("skipped_symlinks")
            if isinstance(symlinks, list) and symlinks:
                notes.append(
                    f"File listing skipped {len(symlinks)} symbolic link(s) for containment safety."
                )

        elif tool == "radon_complexity":
            analyzed = data.get("files_analyzed")
            if isinstance(analyzed, int):
                repo_meta.python_files_analyzed = max(0, analyzed)
            syntax_errs = data.get("syntax_errors")
            if isinstance(syntax_errs, list) and syntax_errs:
                notes.append(
                    f"Radon skipped {len(syntax_errs)} Python file(s) "
                    "due to syntax or decoding errors."
                )
            if data.get("truncated_by_limit") is True:
                notes.append(
                    "Radon complexity scan stopped early due to file count or time limits."
                )

        elif tool == "osv_dependency_scan":
            manifests = data.get("manifests_scanned")
            if isinstance(manifests, list):
                repo_meta.manifests_scanned = [
                    str(m) for m in manifests if isinstance(m, str) and m.strip()
                ]
            unpinned = data.get("unpinned_dependencies")
            if isinstance(unpinned, list) and unpinned:
                notes.append(
                    f"OSV.dev could not audit {len(unpinned)} unpinned dependency specifier(s)."
                )

    return repo_meta, notes


def _opt_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _scrub_metadata(value: Any, secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return redact_secrets(value, secrets=secrets)
    if isinstance(value, list):
        return [_scrub_metadata(item, secrets) for item in value]
    if isinstance(value, dict):
        return {k: _scrub_metadata(v, secrets) for k, v in value.items()}
    return value


def _scrub_repo_metadata(
    repo_meta: RepositoryMetadataSummary, secrets: tuple[str, ...]
) -> RepositoryMetadataSummary:
    return repo_meta.model_copy(
        update={
            "full_name": (
                redact_secrets(repo_meta.full_name, secrets=secrets)
                if repo_meta.full_name
                else None
            ),
            "owner": redact_secrets(repo_meta.owner, secrets=secrets) if repo_meta.owner else None,
            "repo": redact_secrets(repo_meta.repo, secrets=secrets) if repo_meta.repo else None,
            "default_branch": (
                redact_secrets(repo_meta.default_branch, secrets=secrets)
                if repo_meta.default_branch
                else None
            ),
            "html_url": (
                redact_secrets(repo_meta.html_url, secrets=secrets) if repo_meta.html_url else None
            ),
            "description": (
                redact_secrets(repo_meta.description, secrets=secrets)
                if repo_meta.description
                else None
            ),
            "language": (
                redact_secrets(repo_meta.language, secrets=secrets) if repo_meta.language else None
            ),
            "license_spdx": (
                redact_secrets(repo_meta.license_spdx, secrets=secrets)
                if repo_meta.license_spdx
                else None
            ),
            "manifests_scanned": [
                redact_secrets(m, secrets=secrets) for m in repo_meta.manifests_scanned
            ],
        }
    )


def _validate_and_normalize_finding(
    raw_finding: Any,
    *,
    fallback_tool: str,
    step_id: str,
    secrets: tuple[str, ...] = (),
) -> Finding | None:
    try:
        finding = (
            raw_finding if isinstance(raw_finding, Finding) else Finding.model_validate(raw_finding)
        )
    except Exception:
        return None

    title = redact_secrets(" ".join(finding.title.split()), secrets=secrets)
    description = redact_secrets(" ".join(finding.description.split()), secrets=secrets)
    tool_name = (finding.tool or fallback_tool).strip()
    if not title or not description or not tool_name:
        return None
    if finding.line is not None and finding.line < 1:
        return None

    norm_path, valid_path = _normalize_safe_rel_path(finding.file_path)
    if not valid_path:
        return None

    rule_id, column = _extract_rule_and_column(finding)
    raw_evidence = _build_verified_evidence(finding, rel_path=norm_path, rule_id=rule_id)
    evidence = [redact_secrets(item, secrets=secrets) for item in raw_evidence]
    rec_text = (
        redact_secrets(" ".join(finding.recommendation.split()), secrets=secrets)
        if finding.recommendation
        else None
    )
    scrubbed_meta = _scrub_metadata(dict(finding.metadata or {}), secrets)

    stable_id = compute_stable_finding_id(
        tool=tool_name,
        category=finding.category,
        severity=finding.severity,
        file_path=norm_path,
        line=finding.line,
        rule_id=rule_id,
        column=column,
        title=title,
        description=description,
    )

    return Finding(
        id=stable_id,
        title=title,
        description=description,
        severity=finding.severity,
        category=finding.category,
        tool=tool_name,
        file_path=norm_path,
        line=finding.line,
        recommendation=rec_text,
        evidence=evidence,
        rule_id=rule_id,
        source_step_id=step_id,
        is_verified_fact=True,
        metadata=scrubbed_meta,
    )


def normalize_evidence(
    *,
    run_id: str,
    goal: str,
    repository_url: str | None,
    status: AgentState,
    step_records: dict[str, StepExecutionRecord],
    extra_limitations: list[str] | None = None,
    secrets: Iterable[str] = (),
) -> EvidenceBundle:
    """Collect, validate, deduplicate, and deterministically normalize tool outputs."""
    secret_tuple = tuple(s for s in secrets if s)
    repo_meta, tool_notes = _extract_repo_metadata(step_records, repository_url)
    repo_meta = _scrub_repo_metadata(repo_meta, secret_tuple)
    limitations: list[str] = list(tool_notes)
    step_summaries: list[StepExecutionSummary] = []
    executed_tools: list[str] = []
    failed_tools: list[str] = []
    skipped_tools: list[str] = []
    verified_facts: list[VerifiedFact] = []
    normalized_findings: list[Finding] = []
    seen_finding_signatures: set[str] = set()
    discarded_count = 0

    for step_id, rec in step_records.items():
        last_err = rec.attempts[-1].error if rec.attempts else None
        raw_step_error = (
            rec.result.error
            if (rec.result is not None and not rec.result.success and rec.result.error)
            else last_err
        )
        step_error = (
            redact_secrets(raw_step_error, secrets=secret_tuple) if raw_step_error else None
        )
        step_summaries.append(
            StepExecutionSummary(
                step_id=step_id,
                tool_name=rec.tool_name,
                status=rec.status,
                attempts=len(rec.attempts),
                duration_ms=rec.total_duration_ms,
                error=step_error,
            )
        )

        if rec.status == StepStatus.SUCCEEDED:
            if rec.tool_name not in executed_tools:
                executed_tools.append(rec.tool_name)
            if rec.result is None:
                continue

            if rec.result.summary.strip():
                verified_facts.append(
                    VerifiedFact(
                        fact_id=f"FACT-{len(verified_facts) + 1:03d}",
                        statement=redact_secrets(
                            " ".join(rec.result.summary.split()), secrets=secret_tuple
                        ),
                        source_tool=rec.tool_name,
                        source_step_id=step_id,
                    )
                )

            for raw_finding in rec.result.findings:
                cleaned = _validate_and_normalize_finding(
                    raw_finding,
                    fallback_tool=rec.tool_name,
                    step_id=step_id,
                    secrets=secret_tuple,
                )
                if cleaned is None:
                    discarded_count += 1
                    continue

                if cleaned.id in seen_finding_signatures:
                    # Exact duplicate finding across steps -> deduplicate deterministically.
                    continue
                seen_finding_signatures.add(cleaned.id)
                normalized_findings.append(cleaned)

        elif rec.status == StepStatus.FAILED:
            if rec.tool_name not in failed_tools:
                failed_tools.append(rec.tool_name)
            limitations.append(
                f"Step '{step_id}' ({rec.tool_name}) failed: {step_error or 'execution error'}."
            )
        elif rec.status == StepStatus.SKIPPED:
            if rec.tool_name not in skipped_tools:
                skipped_tools.append(rec.tool_name)
            limitations.append(f"Step '{step_id}' ({rec.tool_name}) was skipped before execution.")

    if discarded_count > 0:
        limitations.append(
            f"Discarded {discarded_count} invalid or unsafe finding record(s) during normalization."
        )

    normalized_findings.sort(
        key=lambda f: (
            _SEVERITY_RANK.get(f.severity, 99),
            f.category.value,
            f.tool,
            f.file_path or "",
            f.line or 0,
            f.id,
        )
    )

    for finding in normalized_findings:
        loc = (
            f" at {finding.file_path}:{finding.line}"
            if finding.file_path and finding.line
            else (f" in {finding.file_path}" if finding.file_path else "")
        )
        verified_facts.append(
            VerifiedFact(
                fact_id=f"FACT-{len(verified_facts) + 1:03d}",
                statement=redact_secrets(
                    f"[{finding.tool}] {finding.title}{loc}", secrets=secret_tuple
                ),
                source_tool=finding.tool,
                source_step_id=finding.source_step_id,
                finding_id=finding.id,
                file_path=finding.file_path,
                line=finding.line,
            )
        )

    if "github_acquire" in executed_tools:
        missing_analyzers = [t for t in _STANDARD_ANALYZERS if t not in executed_tools]
        if missing_analyzers:
            limitations.append(
                "Analysis coverage incomplete; these standard analyzers did not succeed: "
                + ", ".join(missing_analyzers)
                + "."
            )
    elif status in (AgentState.COMPLETED, AgentState.PARTIAL_COMPLETION, AgentState.FAILED):
        limitations.append(
            "Repository source archive was not acquired; "
            "source-level static analysis could not run."
        )

    if extra_limitations:
        for item in extra_limitations:
            cleaned_lim = redact_secrets(" ".join(item.split()), secrets=secret_tuple)
            if cleaned_lim and cleaned_lim not in limitations:
                limitations.append(cleaned_lim)

    # Deduplicate and scrub limitations preserving order.
    deduped_limitations: list[str] = []
    for item in limitations:
        safe_lim = redact_secrets(item, secrets=secret_tuple)
        if safe_lim and safe_lim not in deduped_limitations:
            deduped_limitations.append(safe_lim)

    safe_repo_url = repo_meta.html_url or (
        redact_secrets(repository_url, secrets=secret_tuple) if repository_url else None
    )
    return EvidenceBundle(
        run_id=run_id,
        goal=redact_secrets(goal, secrets=secret_tuple),
        repository_url=safe_repo_url,
        status=status,
        repository=repo_meta,
        findings=normalized_findings,
        verified_facts=verified_facts,
        step_summaries=step_summaries,
        executed_tools=executed_tools,
        failed_tools=failed_tools,
        skipped_tools=skipped_tools,
        limitations=deduped_limitations,
        discarded_evidence_count=discarded_count,
    )
