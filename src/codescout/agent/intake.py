"""Goal intake parsing and normalization for natural-language review requests."""

from __future__ import annotations

import re

from codescout.models.agent import GoalIntake
from codescout.models.enums import ReviewScope
from codescout.services.github import GitHubClientError, parse_github_url

_URL_RE = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

_SCOPE_KEYWORDS: tuple[tuple[ReviewScope, tuple[str, ...]], ...] = (
    (
        ReviewScope.SECURITY,
        ("security", "vuln", "vulnerability", "vulnerabilities", "bandit", "cve", "cwe"),
    ),
    (
        ReviewScope.DEPENDENCIES,
        ("dependency", "dependencies", "osv", "package", "packages", "requirements"),
    ),
    (ReviewScope.COMPLEXITY, ("complexity", "radon", "maintainability", "cyclomatic")),
    (ReviewScope.QUALITY, ("quality", "lint", "ruff", "style")),
    (ReviewScope.DISCOVERY, ("list files", "inventory", "discover", "structure")),
)


class GoalIntakeError(ValueError):
    """Raised when a user goal is empty, malformed, or lacks meaningful text."""


def _detect_scopes(normalized_lower: str) -> list[ReviewScope]:
    matched: list[ReviewScope] = []
    for scope, keywords in _SCOPE_KEYWORDS:
        if any(kw in normalized_lower for kw in keywords):
            matched.append(scope)
    if not matched or "full" in normalized_lower or "comprehensive" in normalized_lower:
        return [ReviewScope.FULL]
    return matched


def parse_goal_intake(raw_goal: str) -> GoalIntake:
    """Validate and normalize a natural-language repository review goal."""
    if not isinstance(raw_goal, str):
        raise GoalIntakeError("Goal must be a string")

    normalized = " ".join(raw_goal.strip().split())
    if not normalized or len(normalized) < 3 or not _HAS_ALNUM_RE.search(normalized):
        raise GoalIntakeError("Review goal must be non-empty and contain meaningful text")

    url_match = _URL_RE.search(normalized)
    repository_url: str | None = None
    target_ref: str | None = None
    is_ambiguous = False
    clarification_reason: str | None = None

    if url_match:
        candidate_url = url_match.group(0).rstrip(".,);:!?")
        try:
            parts = parse_github_url(candidate_url)
            repository_url = parts.canonical_url
            target_ref = parts.ref
        except GitHubClientError as exc:
            is_ambiguous = True
            clarification_reason = f"Invalid repository URL '{candidate_url}': {exc}"
    else:
        is_ambiguous = True
        clarification_reason = (
            "No GitHub repository URL was found in your goal. "
            "Please provide a public URL like https://github.com/<owner>/<repo>."
        )

    scopes = _detect_scopes(normalized.lower())
    return GoalIntake(
        raw_goal=raw_goal,
        normalized_goal=normalized,
        repository_url=repository_url,
        target_ref=target_ref,
        scopes=scopes,
        is_ambiguous=is_ambiguous,
        clarification_reason=clarification_reason,
    )
