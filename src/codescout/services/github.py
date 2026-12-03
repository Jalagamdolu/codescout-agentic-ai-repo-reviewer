"""Hardened GitHub URL validator, metadata client, and archive downloader."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from codescout.logging import get_logger
from codescout.models.tools_io import GitHubRepoMetadata, GitHubUrlParts
from codescout.redaction import redact_secrets

logger = get_logger("services.github")

_ALLOWED_REPO_HOSTS = frozenset({"github.com", "www.github.com"})
_ALLOWED_ARCHIVE_REDIRECT_HOSTS = frozenset(
    {"codeload.github.com", "github.com", "objects.githubusercontent.com"}
)
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_REF_RE = re.compile(r"^[A-Za-z0-9._/\-]+$")


class GitHubClientError(RuntimeError):
    """Raised when GitHub URL validation, metadata lookup, or download fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = True,
        allow_replan: bool = True,
        rate_limit_remaining: int | None = None,
        retry_after_seconds: int | None = None,
        rate_limit_reset_at: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.retryable = retryable
        self.allow_replan = allow_replan
        self.rate_limit_remaining = rate_limit_remaining
        self.retry_after_seconds = retry_after_seconds
        self.rate_limit_reset_at = rate_limit_reset_at
        super().__init__(message)


def parse_github_url(raw_url: str) -> GitHubUrlParts:
    """Validate a public GitHub repository URL and extract owner, repo, and optional ref."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise GitHubClientError("Repository URL must not be empty")

    parsed = urlparse(cleaned)
    if parsed.scheme != "https":
        raise GitHubClientError(
            f"Unsupported URL scheme '{parsed.scheme}'; only https://github.com URLs are allowed"
        )
    if parsed.username or parsed.password:
        raise GitHubClientError("Credentials inside repository URL are not allowed")

    hostname = (parsed.hostname or "").lower()
    if hostname not in _ALLOWED_REPO_HOSTS:
        raise GitHubClientError(
            f"Unsupported host '{hostname}'; only github.com repositories are allowed"
        )

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        raise GitHubClientError("GitHub URL must include both owner and repository name")

    owner = parts[0]
    repo = parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not owner or not repo or owner in (".", "..") or repo in (".", ".."):
        raise GitHubClientError("Invalid GitHub owner or repository name")
    if not _SEGMENT_RE.fullmatch(owner) or not _SEGMENT_RE.fullmatch(repo):
        raise GitHubClientError("GitHub owner or repository name contains unsupported characters")

    ref: str | None = None
    if len(parts) >= 4 and parts[2] == "tree":
        candidate_ref = "/".join(parts[3:])
        if not _REF_RE.fullmatch(candidate_ref) or ".." in candidate_ref:
            raise GitHubClientError("Invalid branch or ref in GitHub URL")
        ref = candidate_ref
    elif len(parts) > 2:
        raise GitHubClientError(
            "Unsupported GitHub URL path; provide https://github.com/<owner>/<repo>"
        )

    return GitHubUrlParts(
        owner=owner,
        repo=repo,
        canonical_url=f"https://github.com/{owner}/{repo}",
        ref=ref,
    )


class GitHubClient:
    """Async HTTPX client for public GitHub metadata and safe archive downloads."""

    API_BASE = "https://api.github.com"

    def __init__(
        self,
        *,
        token: str | None = None,
        connect_timeout: float = 10.0,
        request_timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_rate_limit_wait_seconds: float = 2.0,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        cleaned = token.strip() if token else ""
        self._token = cleaned or None
        self._timeout = httpx.Timeout(request_timeout, connect=connect_timeout)
        self._transport = transport
        self._max_rate_limit_wait_seconds = max(0.0, float(max_rate_limit_wait_seconds))
        self._sleep_fn = sleep_fn

    def _api_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "CodeScout/0.1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _build_client(self) -> httpx.AsyncClient:
        # Never follow redirects automatically; validate any redirect target explicitly.
        return httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=False,
            transport=self._transport,
        )

    @staticmethod
    def _parse_int_header(value: str | None) -> int | None:
        if value is None:
            return None
        stripped = value.strip()
        return int(stripped) if stripped.isdigit() else None

    @staticmethod
    def _format_reset_timestamp(reset_epoch: int | None) -> tuple[str | None, int | None]:
        if reset_epoch is None or reset_epoch <= 0:
            return None, None
        reset_iso = datetime.fromtimestamp(reset_epoch, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        wait_seconds = max(0, reset_epoch - int(time.time()))
        return reset_iso, wait_seconds

    def _extract_api_message(self, response: httpx.Response) -> str:
        raw_msg = ""
        try:
            payload = response.json()
            if isinstance(payload, dict) and isinstance(payload.get("message"), str):
                raw_msg = payload["message"]
        except ValueError:
            raw_msg = ""
        cleaned = " ".join(raw_msg.split())[:200]
        secrets = (self._token,) if self._token else ()
        return redact_secrets(cleaned, secrets=secrets)

    def _transient_rate_limit_wait(self, response: httpx.Response) -> float | None:
        """Return bounded wait duration only for short Retry-After throttles with remaining > 0."""
        if response.status_code not in (403, 429):
            return None
        remaining = self._parse_int_header(response.headers.get("X-RateLimit-Remaining"))
        retry_after = self._parse_int_header(response.headers.get("Retry-After"))
        if remaining == 0:
            return None
        if retry_after is not None and 0 < retry_after <= self._max_rate_limit_wait_seconds:
            return float(retry_after)
        return None

    def _raise_for_status(self, response: httpx.Response, context_label: str) -> None:
        status = response.status_code
        if status < 400:
            return

        remaining_raw = response.headers.get("X-RateLimit-Remaining")
        remaining_val = self._parse_int_header(remaining_raw)
        reset_epoch = self._parse_int_header(response.headers.get("X-RateLimit-Reset"))
        reset_iso, reset_wait = self._format_reset_timestamp(reset_epoch)
        retry_after = self._parse_int_header(response.headers.get("Retry-After"))
        api_msg = self._extract_api_message(response)

        if status == 401:
            detail = f" ({api_msg})" if api_msg else ""
            raise GitHubClientError(
                "GitHub API authentication failed (HTTP 401): configured GITHUB_TOKEN was "
                f"rejected as invalid or expired{detail}.",
                status_code=401,
                retryable=False,
                allow_replan=False,
            )

        if status == 404:
            raise GitHubClientError(
                f"{context_label} not found or inaccessible (HTTP 404). Verify the repository "
                "URL is valid and public, or configure GITHUB_TOKEN for private access.",
                status_code=404,
                retryable=False,
                allow_replan=True,
            )

        if status in (403, 429):
            remaining_str = remaining_raw.strip() if remaining_raw else "unknown"
            is_rate_limit = (
                status == 429
                or remaining_val == 0
                or "rate limit" in api_msg.lower()
                or retry_after is not None
            )
            details: list[str] = [f"remaining={remaining_str}"]
            if retry_after is not None:
                details.append(f"retry_after={retry_after}s")
            if reset_iso is not None:
                wait_hint = f" (~{reset_wait}s)" if reset_wait is not None else ""
                details.append(f"reset={reset_iso}{wait_hint}")

            if is_rate_limit:
                auth_hint = (
                    "Configure GITHUB_TOKEN in environment settings to raise API limits "
                    "(unauthenticated requests share 60 req/hr per IP)."
                    if self._token is None
                    else (
                        "Configured GITHUB_TOKEN quota is exhausted; wait for reset "
                        "or rotate token."
                    )
                )
                msg = (
                    f"GitHub API rate limit or access denied (HTTP {status}, "
                    f"{', '.join(details)}). {auth_hint}"
                )
            else:
                reason = f": {api_msg}" if api_msg else ""
                msg = (
                    f"GitHub API rate limit or access denied (HTTP {status}, "
                    f"{', '.join(details)}) due to repository access restrictions{reason}."
                )

            raise GitHubClientError(
                msg,
                status_code=status,
                retryable=False,
                allow_replan=False,
                rate_limit_remaining=remaining_val,
                retry_after_seconds=retry_after,
                rate_limit_reset_at=reset_iso,
            )

        detail = f": {api_msg}" if api_msg else ""
        raise GitHubClientError(
            f"GitHub API request failed with HTTP {status}{detail}",
            status_code=status,
            retryable=status >= 500,
            allow_replan=status >= 500,
        )

    async def get_metadata(self, repository_url: str) -> GitHubRepoMetadata:
        """Fetch and validate repository metadata from the GitHub REST API."""
        parts = parse_github_url(repository_url)
        url = f"{self.API_BASE}/repos/{parts.owner}/{parts.repo}"
        logger.info("Fetching GitHub metadata for %s/%s", parts.owner, parts.repo)

        try:
            async with self._build_client() as client:
                response = await client.get(url, headers=self._api_headers())
                wait_s = self._transient_rate_limit_wait(response)
                if wait_s is not None:
                    logger.info("GitHub metadata throttled; respecting Retry-After=%.1fs", wait_s)
                    await self._sleep_fn(wait_s)
                    response = await client.get(url, headers=self._api_headers())
        except httpx.TimeoutException as exc:
            raise GitHubClientError(
                f"Timed out fetching GitHub metadata: {exc}", retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise GitHubClientError(
                f"Network error fetching GitHub metadata: {exc}", retryable=True
            ) from exc

        self._raise_for_status(response, f"Repository '{parts.owner}/{parts.repo}'")

        try:
            raw: Any = response.json()
        except ValueError as exc:
            raise GitHubClientError("GitHub API returned invalid JSON metadata") from exc

        if not isinstance(raw, dict) or not raw.get("default_branch"):
            raise GitHubClientError("GitHub metadata response missing required 'default_branch'")

        license_info = raw.get("license")
        license_spdx = license_info.get("spdx_id") if isinstance(license_info, dict) else None

        return GitHubRepoMetadata(
            owner=parts.owner,
            repo=parts.repo,
            full_name=str(raw.get("full_name") or f"{parts.owner}/{parts.repo}"),
            default_branch=str(raw["default_branch"]),
            html_url=str(raw.get("html_url") or parts.canonical_url),
            description=raw.get("description"),
            private=bool(raw.get("private", False)),
            archived=bool(raw.get("archived", False)),
            disabled=bool(raw.get("disabled", False)),
            fork=bool(raw.get("fork", False)),
            language=raw.get("language"),
            stargazers_count=int(raw.get("stargazers_count", 0) or 0),
            forks_count=int(raw.get("forks_count", 0) or 0),
            open_issues_count=int(raw.get("open_issues_count", 0) or 0),
            size_kb=int(raw.get("size", 0) or 0),
            license_spdx=license_spdx,
        )

    @staticmethod
    def _validate_redirect_target(location: str) -> str:
        parsed = urlparse(location)
        host = (parsed.hostname or "").lower()
        if parsed.username or parsed.password:
            raise GitHubClientError("Blocked archive redirect containing URL credentials")
        if parsed.scheme != "https" or host not in _ALLOWED_ARCHIVE_REDIRECT_HOSTS:
            raise GitHubClientError(
                f"Blocked untrusted archive redirect target: '{parsed.scheme}://{host}'"
            )
        return location

    async def download_archive(
        self,
        owner: str,
        repo: str,
        ref: str,
        destination_path: Path,
        *,
        max_archive_bytes: int = 50 * 1024 * 1024,
    ) -> int:
        """Stream a repository zipball to `destination_path`, enforcing size and host limits."""
        if (
            not owner
            or not repo
            or owner in (".", "..")
            or repo in (".", "..")
            or not _SEGMENT_RE.fullmatch(owner)
            or not _SEGMENT_RE.fullmatch(repo)
        ):
            raise GitHubClientError("Invalid GitHub owner or repository name")
        if not _REF_RE.fullmatch(ref) or ".." in ref:
            raise GitHubClientError(f"Invalid git reference: '{ref}'")

        current_url = f"{self.API_BASE}/repos/{owner}/{repo}/zipball/{ref}"
        headers = self._api_headers()
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading archive for %s/%s@%s", owner, repo, ref)

        try:
            async with self._build_client() as client:
                # Follow at most 2 allowlisted HTTPS redirects without forwarding auth headers,
                # allowing at most one bounded Retry-After wait for short secondary rate limits.
                did_throttle_wait = False
                hops_used = 0
                while hops_used < 3:
                    async with client.stream("GET", current_url, headers=headers) as response:
                        if response.status_code in (301, 302, 303, 307, 308):
                            location = response.headers.get("Location", "")
                            current_url = self._validate_redirect_target(location)
                            headers = {"User-Agent": "CodeScout/0.1.0"}
                            hops_used += 1
                            continue

                        wait_s = self._transient_rate_limit_wait(response)
                        if wait_s is not None and not did_throttle_wait:
                            did_throttle_wait = True
                            logger.info(
                                "GitHub archive throttled; respecting Retry-After=%.1fs", wait_s
                            )
                            await self._sleep_fn(wait_s)
                            continue

                        self._raise_for_status(response, f"Archive '{owner}/{repo}@{ref}'")

                        content_length = response.headers.get("Content-Length")
                        if (
                            content_length
                            and content_length.isdigit()
                            and int(content_length) > max_archive_bytes
                        ):
                            raise GitHubClientError(
                                f"Archive size ({content_length} bytes) exceeds limit "
                                f"({max_archive_bytes} bytes)"
                            )

                        total_bytes = 0
                        with destination_path.open("wb") as out_file:
                            async for chunk in response.aiter_bytes(chunk_size=65536):
                                total_bytes += len(chunk)
                                if total_bytes > max_archive_bytes:
                                    raise GitHubClientError(
                                        "Downloaded archive exceeded maximum allowed size "
                                        f"({max_archive_bytes} bytes)"
                                    )
                                out_file.write(chunk)
                        return total_bytes

                raise GitHubClientError("Exceeded maximum allowed redirects downloading archive")
        except httpx.TimeoutException as exc:
            destination_path.unlink(missing_ok=True)
            raise GitHubClientError(f"Timed out downloading archive: {exc}") from exc
        except httpx.HTTPError as exc:
            destination_path.unlink(missing_ok=True)
            raise GitHubClientError(f"Network error downloading archive: {exc}") from exc
        except Exception:
            destination_path.unlink(missing_ok=True)
            raise
