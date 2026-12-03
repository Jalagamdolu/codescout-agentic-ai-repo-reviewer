"""OSV.dev dependency vulnerability lookup tool."""

from __future__ import annotations

import os
import re
import time
import tomllib
from pathlib import Path
from typing import Any

import httpx

from codescout.logging import get_logger
from codescout.models.enums import FindingCategory, FindingSeverity
from codescout.models.report import Finding
from codescout.models.tool import ToolExecutionContext, ToolResult
from codescout.models.tools_io import (
    OsvDependencyInput,
    OsvDependencyOutput,
    OsvVulnerabilityRecord,
    ParsedDependency,
)
from codescout.services.workspace import WorkspaceManager
from codescout.tools.base import BaseTool, ToolExecutionError
from codescout.tools.repo_files import DEFAULT_IGNORED_DIRS, _resolve_workspace

logger = get_logger("tools.osv")

_PINNED_RE = re.compile(
    r"^([A-Za-z0-9._-]+)(?:\[[^\]]+\])?\s*===\s*([^\s;,]+)$"
    r"|^([A-Za-z0-9._-]+)(?:\[[^\]]+\])?\s*==\s*([^\s;,]+)$"
)
_NAME_ONLY_RE = re.compile(r"^([A-Za-z0-9._-]+)")
_PEP503_RE = re.compile(r"[-_.]+")


def normalize_pypi_name(name: str) -> str:
    """Normalize a PyPI package name per PEP 503."""
    return _PEP503_RE.sub("-", name.strip()).lower()


def _join_continuations(content: str) -> list[str]:
    """Join physical lines ending with backslash continuation before parsing."""
    logical_lines: list[str] = []
    buffer = ""
    for raw_line in content.splitlines():
        stripped = raw_line.rstrip()
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
        else:
            logical_lines.append(buffer + raw_line)
            buffer = ""
    if buffer:
        logical_lines.append(buffer)
    return logical_lines


def parse_requirements_text(content: str, source_file: str) -> list[ParsedDependency]:
    """Parse `requirements*.txt` lines safely into pinned and unpinned entries."""
    parsed: list[ParsedDependency] = []
    for raw_line in _join_continuations(content):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue

        # Strip environment markers and pip hash/option suffixes.
        line_no_marker = line.split(";", 1)[0].strip()
        line_clean = re.sub(r"\s+--hash=\S+", "", line_no_marker).strip()
        if not line_clean:
            continue

        # Skip pip flags/includes/editable/VCS specs as unpinned/non-queryable.
        if line_clean.startswith(("-", "git+", "http://", "https://", "file:")):
            parsed.append(
                ParsedDependency(
                    name=line_clean[:80],
                    version=None,
                    ecosystem="PyPI",
                    source_file=source_file,
                    pinned=False,
                    raw_spec=raw_line.strip(),
                )
            )
            continue

        match = _PINNED_RE.match(line_clean)
        if match:
            pkg_name = match.group(1) or match.group(3)
            pkg_ver = match.group(2) or match.group(4)
            if "*" not in pkg_ver:
                parsed.append(
                    ParsedDependency(
                        name=normalize_pypi_name(pkg_name),
                        version=pkg_ver.strip(),
                        ecosystem="PyPI",
                        source_file=source_file,
                        pinned=True,
                        raw_spec=raw_line.strip(),
                    )
                )
                continue

        name_match = _NAME_ONLY_RE.match(line_clean)
        pkg_label = normalize_pypi_name(name_match.group(1)) if name_match else line_clean[:80]
        parsed.append(
            ParsedDependency(
                name=pkg_label,
                version=None,
                ecosystem="PyPI",
                source_file=source_file,
                pinned=False,
                raw_spec=raw_line.strip(),
            )
        )
    return parsed


def parse_poetry_lock_text(content: str, source_file: str) -> list[ParsedDependency]:
    """Parse `poetry.lock` TOML into pinned PyPI dependency records."""
    try:
        data = tomllib.loads(content)
    except tomllib.TOMLDecodeError as exc:
        raise ToolExecutionError("osv_dependency_scan", f"Invalid poetry.lock TOML: {exc}") from exc

    packages = data.get("package", [])
    if not isinstance(packages, list):
        return []

    parsed: list[ParsedDependency] = []
    for pkg in packages:
        if not isinstance(pkg, dict):
            continue
        name = pkg.get("name")
        version = pkg.get("version")
        if isinstance(name, str) and isinstance(version, str) and name.strip() and version.strip():
            parsed.append(
                ParsedDependency(
                    name=normalize_pypi_name(name),
                    version=version.strip(),
                    ecosystem="PyPI",
                    source_file=source_file,
                    pinned=True,
                    raw_spec=f"{name}=={version}",
                )
            )
    return parsed


def _extract_affected_versions(vuln_obj: dict[str, Any]) -> list[str]:
    versions: list[str] = []
    for aff in vuln_obj.get("affected", []) or []:
        if not isinstance(aff, dict):
            continue
        for ver in aff.get("versions", []) or []:
            if isinstance(ver, str) and ver not in versions:
                versions.append(ver)
        for rng in aff.get("ranges", []) or []:
            if not isinstance(rng, dict):
                continue
            events = rng.get("events", []) or []
            parts = [f"{k}:{v}" for ev in events if isinstance(ev, dict) for k, v in ev.items()]
            if parts:
                versions.append(", ".join(parts))
    return versions


def _extract_references(vuln_obj: dict[str, Any]) -> list[str]:
    refs: list[str] = []
    for ref in vuln_obj.get("references", []) or []:
        if isinstance(ref, dict) and isinstance(ref.get("url"), str):
            refs.append(ref["url"])
    return refs


class OsvDependencyScanTool(BaseTool):
    """Queries OSV.dev for known vulnerabilities in pinned repository dependencies."""

    name = "osv_dependency_scan"
    description = (
        "Parse requirements*.txt and poetry.lock manifests safely and query OSV.dev "
        "in batches for vulnerabilities in pinned packages."
    )
    input_schema = OsvDependencyInput
    OSV_BASE_URL = "https://api.osv.dev/v1"

    def __init__(
        self,
        workspace_manager: WorkspaceManager,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._workspace_manager = workspace_manager
        self._transport = transport

    def _find_manifests(self, repo_root: Path) -> list[Path]:
        manifests: list[Path] = []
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
                if candidate.is_symlink():
                    continue
                lower = fname.lower()
                if (lower.startswith("requirements") and lower.endswith(".txt")) or (
                    lower == "poetry.lock"
                ):
                    manifests.append(candidate)
        return manifests

    async def _post_querybatch(
        self,
        client: httpx.AsyncClient,
        batch: list[ParsedDependency],
    ) -> list[dict[str, Any]]:
        queries = [
            {
                "version": dep.version,
                "package": {"name": dep.name, "ecosystem": dep.ecosystem},
            }
            for dep in batch
        ]
        try:
            response = await client.post(
                f"{self.OSV_BASE_URL}/querybatch",
                json={"queries": queries},
                headers={"Accept": "application/json", "User-Agent": "CodeScout/0.1.0"},
            )
        except httpx.TimeoutException as exc:
            raise ToolExecutionError(self.name, f"Timed out querying OSV.dev API: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ToolExecutionError(
                self.name, f"Network error querying OSV.dev API: {exc}"
            ) from exc

        if response.status_code == 429:
            raise ToolExecutionError(self.name, "OSV.dev API rate limit exceeded (HTTP 429)")
        if response.status_code >= 400:
            raise ToolExecutionError(self.name, f"OSV.dev API returned HTTP {response.status_code}")

        try:
            payload = response.json()
        except ValueError as exc:
            raise ToolExecutionError(self.name, "OSV.dev returned malformed JSON") from exc

        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list) or len(results) != len(batch):
            raise ToolExecutionError(
                self.name, "OSV.dev querybatch response shape did not match submitted batch"
            )
        return results

    async def _fetch_vuln_detail(
        self,
        client: httpx.AsyncClient,
        vuln_id: str,
        cache: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        if vuln_id in cache:
            return cache[vuln_id]
        try:
            response = await client.get(
                f"{self.OSV_BASE_URL}/vulns/{vuln_id}",
                headers={"Accept": "application/json", "User-Agent": "CodeScout/0.1.0"},
            )
            if response.status_code == 200:
                data = response.json()
                if isinstance(data, dict):
                    cache[vuln_id] = data
                    return data
        except (httpx.HTTPError, ValueError):
            pass
        cache[vuln_id] = {"id": vuln_id}
        return cache[vuln_id]

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        started = time.perf_counter()
        parsed = OsvDependencyInput.model_validate(arguments)
        workspace = _resolve_workspace(self._workspace_manager, parsed.workspace_path, context)
        repo_root = workspace.repo_root

        manifest_paths = self._find_manifests(repo_root)
        manifest_rels = [p.relative_to(repo_root).as_posix() for p in manifest_paths]

        all_deps: list[ParsedDependency] = []
        for path, rel in zip(manifest_paths, manifest_rels, strict=True):
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise ToolExecutionError(
                    self.name, f"Cannot decode '{rel}' as UTF-8: {exc}"
                ) from exc
            if path.name.lower() == "poetry.lock":
                all_deps.extend(parse_poetry_lock_text(content, rel))
            else:
                all_deps.extend(parse_requirements_text(content, rel))

        pinned_deps = [d for d in all_deps if d.pinned and d.version]
        unpinned_deps = [d for d in all_deps if not d.pinned]

        # Deduplicate pinned queries by (ecosystem, name, version).
        unique_pinned: list[ParsedDependency] = []
        seen_keys: set[tuple[str, str, str]] = set()
        for dep in pinned_deps:
            key = (dep.ecosystem, dep.name, dep.version or "")
            if key not in seen_keys:
                seen_keys.add(key)
                unique_pinned.append(dep)

        vulnerabilities: list[OsvVulnerabilityRecord] = []
        vuln_detail_cache: dict[str, dict[str, Any]] = {}

        if unique_pinned:
            timeout = httpx.Timeout(float(parsed.timeout_seconds), connect=10.0)
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
                transport=self._transport,
            ) as client:
                for start_idx in range(0, len(unique_pinned), parsed.batch_size):
                    batch = unique_pinned[start_idx : start_idx + parsed.batch_size]
                    batch_results = await self._post_querybatch(client, batch)

                    for dep, res_entry in zip(batch, batch_results, strict=True):
                        vulns_raw = res_entry.get("vulns") or []
                        if not isinstance(vulns_raw, list):
                            continue
                        for v_item in vulns_raw:
                            if not isinstance(v_item, dict) or not v_item.get("id"):
                                continue
                            vuln_id = str(v_item["id"])
                            has_details = any(
                                k in v_item for k in ("affected", "references", "summary")
                            )
                            if has_details:
                                detail = v_item
                            else:
                                detail = await self._fetch_vuln_detail(
                                    client, vuln_id, vuln_detail_cache
                                )

                            vulnerabilities.append(
                                OsvVulnerabilityRecord(
                                    id=vuln_id,
                                    package_name=dep.name,
                                    package_version=dep.version or "",
                                    ecosystem=dep.ecosystem,
                                    summary=str(
                                        detail.get("summary")
                                        or detail.get("details")
                                        or f"Vulnerability {vuln_id}"
                                    ),
                                    aliases=[str(a) for a in detail.get("aliases", []) or []],
                                    affected_versions=_extract_affected_versions(detail),
                                    references=_extract_references(detail),
                                )
                            )

        dep_source_map = {(d.name, d.version or ""): d.source_file for d in pinned_deps}
        findings = [
            Finding(
                title=f"{v.id} in {v.package_name}=={v.package_version}",
                description=v.summary,
                severity=FindingSeverity.HIGH,
                category=FindingCategory.DEPENDENCY,
                tool=self.name,
                file_path=dep_source_map.get((v.package_name, v.package_version)),
                recommendation=f"Upgrade {v.package_name} beyond affected versions.",
                metadata={
                    "vuln_id": v.id,
                    "aliases": v.aliases,
                    "affected_versions": v.affected_versions,
                    "references": v.references,
                },
            )
            for v in vulnerabilities
        ]

        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        output = OsvDependencyOutput(
            manifests_scanned=manifest_rels,
            pinned_dependencies=pinned_deps,
            unpinned_dependencies=unpinned_deps,
            vulnerabilities=vulnerabilities,
            duration_ms=duration_ms,
        )
        logger.info(
            "OSV scanned %d pinned (%d unpinned) deps across %d manifest(s): %d vuln(s)",
            len(pinned_deps),
            len(unpinned_deps),
            len(manifest_rels),
            len(vulnerabilities),
            extra={"run_id": context.run_id},
        )
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary=(
                f"OSV.dev scanned {len(pinned_deps)} pinned dependency(ies) and found "
                f"{len(vulnerabilities)} vulnerability(ies)"
            ),
            data=output.model_dump(),
            findings=findings,
            duration_ms=duration_ms,
        )
