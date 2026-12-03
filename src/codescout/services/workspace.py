"""Isolated workspace management, path validation, and safe ZIP extraction."""

from __future__ import annotations

import os
import shutil
import stat
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from uuid import uuid4

from codescout.logging import get_logger

logger = get_logger("services.workspace")

_CHUNK_SIZE = 65536


class UnsafePathError(ValueError):
    """Raised when a path escapes or attempts to escape the repository workspace."""


class UnsafeArchiveError(ValueError):
    """Raised when an archive violates extraction security or resource limits."""


@dataclass(slots=True)
class ExtractStats:
    """Summary of a completed safe archive extraction."""

    extracted_files: int
    extracted_bytes: int
    skipped_entries: list[str] = field(default_factory=list)


def _on_rm_error(func: object, path: str, _exc: BaseException) -> None:
    """Clear read-only attributes on Windows before retrying file/dir removal."""
    try:
        os.chmod(path, stat.S_IWRITE)
        if callable(func):
            func(path)
    except OSError:
        pass


def safe_rmtree(path: Path) -> None:
    """Remove a directory tree cleanly, handling Windows read-only files."""
    if not path.exists():
        return
    shutil.rmtree(path, onexc=_on_rm_error)


def _validate_archive_entry_parts(raw_name: str) -> list[str]:
    """Validate an archive entry name and return sanitized relative POSIX parts."""
    if "\x00" in raw_name:
        raise UnsafeArchiveError("Archive entry contains null byte")

    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise UnsafeArchiveError(f"Archive entry uses an absolute path: '{raw_name}'")

    pure = PurePosixPath(normalized)
    if pure.is_absolute():
        raise UnsafeArchiveError(f"Archive entry is absolute: '{raw_name}'")

    parts = [part for part in pure.parts if part not in ("", ".")]
    for part in parts:
        if part == ".." or ":" in part:
            raise UnsafeArchiveError(f"Archive entry attempts path traversal: '{raw_name}'")
    return parts


class Workspace:
    """Isolated temporary directory housing a single acquired repository."""

    def __init__(self, workspace_id: str, root_path: Path, repo_root: Path) -> None:
        self.workspace_id = workspace_id
        self.root_path = root_path.resolve()
        self.repo_root = repo_root.resolve()
        self._cleaned = False

    def resolve_safe_path(self, relative_path: str | Path) -> Path:
        """Resolve a relative path strictly inside `repo_root`, rejecting traversal/symlinks."""
        raw = str(relative_path)
        if not raw or "\x00" in raw:
            raise UnsafePathError("Path must be non-empty and free of null bytes")

        normalized = raw.replace("\\", "/")
        if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
            raise UnsafePathError(f"Absolute paths are not allowed: '{raw}'")

        candidate_pure = PurePosixPath(normalized)
        if candidate_pure.is_absolute() or ".." in candidate_pure.parts:
            raise UnsafePathError(f"Path traversal is not allowed: '{raw}'")

        target = self.repo_root
        for part in candidate_pure.parts:
            if part in ("", "."):
                continue
            if ":" in part:
                raise UnsafePathError(f"Colon / ADS syntax is not allowed in path: '{raw}'")
            target = target / part
            if target.is_symlink() or target.is_junction():
                raise UnsafePathError(f"Symlink traversal is not allowed: '{raw}'")

        resolved = target.resolve()
        if not resolved.is_relative_to(self.repo_root):
            raise UnsafePathError(f"Resolved path escapes repository root: '{raw}'")
        return resolved

    def extract_zip(
        self,
        archive_path: Path,
        *,
        max_files: int = 5000,
        max_decompressed_bytes: int = 150 * 1024 * 1024,
        max_file_size_bytes: int = 20 * 1024 * 1024,
    ) -> ExtractStats:
        """Safely extract a ZIP archive into `repo_root` with ZIP-Slip & bomb defenses."""
        if not archive_path.is_file() or not zipfile.is_zipfile(archive_path):
            raise UnsafeArchiveError("Downloaded file is not a valid ZIP archive")

        self.repo_root.mkdir(parents=True, exist_ok=True)
        extracted_files = 0
        extracted_bytes = 0
        skipped_entries: list[str] = []
        max_total_entries = max(max_files * 2, max_files + 100)

        try:
            with zipfile.ZipFile(archive_path, "r") as zf:
                infos = zf.infolist()
                if len(infos) > max_total_entries:
                    raise UnsafeArchiveError(
                        f"Archive entry count ({len(infos)}) exceeds maximum ({max_total_entries})"
                    )

                # First pass: validate every entry and detect GitHub's single top-level prefix.
                validated: list[tuple[zipfile.ZipInfo, list[str]]] = []
                top_dirs: set[str] = set()
                has_root_level_file = False

                for info in infos:
                    mode = info.external_attr >> 16
                    if stat.S_ISLNK(mode):
                        raise UnsafeArchiveError(
                            f"Archive contains forbidden symbolic link: '{info.filename}'"
                        )

                    parts = _validate_archive_entry_parts(info.filename)
                    if not parts:
                        continue

                    if len(parts) == 1 and not info.is_dir():
                        has_root_level_file = True
                    else:
                        top_dirs.add(parts[0])

                    validated.append((info, parts))

                strip_prefix = len(top_dirs) == 1 and not has_root_level_file
                seen_file_paths_lower: set[str] = set()

                # Second pass: extract safely with streaming byte accounting.
                for info, parts in validated:
                    rel_parts = parts[1:] if strip_prefix else parts
                    if not rel_parts:
                        continue
                    if rel_parts[0] == ".git":
                        skipped_entries.append("/".join(rel_parts))
                        continue

                    dest = self.repo_root.joinpath(*rel_parts)
                    resolved_dest = dest.resolve()
                    if resolved_dest == self.repo_root or not resolved_dest.is_relative_to(
                        self.repo_root
                    ):
                        raise UnsafeArchiveError(
                            f"Archive entry escapes workspace: '{info.filename}'"
                        )

                    if info.is_dir():
                        if dest.is_file():
                            raise UnsafeArchiveError(
                                f"Archive directory collides with existing file: '{info.filename}'"
                            )
                        dest.mkdir(parents=True, exist_ok=True)
                        continue

                    rel_posix_lower = "/".join(rel_parts).lower()
                    if rel_posix_lower in seen_file_paths_lower:
                        raise UnsafeArchiveError(
                            f"Duplicate or case-colliding archive entry: '{info.filename}'"
                        )
                    seen_file_paths_lower.add(rel_posix_lower)

                    extracted_files += 1
                    if extracted_files > max_files:
                        raise UnsafeArchiveError(
                            f"Archive exceeds maximum allowed file count ({max_files})"
                        )

                    if dest.is_dir():
                        raise UnsafeArchiveError(
                            f"Archive file collides with existing directory: '{info.filename}'"
                        )
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    file_written = 0
                    with zf.open(info, "r") as src, dest.open("wb") as dst:
                        while chunk := src.read(_CHUNK_SIZE):
                            file_written += len(chunk)
                            extracted_bytes += len(chunk)
                            if file_written > max_file_size_bytes:
                                raise UnsafeArchiveError(
                                    f"Archive entry '{info.filename}' exceeds max file size "
                                    f"({max_file_size_bytes} bytes)"
                                )
                            if extracted_bytes > max_decompressed_bytes:
                                raise UnsafeArchiveError(
                                    "Archive exceeds maximum decompressed size "
                                    f"({max_decompressed_bytes} bytes)"
                                )
                            dst.write(chunk)
        except Exception:
            safe_rmtree(self.repo_root)
            raise

        return ExtractStats(
            extracted_files=extracted_files,
            extracted_bytes=extracted_bytes,
            skipped_entries=skipped_entries,
        )

    def cleanup(self) -> None:
        """Delete the entire isolated workspace directory safely and at most once."""
        if not self._cleaned:
            try:
                safe_rmtree(self.root_path)
            finally:
                self._cleaned = True


class WorkspaceManager:
    """Creates and cleans up isolated workspaces separate from CodeScout sources."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir.resolve()
        self._run_workspaces: dict[str, list[Workspace]] = {}

    def create(self, run_id: str | None = None) -> Workspace:
        """Provision a fresh unique workspace directory."""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        prefix = "".join(ch for ch in (run_id or "ws") if ch.isalnum() or ch in ("-", "_"))[:16]
        workspace_id = f"{prefix or 'ws'}-{uuid4().hex[:10]}"
        root_path = self.base_dir / workspace_id
        repo_root = root_path / "repo"
        root_path.mkdir(parents=True, exist_ok=False)
        repo_root.mkdir(parents=True, exist_ok=False)
        logger.info("Created isolated workspace %s", workspace_id)
        ws = Workspace(workspace_id=workspace_id, root_path=root_path, repo_root=repo_root)
        if run_id:
            self._run_workspaces.setdefault(run_id, []).append(ws)
        return ws

    def is_managed_workspace(self, candidate_path: str | Path) -> bool:
        """Return True iff `candidate_path` safely resolves strictly inside `base_dir`."""
        raw_text = str(candidate_path).strip()
        if not raw_text or "\x00" in raw_text:
            return False
        raw_path = Path(raw_text)
        if raw_path.is_symlink() or raw_path.is_junction():
            return False
        try:
            candidate = raw_path.resolve()
        except OSError:
            return False
        return candidate != self.base_dir and candidate.is_relative_to(self.base_dir)

    def cleanup_workspace(self, target: Workspace | str | Path) -> bool:
        """Safely delete an isolated workspace once; refuse paths outside `base_dir`."""
        if isinstance(target, Workspace):
            root = target.root_path
            if root.is_symlink() or root.is_junction() or not self.is_managed_workspace(root):
                raise UnsafePathError(
                    f"Refusing to clean up workspace outside managed root: '{root}'"
                )
            if target._cleaned:
                return False
            existed = root.exists()
            target.cleanup()
            return existed

        raw_path = Path(target)
        if raw_path.is_symlink() or raw_path.is_junction():
            raise UnsafePathError(f"Workspace path must not be a symlink: '{target}'")
        candidate = raw_path.resolve()
        if candidate == self.base_dir or not candidate.is_relative_to(self.base_dir):
            raise UnsafePathError(
                f"Refusing to clean up path outside managed workspace root: '{target}'"
            )
        if not candidate.exists():
            return False
        safe_rmtree(candidate)
        return True

    def cleanup_run(
        self,
        run_id: str,
        *,
        cleaned_paths: set[Path] | None = None,
    ) -> int:
        """Clean up all workspaces created for `run_id`, ensuring idempotent removal."""
        workspaces = self._run_workspaces.pop(run_id, [])
        cleaned_count = 0
        first_error: Exception | None = None
        for ws in workspaces:
            try:
                if self.cleanup_workspace(ws):
                    cleaned_count += 1
                if cleaned_paths is not None:
                    cleaned_paths.add(ws.root_path)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
        return cleaned_count

    def from_existing(self, workspace_path: str | Path) -> Workspace:
        """Bind a Workspace handle to an existing workspace directory inside `base_dir`."""
        raw_path = Path(workspace_path)
        if raw_path.is_symlink() or raw_path.is_junction():
            raise UnsafePathError(f"Workspace path must not be a symlink: '{workspace_path}'")

        candidate = raw_path.resolve()
        if candidate == self.base_dir or not candidate.is_relative_to(self.base_dir):
            raise UnsafePathError(
                f"Workspace path must stay inside configured workspace root: '{workspace_path}'"
            )
        if not candidate.exists() or not candidate.is_dir():
            raise UnsafePathError(f"Workspace path does not exist: '{workspace_path}'")

        repo_subdir = candidate / "repo"
        if repo_subdir.is_symlink() or repo_subdir.is_junction():
            raise UnsafePathError(
                f"Workspace repo directory must not be a symlink: '{repo_subdir}'"
            )
        if repo_subdir.is_dir():
            resolved_repo = repo_subdir.resolve()
            if not resolved_repo.is_relative_to(self.base_dir):
                raise UnsafePathError(
                    f"Workspace repo directory escapes base root: '{repo_subdir}'"
                )
            return Workspace(
                workspace_id=candidate.name,
                root_path=candidate,
                repo_root=resolved_repo,
            )
        return Workspace(
            workspace_id=candidate.name,
            root_path=candidate,
            repo_root=candidate,
        )
