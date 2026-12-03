"""Unit, integration, and fault tests for GitHub client, acquisition, and workspace safety."""

from __future__ import annotations

import asyncio
import io
import os
import stat
import sys
import zipfile
from pathlib import Path

import httpx
import pytest

from codescout.models import ToolExecutionContext
from codescout.services import (
    GitHubClient,
    GitHubClientError,
    UnsafeArchiveError,
    UnsafePathError,
    WorkspaceManager,
    parse_github_url,
    run_subprocess,
)
from codescout.tools import GitHubAcquireTool, GitHubMetadataTool


def _build_zip_bytes(entries: dict[str, bytes], *, symlinks: list[str] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
        for link_name in symlinks or []:
            info = zipfile.ZipInfo(link_name)
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, b"/etc/passwd")
    return buf.getvalue()


@pytest.mark.parametrize(
    ("raw_url", "expected_owner", "expected_repo", "expected_ref"),
    [
        ("https://github.com/octocat/Hello-World", "octocat", "Hello-World", None),
        ("https://github.com/octocat/Hello-World.git", "octocat", "Hello-World", None),
        ("https://www.github.com/octocat/Hello-World/tree/main", "octocat", "Hello-World", "main"),
        (
            "https://github.com/octocat/Hello-World/tree/feature/v2",
            "octocat",
            "Hello-World",
            "feature/v2",
        ),
    ],
)
def test_parse_github_url_valid(
    raw_url: str, expected_owner: str, expected_repo: str, expected_ref: str | None
) -> None:
    parsed = parse_github_url(raw_url)
    assert parsed.owner == expected_owner
    assert parsed.repo == expected_repo
    assert parsed.ref == expected_ref
    assert parsed.canonical_url == f"https://github.com/{expected_owner}/{expected_repo}"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://github.com/octocat/repo",
        "https://evil.example.com/octocat/repo",
        "https://user:pass@github.com/octocat/repo",
        "https://github.com/octocat",
        "https://github.com/octocat/repo/issues",
        "https://github.com/../repo",
        "https://github.com/octocat/repo/tree/a..b",
    ],
)
def test_parse_github_url_rejects_invalid_and_unsafe(bad_url: str) -> None:
    with pytest.raises(GitHubClientError):
        parse_github_url(bad_url)


async def test_github_metadata_and_acquire_integration(tmp_path: Path) -> None:
    zip_bytes = _build_zip_bytes(
        {
            "octocat-demo-abc123/README.md": b"# Demo\n",
            "octocat-demo-abc123/src/app.py": b"print('ok')\n",
            "octocat-demo-abc123/.git/config": b"[core]\n",
        }
    )
    seen_auth_on_codeload: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.github.com" and request.url.path == "/repos/octocat/demo":
            return httpx.Response(
                200,
                json={
                    "full_name": "octocat/demo",
                    "default_branch": "main",
                    "html_url": "https://github.com/octocat/demo",
                    "language": "Python",
                    "stargazers_count": 12,
                    "license": {"spdx_id": "MIT"},
                },
            )
        if (
            request.url.host == "api.github.com"
            and request.url.path == "/repos/octocat/demo/zipball/main"
        ):
            return httpx.Response(
                302,
                headers={"Location": "https://codeload.github.com/octocat/demo/legacy.zip/main"},
            )
        if request.url.host == "codeload.github.com":
            seen_auth_on_codeload.append(request.headers.get("Authorization"))
            return httpx.Response(200, content=zip_bytes)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = GitHubClient(token="ghp_" + "A" * 28, transport=transport)
    ws_manager = WorkspaceManager(tmp_path / "workspaces")
    ctx = ToolExecutionContext(run_id="run-gh")

    meta_tool = GitHubMetadataTool(client)
    meta_res = await meta_tool.safe_execute(
        {"repository_url": "https://github.com/octocat/demo"}, ctx
    )
    assert meta_res.success is True
    assert meta_res.data["default_branch"] == "main"
    assert meta_res.data["license_spdx"] == "MIT"

    acq_tool = GitHubAcquireTool(client, ws_manager)
    acq_res = await acq_tool.safe_execute(
        {"repository_url": "https://github.com/octocat/demo"}, ctx
    )
    assert acq_res.success is True
    assert acq_res.data["extracted_files"] == 2
    assert seen_auth_on_codeload == [None]

    repo_root = Path(acq_res.data["repo_root"])
    assert (repo_root / "README.md").is_file()
    assert (repo_root / "src" / "app.py").is_file()
    assert not (repo_root / ".git").exists()

    # Verify Windows-safe cleanup even with read-only files.
    ro_file = repo_root / "README.md"
    os.chmod(ro_file, stat.S_IREAD)
    ws_manager.from_existing(acq_res.data["workspace_path"]).cleanup()
    assert not Path(acq_res.data["workspace_path"]).exists()


@pytest.mark.parametrize(
    ("status_code", "expected_fragment"),
    [
        (404, "not found"),
        (403, "rate limit or access denied"),
        (429, "rate limit or access denied"),
    ],
)
async def test_github_metadata_error_responses(status_code: int, expected_fragment: str) -> None:
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(status_code, json={"message": "err"})
    )
    client = GitHubClient(transport=transport)
    with pytest.raises(GitHubClientError, match=expected_fragment):
        await client.get_metadata("https://github.com/octocat/missing")


async def test_github_timeout_and_invalid_json_faults() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_client = GitHubClient(transport=httpx.MockTransport(timeout_handler))
    with pytest.raises(GitHubClientError, match="Timed out"):
        await timeout_client.get_metadata("https://github.com/octocat/demo")

    bad_json_client = GitHubClient(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, text="not-json"))
    )
    with pytest.raises(GitHubClientError, match="invalid JSON"):
        await bad_json_client.get_metadata("https://github.com/octocat/demo")

    missing_branch_client = GitHubClient(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"full_name": "a/b"}))
    )
    with pytest.raises(GitHubClientError, match="default_branch"):
        await missing_branch_client.get_metadata("https://github.com/octocat/demo")


async def test_github_blocks_untrusted_redirect_and_oversized_archive(tmp_path: Path) -> None:
    evil_redirect = httpx.MockTransport(
        lambda _req: httpx.Response(302, headers={"Location": "https://evil.example.com/x.zip"})
    )
    client_evil = GitHubClient(transport=evil_redirect)
    with pytest.raises(GitHubClientError, match="Blocked untrusted archive redirect"):
        await client_evil.download_archive("octocat", "demo", "main", tmp_path / "a.zip")
    assert not (tmp_path / "a.zip").exists()

    oversized_header_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, content=b"A" * 4096)
    )
    client_big = GitHubClient(transport=oversized_header_transport)
    with pytest.raises(GitHubClientError, match="exceeds limit"):
        await client_big.download_archive(
            "octocat", "demo", "main", tmp_path / "b.zip", max_archive_bytes=1024
        )
    assert not (tmp_path / "b.zip").exists()

    # Also verify streaming size enforcement when Content-Length is omitted/chunked.
    class _ChunkedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"A" * 1024
            yield b"B" * 1024

    chunked_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, stream=_ChunkedStream())
    )
    client_stream = GitHubClient(transport=chunked_transport)
    with pytest.raises(GitHubClientError, match="exceeded maximum allowed size"):
        await client_stream.download_archive(
            "octocat", "demo", "main", tmp_path / "c.zip", max_archive_bytes=1024
        )
    assert not (tmp_path / "c.zip").exists()


def test_workspace_zip_slip_and_security_faults(tmp_path: Path) -> None:
    manager = WorkspaceManager(tmp_path / "ws")

    # 1. Invalid non-ZIP file
    ws1 = manager.create("badzip")
    bad_zip = ws1.root_path / "bad.zip"
    bad_zip.write_bytes(b"definitely-not-a-zip")
    with pytest.raises(UnsafeArchiveError, match="not a valid ZIP"):
        ws1.extract_zip(bad_zip)

    # 2. ZIP Slip traversal entry
    ws2 = manager.create("zipslip")
    slip_zip = ws2.root_path / "slip.zip"
    slip_zip.write_bytes(_build_zip_bytes({"repo/../../escape.txt": b"pwn"}))
    with pytest.raises(UnsafeArchiveError, match="path traversal"):
        ws2.extract_zip(slip_zip)

    # 3. Absolute path entry
    ws3 = manager.create("abszip")
    abs_zip = ws3.root_path / "abs.zip"
    abs_zip.write_bytes(_build_zip_bytes({"/etc/passwd": b"root:x"}))
    with pytest.raises(UnsafeArchiveError, match="absolute path"):
        ws3.extract_zip(abs_zip)

    # 4. Symlink entry
    ws4 = manager.create("symzip")
    sym_zip = ws4.root_path / "sym.zip"
    sym_zip.write_bytes(_build_zip_bytes({}, symlinks=["repo/evil_link"]))
    with pytest.raises(UnsafeArchiveError, match="symbolic link"):
        ws4.extract_zip(sym_zip)

    # 5. Decompressed size bomb limit + partial extraction cleanup check
    ws5 = manager.create("bomb")
    bomb_zip = ws5.root_path / "bomb.zip"
    bomb_zip.write_bytes(
        _build_zip_bytes({"repo/first_ok.txt": b"ok", "repo/big.txt": b"X" * 5000})
    )
    with pytest.raises(UnsafeArchiveError, match="maximum decompressed size"):
        ws5.extract_zip(bomb_zip, max_decompressed_bytes=1024)
    assert not (ws5.repo_root / "first_ok.txt").exists()

    # 6. Windows backslash traversal and drive-letter entry
    ws6 = manager.create("winpaths")
    win_slip = ws6.root_path / "win_slip.zip"
    win_slip.write_bytes(_build_zip_bytes({"repo\\..\\..\\evil.txt": b"pwn"}))
    with pytest.raises(UnsafeArchiveError, match="path traversal"):
        ws6.extract_zip(win_slip)

    drive_zip = ws6.root_path / "drive.zip"
    drive_zip.write_bytes(_build_zip_bytes({"C:\\evil.txt": b"pwn"}))
    with pytest.raises(UnsafeArchiveError, match="absolute path"):
        ws6.extract_zip(drive_zip)

    # 7. Duplicate / case-colliding archive entries rejected
    ws7 = manager.create("dup")
    dup_zip = ws7.root_path / "dup.zip"
    dup_zip.write_bytes(_build_zip_bytes({"repo/App.py": b"a = 1", "repo/app.py": b"a = 2"}))
    with pytest.raises(UnsafeArchiveError, match="Duplicate or case-colliding"):
        ws7.extract_zip(dup_zip)

    # 8. Max file count and excessive entry count limits
    ws8 = manager.create("maxfiles")
    many_zip = ws8.root_path / "many.zip"
    many_zip.write_bytes(_build_zip_bytes({f"repo/f_{i}.py": b"x=1" for i in range(5)}))
    with pytest.raises(UnsafeArchiveError, match="maximum allowed file count"):
        ws8.extract_zip(many_zip, max_files=3)


def test_workspace_path_traversal_and_isolation(tmp_path: Path) -> None:
    manager = WorkspaceManager(tmp_path / "ws")
    ws = manager.create("paths")
    safe_file = ws.repo_root / "src" / "main.py"
    safe_file.parent.mkdir(parents=True, exist_ok=True)
    safe_file.write_text("x = 1\n", encoding="utf-8")

    assert ws.resolve_safe_path("src/main.py") == safe_file.resolve()

    for bad_path in (
        "../secret.txt",
        "src/../../outside.txt",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "a\x00b",
        "src/main.py:hidden_stream",
    ):
        with pytest.raises(UnsafePathError):
            ws.resolve_safe_path(bad_path)

    # WorkspaceManager.from_existing must reject paths outside base_dir.
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    with pytest.raises(UnsafePathError, match="stay inside configured workspace root"):
        manager.from_existing(outside_dir)
    with pytest.raises(UnsafePathError, match="stay inside configured workspace root"):
        manager.from_existing(manager.base_dir)


def test_workspace_symlink_escape_containment(tmp_path: Path) -> None:
    outside_dir = tmp_path / "host_outside"
    outside_dir.mkdir()
    host_secret = outside_dir / "host_secret.txt"
    host_secret.write_text("TOP_SECRET", encoding="utf-8")

    manager = WorkspaceManager(tmp_path / "ws")
    ws = manager.create("sym_escape")

    file_link = ws.repo_root / "escape.txt"
    dir_link = ws.repo_root / "escape_dir"
    ws_link = manager.base_dir / "linked_ws"
    bad_ws = manager.create("bad_repo_link")
    repo_link_dir = bad_ws.root_path / "repo_symlink"

    try:
        os.symlink(host_secret, file_link)
        os.symlink(outside_dir, dir_link, target_is_directory=True)
        os.symlink(outside_dir, ws_link, target_is_directory=True)
        os.symlink(outside_dir, repo_link_dir, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"OS does not permit unprivileged symlink creation: {exc}")

    with pytest.raises(UnsafePathError, match="Symlink traversal"):
        ws.resolve_safe_path("escape.txt")
    with pytest.raises(UnsafePathError, match="Symlink traversal"):
        ws.resolve_safe_path("escape_dir/host_secret.txt")
    with pytest.raises(UnsafePathError, match="must not be a symlink"):
        manager.from_existing(ws_link)

    # Also test symlinked candidate/repo directory inside a valid workspace directory.
    (bad_ws.root_path / "repo").rmdir()
    os.symlink(outside_dir, bad_ws.root_path / "repo", target_is_directory=True)
    with pytest.raises(UnsafePathError, match="must not be a symlink"):
        manager.from_existing(bad_ws.root_path)


@pytest.mark.skipif(sys.platform != "win32", reason="NTFS junction check is Windows-specific")
def test_workspace_windows_junction_escape_containment(tmp_path: Path) -> None:
    import _winapi

    outside_dir = tmp_path / "host_outside"
    outside_dir.mkdir()
    (outside_dir / "host_secret.txt").write_text("TOP_SECRET", encoding="utf-8")

    manager = WorkspaceManager(tmp_path / "ws")
    ws = manager.create("junc_escape")
    _winapi.CreateJunction(str(outside_dir), str(ws.repo_root / "escape_dir"))

    with pytest.raises(UnsafePathError, match="Symlink traversal"):
        ws.resolve_safe_path("escape_dir/host_secret.txt")

    ws_junc = manager.base_dir / "linked_ws"
    _winapi.CreateJunction(str(outside_dir), str(ws_junc))
    with pytest.raises(UnsafePathError, match="must not be a symlink"):
        manager.from_existing(ws_junc)

    bad_ws = manager.create("bad_repo_junc")
    (bad_ws.root_path / "repo").rmdir()
    _winapi.CreateJunction(str(outside_dir), str(bad_ws.root_path / "repo"))
    with pytest.raises(UnsafePathError, match="must not be a symlink"):
        manager.from_existing(bad_ws.root_path)


async def test_github_redirect_loop_creds_and_owner_validation(tmp_path: Path) -> None:
    loop_transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            302, headers={"Location": "https://codeload.github.com/octocat/demo/zip/main"}
        )
    )
    client_loop = GitHubClient(transport=loop_transport)
    with pytest.raises(GitHubClientError, match="Exceeded maximum allowed redirects"):
        await client_loop.download_archive("octocat", "demo", "main", tmp_path / "loop.zip")

    creds_transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            302,
            headers={"Location": "https://user:secret@codeload.github.com/octocat/demo/zip/main"},
        )
    )
    client_creds = GitHubClient(transport=creds_transport)
    with pytest.raises(GitHubClientError, match="URL credentials"):
        await client_creds.download_archive("octocat", "demo", "main", tmp_path / "creds.zip")

    with pytest.raises(GitHubClientError, match="Invalid GitHub owner or repository"):
        await client_loop.download_archive("../evil", "demo", "main", tmp_path / "bad.zip")


async def test_run_subprocess_cancellation_terminates_process_and_tasks(tmp_path: Path) -> None:
    pid_file = tmp_path / "subproc_cancel.pid"
    script = (
        "import os, pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8'); "
        "time.sleep(30)"
    )
    baseline_tasks = set(asyncio.all_tasks())
    task = asyncio.create_task(
        run_subprocess(
            [sys.executable, "-c", script, str(pid_file)],
            cwd=tmp_path,
            timeout_seconds=30.0,
        )
    )
    for _ in range(60):
        if pid_file.is_file():
            break
        await asyncio.sleep(0.05)
    assert pid_file.is_file()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await asyncio.sleep(0.05)
    leftover = set(asyncio.all_tasks()) - baseline_tasks - {asyncio.current_task()}
    assert leftover == set()

    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    if sys.platform == "win32":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, child_pid)
        if handle:
            try:
                code = ctypes.c_ulong()
                ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
                assert code.value != 259
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
    else:
        with pytest.raises(OSError):
            os.kill(child_pid, 0)
