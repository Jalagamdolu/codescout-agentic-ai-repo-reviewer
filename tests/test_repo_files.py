"""Unit and fault tests for repository file listing and safe reading tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from codescout.models import ToolExecutionContext
from codescout.services import WorkspaceManager
from codescout.tools import RepoListFilesTool, RepoReadFileTool


@pytest.fixture
def sample_workspace(tmp_path: Path) -> tuple[WorkspaceManager, str]:
    manager = WorkspaceManager(tmp_path / "workspaces")
    ws = manager.create("files")
    repo = ws.repo_root

    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("def hello() -> str:\n    return 'hi'\n", encoding="utf-8")
    (repo / "README.md").write_text("# Sample\n", encoding="utf-8")
    (repo / ".env.example").write_text("GEMINI_API_KEY=example\n", encoding="utf-8")
    (repo / ".env").write_text("GEMINI_API_KEY=do_not_read\n", encoding="utf-8")
    (repo / ".env.local").write_text("LOCAL_SECRET=do_not_read\n", encoding="utf-8")
    (repo / "secret.pem").write_text("PRIVATE KEY\n", encoding="utf-8")
    (repo / "binary.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")
    (repo / "bad_utf8.txt").write_bytes(b"\xff\xfe\xfd")
    (repo / "large.txt").write_text("A" * 5000, encoding="utf-8")

    # Ignored directories
    (repo / ".git").mkdir()
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / "node_modules" / "pkg").mkdir(parents=True)
    (repo / "node_modules" / "pkg" / "index.js").write_text(
        "module.exports = {};\n", encoding="utf-8"
    )
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"\x00\x01")

    return manager, str(ws.root_path)


async def test_repo_list_files_filters_and_truncates(
    sample_workspace: tuple[WorkspaceManager, str],
) -> None:
    manager, ws_path = sample_workspace
    tool = RepoListFilesTool(manager)
    ctx = ToolExecutionContext(run_id="r1", workspace_path=ws_path)

    res = await tool.safe_execute({}, ctx)
    assert res.success is True
    files = res.data["files"]
    assert "src/app.py" in files
    assert "README.md" in files
    assert ".git/HEAD" not in files
    assert "node_modules/pkg/index.js" not in files
    assert "__pycache__/app.cpython-312.pyc" not in files
    assert set(res.data["ignored_directories_hit"]) >= {".git", "node_modules", "__pycache__"}

    py_only = await tool.safe_execute({"extensions": ["py"]}, ctx)
    assert py_only.success is True
    assert py_only.data["files"] == ["src/app.py"]

    capped = await tool.safe_execute({"max_files": 2}, ctx)
    assert capped.success is True
    assert capped.data["truncated"] is True
    assert capped.data["total_returned"] == 2


async def test_repo_read_file_success_and_security_faults(
    sample_workspace: tuple[WorkspaceManager, str],
) -> None:
    manager, ws_path = sample_workspace
    tool = RepoReadFileTool(manager)
    ctx = ToolExecutionContext(run_id="r1", workspace_path=ws_path)

    # Normal UTF-8 read
    ok = await tool.safe_execute({"relative_path": "src/app.py"}, ctx)
    assert ok.success is True
    assert ok.data["relative_path"] == "src/app.py"
    assert ok.data["line_count"] == 2
    assert "def hello()" in ok.data["content"]

    # .env.example template is readable, while .env and .pem are blocked by default
    tpl = await tool.safe_execute({"relative_path": ".env.example"}, ctx)
    assert tpl.success is True

    for secret_path in (".env", ".env.local", "secret.pem", ".git/HEAD"):
        blocked = await tool.safe_execute({"relative_path": secret_path}, ctx)
        assert blocked.success is False
        assert "blocked" in (blocked.error or "").lower()

    # Path traversal and ADS colons blocked
    for unsafe_path in ("../../etc/passwd", "src/app.py:stream"):
        traversal = await tool.safe_execute({"relative_path": unsafe_path}, ctx)
        assert traversal.success is False

    # Binary, invalid UTF-8, and oversized faults
    binary_res = await tool.safe_execute({"relative_path": "binary.bin"}, ctx)
    assert binary_res.success is False
    assert "binary" in (binary_res.error or "").lower()

    bad_utf8 = await tool.safe_execute({"relative_path": "bad_utf8.txt"}, ctx)
    assert bad_utf8.success is False
    assert "utf-8" in (bad_utf8.error or "").lower()

    oversized = await tool.safe_execute({"relative_path": "large.txt", "max_bytes": 1000}, ctx)
    assert oversized.success is False
    assert "exceeds max_bytes" in (oversized.error or "").lower()
