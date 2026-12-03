"""Unit, synthetic-fixture integration, and fault tests for Phase 2 analyzers."""

from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from codescout.models import FindingCategory, ToolExecutionContext
from codescout.services import SubprocessResult, WorkspaceManager, run_subprocess
from codescout.tools import (
    BanditScanTool,
    OsvDependencyScanTool,
    RadonComplexityTool,
    RuffAnalyzeTool,
    ToolExecutionError,
    ToolRegistry,
    register_phase2_tools,
)
from codescout.tools.bandit_tool import parse_bandit_json
from codescout.tools.osv_tool import parse_poetry_lock_text, parse_requirements_text
from codescout.tools.ruff_tool import parse_ruff_json

SYNTHETIC_FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_repo"


def test_parse_ruff_bandit_and_dependency_manifests(tmp_path: Path) -> None:
    ruff_json = (
        '[{"code": "F401", "message": "`os` imported but unused", '
        '"filename": "sample_app.py", "location": {"row": 6, "column": 8}, '
        '"end_location": {"row": 6, "column": 10}, "fix": {"message": "Remove"}}]'
    )
    ruff_issues = parse_ruff_json(ruff_json, tmp_path)
    assert len(ruff_issues) == 1
    assert ruff_issues[0].code == "F401"
    assert ruff_issues[0].fixable is True

    bandit_json = (
        '{"results": [{"test_id": "B307", "test_name": "blacklist", '
        '"issue_severity": "MEDIUM", "issue_confidence": "HIGH", '
        '"filename": "./sample_app.py", "line_number": 42, '
        '"issue_text": "Use of possibly insecure function - use ast.literal_eval.", '
        '"code": "evaluated = eval(user_expr)", "issue_cwe": {"id": 78}}]}'
    )
    bandit_issues = parse_bandit_json(bandit_json, tmp_path)
    assert len(bandit_issues) == 1
    assert bandit_issues[0].test_id == "B307"
    assert bandit_issues[0].cwe_id == 78

    reqs = parse_requirements_text(
        "Requests[security]==2.31.0 ; python_version >= '3.11'\n"
        "urllib3==1.26.5 \\\n"
        "    --hash=sha256:deadbeef\n"
        "flask>=3.0.0\n"
        "-e git+https://github.com/example/pkg.git#egg=pkg\n"
        "# comment\n",
        "requirements.txt",
    )
    assert len(reqs) == 4
    assert reqs[0].name == "requests" and reqs[0].pinned is True and reqs[0].version == "2.31.0"
    assert reqs[1].name == "urllib3" and reqs[1].pinned is True and reqs[1].version == "1.26.5"
    assert reqs[2].name == "flask" and reqs[2].pinned is False and reqs[2].version is None
    assert reqs[3].pinned is False

    poetry = parse_poetry_lock_text(
        '[[package]]\nname = "urllib3"\nversion = "1.26.5"\n',
        "poetry.lock",
    )
    assert len(poetry) == 1
    assert (
        poetry[0].name == "urllib3" and poetry[0].version == "1.26.5" and poetry[0].pinned is True
    )


async def test_ruff_and_bandit_faults(tmp_path: Path) -> None:
    manager = WorkspaceManager(tmp_path / "ws")
    ws = manager.create("faults")
    ctx = ToolExecutionContext(run_id="r-fault", workspace_path=str(ws.root_path))

    async def timeout_runner(*_args: object, **_kwargs: object) -> SubprocessResult:
        return SubprocessResult(
            exit_code=-1, stdout="", stderr="timeout", duration_ms=50.0, timed_out=True
        )

    async def malformed_runner(*_args: object, **_kwargs: object) -> SubprocessResult:
        return SubprocessResult(exit_code=1, stdout="{not-json", stderr="", duration_ms=10.0)

    async def crash_runner(*_args: object, **_kwargs: object) -> SubprocessResult:
        return SubprocessResult(exit_code=2, stdout="", stderr="fatal error", duration_ms=10.0)

    ruff_timeout = await RuffAnalyzeTool(manager, runner=timeout_runner).safe_execute({}, ctx)
    assert ruff_timeout.success is False
    assert "timed out" in (ruff_timeout.error or "")

    ruff_bad = await RuffAnalyzeTool(manager, runner=malformed_runner).safe_execute({}, ctx)
    assert ruff_bad.success is False
    assert "Malformed Ruff JSON" in (ruff_bad.error or "")

    ruff_crash = await RuffAnalyzeTool(manager, runner=crash_runner).safe_execute({}, ctx)
    assert ruff_crash.success is False
    assert "exit" in (ruff_crash.error or "").lower() or "fatal" in (ruff_crash.error or "").lower()

    bandit_bad = await BanditScanTool(manager, runner=malformed_runner).safe_execute({}, ctx)
    assert bandit_bad.success is False
    assert "Malformed Bandit JSON" in (bandit_bad.error or "")

    bandit_timeout = await BanditScanTool(manager, runner=timeout_runner).safe_execute({}, ctx)
    assert bandit_timeout.success is False
    assert "timed out" in (bandit_timeout.error or "")

    bad_rule_res = await RuffAnalyzeTool(manager).safe_execute(
        {"select_rules": ["--config=/tmp/evil.toml"]}, ctx
    )
    assert bad_rule_res.success is False
    assert "Invalid Ruff rule selector" in (bad_rule_res.error or "")


async def test_subprocess_env_scrubbing_output_limit_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza" + "S" * 28)
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_" + "S" * 28)

    env_check = await run_subprocess(
        [
            sys.executable,
            "-c",
            "import os; print('HAS_GEMINI=' + str('GEMINI_API_KEY' in os.environ)); "
            "print('HAS_GH=' + str('GITHUB_TOKEN' in os.environ))",
        ],
        cwd=tmp_path,
        timeout_seconds=10.0,
    )
    assert env_check.exit_code == 0
    assert "HAS_GEMINI=False" in env_check.stdout
    assert "HAS_GH=False" in env_check.stdout

    bounded = await run_subprocess(
        [sys.executable, "-c", "print('X' * 5000)"],
        cwd=tmp_path,
        timeout_seconds=10.0,
        max_output_bytes=256,
    )
    assert bounded.output_truncated is True
    assert len(bounded.stdout) <= 256

    timed_out = await run_subprocess(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        cwd=tmp_path,
        timeout_seconds=0.15,
    )
    assert timed_out.timed_out is True
    assert timed_out.exit_code == -1


async def test_subprocess_heavy_dual_pipe_no_deadlock_and_overflow(tmp_path: Path) -> None:
    # Write ~200 KiB interleaved to both stdout and stderr (exceeds OS pipe buffer).
    dual_script = (
        "import sys\n"
        "chunk = 'A' * 4096 + '\\n'\n"
        "echunk = 'E' * 4096 + '\\n'\n"
        "for _ in range(50):\n"
        "    sys.stdout.write(chunk)\n"
        "    sys.stderr.write(echunk)\n"
        "sys.stdout.flush()\n"
        "sys.stderr.flush()\n"
    )
    ok_dual = await run_subprocess(
        [sys.executable, "-c", dual_script],
        cwd=tmp_path,
        timeout_seconds=10.0,
    )
    assert ok_dual.exit_code == 0
    assert ok_dual.timed_out is False
    assert ok_dual.output_truncated is False
    assert len(ok_dual.stdout) >= 200_000
    assert len(ok_dual.stderr) >= 200_000

    # Overflow stdout while child keeps writing heavily; must terminate immediately
    # with output_truncated=True rather than deadlocking until timeout_seconds.
    flood_script = (
        "import sys\n"
        "for _ in range(5000):\n"
        "    sys.stdout.write('O' * 4096)\n"
        "    sys.stderr.write('R' * 128)\n"
    )
    overflow = await run_subprocess(
        [sys.executable, "-c", flood_script],
        cwd=tmp_path,
        timeout_seconds=5.0,
        max_output_bytes=8192,
    )
    assert overflow.output_truncated is True
    assert overflow.timed_out is False
    assert overflow.exit_code == -1
    assert overflow.duration_ms < 4000.0


async def test_ruff_and_bandit_ignore_target_repo_disabling_configs(tmp_path: Path) -> None:
    manager = WorkspaceManager(tmp_path / "ws")
    ws = manager.create("override")
    # Plant target pyproject.toml AND .bandit INI attempting to disable F401 and Bandit B307.
    (ws.repo_root / "pyproject.toml").write_text(
        '[tool.ruff.lint]\nignore = ["F401"]\n\n[tool.bandit]\nskips = ["B307"]\n',
        encoding="utf-8",
    )
    (ws.repo_root / ".bandit").write_text(
        "[bandit]\nskips = B307\n",
        encoding="utf-8",
    )
    (ws.repo_root / "bad.py").write_text(
        "import os\nx = eval('1 + 1')\n",
        encoding="utf-8",
    )
    ctx = ToolExecutionContext(run_id="r-override", workspace_path=str(ws.root_path))

    ruff_res = await RuffAnalyzeTool(manager).safe_execute({}, ctx)
    assert ruff_res.success is True
    assert any(issue["code"] == "F401" for issue in ruff_res.data["issues"])

    bandit_res = await BanditScanTool(manager).safe_execute({}, ctx)
    assert bandit_res.success is True
    assert any(issue["test_id"] == "B307" for issue in bandit_res.data["issues"])


async def test_radon_handles_syntax_errors_and_never_marks_security(tmp_path: Path) -> None:
    manager = WorkspaceManager(tmp_path / "ws")
    ws = manager.create("radon")
    (ws.repo_root / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (ws.repo_root / "cls.py").write_text(
        "class Worker:\n    def run(self, x):\n        return x + 1 if x else 0\n",
        encoding="utf-8",
    )
    ctx = ToolExecutionContext(run_id="r-radon", workspace_path=str(ws.root_path))

    res = await RadonComplexityTool(manager).safe_execute({"min_report_rank": "A"}, ctx)
    assert res.success is True
    assert len(res.data["syntax_errors"]) == 1
    assert res.data["syntax_errors"][0]["file_path"] == "broken.py"
    assert any(b["block_type"] == "class" and b["name"] == "Worker" for b in res.data["blocks"])
    assert any(
        b["block_type"] == "method" and b["classname"] == "Worker" for b in res.data["blocks"]
    )
    assert all(f.category != FindingCategory.SECURITY for f in res.findings)


async def test_osv_api_failure_and_unpinned_handling(tmp_path: Path) -> None:
    manager = WorkspaceManager(tmp_path / "ws")
    ws = manager.create("osv")
    (ws.repo_root / "requirements.txt").write_text("flask>=3.0.0\n", encoding="utf-8")
    ctx = ToolExecutionContext(run_id="r-osv", workspace_path=str(ws.root_path))

    # Unpinned-only repo does not call OSV and never claims packages are vulnerable.
    unpinned_res = await OsvDependencyScanTool(manager).safe_execute({}, ctx)
    assert unpinned_res.success is True
    assert len(unpinned_res.data["unpinned_dependencies"]) == 1
    assert unpinned_res.data["vulnerabilities"] == []
    assert unpinned_res.findings == []

    # Now add a pinned package and simulate OSV 503 failure.
    (ws.repo_root / "requirements.txt").write_text("urllib3==1.26.5\n", encoding="utf-8")
    fail_transport = httpx.MockTransport(lambda _req: httpx.Response(503))
    fail_res = await OsvDependencyScanTool(manager, transport=fail_transport).safe_execute({}, ctx)
    assert fail_res.success is False
    assert "HTTP 503" in (fail_res.error or "")

    # Invalid TOML in poetry.lock raises predictable failure
    (ws.repo_root / "poetry.lock").write_text("[[package]\nbad_toml", encoding="utf-8")
    with pytest.raises(ToolExecutionError, match=r"Invalid poetry\.lock TOML"):
        parse_poetry_lock_text("[[package]\nbad_toml", "poetry.lock")


async def test_synthetic_fixture_full_tool_pipeline_and_registry(tmp_path: Path) -> None:
    manager = WorkspaceManager(tmp_path / "ws")
    ws = manager.create("synthetic")
    shutil.copytree(SYNTHETIC_FIXTURE, ws.repo_root, dirs_exist_ok=True)

    def osv_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/querybatch":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"vulns": []},
                        {
                            "vulns": [
                                {"id": "GHSA-q2q7-5pp4-w6pg", "modified": "2024-01-01T00:00:00Z"}
                            ]
                        },
                    ]
                },
            )
        if request.url.path == "/v1/vulns/GHSA-q2q7-5pp4-w6pg":
            return httpx.Response(
                200,
                json={
                    "id": "GHSA-q2q7-5pp4-w6pg",
                    "summary": "urllib3 synthetic test advisory",
                    "aliases": ["CVE-2023-43804"],
                    "affected": [{"versions": ["1.26.5"]}],
                    "references": [
                        {
                            "type": "ADVISORY",
                            "url": "https://osv.dev/vulnerability/GHSA-q2q7-5pp4-w6pg",
                        }
                    ],
                },
            )
        return httpx.Response(404)

    registry = ToolRegistry()
    register_phase2_tools(
        registry,
        workspace_manager=manager,
        osv_transport=httpx.MockTransport(osv_handler),
    )
    assert registry.list_names() == [
        "bandit_scan",
        "github_acquire",
        "github_metadata",
        "osv_dependency_scan",
        "radon_complexity",
        "repo_list_files",
        "repo_read_file",
        "ruff_analyze",
    ]

    ctx = ToolExecutionContext(run_id="run-synth", workspace_path=str(ws.root_path))

    listed = await registry.get("repo_list_files").safe_execute({}, ctx)
    assert listed.success is True
    assert set(listed.data["files"]) == {"README.md", "requirements.txt", "sample_app.py"}

    read_res = await registry.get("repo_read_file").safe_execute(
        {"relative_path": "sample_app.py"}, ctx
    )
    assert read_res.success is True
    assert "complex_classifier" in read_res.data["content"]

    ruff_res = await registry.get("ruff_analyze").safe_execute({}, ctx)
    assert ruff_res.success is True
    assert any(issue["code"] == "F401" for issue in ruff_res.data["issues"])

    radon_res = await registry.get("radon_complexity").safe_execute({}, ctx)
    assert radon_res.success is True
    assert any(
        b["name"] == "complex_classifier" and b["rank"] in {"C", "D", "E", "F"}
        for b in radon_res.data["blocks"]
    )
    assert all(f.category != FindingCategory.SECURITY for f in radon_res.findings)

    bandit_res = await registry.get("bandit_scan").safe_execute({}, ctx)
    assert bandit_res.success is True
    bandit_ids = {issue["test_id"] for issue in bandit_res.data["issues"]}
    assert {"B307", "B324"}.issubset(bandit_ids)

    osv_res = await registry.get("osv_dependency_scan").safe_execute({}, ctx)
    assert osv_res.success is True
    assert len(osv_res.data["pinned_dependencies"]) == 2
    assert len(osv_res.data["unpinned_dependencies"]) == 1
    assert len(osv_res.data["vulnerabilities"]) == 1
    assert osv_res.data["vulnerabilities"][0]["id"] == "GHSA-q2q7-5pp4-w6pg"
    assert osv_res.data["vulnerabilities"][0]["references"] == [
        "https://osv.dev/vulnerability/GHSA-q2q7-5pp4-w6pg"
    ]

    # Clean up isolated workspace and confirm removal.
    ws.cleanup()
    assert not ws.root_path.exists()


async def test_radon_tool_runs_without_blocking_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    manager = WorkspaceManager(tmp_path / "ws")
    ws = manager.create("radon-async")
    (ws.repo_root / "mod.py").write_text("def f(x):\n    return x + 1\n", encoding="utf-8")

    # Simulate slow synchronous CPU work inside Radon's AST visitor while checking event-loop ticks.
    from codescout.tools import radon_tool

    original_analyze = radon_tool.analyze_python_source

    def slow_analyze(source: str, rel_path: str) -> Any:
        time.sleep(0.08)
        return original_analyze(source, rel_path)

    monkeypatch.setattr(radon_tool, "analyze_python_source", slow_analyze)

    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        for _ in range(5):
            await asyncio.sleep(0.01)
            ticks += 1

    tool = RadonComplexityTool(manager)
    ctx = ToolExecutionContext(run_id="r-async", workspace_path=str(ws.root_path))

    ticker_task = asyncio.create_task(ticker())
    res = await tool.safe_execute({}, ctx)
    await ticker_task

    assert res.success is True
    assert ticks >= 2
    ws.cleanup()
