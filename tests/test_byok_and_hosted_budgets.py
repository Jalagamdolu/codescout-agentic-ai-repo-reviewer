"""Regression and security tests for Phase 6.2.2 BYOK and hosted execution budgets."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr, ValidationError
from tests.test_github_and_workspace import _build_zip_bytes

from codescout.agent import (
    HostedBudgetExceededError,
    HostedBudgetPolicy,
    HostedRunLimiter,
    build_orchestrator_from_settings,
)
from codescout.config import Settings
from codescout.events import EventBus, TraceWriter
from codescout.llm import (
    APPROVED_GEMINI_BASE_URL,
    APPROVED_GROQ_BASE_URL,
    GeminiPlannerProvider,
    GroqPlannerProvider,
    InvalidCredentialError,
    LLMProviderConfig,
    ProviderError,
    VisitorCredentials,
    build_planner_from_settings,
    is_approved_provider_base_url,
    validate_provider_base_url,
    validate_visitor_api_key,
)
from codescout.logging import configure_logging, get_logger
from codescout.models import (
    AgentState,
    ExecutionBudget,
    GoalIntake,
    ToolExecutionContext,
    ToolResult,
)
from codescout.models.enums import ProviderFailureCategory
from codescout.models.tools_io import GitHubMetadataInput
from codescout.services import GitHubClient, WorkspaceManager, run_subprocess
from codescout.tools import BaseTool, ToolRegistry, register_phase2_tools

SYNTHETIC_FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_repo"


def _simple_plan_payload(tool_name: str = "github_metadata") -> dict[str, Any]:
    args = (
        {"repository_url": "https://github.com/octocat/Hello-World"}
        if tool_name == "github_metadata"
        else {}
    )
    return {
        "kind": "plan",
        "clarification_question": None,
        "rationale": "Run minimal check",
        "explanation": "Inspect repository metadata",
        "expected_output": "Repository metadata summary",
        "steps": [
            {
                "id": "step_1",
                "title": "Inspect metadata",
                "purpose": "Inspect metadata",
                "tool_name": tool_name,
                "arguments": args,
                "depends_on": [],
                "failure_policy": "retry_and_abort",
                "max_retries": 0,
                "critical": True,
            }
        ],
    }


def _gemini_plan_response(payload: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}],
            "usageMetadata": {
                "promptTokenCount": 20,
                "candidatesTokenCount": 15,
                "totalTokenCount": 35,
            },
        },
    )


def _groq_plan_response(payload: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 18, "completion_tokens": 12, "total_tokens": 30},
        },
    )


def _mock_gh_client(
    zip_bytes: bytes | None = None,
    *,
    extra_files: dict[str, bytes] | None = None,
) -> GitHubClient:
    if zip_bytes is None:
        files = {
            "repo-main/README.md": (SYNTHETIC_FIXTURE / "README.md").read_bytes(),
            "repo-main/sample_app.py": (SYNTHETIC_FIXTURE / "sample_app.py").read_bytes(),
            "repo-main/requirements.txt": (SYNTHETIC_FIXTURE / "requirements.txt").read_bytes(),
        }
        if extra_files:
            files.update(extra_files)
        zip_bytes = _build_zip_bytes(files)

    assert zip_bytes is not None

    def gh_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/octocat/Hello-World":
            return httpx.Response(
                200,
                json={
                    "full_name": "octocat/Hello-World",
                    "default_branch": "main",
                    "html_url": "https://github.com/octocat/Hello-World",
                },
            )
        if request.url.path == "/repos/octocat/Hello-World/zipball/main":
            return httpx.Response(
                302,
                headers={
                    "Location": "https://codeload.github.com/octocat/Hello-World/legacy.zip/main"
                },
            )
        if request.url.host == "codeload.github.com":
            return httpx.Response(200, content=zip_bytes)
        return httpx.Response(404, json={"message": "Not Found"})

    return GitHubClient(transport=httpx.MockTransport(gh_handler))


async def test_byok_gemini_and_groq_independently_and_preserve_server_fallback(
    tmp_path: Path,
) -> None:
    server_gem = "AIza" + "S" * 28
    server_groq = "gsk_" + "S" * 28
    byok_gem = "AIza" + "V" * 28
    byok_groq = "gsk_" + "V" * 28

    settings = Settings(
        _env_file=None,
        llm_primary_provider="gemini",
        gemini_api_key=SecretStr(server_gem),
        groq_api_key=SecretStr(server_groq),
        llm_enable_reflection=False,
        llm_enable_synthesis=False,
        codescout_workspace_dir=tmp_path / "ws",
    )

    # 1. Gemini BYOK uses only visitor Gemini key, calls approved URL, leaves settings untouched.
    seen_gem_keys: list[str | None] = []
    seen_gem_urls: list[str] = []

    def gem_ok_handler(request: httpx.Request) -> httpx.Response:
        seen_gem_keys.append(request.headers.get("x-goog-api-key"))
        seen_gem_urls.append(str(request.url))
        return _gemini_plan_response(_simple_plan_payload())

    def groq_forbidden(_req: httpx.Request) -> httpx.Response:
        raise AssertionError("Server Groq key must NOT be used as fallback for Gemini-only BYOK")

    orch_gem = build_orchestrator_from_settings(
        settings,
        gemini_transport=httpx.MockTransport(gem_ok_handler),
        groq_transport=httpx.MockTransport(groq_forbidden),
        github_client=_mock_gh_client(),
        visitor_credentials=VisitorCredentials(gemini_api_key=SecretStr(byok_gem)),
    )
    res_gem = await orch_gem.run("Review https://github.com/octocat/Hello-World", run_id="byok-g")
    assert res_gem.final_state == AgentState.COMPLETED
    assert seen_gem_keys == [byok_gem]
    assert seen_gem_urls[0].startswith(APPROVED_GEMINI_BASE_URL)
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == server_gem

    # 2. Groq BYOK uses only visitor Groq key even if llm_primary_provider defaults to "gemini".
    seen_groq_auth: list[str | None] = []
    seen_groq_urls: list[str] = []

    def gem_forbidden(_req: httpx.Request) -> httpx.Response:
        raise AssertionError("Gemini must NOT be called for Groq-only BYOK")

    def groq_ok_handler(request: httpx.Request) -> httpx.Response:
        seen_groq_auth.append(request.headers.get("Authorization"))
        seen_groq_urls.append(str(request.url))
        return _groq_plan_response(_simple_plan_payload())

    orch_groq = build_orchestrator_from_settings(
        settings,
        gemini_transport=httpx.MockTransport(gem_forbidden),
        groq_transport=httpx.MockTransport(groq_ok_handler),
        github_client=_mock_gh_client(),
        visitor_credentials=VisitorCredentials(groq_api_key=SecretStr(byok_groq)),
    )
    res_groq = await orch_groq.run("Review https://github.com/octocat/Hello-World", run_id="byok-q")
    assert res_groq.final_state == AgentState.COMPLETED
    assert seen_groq_auth == [f"Bearer {byok_groq}"]
    assert seen_groq_urls[0].startswith(APPROVED_GROQ_BASE_URL)

    # 3. Without visitor keys, preserved server Gemini->Groq fallback works as before.
    fallback_calls: list[str] = []

    def gem_429(_req: httpx.Request) -> httpx.Response:
        fallback_calls.append("gemini")
        return httpx.Response(429, json={"error": {"message": "rate limit"}})

    def groq_srv(request: httpx.Request) -> httpx.Response:
        fallback_calls.append("groq")
        assert request.headers.get("Authorization") == f"Bearer {server_groq}"
        return _groq_plan_response(_simple_plan_payload())

    orch_srv = build_orchestrator_from_settings(
        settings,
        gemini_transport=httpx.MockTransport(gem_429),
        groq_transport=httpx.MockTransport(groq_srv),
        github_client=_mock_gh_client(),
    )
    res_srv = await orch_srv.run("Review https://github.com/octocat/Hello-World", run_id="srv-fb")
    assert res_srv.final_state == AgentState.COMPLETED
    assert "gemini" in fallback_calls and "groq" in fallback_calls


def test_byok_missing_invalid_keys_and_endpoint_allowlist() -> None:
    # 1. Invalid visitor keys raise safe error without echoing the raw secret.
    for bad_key in ("", "   ", "short", "bad\nkey-injection-attempt", "key with spaces"):
        with pytest.raises(InvalidCredentialError) as key_exc:
            validate_visitor_api_key(bad_key, provider="gemini")
        assert "injection" not in str(key_exc.value)
        with pytest.raises(ValidationError) as model_exc:
            VisitorCredentials(gemini_api_key=SecretStr(bad_key))
        assert "injection" not in str(model_exc.value)

    # 2. Disallowed extra fields (e.g., visitor-supplied base_url) are rejected outright.
    with pytest.raises(ValidationError):
        VisitorCredentials(
            gemini_api_key=SecretStr("AIza" + "1" * 24),
            base_url="https://attacker.example.com",  # type: ignore[call-arg]
        )

    # 3. Missing both server and visitor keys -> CONFIGURATION failure cleanly.
    empty_settings = Settings(_env_file=None, llm_primary_provider="gemini")
    planner = build_planner_from_settings(empty_settings, visitor_credentials=VisitorCredentials())
    with pytest.raises(ProviderError) as cfg_exc:
        asyncio.run(
            planner.create_plan(
                GoalIntake(raw_goal="Review octocat/Hello-World", normalized_goal="Review"),
                [],
                ExecutionBudget(),
            )
        )
    assert cfg_exc.value.category == ProviderFailureCategory.CONFIGURATION

    # 4. Endpoint allowlisting rejects unapproved base URLs without network calls.
    assert is_approved_provider_base_url("gemini", APPROVED_GEMINI_BASE_URL)
    assert is_approved_provider_base_url("groq", APPROVED_GROQ_BASE_URL)
    for bad_url in (
        "http://generativelanguage.googleapis.com/v1beta",
        "https://generativelanguage.googleapis.com.evil.com/v1beta",
        "https://user:pass@generativelanguage.googleapis.com/v1beta",
        "https://generativelanguage.googleapis.com:8443/v1beta",
        "https://generativelanguage.googleapis.com/v1beta?key=leak",
        "https://generativelanguage.googleapis.com/v1beta/../evil",
        "https://evil.example.com/openai/v1",
    ):
        with pytest.raises(ProviderError) as ep_exc:
            validate_provider_base_url("gemini", bad_url)
        assert ep_exc.value.category == ProviderFailureCategory.CONFIGURATION
        assert bad_url not in str(ep_exc.value)

    tampered_settings = Settings(
        _env_file=None,
        llm_primary_provider="gemini",
        gemini_api_key=SecretStr("AIza" + "K" * 24),
        gemini_base_url="https://evil.example.com/v1beta",
    )
    with pytest.raises(ProviderError) as build_exc:
        build_planner_from_settings(tampered_settings)
    assert build_exc.value.category == ProviderFailureCategory.CONFIGURATION

    # Direct provider invocation also refuses disallowed base URLs before any HTTP call.
    bad_gem = GeminiPlannerProvider(
        LLMProviderConfig(
            provider_name="gemini",
            model_name="gemini-3.5-flash-lite",
            api_key=SecretStr("AIza" + "1" * 24),
            base_url="https://attacker.example/v1beta",
        )
    )
    with pytest.raises(ProviderError):
        asyncio.run(bad_gem.generate_raw(system_prompt="s", user_prompt="u"))

    bad_groq = GroqPlannerProvider(
        LLMProviderConfig(
            provider_name="groq",
            model_name="openai/gpt-oss-120b",
            api_key=SecretStr("gsk_" + "1" * 24),
            base_url="https://attacker.example/openai/v1",
        )
    )
    with pytest.raises(ProviderError):
        asyncio.run(bad_groq.generate_raw(system_prompt="s", user_prompt="u"))


async def test_byok_concurrent_isolation_and_zero_leakage(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    key_a = "customVisitorKeyAlpha98765"
    key_b = "customVisitorKeyBeta12345"
    env_snapshot = dict(os.environ)

    pkg_logger = logging.getLogger("codescout")
    prev_handlers = list(pkg_logger.handlers)
    configure_logging(level="INFO", log_format="json")
    test_logger = get_logger("tests.byok_isolation")

    gate_a = asyncio.Event()
    gate_b = asyncio.Event()
    observed_keys_a: list[str | None] = []
    observed_keys_b: list[str | None] = []

    def handler_a(request: httpx.Request) -> httpx.Response:
        observed_keys_a.append(request.headers.get("x-goog-api-key"))
        test_logger.warning("Run A debug saw %s", key_a)
        gate_a.set()
        return httpx.Response(
            401,
            json={"error": {"message": f"Invalid key {key_a}"}},
        )

    def handler_b(request: httpx.Request) -> httpx.Response:
        observed_keys_b.append(request.headers.get("x-goog-api-key"))
        test_logger.warning("Run B debug saw %s", key_b)
        gate_b.set()
        return _gemini_plan_response(_simple_plan_payload())

    base_settings = Settings(
        _env_file=None,
        llm_primary_provider="gemini",
        llm_enable_reflection=False,
        llm_enable_synthesis=False,
        codescout_workspace_dir=tmp_path / "ws",
    )

    trace_a = tmp_path / "traces" / "run-a.jsonl"
    trace_b = tmp_path / "traces" / "run-b.jsonl"
    creds_a = VisitorCredentials(gemini_api_key=SecretStr(key_a))
    creds_b = VisitorCredentials(gemini_api_key=SecretStr(key_b))

    bus_a = EventBus(trace_writer=TraceWriter(trace_a, secrets=creds_a.secret_values()))
    bus_b = EventBus(trace_writer=TraceWriter(trace_b, secrets=creds_b.secret_values()))

    orch_a = build_orchestrator_from_settings(
        base_settings,
        event_bus=bus_a,
        gemini_transport=httpx.MockTransport(handler_a),
        github_client=_mock_gh_client(),
        visitor_credentials=creds_a,
    )
    orch_b = build_orchestrator_from_settings(
        base_settings,
        event_bus=bus_b,
        gemini_transport=httpx.MockTransport(handler_b),
        github_client=_mock_gh_client(),
        visitor_credentials=creds_b,
    )

    try:
        res_a, res_b = await asyncio.gather(
            orch_a.run("Review https://github.com/octocat/Hello-World", run_id="run-a"),
            orch_b.run("Review https://github.com/octocat/Hello-World", run_id="run-b"),
        )
    finally:
        pkg_logger.handlers = prev_handlers

    assert observed_keys_a == [key_a]
    assert observed_keys_b == [key_b]
    assert res_a.final_state == AgentState.FAILED
    assert res_b.final_state == AgentState.COMPLETED

    # Verify zero secret leakage into logs, events, traces, reports, call records, or env.
    log_output = capsys.readouterr().out
    trace_a_raw = trace_a.read_text(encoding="utf-8")
    trace_b_raw = trace_b.read_text(encoding="utf-8")
    events_a_json = json.dumps([e.model_dump(mode="json") for e in bus_a.history])
    events_b_json = json.dumps([e.model_dump(mode="json") for e in bus_b.history])
    report_a_json = res_a.model_dump_json()
    report_b_json = res_b.model_dump_json()

    for secret in (key_a, key_b):
        assert secret not in log_output
        assert secret not in trace_a_raw
        assert secret not in trace_b_raw
        assert secret not in events_a_json
        assert secret not in events_b_json
        assert secret not in report_a_json
        assert secret not in report_b_json
        assert secret not in repr(creds_a)
        assert secret not in repr(creds_b)

    assert dict(os.environ) == env_snapshot
    assert base_settings.gemini_api_key is None


async def test_hosted_concurrency_and_per_ip_rate_limits_and_local_compat(
    tmp_path: Path,
) -> None:
    now = {"t": 1000.0}
    hosted_settings = Settings(
        _env_file=None,
        codescout_mode="hosted",
        max_concurrent_runs=1,
        runs_per_ip_per_hour=2,
        llm_primary_provider="fake",
        llm_enable_reflection=False,
        llm_enable_synthesis=False,
        codescout_workspace_dir=tmp_path / "ws_hosted",
    )
    limiter = HostedRunLimiter.from_settings(hosted_settings, clock=lambda: now["t"])
    policy = HostedBudgetPolicy.from_settings(hosted_settings)
    assert policy.max_archive_bytes == 15 * 1024 * 1024
    assert policy.max_files == 1500
    assert policy.max_wall_seconds == 180.0

    # 1. Enforce max_concurrent_runs == 1 cleanly without charging rejected call to IP quota.
    started = asyncio.Event()
    release_gate = asyncio.Event()

    class _GateTool(BaseTool):
        name = "github_metadata"
        description = "Blocks until released."
        input_schema = GitHubMetadataInput

        async def execute(self, _args: dict[str, Any], _ctx: ToolExecutionContext) -> ToolResult:
            started.set()
            await release_gate.wait()
            return ToolResult(tool_name=self.name, success=True, summary="ok")

    mock_osv = httpx.MockTransport(
        lambda _req: httpx.Response(200, json={"results": [{"vulns": []}, {"vulns": []}]})
    )
    reg1 = ToolRegistry()
    register_phase2_tools(
        reg1,
        settings=hosted_settings,
        github_client=_mock_gh_client(),
        osv_transport=mock_osv,
    )
    reg1.register(_GateTool(), replace=True)
    orch1 = build_orchestrator_from_settings(
        hosted_settings,
        registry=reg1,
        hosted_limiter=limiter,
    )
    orch2 = build_orchestrator_from_settings(
        hosted_settings,
        github_client=_mock_gh_client(),
        osv_transport=mock_osv,
        hosted_limiter=limiter,
    )

    task1 = asyncio.create_task(
        orch1.run(
            "Review https://github.com/octocat/Hello-World",
            run_id="h-1",
            client_ip="203.0.113.10",
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2.0)
    assert limiter.active_run_count == 1

    with pytest.raises(HostedBudgetExceededError) as conc_exc:
        await orch2.run(
            "Review https://github.com/octocat/Hello-World",
            run_id="h-2",
            client_ip="203.0.113.10",
        )
    assert conc_exc.value.violation.code == "concurrency_limit_exceeded"
    # Rejected concurrent request must not have consumed IP quota.
    assert limiter.remaining_ip_quota("203.0.113.10") == 1

    release_gate.set()
    res1 = await task1
    assert res1.final_state == AgentState.COMPLETED
    assert limiter.active_run_count == 0

    # 2. Enforce runs_per_ip_per_hour == 2 cleanly; 3rd run rejected, other IP allowed.
    res2 = await orch2.run(
        "Review https://github.com/octocat/Hello-World",
        run_id="h-3",
        client_ip="203.0.113.10",
    )
    assert res2.final_state == AgentState.COMPLETED
    assert limiter.remaining_ip_quota("203.0.113.10") == 0

    with pytest.raises(HostedBudgetExceededError) as rate_exc:
        await orch2.run(
            "Review https://github.com/octocat/Hello-World",
            run_id="h-4",
            client_ip="203.0.113.10",
        )
    assert rate_exc.value.violation.code == "rate_limit_exceeded"
    assert (rate_exc.value.violation.retry_after_seconds or 0) > 0

    # Different IP is unaffected.
    res_other_ip = await orch2.run(
        "Review https://github.com/octocat/Hello-World",
        run_id="h-5",
        client_ip="198.51.100.77",
    )
    assert res_other_ip.final_state == AgentState.COMPLETED

    # Advancing clock > 3600s clears window for original IP.
    now["t"] += 3601.0
    res_after_hour = await orch2.run(
        "Review https://github.com/octocat/Hello-World",
        run_id="h-6",
        client_ip="203.0.113.10",
    )
    assert res_after_hour.final_state == AgentState.COMPLETED

    # 3. Local mode leaves concurrency and IP quotas unrestricted and defaults untouched.
    local_settings = Settings(_env_file=None, llm_primary_provider="fake")
    local_limiter = HostedRunLimiter.from_settings(local_settings)
    assert local_limiter.remaining_ip_quota("203.0.113.10") is None
    for idx in range(5):
        local_limiter.acquire(f"local-{idx}", client_ip="203.0.113.10")
    assert local_limiter.active_run_count == 5
    for idx in range(5):
        local_limiter.release(f"local-{idx}")


async def test_hosted_archive_and_file_count_boundary_conditions(tmp_path: Path) -> None:
    # Build an archive with incompressible bytes so zip_size >= 1024 for exact boundary testing.
    incompressible = os.urandom(2500)
    padded_zip = _build_zip_bytes(
        {
            "repo-main/a.bin": incompressible,
            "repo-main/b.py": b"y = 2\n",
        }
    )
    zip_size = len(padded_zip)
    assert zip_size >= 1024

    hosted_settings = Settings(
        _env_file=None,
        codescout_mode="hosted",
        llm_primary_provider="gemini",
        gemini_api_key=SecretStr("AIza" + "H" * 24),
        llm_enable_reflection=False,
        llm_enable_synthesis=False,
        codescout_workspace_dir=tmp_path / "ws_caps",
    )

    def _plan_acquire(request: httpx.Request) -> httpx.Response:
        assert request
        return _gemini_plan_response(
            {
                "kind": "plan",
                "clarification_question": None,
                "rationale": "Acquire archive",
                "explanation": "Acquire repo",
                "expected_output": "Workspace info",
                "steps": [
                    {
                        "id": "acq",
                        "title": "Acquire repo",
                        "purpose": "Acquire repo",
                        "tool_name": "github_acquire",
                        "arguments": {"repository_url": "https://github.com/octocat/Hello-World"},
                        "depends_on": [],
                        "failure_policy": "retry_and_abort",
                        "max_retries": 0,
                        "critical": True,
                    }
                ],
            }
        )

    # Exact byte & file boundary (zip_size bytes, 2 files) -> succeeds cleanly.
    limiter_ok = HostedRunLimiter.from_settings(hosted_settings)
    orch_ok = build_orchestrator_from_settings(
        hosted_settings,
        budget=ExecutionBudget(max_archive_bytes=zip_size, max_files=2),
        gemini_transport=httpx.MockTransport(_plan_acquire),
        github_client=_mock_gh_client(padded_zip),
        hosted_limiter=limiter_ok,
    )
    res_ok = await orch_ok.run("Review https://github.com/octocat/Hello-World", run_id="cap-ok")
    assert res_ok.final_state == AgentState.COMPLETED
    assert limiter_ok.active_run_count == 0
    assert list((tmp_path / "ws_caps").iterdir()) == []

    # 1 byte below archive size -> fails safely & cleans up workspace + limiter slot.
    limiter_bytes = HostedRunLimiter.from_settings(hosted_settings)
    orch_over_bytes = build_orchestrator_from_settings(
        hosted_settings,
        budget=ExecutionBudget(max_archive_bytes=max(1024, zip_size - 1), max_files=5),
        gemini_transport=httpx.MockTransport(_plan_acquire),
        github_client=_mock_gh_client(padded_zip),
        hosted_limiter=limiter_bytes,
    )
    if zip_size > 1024:
        res_bytes = await orch_over_bytes.run(
            "Review https://github.com/octocat/Hello-World", run_id="cap-bytes-over"
        )
        assert res_bytes.final_state == AgentState.FAILED
        assert "exceed" in (res_bytes.error or "").lower()
        assert limiter_bytes.active_run_count == 0
        assert list((tmp_path / "ws_caps").iterdir()) == []

    # 1 file over file limit (2 files in zip vs max_files=1) -> fails & cleans up workspace.
    limiter_files = HostedRunLimiter.from_settings(hosted_settings)
    orch_over_files = build_orchestrator_from_settings(
        hosted_settings,
        budget=ExecutionBudget(max_archive_bytes=zip_size + 1000, max_files=1),
        gemini_transport=httpx.MockTransport(_plan_acquire),
        github_client=_mock_gh_client(padded_zip),
        hosted_limiter=limiter_files,
    )
    res_files = await orch_over_files.run(
        "Review https://github.com/octocat/Hello-World", run_id="cap-files-over"
    )
    assert res_files.final_state == AgentState.FAILED
    assert "file count" in (res_files.error or "").lower()
    assert limiter_files.active_run_count == 0
    assert list((tmp_path / "ws_caps").iterdir()) == []

    # Explicit request overrides exceeding hosted policy limits are rejected structurally.
    policy = HostedBudgetPolicy.from_settings(hosted_settings)
    with pytest.raises(HostedBudgetExceededError) as arch_req_exc:
        policy.validate_request_limits(requested_archive_bytes=15 * 1024 * 1024 + 1)
    assert arch_req_exc.value.violation.code == "archive_size_exceeded"
    with pytest.raises(HostedBudgetExceededError) as files_req_exc:
        policy.validate_request_limits(requested_files=1501)
    assert files_req_exc.value.violation.code == "file_count_exceeded"
    with pytest.raises(HostedBudgetExceededError) as wall_req_exc:
        policy.validate_request_limits(requested_wall_seconds=181.0)
    assert wall_req_exc.value.violation.code == "wall_time_exceeded"


async def test_hosted_wall_clock_cancellation_cleanup_and_limiter_release(
    tmp_path: Path,
) -> None:
    hosted_settings = Settings(
        _env_file=None,
        codescout_mode="hosted",
        llm_primary_provider="gemini",
        gemini_api_key=SecretStr("AIza" + "W" * 24),
        llm_enable_reflection=False,
        llm_enable_synthesis=False,
        codescout_workspace_dir=tmp_path / "ws_wall",
    )
    ws_manager = WorkspaceManager(tmp_path / "ws_wall")
    ws_manager.create(run_id="wall-run")
    pid_file = tmp_path / "wall_child.pid"
    started = asyncio.Event()

    class _SlowHostedSubprocTool(BaseTool):
        name = "github_metadata"
        description = "Spawns slow subprocess exceeding short hosted wall budget."
        input_schema = GitHubMetadataInput

        async def execute(self, _args: dict[str, Any], _ctx: ToolExecutionContext) -> ToolResult:
            started.set()
            script = (
                "import os, pathlib, sys, time; "
                "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8'); "
                "time.sleep(20)"
            )
            await run_subprocess(
                [sys.executable, "-c", script, str(pid_file)],
                cwd=tmp_path,
                timeout_seconds=20.0,
            )
            return ToolResult(tool_name=self.name, success=True, summary="done")

    reg = ToolRegistry()
    reg.register(_SlowHostedSubprocTool())
    limiter = HostedRunLimiter.from_settings(hosted_settings)
    bus = EventBus()

    def gem_plan(_req: httpx.Request) -> httpx.Response:
        return _gemini_plan_response(_simple_plan_payload("github_metadata"))

    orch = build_orchestrator_from_settings(
        hosted_settings,
        registry=reg,
        event_bus=bus,
        budget=ExecutionBudget(max_run_seconds=0.35),
        gemini_transport=httpx.MockTransport(gem_plan),
        workspace_manager=ws_manager,
        hosted_limiter=limiter,
    )

    with pytest.raises(HostedBudgetExceededError) as wall_exc:
        await orch.run(
            "Review https://github.com/octocat/Hello-World",
            run_id="wall-run",
            client_ip="192.0.2.44",
        )
    assert wall_exc.value.violation.code == "wall_time_exceeded"
    assert orch.get_run_state("wall-run") == AgentState.CANCELLED
    assert limiter.active_run_count == 0
    assert list(ws_manager.base_dir.iterdir()) == []
    if pid_file.is_file():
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
