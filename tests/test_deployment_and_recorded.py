"""Focused tests for Phase 6.5 deployment config, startup hardening, and /recorded demos."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import pytest

from codescout.api import (
    list_recorded_runs,
    load_recorded_events,
    load_recorded_report,
    load_recorded_trace_text,
)
from codescout.config import Settings, StartupConfigurationError, validate_startup_settings
from codescout.redaction import redact_secrets

_REPO_ROOT = Path(__file__).resolve().parents[1]

_SECRET_CHECK_RE = re.compile(
    r"(AIza[0-9A-Za-z_\-]{20,}|gsk_[0-9A-Za-z_\-]{20,}|gh[pousr]_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z_\-]{20,})"
)


def test_render_blueprint_configuration_and_single_worker() -> None:
    """render.yaml defines Render Free single-worker uvicorn config with zero secrets."""
    render_path = _REPO_ROOT / "render.yaml"
    assert render_path.is_file()
    raw = render_path.read_text(encoding="utf-8")

    assert not _SECRET_CHECK_RE.search(raw)
    assert "runtime: python" in raw
    assert "plan: free" in raw
    assert "uv export --frozen --no-dev --extra web --no-emit-project" in raw
    assert "--require-hashes -r /tmp/requirements.lock.txt" in raw
    assert (
        "startCommand: uvicorn codescout.api.asgi:app --host 0.0.0.0 --port $PORT --workers 1"
        in raw
    )
    assert "healthCheckPath: /healthz" in raw
    assert 'value: "3.12"' in raw
    assert "CODESCOUT_MODE" in raw and "value: hosted" in raw
    assert "CODESCOUT_WORKSPACE_DIR" in raw and "value: /tmp/codescout/workspaces" in raw
    assert "CODESCOUT_TRACE_DIR" in raw and "value: /tmp/codescout/traces" in raw
    assert "MAX_CONCURRENT_RUNS" in raw and 'value: "1"' in raw
    assert "MAX_ARCHIVE_MB" in raw and 'value: "15"' in raw
    assert "MAX_FILES" in raw and 'value: "1500"' in raw
    assert "MAX_WALL_SECONDS" in raw and 'value: "180"' in raw
    assert "CODESCOUT_TRUST_PROXY_HEADERS" in raw and 'value: "true"' in raw
    for secret_key in ("GEMINI_API_KEY", "GROQ_API_KEY", "GITHUB_TOKEN"):
        assert secret_key in raw
    assert raw.count("sync: false") == 3


def test_startup_validation_fails_closed_on_unsafe_or_invalid_settings(tmp_path: Path) -> None:
    """Startup validation rejects unsafe provider URLs, blank models, or unwritable dirs."""
    valid = Settings(
        _env_file=None,
        CODESCOUT_MODE="hosted",
        CODESCOUT_WORKSPACE_DIR=tmp_path / "ws",
        CODESCOUT_TRACE_DIR=tmp_path / "traces",
    )
    assert validate_startup_settings(valid) is valid
    assert valid.trust_proxy_headers is False  # Never trust proxy headers by default
    assert (tmp_path / "ws").is_dir()
    assert (tmp_path / "traces").is_dir()

    bad_gemini_url = Settings(
        _env_file=None,
        GEMINI_BASE_URL="https://attacker.example/v1beta",
        CODESCOUT_WORKSPACE_DIR=tmp_path / "ws2",
        CODESCOUT_TRACE_DIR=tmp_path / "tr2",
    )
    with pytest.raises(StartupConfigurationError, match="GEMINI_BASE_URL"):
        validate_startup_settings(bad_gemini_url)

    bad_groq_url = Settings(
        _env_file=None,
        GROQ_BASE_URL="http://api.groq.com/openai/v1",
        CODESCOUT_WORKSPACE_DIR=tmp_path / "ws3",
        CODESCOUT_TRACE_DIR=tmp_path / "tr3",
    )
    with pytest.raises(StartupConfigurationError, match="GROQ_BASE_URL"):
        validate_startup_settings(bad_groq_url)

    blank_model = Settings(
        _env_file=None,
        GEMINI_MODEL="   ",
        CODESCOUT_WORKSPACE_DIR=tmp_path / "ws4",
        CODESCOUT_TRACE_DIR=tmp_path / "tr4",
    )
    with pytest.raises(StartupConfigurationError, match="GEMINI_MODEL"):
        validate_startup_settings(blank_model)

    regular_file = tmp_path / "not_a_dir"
    regular_file.write_text("file", encoding="utf-8")
    file_ws = Settings(
        _env_file=None,
        CODESCOUT_WORKSPACE_DIR=regular_file,
        CODESCOUT_TRACE_DIR=tmp_path / "tr5",
    )
    with pytest.raises(StartupConfigurationError, match="CODESCOUT_WORKSPACE_DIR"):
        validate_startup_settings(file_ws)

    bad_cidr = Settings(
        _env_file=None,
        CODESCOUT_TRUSTED_PROXY_CIDRS="not-a-valid-cidr",
        CODESCOUT_WORKSPACE_DIR=tmp_path / "ws6",
        CODESCOUT_TRACE_DIR=tmp_path / "tr6",
    )
    with pytest.raises(StartupConfigurationError, match="CODESCOUT_TRUSTED_PROXY_CIDRS"):
        validate_startup_settings(bad_cidr)


def test_shipped_recorded_runs_are_genuine_and_secret_free() -> None:
    """Three deterministic recorded demo runs load cleanly with metadata and zero secrets."""
    runs = list_recorded_runs()
    run_ids = [r.run_id for r in runs]
    assert run_ids == [
        "sample-clarify-resume",
        "sample-happy-path",
        "sample-recovery-replan",
    ]

    for summary in runs:
        assert summary.is_recorded is True
        assert summary.recorded_at
        assert summary.model
        assert summary.event_count >= 10
        assert summary.finding_count >= 1

        events = load_recorded_events(summary.run_id)
        assert len(events) == summary.event_count
        assert all(ev.run_id == summary.run_id for ev in events)
        assert [ev.sequence for ev in events] == sorted(ev.sequence for ev in events)

        report_res = load_recorded_report(summary.run_id)
        assert report_res.report.run_id == summary.run_id
        assert len(report_res.report.findings) == summary.finding_count

        trace_text = load_recorded_trace_text(summary.run_id)
        report_json_text = json.dumps(report_res.model_dump(mode="json"))
        for blob in (trace_text, report_json_text):
            assert not _SECRET_CHECK_RE.search(blob)
            assert redact_secrets(blob) == blob
            assert "C:\\Users\\jalag" not in blob

    # Scenario checks across the 3 genuine traces
    happy_types = {ev.event_type.value for ev in load_recorded_events("sample-happy-path")}
    assert "plan_created" in happy_types
    assert "reflection_completed" in happy_types
    assert "run_completed" in happy_types

    recovery_types = {ev.event_type.value for ev in load_recorded_events("sample-recovery-replan")}
    assert "step_retried" in recovery_types
    assert "replanning" in recovery_types
    assert "plan_updated" in recovery_types

    clarify_types = {ev.event_type.value for ev in load_recorded_events("sample-clarify-resume")}
    assert "user_input_required" in clarify_types
    assert "user_input_received" in clarify_types


@pytest.mark.asyncio
async def test_asgi_app_and_recorded_endpoints_and_proxy_header_trust(tmp_path: Path) -> None:
    """ASGI entry point, GET /recorded endpoints, downloads, and trusted proxy headers work."""
    fastapi = pytest.importorskip("fastapi")
    assert fastapi is not None
    import httpx

    from codescout.agent import AgentOrchestrator
    from codescout.api import RunManager, create_app
    from codescout.api.asgi import app as production_app
    from codescout.events import EventBus
    from codescout.llm.fake_planner import DeterministicFakePlanner
    from codescout.models.agent import ExecutionBudget
    from codescout.services.workspace import WorkspaceManager
    from codescout.tools import ToolRegistry

    # ASGI app imports and serves healthz + /recorded cleanly
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=production_app),
        base_url="http://testserver",
    ) as prod_client:
        h = await prod_client.get("/healthz")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        rec_list = await prod_client.get("/recorded")
        assert rec_list.status_code == 200
        samples = rec_list.json()["runs"]
        assert len(samples) == 3

        sample_id = samples[0]["run_id"]
        sse_resp = await prod_client.get(f"/recorded/{sample_id}/events")
        assert sse_resp.status_code == 200
        assert "text/event-stream" in sse_resp.headers["content-type"]

        first_events = load_recorded_events(sample_id)
        replay_resp = await prod_client.get(
            f"/recorded/{sample_id}/events",
            headers={"Last-Event-ID": first_events[0].event_id},
        )
        assert replay_resp.status_code == 200
        assert first_events[0].event_id not in replay_resp.text
        assert first_events[1].event_id in replay_resp.text

        bad_cursor = await prod_client.get(
            f"/recorded/{sample_id}/events",
            headers={"Last-Event-ID": "nonexistent-cursor"},
        )
        assert bad_cursor.status_code == 400

        dl_report = await prod_client.get(f"/recorded/{sample_id}/report?download=1")
        assert dl_report.status_code == 200
        assert "attachment;" in dl_report.headers.get("content-disposition", "")

        dl_trace = await prod_client.get(f"/recorded/{sample_id}/trace")
        assert dl_trace.status_code == 200
        assert "attachment;" in dl_trace.headers.get("content-disposition", "")

        assert (await prod_client.get("/recorded/../bad/trace")).status_code in (400, 404)
        assert (await prod_client.get("/recorded/missing-sample/report")).status_code == 404

    # Verify Render CF-Connecting-IP preference, XFF anti-spoofing, and /runs/{id}/trace
    cfg = Settings(
        _env_file=None,
        CODESCOUT_MODE="hosted",
        MAX_CONCURRENT_RUNS=4,
        RUNS_PER_IP_PER_HOUR=1,
        CODESCOUT_TRUST_PROXY_HEADERS=True,
        CODESCOUT_WORKSPACE_DIR=tmp_path / "ws",
        CODESCOUT_TRACE_DIR=tmp_path / "traces",
    )
    ws_mgr = WorkspaceManager(base_dir=tmp_path / "ws" / "runs")

    def _orch_factory(
        settings: Settings,
        *,
        event_bus: EventBus | None = None,
        workspace_manager: WorkspaceManager | None = None,
        **_: Any,
    ) -> AgentOrchestrator:
        return AgentOrchestrator(
            planner=DeterministicFakePlanner(replan_mode="clarify"),
            registry=ToolRegistry(),
            event_bus=event_bus,
            budget=ExecutionBudget(max_run_seconds=settings.effective_max_wall_seconds()),
            workspace_manager=workspace_manager or ws_mgr,
        )

    mgr = RunManager(settings=cfg, workspace_manager=ws_mgr, orchestrator_factory=_orch_factory)
    app = create_app(run_manager=mgr)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client,
    ):
        # Valid CF-Connecting-IP headers (IPv4 and IPv6) isolate rate limits even if XFF varies
        r_cf1 = await client.post(
            "/runs",
            json={"goal": "Review my repo for lint issues"},
            headers={
                "CF-Connecting-IP": "198.51.100.10",
                "X-Forwarded-For": "203.0.113.1",
            },
        )
        assert r_cf1.status_code == 202

        r_cf2 = await client.post(
            "/runs",
            json={"goal": "Review my repo for lint issues"},
            headers={
                "CF-Connecting-IP": "2001:0db8:0000:0000:0000:0000:0000:0001",
                "X-Forwarded-For": "203.0.113.2",
            },
        )
        assert r_cf2.status_code == 202

        # Repeat same CF-Connecting-IP (with spoofed XFF) still hits 429
        r_cf1_repeat = await client.post(
            "/runs",
            json={"goal": "Review my repo for lint issues"},
            headers={
                "CF-Connecting-IP": "198.51.100.10",
                "X-Forwarded-For": "203.0.113.99",
            },
        )
        assert r_cf1_repeat.status_code == 429

        # Without CF-Connecting-IP, spoofed XFF is NOT trusted (falls back to peer 127.0.0.1)
        r_xff_1 = await client.post(
            "/runs",
            json={"goal": "Review my repo for lint issues"},
            headers={"X-Forwarded-For": "198.51.100.200"},
        )
        assert r_xff_1.status_code == 202

        r_xff_spoof = await client.post(
            "/runs",
            json={"goal": "Review my repo for lint issues"},
            headers={"X-Forwarded-For": "198.51.100.201"},
        )
        assert r_xff_spoof.status_code == 429

        # Invalid CF-Connecting-IP falls back safely to peer IP (already saturated at 429)
        r_bad_cf = await client.post(
            "/runs",
            json={"goal": "Review my repo for lint issues"},
            headers={"CF-Connecting-IP": "not-an-ip, 1.2.3.4"},
        )
        assert r_bad_cf.status_code == 429

        run_a_id = r_cf1.json()["run_id"]
        trace_dl = await client.get(f"/runs/{run_a_id}/trace")
        assert trace_dl.status_code == 200
        assert "attachment;" in trace_dl.headers.get("content-disposition", "")


@pytest.mark.asyncio
async def test_verified_trusted_proxy_cidr_chain_and_logging_startup(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Trusted proxy CIDR chain peels verified XFF; create_app configures JSON redacting logs."""
    fastapi = pytest.importorskip("fastapi")
    assert fastapi is not None
    import httpx

    from codescout.agent import AgentOrchestrator
    from codescout.api import RunManager, create_app
    from codescout.events import EventBus
    from codescout.llm.fake_planner import DeterministicFakePlanner
    from codescout.logging import get_logger
    from codescout.models.agent import ExecutionBudget
    from codescout.services.workspace import WorkspaceManager
    from codescout.tools import ToolRegistry

    secret = "AIzaAppStartupLogSecret987654321"
    cfg = Settings(
        _env_file=None,
        CODESCOUT_MODE="hosted",
        CODESCOUT_LOG_FORMAT="json",
        CODESCOUT_LOG_LEVEL="DEBUG",
        GEMINI_API_KEY=secret,
        MAX_CONCURRENT_RUNS=4,
        RUNS_PER_IP_PER_HOUR=1,
        CODESCOUT_TRUST_PROXY_HEADERS=True,
        CODESCOUT_TRUSTED_PROXY_CIDRS="127.0.0.1/32,10.0.0.0/8",
        CODESCOUT_WORKSPACE_DIR=tmp_path / "ws_log",
        CODESCOUT_TRACE_DIR=tmp_path / "tr_log",
    )
    ws_mgr = WorkspaceManager(base_dir=tmp_path / "ws_log" / "runs")

    def _orch_factory(
        settings: Settings,
        *,
        event_bus: EventBus | None = None,
        workspace_manager: WorkspaceManager | None = None,
        **_: Any,
    ) -> AgentOrchestrator:
        return AgentOrchestrator(
            planner=DeterministicFakePlanner(replan_mode="clarify"),
            registry=ToolRegistry(),
            event_bus=event_bus,
            budget=ExecutionBudget(max_run_seconds=settings.effective_max_wall_seconds()),
            workspace_manager=workspace_manager or ws_mgr,
        )

    mgr1 = RunManager(settings=cfg, workspace_manager=ws_mgr, orchestrator_factory=_orch_factory)
    mgr2 = RunManager(settings=cfg, workspace_manager=ws_mgr, orchestrator_factory=_orch_factory)
    _ = create_app(run_manager=mgr1)
    app = create_app(run_manager=mgr2)

    # Repeated app creation must leave exactly one handler on root 'codescout' logger
    pkg_logger = logging.getLogger("codescout")
    assert len(pkg_logger.handlers) == 1
    assert pkg_logger.level == logging.DEBUG

    @app.get("/_log_secret_test")
    async def _log_boom() -> None:
        raise RuntimeError(f"leaked secret {secret}")

    get_logger("api.test").debug(f"debug startup check {secret}")

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://testserver",
        ) as client,
    ):
        boom = await client.get("/_log_secret_test")
        assert boom.status_code == 500
        assert secret not in boom.text

        # Peer 127.0.0.1 is in CODESCOUT_TRUSTED_PROXY_CIDRS; XFF peels trusted hop 10.0.0.9
        r1 = await client.post(
            "/runs",
            json={"goal": "Review my repo for lint issues"},
            headers={"X-Forwarded-For": "203.0.113.5, 198.51.100.77, 10.0.0.9"},
        )
        assert r1.status_code == 202
        r2 = await client.post(
            "/runs",
            json={"goal": "Review my repo for lint issues"},
            headers={"X-Forwarded-For": "198.51.100.77, 10.0.0.8"},
        )
        assert r2.status_code == 429

        # Malformed hop in XFF falls back safely to peer IP (127.0.0.1 succeeds once, then 429)
        r_bad_hop = await client.post(
            "/runs",
            json={"goal": "Review my repo for lint issues"},
            headers={"X-Forwarded-For": "spoofed-text, 10.0.0.8"},
        )
        assert r_bad_hop.status_code == 202
        r_bad_hop2 = await client.post(
            "/runs",
            json={"goal": "Review my repo for lint issues"},
            headers={"X-Forwarded-For": "another-bad-text, 10.0.0.8"},
        )
        assert r_bad_hop2.status_code == 429

    captured = capsys.readouterr().out.strip().splitlines()
    assert captured
    parsed_logs = [json.loads(line) for line in captured]
    assert any(entry["level"] == "DEBUG" for entry in parsed_logs)
    assert any(
        entry["logger"] == "codescout.api.app" and "[REDACTED]" in entry["message"]
        for entry in parsed_logs
    )
    for line in captured:
        assert secret not in line
