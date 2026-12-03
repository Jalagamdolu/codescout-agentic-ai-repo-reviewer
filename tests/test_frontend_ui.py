"""Phase 6.4 frontend UI, static serving, SSE integration, XSS, and BYOK tests."""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

fastapi = pytest.importorskip("fastapi")

from codescout.agent import AgentOrchestrator  # noqa: E402
from codescout.agent.fault_injection import parse_fault_spec  # noqa: E402
from codescout.api import RunManager, create_app  # noqa: E402
from codescout.config import Settings  # noqa: E402
from codescout.events import EventBus  # noqa: E402
from codescout.llm.base import PlannerProvider  # noqa: E402
from codescout.llm.types import VisitorCredentials  # noqa: E402
from codescout.models.agent import (  # noqa: E402
    ExecutionBudget,
    GoalIntake,
    PlannerDecision,
    ReflectionContext,
    ReflectionDecision,
    ReplanContext,
)
from codescout.models.enums import FindingCategory, FindingSeverity  # noqa: E402
from codescout.models.plan import ExecutionPlan, PlanStep  # noqa: E402
from codescout.models.tool import Finding, ToolExecutionContext, ToolResult  # noqa: E402
from codescout.services.github import GitHubClient  # noqa: E402
from codescout.services.workspace import WorkspaceManager  # noqa: E402
from codescout.tools import AskUserTool, BaseTool, ToolRegistry, register_phase2_tools  # noqa: E402


class _EmptyArgs(BaseModel):
    pass


class _XssProbeTool(BaseTool):
    name = "xss_probe"
    description = "Emits a finding containing untrusted HTML/script payloads."
    input_schema = _EmptyArgs

    def __init__(self, *, workspace_manager: WorkspaceManager) -> None:
        self._workspace_manager = workspace_manager

    async def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> ToolResult:
        ws = self._workspace_manager.create(run_id=context.run_id)
        (ws.repo_root / "app.py").write_text("print('hi')\n", encoding="utf-8")
        return ToolResult(
            tool_name=self.name,
            success=True,
            summary="Analyzed repo with <script>alert('xss')</script> payload",
            data={"workspace_path": str(ws.repo_root)},
            findings=[
                Finding(
                    id="FND-xss001",
                    title="Unsafe tag <img src=x onerror=alert(1)>",
                    description="Untrusted comment <script>alert(2)</script> in repo",
                    severity=FindingSeverity.HIGH,
                    category=FindingCategory.SECURITY,
                    tool=self.name,
                    file_path="app.py",
                    line=1,
                    evidence=["1: # <script>alert(3)</script>"],
                    rule_id="XS001",
                    source_step_id="s1",
                )
            ],
        )


class _UiTestPlanner(PlannerProvider):
    provider_name = "scripted"

    def __init__(self, *, include_ask_user: bool = False) -> None:
        self._include_ask_user = include_ask_user
        self.call_records = []

    async def create_plan(
        self,
        intake: GoalIntake,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        steps = [
            PlanStep(
                id="s1",
                tool_name="xss_probe",
                title="Scan repository source",
                purpose="Detect issues safely",
            )
        ]
        if self._include_ask_user:
            steps.append(
                PlanStep(
                    id="s2",
                    tool_name="ask_user",
                    title="Request scope confirmation",
                    purpose="Confirm focus",
                    depends_on=["s1"],
                    arguments={"question": "Confirm focus? <script>bad()</script>"},
                )
            )
        return PlannerDecision(
            kind="plan",
            plan=ExecutionPlan(
                goal=intake.normalized_goal,
                repository_url=intake.repository_url,
                explanation="UI test plan",
                steps=steps,
            ),
            rationale="Ready",
        )

    async def replan(
        self,
        context: ReplanContext,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        return PlannerDecision(kind="clarify", clarification_question="Help?", rationale="Fail")

    async def reflect(
        self,
        context: ReflectionContext,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> ReflectionDecision:
        return ReflectionDecision(should_add_steps=False, rationale="Done")

    async def synthesize_report(self, prompt: str) -> str:
        return "{}"


def _make_ui_test_app(
    tmp_path: Path,
    *,
    include_ask_user: bool = False,
) -> tuple[Any, RunManager]:
    cfg = Settings(
        _env_file=None,
        CODESCOUT_MODE="local",
        CODESCOUT_WORKSPACE_DIR=tmp_path / "ws",
        CODESCOUT_TRACE_DIR=tmp_path / "traces",
        GEMINI_API_KEY="AIzaUiServerSecretNeverLeak1234",
    )
    ws_mgr = WorkspaceManager(base_dir=tmp_path / "ws" / "runs")

    def _orch_factory(
        settings: Settings,
        *,
        planner: PlannerProvider | None = None,
        event_bus: EventBus | None = None,
        fault_injector: Any = None,
        visitor_credentials: VisitorCredentials | None = None,
        workspace_manager: WorkspaceManager | None = None,
        **_: Any,
    ) -> AgentOrchestrator:
        reg = ToolRegistry()
        reg.register(_XssProbeTool(workspace_manager=workspace_manager or ws_mgr))
        reg.register(AskUserTool())
        all_secrets = [
            *settings.configured_secret_values(),
            *(visitor_credentials.secret_values() if visitor_credentials else ()),
        ]
        return AgentOrchestrator(
            planner=planner or _UiTestPlanner(include_ask_user=include_ask_user),
            registry=reg,
            event_bus=event_bus,
            budget=ExecutionBudget(max_run_seconds=settings.effective_max_wall_seconds()),
            fault_injector=fault_injector,
            secrets=all_secrets,
            workspace_manager=workspace_manager or ws_mgr,
        )

    manager = RunManager(
        settings=cfg,
        workspace_manager=ws_mgr,
        planner_factory=lambda _rid, _c, _b: _UiTestPlanner(include_ask_user=include_ask_user),
        orchestrator_factory=_orch_factory,
    )
    return create_app(run_manager=manager), manager


def _parse_sse(raw_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip() or block.lstrip().startswith(":"):
            continue
        item: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("id: "):
                item["id"] = line[4:]
            elif line.startswith("event: "):
                item["event"] = line[7:]
            elif line.startswith("data: "):
                item["data"] = json.loads(line[6:])
        if item:
            events.append(item)
    return events


@pytest.mark.asyncio
async def test_frontend_static_assets_csp_and_no_inline_scripts(tmp_path: Path) -> None:
    """GET /, /static/styles.css, and /static/app.js serve cleanly under strict CSP."""
    app, manager = _make_ui_test_app(tmp_path)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        html_resp = await client.get("/")
        assert html_resp.status_code == 200
        assert "text/html" in html_resp.headers["content-type"]
        assert "CodeScout Repository Reviewer API" in html_resp.text
        assert 'src="/static/app.js"' in html_resp.text
        assert 'href="/static/styles.css"' in html_resp.text
        assert 'type="password"' in html_resp.text
        # Ensure strict CSP compatibility: no inline script or style blocks
        assert "<script>" not in html_resp.text
        assert "<style>" not in html_resp.text
        csp = html_resp.headers.get("content-security-policy", "")
        assert "script-src 'self'" in csp
        assert "style-src 'self'" in csp
        assert "unsafe-inline" not in csp

        css_resp = await client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers["content-type"]
        assert css_resp.headers.get("x-content-type-options") == "nosniff"
        assert "@media" in css_resp.text

        js_resp = await client.get("/static/app.js")
        assert js_resp.status_code == 200
        assert "javascript" in js_resp.headers["content-type"]
        assert js_resp.headers.get("x-content-type-options") == "nosniff"
        assert "innerHTML" not in js_resp.text
        assert "localStorage" not in js_resp.text
        assert "sessionStorage" not in js_resp.text

        traversal_resp = await client.get("/static/../secret.py")
        assert traversal_resp.status_code in (400, 404)
    await manager.shutdown()


@pytest.mark.asyncio
async def test_plan_steps_in_events_and_query_last_event_id_reconnect(tmp_path: Path) -> None:
    """PLAN_CREATED includes plan steps before step execution; query last_event_id replays."""
    app, manager = _make_ui_test_app(tmp_path)
    transport = httpx.ASGITransport(app=app)
    visitor_key = "AIzaFrontendSecretShouldNotLeak99"

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        create_resp = await client.post(
            "/runs",
            json={
                "goal": "Review https://github.com/octocat/Hello-World",
                "gemini_api_key": visitor_key,
            },
        )
        assert create_resp.status_code == 202
        run_id = create_resp.json()["run_id"]
        await manager.wait_for_run(run_id)

        sse_resp = await client.get(f"/runs/{run_id}/events")
        assert sse_resp.status_code == 200
        assert visitor_key not in sse_resp.text
        frames = _parse_sse(sse_resp.text)

        plan_frames = [f for f in frames if f["event"] == "plan_created"]
        step_frames = [f for f in frames if f["event"] == "step_started"]
        assert len(plan_frames) == 1 and len(step_frames) >= 1
        assert plan_frames[0]["data"]["sequence"] < step_frames[0]["data"]["sequence"]
        plan_steps = plan_frames[0]["data"]["payload"]["steps"]
        assert plan_steps[0]["id"] == "s1"
        assert plan_steps[0]["tool_name"] == "xss_probe"

        # Verify manual reconnect using ?last_event_id=... query parameter
        cursor = plan_frames[0]["id"]
        reconnect_resp = await client.get(
            f"/runs/{run_id}/events",
            params={"last_event_id": cursor},
        )
        assert reconnect_resp.status_code == 200
        replayed = _parse_sse(reconnect_resp.text)
        assert replayed
        assert all(f["data"]["sequence"] > plan_frames[0]["data"]["sequence"] for f in replayed)

        report_resp = await client.get(f"/runs/{run_id}/report")
        assert report_resp.status_code == 200
        report_json = report_resp.json()
        assert report_json["report"]["findings"][0]["title"].startswith("Unsafe tag <img")
        assert visitor_key not in report_resp.text
    await manager.shutdown()


def test_vanilla_js_ui_behavior_xss_reconnect_byok_and_recorded_replay() -> None:
    """Execute app.js under Node.js mock DOM verifying XSS safety, BYOK, SSE dedup, and replay."""
    if shutil.which("node") is None:
        pytest.skip("Node.js runtime not installed")

    js_path = Path("src/codescout/api/static/app.js").resolve()
    syntax_proc = subprocess.run(
        ["node", "--check", str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax_proc.returncode == 0, syntax_proc.stderr

    harness_script = r"""
const fs = require("fs");
const assert = require("assert");

const jsCode = fs.readFileSync(process.argv[1], "utf8");
const elements = new Map();
const createdNodes = [];

function makeNode(tag, id) {
  const listeners = new Map();
  const children = [];
  let _text = "";
  const node = {
    tagName: tag.toUpperCase(),
    id: id || "",
    value: "",
    type: "",
    disabled: false,
    files: [],
    scrollTop: 0,
    scrollHeight: 100,
    style: {},
    className: "",
    _attrs: new Map(),
    children,
    get firstChild() { return children[0] || null; },
    classList: {
      _set: new Set(),
      add(...cls) { cls.forEach(c => this._set.add(c)); },
      remove(...cls) { cls.forEach(c => this._set.delete(c)); },
      toggle(c, force) {
        if (force === undefined) {
          if (this._set.has(c)) this._set.delete(c); else this._set.add(c);
        } else if (force) this._set.add(c); else this._set.delete(c);
      },
      contains(c) { return this._set.has(c); }
    },
    set textContent(v) { _text = String(v); },
    get textContent() { return _text; },
    set innerHTML(_v) { throw new Error("FORBIDDEN innerHTML assignment detected!"); },
    insertAdjacentHTML() { throw new Error("FORBIDDEN insertAdjacentHTML detected!"); },
    appendChild(child) { children.push(child); return child; },
    removeChild(child) {
      const idx = children.indexOf(child);
      if (idx >= 0) children.splice(idx, 1);
      return child;
    },
    setAttribute(k, v) { this._attrs.set(k, String(v)); },
    getAttribute(k) { return this._attrs.get(k) ?? null; },
    addEventListener(ev, fn) {
      if (!listeners.has(ev)) listeners.set(ev, []);
      listeners.get(ev).push(fn);
    },
    dispatchEvent(evObj) {
      const list = listeners.get(evObj.type) || [];
      for (const fn of list) fn(evObj);
    },
    focus() {},
    click() {}
  };
  if (id) elements.set(id, node);
  createdNodes.push(node);
  return node;
}

const requiredIds = [
  "health-pill", "run-origin-pill", "sse-status-pill", "mode-banner", "error-banner",
  "run-form", "goal-input", "repo-url-input", "timeout-input", "fault-select",
  "gemini-key-input", "groq-key-input", "submit-run-btn", "cancel-run-btn",
  "reconnect-sse-btn", "trace-file-input", "clarification-section",
  "clarification-qid-pill", "clarification-question", "clarification-choices",
  "answer-form", "answer-input", "submit-answer-btn", "run-summary-bar",
  "active-run-id", "agent-state-pill", "active-plan-id", "step-progress-text",
  "plan-meta-pill", "plan-empty", "plan-table-wrap", "plan-steps-body",
  "event-count-pill", "events-empty", "event-log", "report-empty", "report-content",
  "metrics-row", "report-summary-text", "assumptions-block", "assumptions-list",
  "findings-count-label", "findings-container", "recommendations-count-label",
  "recommendations-container", "markdown-rendered", "json-rendered", "download-json-btn",
  "download-markdown-btn", "download-trace-link"
];
for (const id of requiredIds) makeNode("div", id);
elements.get("timeout-input").value = "60";
elements.get("download-json-btn").disabled = true;
elements.get("download-markdown-btn").disabled = true;

const tabBtns = ["findings", "markdown", "json"].map(tab => {
  const b = makeNode("button");
  b.setAttribute("data-tab", tab);
  return b;
});

const fetchCalls = [];
const openedEventSources = [];
let mockReportBody = {
  run_id: "run-live-1",
  status: "completed",
  duration_ms: 42,
  assumptions: [],
  markdown_report: "# Report\n\n- Issue <script>alert(9)</script>",
  report: {
    status: "completed",
    synthesis_mode: "deterministic",
    executive_summary: "Summary <img src=x onerror=alert(1)>",
    limitations: [],
    metrics: { total_findings: 1 },
    findings: [
      {
        id: "FND-1",
        severity: "high",
        category: "security",
        tool: "bandit",
        file_path: "app.py",
        line: 3,
        rule_id: "B101",
        is_verified_fact: true,
        title: "<script>alert(1)</script>",
        description: "Desc <svg onload=alert(1)>",
        evidence: ["3: <script>alert(2)</script>"]
      }
    ],
    recommendations: [
      {
        id: "REC-1",
        priority: "high",
        title: "Fix <script>bad</script>",
        action: "Escape HTML",
        rationale: "Safety",
        grounding: "deterministic",
        finding_ids: ["FND-1"]
      }
    ]
  }
};

class MockEventSource {
  constructor(url) {
    this.url = url;
    this.listeners = new Map();
    this.readyState = 1;
    openedEventSources.push(this);
  }
  addEventListener(name, fn) {
    if (!this.listeners.has(name)) this.listeners.set(name, []);
    this.listeners.get(name).push(fn);
  }
  emit(name, payloadObj) {
    const fns = this.listeners.get(name) || [];
    const data = JSON.stringify(payloadObj);
    for (const fn of fns) fn({ data });
  }
  close() {
    this.readyState = 2;
  }
}
MockEventSource.CLOSED = 2;

global.document = {
  getElementById(id) { return elements.get(id) || makeNode("div", id); },
  createElement(tag) { return makeNode(tag); },
  querySelectorAll(sel) { return sel === ".tab-btn" ? tabBtns : []; },
  body: makeNode("body")
};
global.EventSource = MockEventSource;
const downloadedFiles = [];
const capturedBlobs = [];
let clickCaptureActive = true;
const origAppendChild = document.body.appendChild.bind(document.body);
document.body.appendChild = (child) => {
  origAppendChild(child);
  const origClick = child.click.bind(child);
  child.click = () => {
    origClick();
    if (clickCaptureActive && child.tagName === "A") {
      const latestBlob = capturedBlobs[capturedBlobs.length - 1] || null;
      downloadedFiles.push({
        download: child.download,
        href: child.href,
        content: latestBlob ? latestBlob.parts.join("") : "",
        type: latestBlob ? latestBlob.type : "",
      });
    }
  };
  return child;
};
global.URL = { createObjectURL: () => "blob:mock", revokeObjectURL: () => {} };
global.Blob = class MockBlob {
  constructor(parts, opts) {
    this.parts = parts;
    this.type = (opts && opts.type) || "";
    capturedBlobs.push(this);
  }
};
global.FileReader = class MockFileReader {
  readAsText(file) {
    this.result = file._content;
    if (this.onload) this.onload();
  }
};
global.fetch = async (url, opts) => {
  fetchCalls.push({ url, opts });
  if (url === "/healthz") {
    return {
      ok: true,
      status: 200,
      json: async () => ({ mode: "local", active_runs: 0, max_concurrent_runs: 1 })
    };
  }
  if (url === "/recorded") {
    return {
      ok: true,
      status: 200,
      json: async () => ({ runs: [] })
    };
  }
  if (url === "/runs") {
    return { ok: true, status: 202, json: async () => ({ run_id: "run-live-1", status: "idle" }) };
  }
  if (url === "/runs/run-live-1/answer") {
    return {
      ok: true,
      status: 200,
      json: async () => ({ run_id: "run-live-1", accepted: true, status: "executing" })
    };
  }
  if (url === "/runs/run-live-1/cancel") {
    return {
      ok: true,
      status: 200,
      json: async () => ({ run_id: "run-live-1", cancelled: true, status: "cancelled" })
    };
  }
  if (url === "/runs/run-live-1/report") {
    return { ok: true, status: 200, json: async () => mockReportBody };
  }
  throw new Error("Unexpected URL: " + url);
};

async function runScenario() {
  eval(jsCode);
  await new Promise(r => setTimeout(r, 10));

  // 1) Goal submit + immediate BYOK input clearing
  elements.get("goal-input").value = "Security review";
  elements.get("repo-url-input").value = "https://github.com/octocat/Hello-World";
  elements.get("gemini-key-input").value = "AIzaSecretVisitorKey987654";
  elements.get("groq-key-input").value = "gsk_SecretVisitorKey123456";

  const submitListeners = [];
  // Dispatch form submit through our form event listener
  elements.get("run-form").dispatchEvent({ type: "submit", preventDefault() {} });
  await new Promise(r => setTimeout(r, 20));

  assert.strictEqual(elements.get("gemini-key-input").value, "", "BYOK gemini key must be cleared");
  assert.strictEqual(elements.get("groq-key-input").value, "", "BYOK groq key must be cleared");
  assert.strictEqual(elements.get("run-origin-pill").textContent, "LIVE RUN");
  assert.strictEqual(openedEventSources.length, 1);
  const es1 = openedEventSources[0];

  // 2) Plan rendered before step execution + duplicate event deduplication
  const planEv = {
    event_id: "ev-1",
    sequence: 1,
    event_type: "plan_created",
    run_id: "run-live-1",
    state: "planning",
    message: "Plan ready",
    payload: {
      plan_id: "plan-1",
      steps: [
        { id: "s1", tool_name: "bandit_scan", title: "Security scan", depends_on: [] },
        { id: "s2", tool_name: "ask_user", title: "Clarify", depends_on: ["s1"] }
      ]
    }
  };
  es1.emit("plan_created", planEv);
  assert.strictEqual(elements.get("plan-steps-body").children.length, 2);

  // Duplicate SSE frame must not double-count
  es1.emit("plan_created", planEv);
  assert.strictEqual(elements.get("event-log").children.length, 1);

  // Step start & retry & complete
  es1.emit("step_started", {
    event_id: "ev-2", sequence: 2, event_type: "step_started", run_id: "run-live-1",
    state: "executing", step_id: "s1", message: "Starting", payload: { tool_name: "bandit_scan" }
  });
  es1.emit("step_retried", {
    event_id: "ev-3", sequence: 3, event_type: "step_retried", run_id: "run-live-1",
    state: "recovering", step_id: "s1", message: "Retrying", payload: { retry_number: 1 }
  });

  // Reconnect button reopens SSE stream with ?last_event_id=ev-3
  elements.get("reconnect-sse-btn").dispatchEvent({ type: "click" });
  assert.strictEqual(openedEventSources.length, 2);
  assert(openedEventSources[1].url.includes("last_event_id=ev-3"));
  const es2 = openedEventSources[1];

  // 3) Clarification prompt and answer submission
  es2.emit("user_input_required", {
    event_id: "ev-4", sequence: 4, event_type: "user_input_required", run_id: "run-live-1",
    state: "awaiting_user_input", step_id: "s2",
    message: "Select <script>alert(1)</script>?", payload: { question_id: "q-99" }
  });
  assert(!elements.get("clarification-section").classList.contains("hidden"));
  elements.get("answer-input").value = "high-severity";
  elements.get("answer-form").dispatchEvent({ type: "submit", preventDefault() {} });
  await new Promise(r => setTimeout(r, 15));
  const ansCall = fetchCalls.find(c => c.url === "/runs/run-live-1/answer");
  assert(ansCall, "Expected POST /answer");
  assert.strictEqual(JSON.parse(ansCall.opts.body).question_id, "q-99");

  // 4) Cancel button triggers POST /cancel cleanly when active before terminal
  elements.get("cancel-run-btn").dispatchEvent({ type: "click" });
  await new Promise(r => setTimeout(r, 15));
  assert(fetchCalls.some(c => c.url === "/runs/run-live-1/cancel"), "Expected POST /cancel");

  // 5) Terminal event fetches & renders report safely (no innerHTML called!)
  es2.emit("run_completed", {
    event_id: "ev-5", sequence: 5, event_type: "run_completed", run_id: "run-live-1",
    state: "completed", message: "Done", payload: {}
  });
  await new Promise(r => setTimeout(r, 20));
  assert.strictEqual(elements.get("findings-count-label").textContent, "1");
  assert.strictEqual(elements.get("recommendations-count-label").textContent, "1");
  assert(elements.get("report-summary-text").textContent.includes("<img src=x onerror=alert(1)>"));
  assert.strictEqual(elements.get("download-json-btn").disabled, false);
  assert.strictEqual(elements.get("download-markdown-btn").disabled, false);

  elements.get("download-json-btn").dispatchEvent({ type: "click" });
  elements.get("download-markdown-btn").dispatchEvent({ type: "click" });
  assert.strictEqual(downloadedFiles.length, 2);
  assert.strictEqual(downloadedFiles[0].download, "codescout-report-run-live-1.json");
  assert.strictEqual(downloadedFiles[0].type, "application/json");
  assert.strictEqual(downloadedFiles[1].download, "codescout-report-run-live-1.md");
  assert(downloadedFiles[1].type.startsWith("text/markdown"));
  assert.strictEqual(downloadedFiles[1].content, mockReportBody.markdown_report);

  // 6) Recorded replay switches mode badge to RECORDED REPLAY and resets download buttons
  const traceInput = elements.get("trace-file-input");
  traceInput.files = [{
    name: "sample.jsonl",
    _content: JSON.stringify({
      event_id: "rec-1", sequence: 1, event_type: "run_completed",
      run_id: "recorded-run-7", state: "completed", message: "Recorded finish", payload: {}
    }) + "\n"
  }];
  traceInput.dispatchEvent({ type: "change", target: traceInput });
  assert.strictEqual(elements.get("run-origin-pill").textContent, "RECORDED REPLAY");
  assert(elements.get("mode-banner").textContent.includes("Recorded Run Replay"));
  assert.strictEqual(elements.get("download-json-btn").disabled, true);
  assert.strictEqual(elements.get("download-markdown-btn").disabled, true);
}

runScenario().catch(err => { console.error(err); process.exit(1); });
"""

    proc = subprocess.run(
        ["node", "-e", harness_script, str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Node UI harness failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    )


def _extract_fault_presets_from_html(html: str) -> list[str]:
    select_match = re.search(
        r'<select\b[^>]*id="fault-select"[^>]*>(.*?)</select>',
        html,
        flags=re.DOTALL,
    )
    assert select_match is not None, "Expected <select id='fault-select'> in index.html"
    values = re.findall(r'<option\b[^>]*value="([^"]*)"', select_match.group(1))
    return [val for val in values if val]


def _make_sample_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("octocat-Hello-World-abc1234/app.py", "def greet():\n    return 'hello'\n")
    return buf.getvalue()


class _FaultPresetPlanner(PlannerProvider):
    provider_name = "scripted"

    async def create_plan(
        self,
        intake: GoalIntake,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        return PlannerDecision(
            kind="plan",
            plan=ExecutionPlan(
                goal=intake.normalized_goal,
                repository_url=intake.repository_url,
                explanation="Registered tool chain for fault preset verification",
                steps=[
                    PlanStep(
                        id="s1",
                        tool_name="github_metadata",
                        title="Fetch GitHub metadata",
                        purpose="Verify target metadata",
                        arguments={"repository_url": "https://github.com/octocat/Hello-World"},
                        max_retries=1,
                    ),
                    PlanStep(
                        id="s2",
                        tool_name="github_acquire",
                        title="Download repository archive",
                        purpose="Acquire repository workspace",
                        depends_on=["s1"],
                        arguments={"repository_url": "https://github.com/octocat/Hello-World"},
                        max_retries=1,
                    ),
                    PlanStep(
                        id="s3",
                        tool_name="ruff_analyze",
                        title="Run Ruff lint",
                        purpose="Check lint quality",
                        depends_on=["s2"],
                        arguments={},
                        max_retries=1,
                    ),
                ],
            ),
            rationale="Ready",
        )

    async def replan(
        self,
        context: ReplanContext,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> PlannerDecision:
        return PlannerDecision(kind="clarify", clarification_question="Help?", rationale="Fail")

    async def reflect(
        self,
        context: ReflectionContext,
        tools: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> ReflectionDecision:
        return ReflectionDecision(should_add_steps=False, rationale="Done")

    async def synthesize_report(self, prompt: str) -> str:
        return "{}"


@pytest.mark.asyncio
async def test_frontend_html_unique_ids_fault_presets_and_download_controls(tmp_path: Path) -> None:
    """HTML avoids duplicate IDs, shows recorded demos, and exposes Markdown download."""
    app, manager = _make_ui_test_app(tmp_path)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        html_resp = await client.get("/")
        assert html_resp.status_code == 200
        html = html_resp.text

    await manager.shutdown()

    all_ids = re.findall(r'\bid="([^"]+)"', html)
    duplicates = {dom_id: count for dom_id, count in Counter(all_ids).items() if count > 1}
    assert not duplicates, f"Duplicate DOM IDs found in index.html: {duplicates}"
    assert all_ids.count("recorded-demos-section") == 1
    assert all_ids.count("recorded-demos-list") == 1
    assert html.index('id="recorded-demos-section"') < html.index('id="clarification-section"')

    assert 'id="download-json-btn"' in html
    assert 'id="download-markdown-btn"' in html
    assert 'id="download-trace-link"' in html

    presets = _extract_fault_presets_from_html(html)
    assert presets == [
        "github_metadata:timeout:1",
        "github_acquire:error:1",
        "ruff_analyze:malformed:1",
    ]

    registered_names = set(register_phase2_tools(ToolRegistry()).list_names())
    for raw_spec in presets:
        spec = parse_fault_spec(raw_spec)
        assert spec.tool_name in registered_names


@pytest.mark.asyncio
async def test_frontend_fault_presets_trigger_registered_tools_and_recover(tmp_path: Path) -> None:
    """Submitting each HTML fault preset triggers the intended tool fault and retry recovery."""
    zip_bytes = _make_sample_zip_bytes()

    def _github_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/octocat/Hello-World":
            return httpx.Response(
                200,
                json={
                    "full_name": "octocat/Hello-World",
                    "default_branch": "main",
                    "html_url": "https://github.com/octocat/Hello-World",
                    "description": "Test repo",
                },
            )
        if request.url.path == "/repos/octocat/Hello-World/zipball/main":
            return httpx.Response(200, content=zip_bytes)
        return httpx.Response(404, json={"message": "Not Found"})

    cfg = Settings(
        _env_file=None,
        CODESCOUT_MODE="local",
        CODESCOUT_WORKSPACE_DIR=tmp_path / "ws_fault",
        CODESCOUT_TRACE_DIR=tmp_path / "tr_fault",
    )
    ws_mgr = WorkspaceManager(base_dir=tmp_path / "ws_fault" / "runs")

    def _orch_factory(
        settings: Settings,
        *,
        event_bus: EventBus | None = None,
        fault_injector: Any = None,
        workspace_manager: WorkspaceManager | None = None,
        **_: Any,
    ) -> AgentOrchestrator:
        active_ws = workspace_manager or ws_mgr
        reg = ToolRegistry()
        gh_client = GitHubClient(transport=httpx.MockTransport(_github_handler))
        register_phase2_tools(
            reg,
            settings=settings,
            workspace_manager=active_ws,
            github_client=gh_client,
        )
        return AgentOrchestrator(
            planner=_FaultPresetPlanner(),
            registry=reg,
            event_bus=event_bus,
            budget=ExecutionBudget(max_run_seconds=settings.effective_max_wall_seconds()),
            fault_injector=fault_injector,
            workspace_manager=active_ws,
        )

    manager = RunManager(
        settings=cfg,
        workspace_manager=ws_mgr,
        planner_factory=lambda _rid, _c, _b: _FaultPresetPlanner(),
        orchestrator_factory=_orch_factory,
    )
    app = create_app(run_manager=manager)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        html_resp = await client.get("/")
        assert html_resp.status_code == 200
        presets = _extract_fault_presets_from_html(html_resp.text)

        expected_failures = {
            "github_metadata": ("TimeoutError", "timed out"),
            "github_acquire": ("InjectedError", "Injected error failure for 'github_acquire'"),
            "ruff_analyze": (
                "ToolExecutionError",
                "Injected malformed output for 'ruff_analyze'",
            ),
        }
        for preset in presets:
            tool_name = preset.split(":")[0]
            create_resp = await client.post(
                "/runs",
                json={
                    "goal": "Review https://github.com/octocat/Hello-World",
                    "inject_faults": [preset],
                },
            )
            assert create_resp.status_code == 202, create_resp.text
            run_id = create_resp.json()["run_id"]
            await manager.wait_for_run(run_id)

            sse_resp = await client.get(f"/runs/{run_id}/events")
            assert sse_resp.status_code == 200
            frames = _parse_sse(sse_resp.text)

            failed_events = [
                f
                for f in frames
                if f["event"] == "step_failed"
                and f["data"]["payload"].get("tool_name") == tool_name
            ]
            retried_events = [
                f
                for f in frames
                if f["event"] == "step_retried"
                and f["data"]["payload"].get("tool_name") == tool_name
            ]
            expected_type, expected_msg = expected_failures[tool_name]
            assert len(failed_events) == 1, f"Expected step_failed for {preset}: {frames}"
            assert failed_events[0]["data"]["payload"].get("error_type") == expected_type
            assert expected_msg in failed_events[0]["data"]["message"]
            assert len(retried_events) == 1, f"Expected step_retried for {preset}: {frames}"

            report_resp = await client.get(f"/runs/{run_id}/report")
            assert report_resp.status_code == 200
            report_data = report_resp.json()
            assert report_data["status"] == "completed"
            assert report_data["markdown_report"].strip()

    await manager.shutdown()
