"use strict";

(function () {
  const EVENT_TYPES = [
    "goal_received",
    "planning_started",
    "planning_completed",
    "plan_created",
    "plan_validation_failed",
    "plan_validated",
    "step_started",
    "step_completed",
    "step_failed",
    "step_retried",
    "tool_fallback",
    "tool_attempt",
    "replanning",
    "plan_updated",
    "reflection_started",
    "reflection_completed",
    "report_ready",
    "user_input_required",
    "user_input_received",
    "user_input_timeout",
    "budget_exhausted",
    "state_changed",
    "run_completed",
    "run_partial",
    "run_failed",
    "run_cancelled",
  ];

  const TERMINAL_EVENTS = new Set([
    "run_completed",
    "run_partial",
    "run_failed",
    "run_cancelled",
  ]);

  const state = {
    runId: null,
    mode: "idle", // "idle" | "live" | "recorded"
    agentState: "idle",
    isTerminal: false,
    eventSource: null,
    lastEventId: null,
    seenEventIds: new Set(),
    eventCount: 0,
    planId: null,
    steps: new Map(),
    stepOrder: [],
    pendingQuestionId: null,
    reportData: null,
    activeTab: "findings",
  };

  const dom = {
    healthPill: document.getElementById("health-pill"),
    runOriginPill: document.getElementById("run-origin-pill"),
    sseStatusPill: document.getElementById("sse-status-pill"),
    modeBanner: document.getElementById("mode-banner"),
    errorBanner: document.getElementById("error-banner"),
    runForm: document.getElementById("run-form"),
    goalInput: document.getElementById("goal-input"),
    repoUrlInput: document.getElementById("repo-url-input"),
    timeoutInput: document.getElementById("timeout-input"),
    faultSelect: document.getElementById("fault-select"),
    geminiKeyInput: document.getElementById("gemini-key-input"),
    groqKeyInput: document.getElementById("groq-key-input"),
    submitRunBtn: document.getElementById("submit-run-btn"),
    cancelRunBtn: document.getElementById("cancel-run-btn"),
    reconnectSseBtn: document.getElementById("reconnect-sse-btn"),
    traceFileInput: document.getElementById("trace-file-input"),
    clarificationSection: document.getElementById("clarification-section"),
    clarificationQidPill: document.getElementById("clarification-qid-pill"),
    clarificationQuestion: document.getElementById("clarification-question"),
    clarificationChoices: document.getElementById("clarification-choices"),
    answerForm: document.getElementById("answer-form"),
    answerInput: document.getElementById("answer-input"),
    submitAnswerBtn: document.getElementById("submit-answer-btn"),
    runSummaryBar: document.getElementById("run-summary-bar"),
    activeRunId: document.getElementById("active-run-id"),
    agentStatePill: document.getElementById("agent-state-pill"),
    activePlanId: document.getElementById("active-plan-id"),
    stepProgressText: document.getElementById("step-progress-text"),
    planMetaPill: document.getElementById("plan-meta-pill"),
    planEmpty: document.getElementById("plan-empty"),
    planTableWrap: document.getElementById("plan-table-wrap"),
    planStepsBody: document.getElementById("plan-steps-body"),
    eventCountPill: document.getElementById("event-count-pill"),
    eventsEmpty: document.getElementById("events-empty"),
    eventLog: document.getElementById("event-log"),
    reportEmpty: document.getElementById("report-empty"),
    reportContent: document.getElementById("report-content"),
    metricsRow: document.getElementById("metrics-row"),
    reportSummaryText: document.getElementById("report-summary-text"),
    assumptionsBlock: document.getElementById("assumptions-block"),
    assumptionsList: document.getElementById("assumptions-list"),
    findingsCountLabel: document.getElementById("findings-count-label"),
    findingsContainer: document.getElementById("findings-container"),
    recommendationsCountLabel: document.getElementById("recommendations-count-label"),
    recommendationsContainer: document.getElementById("recommendations-container"),
    markdownRendered: document.getElementById("markdown-rendered"),
    jsonRendered: document.getElementById("json-rendered"),
    downloadJsonBtn: document.getElementById("download-json-btn"),
    downloadMarkdownBtn: document.getElementById("download-markdown-btn"),
    downloadTraceLink: document.getElementById("download-trace-link"),
    recordedDemosSection: document.getElementById("recorded-demos-section"),
    recordedDemosList: document.getElementById("recorded-demos-list"),
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function showError(message) {
    if (!message) {
      dom.errorBanner.classList.add("hidden");
      dom.errorBanner.textContent = "";
      return;
    }
    dom.errorBanner.textContent = String(message);
    dom.errorBanner.classList.remove("hidden");
  }

  function setRunOriginMode(mode, labelText) {
    state.mode = mode;
    dom.modeBanner.className = "banner";
    if (mode === "live") {
      dom.runOriginPill.textContent = "LIVE RUN";
      dom.runOriginPill.className = "pill pill-live";
      dom.modeBanner.textContent =
        labelText || "Live Run — streaming real-time agent execution events from the backend EventBus.";
      dom.modeBanner.classList.add("banner-live");
    } else if (mode === "recorded") {
      dom.runOriginPill.textContent = "RECORDED REPLAY";
      dom.runOriginPill.className = "pill pill-warn";
      dom.modeBanner.textContent =
        labelText || "Recorded Trace Replay — historical trace inspection only (no live execution).";
      dom.modeBanner.classList.add("banner-recorded");
    } else {
      dom.runOriginPill.textContent = "IDLE";
      dom.runOriginPill.className = "pill pill-muted";
      dom.modeBanner.classList.add("hidden");
      dom.modeBanner.textContent = "";
    }
  }

  function setSseStatus(statusText, tone) {
    dom.sseStatusPill.textContent = "SSE: " + statusText;
    dom.sseStatusPill.className = "pill " + (tone || "pill-muted");
  }

  function pillClassForState(agentState) {
    if (agentState === "completed") return "pill pill-success";
    if (agentState === "partial_completion" || agentState === "awaiting_user_input") {
      return "pill pill-warn";
    }
    if (agentState === "failed" || agentState === "cancelled") return "pill pill-danger";
    if (agentState === "idle") return "pill pill-muted";
    return "pill pill-info";
  }

  function pillClassForStepStatus(stepStatus) {
    if (stepStatus === "succeeded") return "pill pill-success";
    if (stepStatus === "running") return "pill pill-info";
    if (stepStatus === "skipped") return "pill pill-warn";
    if (stepStatus === "failed") return "pill pill-danger";
    return "pill pill-muted";
  }

  function pillClassForSeverity(severity) {
    const sev = String(severity || "").toLowerCase();
    if (sev === "critical" || sev === "high") return "pill pill-danger";
    if (sev === "medium") return "pill pill-warn";
    if (sev === "low") return "pill pill-info";
    return "pill pill-muted";
  }

  function updateSummaryStrip() {
    if (!state.runId) {
      dom.runSummaryBar.classList.add("hidden");
      return;
    }
    dom.runSummaryBar.classList.remove("hidden");
    dom.activeRunId.textContent = state.runId;
    dom.agentStatePill.textContent = state.agentState;
    dom.agentStatePill.className = pillClassForState(state.agentState);
    dom.activePlanId.textContent = state.planId || "-";

    let doneCount = 0;
    for (const id of state.stepOrder) {
      const step = state.steps.get(id);
      if (step && (step.status === "succeeded" || step.status === "failed" || step.status === "skipped")) {
        doneCount += 1;
      }
    }
    dom.stepProgressText.textContent = doneCount + " / " + state.stepOrder.length + " steps";
  }

  function renderPlanTable() {
    clearNode(dom.planStepsBody);
    if (state.stepOrder.length === 0) {
      dom.planEmpty.classList.remove("hidden");
      dom.planTableWrap.classList.add("hidden");
      dom.planMetaPill.textContent = "No active plan";
      dom.planMetaPill.className = "pill pill-muted";
      return;
    }

    dom.planEmpty.classList.add("hidden");
    dom.planTableWrap.classList.remove("hidden");
    dom.planMetaPill.textContent = state.stepOrder.length + " steps";
    dom.planMetaPill.className = "pill pill-info";

    for (const stepId of state.stepOrder) {
      const step = state.steps.get(stepId);
      if (!step) continue;
      const tr = document.createElement("tr");

      const tdId = el("td");
      tdId.appendChild(el("code", "", step.id));
      tr.appendChild(tdId);

      const tdTool = el("td");
      tdTool.appendChild(el("code", "", step.tool_name));
      tr.appendChild(tdTool);

      const tdDetails = el("td");
      tdDetails.appendChild(el("div", "", step.title || step.id));
      if (step.purpose) {
        tdDetails.appendChild(el("div", "step-subtext", step.purpose));
      }
      if (Array.isArray(step.depends_on) && step.depends_on.length > 0) {
        tdDetails.appendChild(
          el("div", "step-subtext", "Depends on: " + step.depends_on.join(", "))
        );
      }
      tr.appendChild(tdDetails);

      const tdStatus = el("td");
      tdStatus.appendChild(el("span", pillClassForStepStatus(step.status), step.status));
      tr.appendChild(tdStatus);

      const tdActivity = el("td");
      const notes = [];
      if (step.attempts > 0) notes.push("attempts: " + step.attempts);
      if (step.retries > 0) notes.push("retries: " + step.retries);
      if (step.fallbackTool) notes.push("fallback: " + step.fallbackTool);
      if (typeof step.durationMs === "number") notes.push(Math.round(step.durationMs) + " ms");
      if (step.note) notes.push(step.note);
      tdActivity.textContent = notes.length > 0 ? notes.join(" | ") : "-";
      tr.appendChild(tdActivity);

      dom.planStepsBody.appendChild(tr);
    }
    updateSummaryStrip();
  }

  function appendEventItem(ev) {
    dom.eventsEmpty.classList.add("hidden");
    dom.eventLog.classList.remove("hidden");

    const li = el("li", "event-item");
    const top = el("div", "event-top");
    top.appendChild(el("span", "event-seq", "#" + ev.sequence));
    top.appendChild(el("span", "event-type", ev.event_type));
    if (ev.state) {
      top.appendChild(el("span", "pill pill-muted", ev.state));
    }
    if (ev.step_id) {
      top.appendChild(el("code", "", ev.step_id));
    }
    li.appendChild(top);
    if (ev.message) {
      li.appendChild(el("div", "event-msg", ev.message));
    }

    dom.eventLog.appendChild(li);
    dom.eventLog.scrollTop = dom.eventLog.scrollHeight;
    state.eventCount += 1;
    dom.eventCountPill.textContent = state.eventCount + " events";
  }

  function showClarificationPrompt(ev) {
    const payload = ev.payload || {};
    state.pendingQuestionId = payload.question_id || null;
    dom.clarificationQuestion.textContent = ev.message || "Clarification required to continue.";
    dom.clarificationQidPill.textContent = state.pendingQuestionId
      ? "Question " + state.pendingQuestionId
      : "AWAITING_USER_INPUT";

    clearNode(dom.clarificationChoices);
    if (Array.isArray(payload.choices) && payload.choices.length > 0) {
      dom.clarificationChoices.classList.remove("hidden");
      for (const choice of payload.choices) {
        const btn = el("button", "btn btn-secondary btn-sm", choice);
        btn.type = "button";
        btn.addEventListener("click", function () {
          dom.answerInput.value = String(choice);
        });
        dom.clarificationChoices.appendChild(btn);
      }
    } else {
      dom.clarificationChoices.classList.add("hidden");
    }

    dom.clarificationSection.classList.remove("hidden");
    dom.answerInput.focus();
  }

  function hideClarificationPrompt() {
    state.pendingQuestionId = null;
    dom.clarificationSection.classList.add("hidden");
    clearNode(dom.clarificationChoices);
    dom.answerInput.value = "";
  }

  function mergePlanSteps(payload, preserveExisting) {
    if (payload && payload.plan_id) {
      state.planId = payload.plan_id;
    }
    const incoming = Array.isArray(payload && payload.steps) ? payload.steps : [];
    if (!preserveExisting && incoming.length > 0) {
      state.steps.clear();
      state.stepOrder = [];
    }
    for (const rawStep of incoming) {
      if (!rawStep || !rawStep.id) continue;
      if (!state.steps.has(rawStep.id)) {
        state.stepOrder.push(rawStep.id);
        state.steps.set(rawStep.id, {
          id: rawStep.id,
          tool_name: rawStep.tool_name || "tool",
          title: rawStep.title || rawStep.id,
          purpose: rawStep.purpose || "",
          depends_on: Array.isArray(rawStep.depends_on) ? rawStep.depends_on : [],
          status: "pending",
          attempts: 0,
          retries: 0,
          fallbackTool: null,
          durationMs: null,
          note: "",
        });
      }
    }
    renderPlanTable();
  }

  function ensureStep(stepId, toolName) {
    if (!stepId) return null;
    if (!state.steps.has(stepId)) {
      state.stepOrder.push(stepId);
      state.steps.set(stepId, {
        id: stepId,
        tool_name: toolName || "tool",
        title: stepId,
        purpose: "",
        depends_on: [],
        status: "pending",
        attempts: 0,
        retries: 0,
        fallbackTool: null,
        durationMs: null,
        note: "",
      });
    }
    return state.steps.get(stepId);
  }

  function processEvent(ev) {
    if (!ev || !ev.event_id) return;
    if (state.runId && ev.run_id && ev.run_id !== state.runId) {
      return;
    }
    if (state.seenEventIds.has(ev.event_id)) {
      return;
    }
    state.seenEventIds.add(ev.event_id);
    state.lastEventId = ev.event_id;

    if (ev.state) {
      state.agentState = ev.state;
    }

    const payload = ev.payload || {};
    switch (ev.event_type) {
      case "plan_created":
        mergePlanSteps(payload, false);
        break;
      case "plan_updated":
        mergePlanSteps(payload, true);
        break;
      case "step_started": {
        const s = ensureStep(ev.step_id, payload.tool_name);
        if (s) {
          s.status = "running";
          renderPlanTable();
        }
        break;
      }
      case "tool_attempt": {
        const s = ensureStep(ev.step_id, payload.tool_name);
        if (s) {
          s.attempts = Math.max(s.attempts, Number(payload.attempt || 1));
          renderPlanTable();
        }
        break;
      }
      case "step_retried": {
        const s = ensureStep(ev.step_id, payload.tool_name);
        if (s) {
          s.retries = Number(payload.retry_number || s.retries + 1);
          s.note = ev.message || "";
          renderPlanTable();
        }
        break;
      }
      case "tool_fallback": {
        const s = ensureStep(ev.step_id, payload.fallback_tool);
        if (s) {
          s.fallbackTool = payload.fallback_tool || "fallback";
          renderPlanTable();
        }
        break;
      }
      case "step_completed": {
        const s = ensureStep(ev.step_id, payload.tool_name);
        if (s) {
          s.status = "succeeded";
          if (typeof payload.duration_ms === "number") s.durationMs = payload.duration_ms;
          if (typeof payload.attempts === "number") s.attempts = payload.attempts;
          s.note = "";
          renderPlanTable();
        }
        break;
      }
      case "step_failed": {
        const s = ensureStep(ev.step_id, payload.tool_name);
        if (s) {
          s.status = payload.skipped ? "skipped" : "failed";
          s.note = ev.message || "";
          if (typeof payload.duration_ms === "number") s.durationMs = payload.duration_ms;
          renderPlanTable();
        }
        break;
      }
      case "user_input_required":
        if (state.mode === "live" && !state.isTerminal) {
          showClarificationPrompt(ev);
        }
        break;
      case "user_input_received":
      case "user_input_timeout":
        hideClarificationPrompt();
        break;
      default:
        break;
    }

    appendEventItem(ev);
    updateSummaryStrip();

    if (TERMINAL_EVENTS.has(ev.event_type)) {
      state.isTerminal = true;
      hideClarificationPrompt();
      dom.cancelRunBtn.disabled = true;
      dom.reconnectSseBtn.disabled = true;
      closeEventSource();
      setSseStatus(state.mode === "recorded" ? "Recorded Replay" : "Completed", "pill-muted");
      if (state.mode === "live" && state.runId) {
        if (dom.downloadTraceLink) {
          dom.downloadTraceLink.href = "/runs/" + encodeURIComponent(state.runId) + "/trace";
          dom.downloadTraceLink.classList.remove("disabled-link");
        }
        fetchAndRenderReport(state.runId);
      }
    }
  }

  function closeEventSource() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
  }

  function openEventStream(runId, cursorId) {
    closeEventSource();
    if (!runId) return;

    let url = "/runs/" + encodeURIComponent(runId) + "/events";
    if (cursorId) {
      url += "?last_event_id=" + encodeURIComponent(cursorId);
    }

    setSseStatus("Connecting...", "pill-info");
    const es = new EventSource(url);
    state.eventSource = es;
    dom.reconnectSseBtn.disabled = false;

    es.onopen = function () {
      setSseStatus("Connected (Live)", "pill-live");
    };

    for (const eventName of EVENT_TYPES) {
      es.addEventListener(eventName, function (msgEvent) {
        try {
          const parsed = JSON.parse(msgEvent.data);
          processEvent(parsed);
        } catch (_err) {
          showError("Received malformed SSE event payload.");
        }
      });
    }

    es.onerror = function () {
      if (state.isTerminal) {
        closeEventSource();
        setSseStatus("Completed", "pill-muted");
        return;
      }
      if (es.readyState === EventSource.CLOSED) {
        setSseStatus("Disconnected", "pill-danger");
        showError("SSE stream disconnected. Use Reconnect Stream to resume with Last-Event-ID.");
      } else {
        setSseStatus("Reconnecting...", "pill-warn");
      }
    };
  }

  function renderSafeMarkdown(container, markdownText) {
    clearNode(container);
    const lines = String(markdownText || "").split(/\r?\n/);
    let currentList = null;
    let codeBlock = null;
    let codeLines = [];

    function flushList() {
      if (currentList) {
        container.appendChild(currentList);
        currentList = null;
      }
    }

    for (const line of lines) {
      if (line.trim().startsWith("```")) {
        flushList();
        if (codeBlock === null) {
          codeBlock = true;
          codeLines = [];
        } else {
          container.appendChild(el("pre", "code-block", codeLines.join("\n")));
          codeBlock = null;
          codeLines = [];
        }
        continue;
      }
      if (codeBlock) {
        codeLines.push(line);
        continue;
      }
      if (line.startsWith("### ")) {
        flushList();
        container.appendChild(el("h4", "", line.slice(4)));
      } else if (line.startsWith("## ")) {
        flushList();
        container.appendChild(el("h3", "", line.slice(3)));
      } else if (line.startsWith("# ")) {
        flushList();
        container.appendChild(el("h2", "", line.slice(2)));
      } else if (line.startsWith("- ") || line.startsWith("* ")) {
        if (!currentList) {
          currentList = document.createElement("ul");
        }
        currentList.appendChild(el("li", "", line.slice(2)));
      } else if (line.trim() === "") {
        flushList();
      } else {
        flushList();
        container.appendChild(el("p", "", line));
      }
    }
    flushList();
    if (codeBlock) {
      container.appendChild(el("pre", "code-block", codeLines.join("\n")));
    }
  }

  function renderReport(payload) {
    state.reportData = payload;
    const report = payload.report || {};
    const metrics = report.metrics || {};

    dom.reportEmpty.classList.add("hidden");
    dom.reportContent.classList.remove("hidden");
    dom.downloadJsonBtn.disabled = false;
    if (dom.downloadMarkdownBtn) {
      dom.downloadMarkdownBtn.disabled = !payload.markdown_report;
    }

    clearNode(dom.metricsRow);
    const kpis = [
      { label: "Final Status", value: payload.status || report.status || "-" },
      { label: "Total Findings", value: metrics.total_findings ?? (report.findings || []).length },
      { label: "Synthesis Mode", value: report.synthesis_mode || "deterministic" },
      { label: "Duration", value: Math.round(payload.duration_ms || 0) + " ms" },
    ];
    for (const kpi of kpis) {
      const box = el("div", "metric-card");
      box.appendChild(el("div", "metric-label", kpi.label));
      box.appendChild(el("div", "metric-value", String(kpi.value)));
      dom.metricsRow.appendChild(box);
    }

    dom.reportSummaryText.textContent = report.executive_summary || "No summary generated.";

    clearNode(dom.assumptionsList);
    const combinedNotes = [
      ...(Array.isArray(payload.assumptions) ? payload.assumptions : []),
      ...(Array.isArray(report.limitations) ? report.limitations : []),
    ];
    if (combinedNotes.length > 0) {
      dom.assumptionsBlock.classList.remove("hidden");
      for (const note of combinedNotes) {
        dom.assumptionsList.appendChild(el("li", "", note));
      }
    } else {
      dom.assumptionsBlock.classList.add("hidden");
    }

    const findings = Array.isArray(report.findings) ? report.findings : [];
    dom.findingsCountLabel.textContent = String(findings.length);
    clearNode(dom.findingsContainer);
    if (findings.length === 0) {
      dom.findingsContainer.appendChild(el("div", "empty-state", "No verified findings reported."));
    } else {
      for (const f of findings) {
        const card = el("div", "finding-card");
        const head = el("div", "finding-head");
        head.appendChild(el("span", pillClassForSeverity(f.severity), f.severity || "info"));
        head.appendChild(el("code", "", f.id || "-"));
        head.appendChild(el("strong", "", f.title || "Finding"));
        if (f.is_verified_fact) {
          head.appendChild(el("span", "pill pill-live", "Verified Fact"));
        }
        card.appendChild(head);

        const metaParts = [f.tool || "tool", f.category || "general"];
        if (f.file_path) {
          metaParts.push(f.file_path + (f.line ? ":" + f.line : ""));
        }
        if (f.rule_id) {
          metaParts.push("rule: " + f.rule_id);
        }
        card.appendChild(el("div", "finding-meta", metaParts.join(" | ")));
        card.appendChild(el("div", "", f.description || ""));

        if (Array.isArray(f.evidence) && f.evidence.length > 0) {
          card.appendChild(el("pre", "code-block", f.evidence.join("\n")));
        }
        dom.findingsContainer.appendChild(card);
      }
    }

    const recs = Array.isArray(report.recommendations) ? report.recommendations : [];
    dom.recommendationsCountLabel.textContent = String(recs.length);
    clearNode(dom.recommendationsContainer);
    if (recs.length === 0) {
      dom.recommendationsContainer.appendChild(
        el("div", "empty-state", "No grounded recommendations available.")
      );
    } else {
      for (const r of recs) {
        const card = el("div", "rec-card");
        const head = el("div", "finding-head");
        head.appendChild(el("span", pillClassForSeverity(r.priority), r.priority || "medium"));
        head.appendChild(el("strong", "", r.title || r.id));
        head.appendChild(el("span", "pill pill-muted", r.grounding || "deterministic"));
        card.appendChild(head);
        card.appendChild(el("div", "", r.action || ""));
        if (r.rationale) {
          card.appendChild(el("div", "step-subtext", r.rationale));
        }
        if (Array.isArray(r.finding_ids) && r.finding_ids.length > 0) {
          card.appendChild(
            el("div", "step-subtext", "Grounded to: " + r.finding_ids.join(", "))
          );
        }
        dom.recommendationsContainer.appendChild(card);
      }
    }

    renderSafeMarkdown(dom.markdownRendered, payload.markdown_report || "");
    dom.jsonRendered.textContent = JSON.stringify(payload.report, null, 2);
  }

  async function fetchAndRenderReport(runId) {
    if (!runId) return;
    try {
      const resp = await fetch("/runs/" + encodeURIComponent(runId) + "/report");
      const data = await resp.json();
      if (!resp.ok) {
        if (resp.status !== 409) {
          showError(data.detail || "Failed to load report (" + resp.status + ").");
        }
        return;
      }
      renderReport(data);
    } catch (_err) {
      showError("Network error while fetching report.");
    }
  }

  function resetRunStateForNewSession(newRunId, mode, bannerMsg) {
    closeEventSource();
    hideClarificationPrompt();
    showError("");
    state.runId = newRunId;
    state.agentState = "idle";
    state.isTerminal = false;
    state.lastEventId = null;
    state.seenEventIds.clear();
    state.eventCount = 0;
    state.planId = null;
    state.steps.clear();
    state.stepOrder = [];
    state.reportData = null;

    clearNode(dom.eventLog);
    dom.eventLog.classList.add("hidden");
    dom.eventsEmpty.classList.remove("hidden");
    dom.eventCountPill.textContent = "0 events";
    dom.reportEmpty.classList.remove("hidden");
    dom.reportContent.classList.add("hidden");
    dom.downloadJsonBtn.disabled = true;
    if (dom.downloadMarkdownBtn) {
      dom.downloadMarkdownBtn.disabled = true;
    }
    if (dom.downloadTraceLink) {
      dom.downloadTraceLink.href = "#";
      dom.downloadTraceLink.classList.add("disabled-link");
    }

    setRunOriginMode(mode, bannerMsg);
    renderPlanTable();
    updateSummaryStrip();
  }

  async function refreshHealth() {
    try {
      const resp = await fetch("/healthz");
      if (!resp.ok) return;
      const data = await resp.json();
      dom.healthPill.textContent =
        "Mode: " + data.mode + " (" + data.active_runs + "/" + data.max_concurrent_runs + " active)";
      dom.healthPill.className = "pill pill-info";
    } catch (_err) {
      dom.healthPill.textContent = "Health unavailable";
      dom.healthPill.className = "pill pill-danger";
    }
  }

  async function handleRunSubmit(event) {
    event.preventDefault();
    showError("");

    let goalText = dom.goalInput.value.trim();
    const repoUrl = dom.repoUrlInput.value.trim();
    if (repoUrl) {
      if (!/^https:\/\/github\.com\/[^/\s]+\/[^/\s]+/i.test(repoUrl)) {
        showError("GitHub Repository URL must start with https://github.com/<owner>/<repo>.");
        return;
      }
      if (!goalText.toLowerCase().includes(repoUrl.toLowerCase())) {
        goalText = goalText ? goalText + " (" + repoUrl + ")" : "Review " + repoUrl;
      }
    }
    if (goalText.length < 3) {
      showError("Please enter a repository review goal (at least 3 characters).");
      return;
    }

    const payload = { goal: goalText };
    const timeoutVal = Number(dom.timeoutInput.value);
    if (!Number.isNaN(timeoutVal) && timeoutVal >= 1 && timeoutVal <= 300) {
      payload.user_input_timeout_seconds = timeoutVal;
    }
    const faultVal = dom.faultSelect.value.trim();
    if (faultVal) {
      payload.inject_faults = [faultVal];
    }

    // Read BYOK keys transiently into memory only and clear DOM inputs immediately.
    const geminiKey = dom.geminiKeyInput.value.trim();
    const groqKey = dom.groqKeyInput.value.trim();
    dom.geminiKeyInput.value = "";
    dom.groqKeyInput.value = "";
    if (geminiKey) payload.gemini_api_key = geminiKey;
    if (groqKey) payload.groq_api_key = groqKey;

    dom.submitRunBtn.disabled = true;
    try {
      const resp = await fetch("/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await resp.json();
      if (!resp.ok) {
        showError(body.detail || "Unable to start run (" + resp.status + ").");
        return;
      }

      resetRunStateForNewSession(body.run_id, "live");
      dom.cancelRunBtn.disabled = false;
      openEventStream(body.run_id, null);
      refreshHealth();
    } catch (_err) {
      showError("Network error submitting run request.");
    } finally {
      dom.submitRunBtn.disabled = false;
    }
  }

  async function handleAnswerSubmit(event) {
    event.preventDefault();
    if (!state.runId) return;
    const answerText = dom.answerInput.value.trim();
    if (!answerText) {
      showError("Please enter a non-empty clarification answer.");
      return;
    }

    dom.submitAnswerBtn.disabled = true;
    try {
      const body = { answer: answerText };
      if (state.pendingQuestionId) {
        body.question_id = state.pendingQuestionId;
      }
      const resp = await fetch("/runs/" + encodeURIComponent(state.runId) + "/answer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showError(data.detail || "Unable to submit clarification answer.");
        return;
      }
      showError("");
      hideClarificationPrompt();
    } catch (_err) {
      showError("Network error submitting clarification answer.");
    } finally {
      dom.submitAnswerBtn.disabled = false;
    }
  }

  async function handleCancelRun() {
    if (!state.runId || state.isTerminal) return;
    dom.cancelRunBtn.disabled = true;
    try {
      const resp = await fetch("/runs/" + encodeURIComponent(state.runId) + "/cancel", {
        method: "POST",
      });
      const data = await resp.json();
      if (!resp.ok) {
        showError(data.detail || "Cancellation failed.");
        return;
      }
      state.agentState = data.status || "cancelled";
      updateSummaryStrip();
      refreshHealth();
    } catch (_err) {
      showError("Network error requesting cancellation.");
    }
  }

  function handleTraceFileLoad(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = function () {
      const raw = String(reader.result || "");
      const parsedEvents = [];
      for (const line of raw.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        try {
          parsedEvents.push(JSON.parse(trimmed));
        } catch (_err) {
          // Ignore malformed lines cleanly
        }
      }
      if (parsedEvents.length === 0) {
        showError("Selected file does not contain valid CodeScout JSONL events.");
        return;
      }
      const recordedRunId = parsedEvents[0].run_id || "recorded-trace";
      resetRunStateForNewSession(
        recordedRunId,
        "recorded",
        "Recorded Run Replay (" + file.name + ") — Historical trace events only; no live execution."
      );
      setSseStatus("Recorded Replay", "pill-warn");
      dom.cancelRunBtn.disabled = true;
      dom.reconnectSseBtn.disabled = true;
      dom.reportEmpty.textContent =
        "Recorded trace replay loaded (events only). Live findings JSON is not embedded in trace.jsonl.";
      for (const ev of parsedEvents) {
        processEvent(ev);
      }
    };
    reader.readAsText(file);
    event.target.value = "";
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    for (const btn of document.querySelectorAll(".tab-btn")) {
      btn.classList.toggle("active", btn.getAttribute("data-tab") === tabName);
    }
    document.getElementById("tab-panel-findings").classList.toggle("hidden", tabName !== "findings");
    document.getElementById("tab-panel-markdown").classList.toggle("hidden", tabName !== "markdown");
    document.getElementById("tab-panel-json").classList.toggle("hidden", tabName !== "json");
  }

  function triggerBlobDownload(content, mimeType, filename) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  function downloadJsonReport() {
    if (!state.reportData || !state.reportData.report) return;
    triggerBlobDownload(
      JSON.stringify(state.reportData.report, null, 2),
      "application/json",
      "codescout-report-" + (state.runId || "run") + ".json"
    );
  }

  function downloadMarkdownReport() {
    if (!state.reportData || typeof state.reportData.markdown_report !== "string" || !state.reportData.markdown_report) {
      return;
    }
    triggerBlobDownload(
      state.reportData.markdown_report,
      "text/markdown;charset=utf-8",
      "codescout-report-" + (state.runId || "run") + ".md"
    );
  }

  // Event bindings
  dom.runForm.addEventListener("submit", handleRunSubmit);
  dom.answerForm.addEventListener("submit", handleAnswerSubmit);
  dom.cancelRunBtn.addEventListener("click", handleCancelRun);
  dom.reconnectSseBtn.addEventListener("click", function () {
    if (state.runId && !state.isTerminal) {
      showError("");
      openEventStream(state.runId, state.lastEventId);
    }
  });
  dom.traceFileInput.addEventListener("change", handleTraceFileLoad);
  dom.downloadJsonBtn.addEventListener("click", downloadJsonReport);
  if (dom.downloadMarkdownBtn) {
    dom.downloadMarkdownBtn.addEventListener("click", downloadMarkdownReport);
  }

  for (const presetBtn of document.querySelectorAll(".preset-btn")) {
    presetBtn.addEventListener("click", function () {
      dom.goalInput.value = presetBtn.getAttribute("data-goal") || "";
      dom.repoUrlInput.value = presetBtn.getAttribute("data-repo") || "";
      dom.goalInput.focus();
    });
  }

  for (const tabBtn of document.querySelectorAll(".tab-btn")) {
    tabBtn.addEventListener("click", function () {
      switchTab(tabBtn.getAttribute("data-tab") || "findings");
    });
  }

  async function replayShippedSample(sample) {
    if (!sample || !sample.run_id) return;
    const banner =
      "Recorded Run Replay (" +
      (sample.title || sample.run_id) +
      ") — Date: " +
      (sample.recorded_at || "unknown") +
      " | Model: " +
      (sample.model || "deterministic_fake") +
      " — Historical capture, not a live run.";
    resetRunStateForNewSession(sample.run_id, "recorded", banner);
    setSseStatus("Recorded Replay", "pill-warn");
    dom.cancelRunBtn.disabled = true;
    dom.reconnectSseBtn.disabled = true;

    try {
      const [traceResp, reportResp] = await Promise.all([
        fetch("/recorded/" + encodeURIComponent(sample.run_id) + "/trace"),
        fetch("/recorded/" + encodeURIComponent(sample.run_id) + "/report"),
      ]);
      if (traceResp.ok) {
        const rawTrace = await traceResp.text();
        for (const line of rawTrace.split(/\r?\n/)) {
          const trimmed = line.trim();
          if (!trimmed) continue;
          try {
            processEvent(JSON.parse(trimmed));
          } catch (_err) {
            // Skip malformed trace lines cleanly
          }
        }
      }
      if (reportResp.ok) {
        const repData = await reportResp.json();
        renderReport(repData);
      }
      if (dom.downloadTraceLink) {
        dom.downloadTraceLink.href = "/recorded/" + encodeURIComponent(sample.run_id) + "/trace";
        dom.downloadTraceLink.classList.remove("disabled-link");
      }
    } catch (_err) {
      showError("Unable to load recorded sample run.");
    }
  }

  async function loadRecordedSamples() {
    if (!dom.recordedDemosSection || !dom.recordedDemosList) return;
    try {
      const resp = await fetch("/recorded");
      if (!resp.ok) return;
      const data = await resp.json();
      const runs = Array.isArray(data && data.runs) ? data.runs : [];
      if (runs.length === 0) return;

      clearNode(dom.recordedDemosList);
      for (const sample of runs) {
        const card = el("div", "recorded-card");
        card.appendChild(el("strong", "", sample.title || sample.run_id));
        card.appendChild(el("div", "step-subtext", sample.description || sample.goal || ""));
        card.appendChild(
          el(
            "div",
            "recorded-meta",
            "Recorded: " +
              (sample.recorded_at || "-") +
              " | Model: " +
              (sample.model || "-") +
              " | Findings: " +
              String(sample.finding_count ?? 0)
          )
        );
        const actions = el("div", "recorded-actions");
        const replayBtn = el("button", "btn btn-secondary btn-sm", "Replay Demo");
        replayBtn.type = "button";
        replayBtn.addEventListener("click", function () {
          replayShippedSample(sample);
        });
        actions.appendChild(replayBtn);

        const traceLink = el("a", "btn btn-secondary btn-sm", "Trace");
        traceLink.href = "/recorded/" + encodeURIComponent(sample.run_id) + "/trace";
        actions.appendChild(traceLink);

        const reportLink = el("a", "btn btn-secondary btn-sm", "Report JSON");
        reportLink.href = "/recorded/" + encodeURIComponent(sample.run_id) + "/report?download=1";
        actions.appendChild(reportLink);

        card.appendChild(actions);
        dom.recordedDemosList.appendChild(card);
      }
      dom.recordedDemosSection.classList.remove("hidden");
    } catch (_err) {
      // Non-fatal if recorded endpoint is unavailable
    }
  }

  refreshHealth();
  loadRecordedSamples();
})();
