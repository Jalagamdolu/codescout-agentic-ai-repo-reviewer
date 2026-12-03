# CodeScout Architecture (Implemented Phases 1–6.5)

This document reflects the actual implemented codebase in `src/codescout/`. Planned Phase 7 components (such as a CLI entrypoint or live benchmark evaluation runner) and unimplemented design extensions (`search_repos`, `git clone` fallback) are intentionally omitted.

## 1. End-to-End System & Security Architecture

```mermaid
flowchart TB
    subgraph Client["Browser Client (Plain HTML/CSS/JS, Strict CSP)"]
        UI["SPA UI (static/index.html + app.js) - textContent only, no storage"]
        BYOK["Optional In-Memory BYOK Fields - cleared from DOM on submit"]
        Downloads["Downloads & Replay - Report JSON, Markdown, Trace JSONL, /recorded"]
    end

    subgraph WebAPI["FastAPI Single-Worker Web Layer (uvicorn --workers 1)"]
        API["api/app.py - 32KB cap, Security Headers & CSP, /healthz, /runs, SSE, /recorded"]
        IP["Client IP Guard - CF-Connecting-IP validated, XFF via Trusted CIDRs"]
        RM["RunManager & HostedRunLimiter - concurrency cap, hourly IP quota, ephemeral dirs"]
        LogRed["logging.py & redaction.py - JSON/Text Logs + ContextVar RedactingFormatter"]
    end

    subgraph AgentCore["Single-Agent Orchestrator (Custom State Machine)"]
        Intake["agent/intake.py - parse_goal_intake extracts GitHub URL & ReviewScope"]
        Orch["agent/orchestrator.py + state_machine.py - AgentStateMachine & ExecutionBudget"]
        UIWait["agent/user_input.py - UserInputCoordinator (pause, validate, wait timeout)"]
        Router["llm/router.py - ProviderRouter (Gemini -> Groq fallback or FakePlanner)"]
        Valid["agent/validator.py - PlanValidator (DAG, schemas, tool allowlist, path guard)"]
        Exec["agent/executor.py + fault_injection.py - PlanExecutor, FaultInjector, retries"]
    end

    subgraph SandboxTools["Isolated Sandbox & Phase 2 Tools"]
        WS["services/workspace.py - WorkspaceManager (ZIP-only, ZIP-Slip/symlink/size caps)"]
        GH["services/github.py - GitHubClient (HTTPS github.com, redirect allowlist)"]
        Subproc["services/subprocess_runner.py - allowlisted env & OS timeouts"]
        Tools["tools/registration.py - github_metadata, github_acquire, repo_list_files, repo_read_file, ruff_analyze, radon_complexity, bandit_scan, osv_dependency_scan + ask_user"]
    end

    subgraph GroundingEvents["Evidence Grounding, Trace & Synthesis"]
        EvNorm["agent/evidence.py - normalize_evidence (path guard, FND-* dedup, scrub)"]
        Synth["agent/synthesis.py - apply_grounding_guardrails (rejects unverified FND-* IDs)"]
        Bus["events/bus.py - EventBus (sequenced events, secret scrub, Last-Event-ID)"]
        Trace["events/trace_writer.py - TraceWriter appends trace.jsonl"]
        RecData["api/recorded.py & api/recorded/* - 3 offline reference captures"]
    end

    UI -->|"POST /runs (extra=forbid), /answer, /cancel"| API
    BYOK -->|"Per-run VisitorCredentials in memory"| API
    API -->|"SSE Frames & Replay"| UI
    API -->|"JSON / Markdown / JSONL"| Downloads
    API --> IP --> RM
    RM -->|"Isolated run state & budget"| Orch
    RM -->|"Creates per-run"| Bus
    Bus -->|"Streams frames"| API
    Bus --> Trace
    RecData -->|"Read-only /recorded/*"| API

    Orch --> Intake
    Orch -->|"ask_user or ambiguous goal"| UIWait
    UIWait -.->|"POST /answer"| API
    Orch -->|"Plan, Replan, Reflect, Synthesize"| Router
    Router -.->|"BYOK never falls back to server keys"| LogRed
    Orch --> Valid
    Valid --> Exec
    Exec --> Tools
    Tools --> GH
    Tools --> WS
    Tools --> Subproc
    Exec -->|"StepExecutionRecord outputs"| EvNorm
    EvNorm --> Synth
    Synth -->|"ReviewReport & markdown_report"| RM
    Orch -->|"Emits AgentEvents"| Bus
    Exec -->|"Step & Tool Events"| Bus
    API -.-> LogRed
    Tools -.-> LogRed
```

## 2. Control Flow, Data Flow & Failure Recovery

```mermaid
flowchart LR
    Start(["IDLE"]) -->|"POST /runs accepted"| GoalRec["GOAL_RECEIVED (parse_goal_intake)"]
    GoalRec -->|"URL missing or invalid"| WaitInput["AWAITING_USER_INPUT (UserInputCoordinator)"]
    GoalRec -->|"Clear goal"| Plan["PLANNING (ProviderRouter or FakePlanner)"]

    WaitInput -->|"Valid POST /runs/{id}/answer"| Plan
    WaitInput -->|"Wait timeout expired"| TermFail(["FAILED / PARTIAL_COMPLETION"])
    WaitInput -->|"POST /cancel or shutdown"| Cancelled(["CANCELLED"])

    Plan -->|"PlannerDecision: clarify"| WaitInput
    Plan -->|"PlannerDecision: plan"| Validate["PLAN_VALIDATION (PlanValidator)"]
    Validate -->|"Schema, cycle, or budget invalid"| TermFail
    Validate -->|"Valid DAG plan"| Execute["EXECUTING (PlanExecutor topological loop)"]

    Execute -->|"Tool call or FaultInjector"| StepCheck{"Step Succeeded?"}
    StepCheck -->|"Yes, steps remain"| Execute
    StepCheck -->|"No, retries remain"| Recover["RECOVERING (Retry or fallback_tool)"]
    Recover -->|"Retry or fallback succeeds"| Execute
    Recover -->|"Exhausted & policy RETRY_AND_REPLAN"| Replan["REPLANNING (keeps completed_step_ids)"]
    Replan -->|"New validated plan"| Execute
    Replan -->|"Clarify requested"| WaitInput
    Replan -->|"Budget or replans exhausted"| Synth

    StepCheck -->|"ask_user step"| WaitInput
    StepCheck -->|"Steps finished or partial"| Reflect{"Reflection enabled?"}
    Reflect -->|"At most 1 cycle, max 4 steps"| Execute
    Reflect -->|"Done"| Synth["SYNTHESIZING (normalize_evidence + guardrails)"]

    Synth --> Completed(["COMPLETED / PARTIAL_COMPLETION"])
```

## 3. Component & Security Boundary Summary

| Component | Source Location | Key Responsibility & Boundary |
| :--- | :--- | :--- |
| **Static SPA UI** | `src/codescout/api/static/` | Vanilla HTML/CSS/JS served under strict CSP (`default-src 'none'`; `script-src 'self'`). Uses `textContent` only (`innerHTML` forbidden), clears BYOK inputs on submit, and distinguishes `LIVE RUN` vs `RECORDED REPLAY`. |
| **API & RunManager** | `src/codescout/api/app.py`, `run_manager.py`, `schemas.py` | Single-worker ASGI server (`--workers 1`). Enforces `32 KB` request limit, `CreateRunRequest(extra="forbid")` (blocking custom base URLs), 422 secret stripping, trusted proxy IP validation, and `HostedRunLimiter`. |
| **Agent Orchestrator** | `src/codescout/agent/orchestrator.py`, `state_machine.py` | Enforces explicit `AgentState` transitions, wall-clock/step/replan/reflection budgets, workspace cleanup on finish/cancel, and recoverable pause/resume state isolation per run. |
| **LLM Router** | `src/codescout/llm/router.py`, `types.py` | Routes primary→fallback across approved HTTPS Gemini (`generativelanguage.googleapis.com`) and Groq (`api.groq.com`) endpoints only. Enforces strict JSON schema parsing with bounded repair. |
| **Workspace & Tools** | `src/codescout/services/`, `src/codescout/tools/` | ZIP-only GitHub download (validated HTTPS redirects), safe extraction (rejects `..`, Windows drives/ADS, NUL bytes, symlinks, file/byte bombs), allowlisted subprocess environment, and isolated analyzer configs. |
| **Evidence & Trace** | `src/codescout/agent/evidence.py`, `synthesis.py`, `events/` | Normalizes verified findings into deterministic `FND-*` IDs, scrubs secrets, filters ungrounded LLM claims/recommendations, and streams redacted `AgentEvent` records via `EventBus` and `TraceWriter`. |
