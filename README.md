# CodeScout — Agentic AI Repository Reviewer

CodeScout is a single-agent, plan-and-execute AI system built on a custom Python state machine (no LangGraph, React, Streamlit, or database). It reviews public GitHub repositories for:

- Code quality & lint issues (`ruff`)
- Security vulnerabilities (`bandit`)
- Complexity hotspots (`radon`)
- Known dependency advisories (`OSV.dev`)

The FastAPI backend streams real events from the in-process `EventBus` (backed by JSONL `TraceWriter`) over Server-Sent Events (SSE) to a plain HTML/CSS/JavaScript web interface.

- [Architecture Diagram & Component Boundaries](docs/architecture.md)
- [One-Page Technical Write-Up](docs/technical-writeup.md)

---

## Architecture Highlights (Phases 1–6.5)

- **Custom State Machine & Bounded Autonomy:** Explicit transition table (`AgentStateMachine`) coordinating Planning → Validation → Execution (`PlanExecutor` topological DAG) → Recovery (`Retry` / `Fallback` / `Replan`) → Bounded Reflection (at most 1 cycle, <= 4 steps) → Grounded Report Synthesis.
- **LLM Provider Policy:** Google Gemini primary (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`) with Groq fallback (`GROQ_MODEL`, default `openai/gpt-oss-120b`), strict JSON parsing & bounded repair, prompt-injection `<untrusted_data>` delimiters, and `DeterministicFakePlanner` for offline verification.
- **Evidence Grounding:** Findings originate solely from deterministic tools reading files from the isolated sandbox (`git`/`zip` extraction with traversal/size/symlink guards). LLM recommendations must cite verified `FND-*` IDs or are discarded.
- **Web API & Single-Page UI:** FastAPI (`codescout[web]` optional extra), isolated per-run `RunManager`, SSE streaming with `Last-Event-ID` replay, in-memory BYOK credentials, hosted rate/concurrency caps, static HTML/CSS/JS frontend, and 3 deterministic recorded demo runs (`/recorded`).

---

## Local Setup (Windows CMD & Linux/macOS)

1. Install Python 3.12 and dependencies via `uv`:

```cmd
uv python install 3.12
uv sync --locked --extra web
```

*(To install core tests/libraries without FastAPI/Uvicorn, run `uv sync --locked`.)*

2. Create `.env` from `.env.example` (never commit `.env` or real secrets):

```cmd
copy .env.example .env
```

3. Start the web application locally (single worker):

```cmd
.venv\Scripts\python.exe -m uvicorn codescout.api.asgi:app --host 127.0.0.1 --port 8000 --workers 1
```

Open `http://127.0.0.1:8000/` in your browser.

---

## Environment Variables

Configure secrets in `.env` locally or in the host dashboard (never commit keys):

| Variable | Default | Purpose | Secret |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | unset | Primary Gemini API key (or visitor BYOK) | Yes |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary Gemini model identifier | No |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta` | Approved Gemini API base URL | No |
| `GROQ_API_KEY` | unset | Fallback Groq API key (or visitor BYOK) | Yes |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Fallback Groq model identifier | No |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Approved Groq API base URL | No |
| `LLM_PRIMARY_PROVIDER` | `gemini` | `gemini`, `groq`, or `fake` | No |
| `LLM_ENABLE_REFLECTION` | `true` | Enable bounded reflection pass | No |
| `LLM_ENABLE_SYNTHESIS` | `true` | Enable grounded LLM report synthesis | No |
| `GITHUB_TOKEN` | unset | Optional GitHub PAT raising rate limits | Yes |
| `CODESCOUT_MODE` | `local` | `local` or `hosted` (enables quotas & stricter limits) | No |
| `CODESCOUT_TRUST_PROXY_HEADERS` | `false` | Trust `X-Forwarded-For` (enable only behind reverse proxy) | No |
| `MAX_CONCURRENT_RUNS` | `1` | Max simultaneous admitted runs | No |
| `RUNS_PER_IP_PER_HOUR` | `10` | Per-IP hourly run limit in `hosted` mode | No |
| `MAX_ARCHIVE_MB` | `50` (`15` hosted) | Maximum archive download cap | No |
| `MAX_FILES` | `5000` (`1500` hosted) | Maximum extracted repository files | No |
| `MAX_WALL_SECONDS` | `300` (`180` hosted) | Cooperative wall-clock run limit | No |

---

## Render Free Deployment (`render.yaml`)

The repository ships a Render Blueprint at [render.yaml](render.yaml) targeting the **Render Free Web Service** tier (512 MB RAM / 0.1 CPU):

- **Runtime:** Python (`3.12`)
- **Build command:** Reproducible locked install from `uv.lock` (`pip install --upgrade pip uv && uv export --frozen --no-dev --extra web --no-emit-project -o /tmp/requirements.lock.txt && pip install --no-deps --require-hashes -r /tmp/requirements.lock.txt && pip install --no-deps .`)
- **Start command:** `uvicorn codescout.api.asgi:app --host 0.0.0.0 --port $PORT --workers 1`
- **Health check path:** `/healthz`
- **Hosted settings:** `CODESCOUT_MODE=hosted`, `CODESCOUT_TRUST_PROXY_HEADERS=true`, `CODESCOUT_WORKSPACE_DIR=/tmp/codescout/workspaces`, `CODESCOUT_TRACE_DIR=/tmp/codescout/traces`, `MAX_CONCURRENT_RUNS=1`, `RUNS_PER_IP_PER_HOUR=10`, `MAX_ARCHIVE_MB=15`, `MAX_FILES=1500`, `MAX_WALL_SECONDS=180`
- **Dashboard-only secrets (`sync: false`):** `GEMINI_API_KEY`, `GROQ_API_KEY`, `GITHUB_TOKEN`

To deploy on Render:
1. Create a new Render Blueprint instance from this repository (`render.yaml`).
2. Populate `GEMINI_API_KEY`, `GROQ_API_KEY`, and optionally `GITHUB_TOKEN` in the Render Dashboard environment group.
3. Verify `/healthz` returns `{"status":"ok","mode":"hosted",...}`.

---

## Architecture Limitations & Free-Tier Behavior

- **Single process & in-memory state (`--workers 1`):** `RunManager`, SSE subscriptions, active rate-limit windows, and completed reports reside in memory inside one Uvicorn worker process (`trace.jsonl` writes to ephemeral local disk). Multi-worker scaling (`--workers > 1`) is intentionally unsupported without external shared state.
- **Restart & free-tier sleep behavior:** Render's free tier spins down after ~15 minutes of inactivity (causing ~30–60s cold-start delay on first request) and discards ephemeral memory/disk on restart or redeploy. Any active or in-memory completed runs are cleared on process restart, while shipped `/recorded` demo runs remain permanently available.
- **No persistent database:** Deliberately avoids SQLite/Redis/external databases for a single-container demo footprint.
- **Cooperative wall-clock timeout:** HTTPX requests and tool subprocesses enforce per-operation OS/stream timeouts, while overall run wall time is checked cooperatively by asyncio/orchestrator boundaries.
- **Python-focused deep analysis:** Ruff, Radon, and Bandit analyze Python files deeply; non-Python repositories receive hygiene/dependency coverage and honest `partial_completion` reporting where applicable.

---

## Recorded Demo Runs (`/recorded`) & Demo Instructions

When shared free-tier LLM quotas are unavailable or offline inspection is desired, CodeScout ships three genuine deterministic demo captures generated via real `AgentOrchestrator`, `TraceWriter`, and Phase 2 tools against the synthetic fixture repository under `src/codescout/api/recorded/`:

1. `sample-happy-path` — Full security, lint, complexity, and OSV dependency scan with bounded reflection.
2. `sample-recovery-replan` — Simulated fault-injected transient retry plus `404` repository typo replanning.
3. `sample-clarify-resume` — Ambiguous goal entering `AWAITING_USER_INPUT` and resuming after user clarification.

- List samples: `GET /recorded`
- Stream SSE replay: `GET /recorded/{sample_id}/events` (supports `Last-Event-ID` / `?last_event_id=`)
- Download report JSON: `GET /recorded/{sample_id}/report?download=1`
- Download trace JSONL: `GET /recorded/{sample_id}/trace`
- In the web UI, recorded replays always display a **`RECORDED REPLAY`** badge alongside capture timestamp and model metadata (`deterministic_fake (offline reference run)`) so they cannot be mistaken for live LLM runs.

---

## Verification & Troubleshooting

Run all offline verification checks:

```cmd
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\ruff.exe format --check src tests
uv lock --check
```

### Troubleshooting
- **Startup fails with `StartupConfigurationError`:** Verify `GEMINI_BASE_URL` / `GROQ_BASE_URL` point to the approved HTTPS provider endpoints and `CODESCOUT_WORKSPACE_DIR` / `CODESCOUT_TRACE_DIR` do not point to a regular file.
- **`429 Too Many Requests`:** Expected in `hosted` mode when `MAX_CONCURRENT_RUNS=1` or `RUNS_PER_IP_PER_HOUR` is reached. Respect the `Retry-After` header, use a visitor BYOK key if provider quota exhausted, or explore `/recorded` demo runs.
- **Symlink test skipped on Windows (`[WinError 1314]`):** Expected on Windows hosts without Developer Mode / unprivileged symlink privilege; skipped automatically in pytest.
