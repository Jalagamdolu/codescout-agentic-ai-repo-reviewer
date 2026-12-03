"""FastAPI application factory, SSE streaming, endpoints, and security middleware."""

from __future__ import annotations

import asyncio
import ipaddress
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

from codescout.agent.hosted_budget import HostedBudgetExceededError
from codescout.agent.intake import GoalIntakeError
from codescout.agent.user_input import (
    DuplicateUserInputError,
    InvalidUserInputError,
    UserInputNotPendingError,
    UserInputQuestionMismatchError,
)
from codescout.api.recorded import (
    RecordedRunNotFoundError,
    list_recorded_runs,
    load_recorded_events,
    load_recorded_report,
    load_recorded_trace_text,
)
from codescout.api.run_manager import ReportNotReadyError, RunManager, RunNotFoundError
from codescout.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    CancelResponse,
    CreateRunRequest,
    CreateRunResponse,
    ErrorResponse,
    HealthResponse,
    InvalidRunIdError,
    RecordedRunsListResponse,
    ReportResponse,
    validate_run_id,
)
from codescout.config import (
    Settings,
    parse_trusted_proxy_cidrs,
    validate_startup_settings,
)
from codescout.events.bus import ReplayCursorError
from codescout.llm.types import InvalidCredentialError
from codescout.logging import configure_logging, get_logger
from codescout.redaction import redact_secrets

logger = get_logger("api.app")

DEFAULT_MAX_REQUEST_BYTES = 32_768
DEFAULT_SSE_KEEPALIVE_SECONDS = 15.0

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _load_static_asset(filename: str) -> str:
    return (_STATIC_DIR / filename).read_text(encoding="utf-8")


_CSP_HEADER = (
    "default-src 'none'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self'; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "form-action 'self'"
)


def _parse_valid_ip(raw_value: str | None) -> str | None:
    if not raw_value:
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    try:
        return str(ipaddress.ip_address(cleaned))
    except ValueError:
        return None


def _extract_client_ip(
    request: Request,
    *,
    trust_proxy_headers: bool,
    trusted_proxy_networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (),
) -> str | None:
    """Resolve client IP safely without trusting spoofable X-Forwarded-For values."""
    peer_host = request.client.host if request.client is not None else None
    peer_ip = _parse_valid_ip(peer_host)

    if not trust_proxy_headers:
        return peer_ip or peer_host

    # Prefer Cloudflare/Render single-IP edge header when syntactically valid.
    cf_ip = _parse_valid_ip(request.headers.get("cf-connecting-ip"))
    if cf_ip is not None:
        return cf_ip

    # Only consult X-Forwarded-For if the immediate TCP peer belongs to verified proxy CIDRs.
    if peer_ip is not None and trusted_proxy_networks:
        peer_addr = ipaddress.ip_address(peer_ip)
        if any(peer_addr in net for net in trusted_proxy_networks):
            raw_xff = request.headers.get("x-forwarded-for", "")
            if raw_xff:
                hops = [part.strip() for part in raw_xff.split(",") if part.strip()]
                parsed_hops = [_parse_valid_ip(hop) for hop in hops]
                if parsed_hops and all(item is not None for item in parsed_hops):
                    for candidate in reversed(parsed_hops):
                        assert candidate is not None
                        cand_addr = ipaddress.ip_address(candidate)
                        if not any(cand_addr in net for net in trusted_proxy_networks):
                            return candidate

    return peer_ip or peer_host


def _apply_security_headers(response: Response) -> None:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("Content-Security-Policy", _CSP_HEADER)
    if "cache-control" not in {k.lower() for k in response.headers}:
        response.headers["Cache-Control"] = "no-store"


def _error_json(
    status_code: int,
    detail: str,
    *,
    code: str | None = None,
    retry_after_seconds: int | None = None,
    secrets: tuple[str, ...] = (),
) -> JSONResponse:
    safe_detail = redact_secrets(detail, secrets=secrets)
    body = ErrorResponse(
        detail=safe_detail,
        code=code,
        retry_after_seconds=retry_after_seconds,
    )
    headers: dict[str, str] = {}
    if retry_after_seconds is not None:
        headers["Retry-After"] = str(max(1, retry_after_seconds))
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(exclude_none=True),
        headers=headers,
    )


def create_app(
    *,
    run_manager: RunManager | None = None,
    settings: Settings | None = None,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    sse_keepalive_seconds: float = DEFAULT_SSE_KEEPALIVE_SECONDS,
    shutdown_on_exit: bool = True,
) -> FastAPI:
    """Create a configured FastAPI application wrapping a single `RunManager`."""
    manager = run_manager or RunManager(settings=settings)
    cfg = validate_startup_settings(manager.settings)
    trusted_networks = parse_trusted_proxy_cidrs(cfg.trusted_proxy_cidrs)
    app_secrets = tuple(cfg.configured_secret_values())
    configure_logging(
        level=cfg.codescout_log_level,
        log_format=cfg.codescout_log_format,
        secrets=app_secrets,
    )
    request_byte_limit = max(1024, max_request_bytes)
    keepalive_interval = max(0.5, sse_keepalive_seconds)

    @asynccontextmanager
    async def _lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        app_instance.state.run_manager = manager
        try:
            yield
        finally:
            if shutdown_on_exit:
                await manager.shutdown()

    app = FastAPI(
        title="CodeScout Repository Reviewer",
        version="0.1.0",
        docs_url=None if cfg.is_hosted else "/docs",
        redoc_url=None,
        lifespan=_lifespan,
    )
    app.state.run_manager = manager

    @app.middleware("http")
    async def _security_and_size_guard(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        raw_content_length = request.headers.get("content-length")
        if raw_content_length is not None:
            try:
                declared_len = int(raw_content_length)
            except ValueError:
                resp = _error_json(
                    status.HTTP_400_BAD_REQUEST,
                    "Invalid Content-Length header",
                    code="invalid_content_length",
                )
                _apply_security_headers(resp)
                return resp
            if declared_len < 0:
                resp = _error_json(
                    status.HTTP_400_BAD_REQUEST,
                    "Negative Content-Length header is not allowed",
                    code="invalid_content_length",
                )
                _apply_security_headers(resp)
                return resp
            if declared_len > request_byte_limit:
                resp = _error_json(
                    status.HTTP_413_CONTENT_TOO_LARGE,
                    f"Request body exceeds maximum allowed size ({request_byte_limit} bytes)",
                    code="request_too_large",
                )
                _apply_security_headers(resp)
                return resp

        if request.method in ("POST", "PUT", "PATCH"):
            body = await request.body()
            if len(body) > request_byte_limit:
                resp = _error_json(
                    status.HTTP_413_CONTENT_TOO_LARGE,
                    f"Request body exceeds maximum allowed size ({request_byte_limit} bytes)",
                    code="request_too_large",
                )
                _apply_security_headers(resp)
                return resp

        response = await call_next(request)
        _apply_security_headers(response)
        return response

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        # Strip raw `input` payloads so visitor API keys or tokens never echo in 422 responses.
        sanitized_errors: list[dict[str, Any]] = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = redact_secrets(str(err.get("msg", "Invalid input")), secrets=app_secrets)
            sanitized_errors.append(
                {
                    "loc": loc,
                    "msg": msg,
                    "type": str(err.get("type", "validation_error")),
                }
            )
        summary = "; ".join(
            f"{item['loc']}: {item['msg']}" if item["loc"] else item["msg"]
            for item in sanitized_errors
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "detail": summary or "Validation failed",
                "code": "validation_error",
                "errors": sanitized_errors,
            },
        )

    @app.exception_handler(HostedBudgetExceededError)
    async def _budget_error_handler(
        _request: Request,
        exc: HostedBudgetExceededError,
    ) -> JSONResponse:
        violation = exc.violation
        if violation.code in ("concurrency_limit_exceeded", "rate_limit_exceeded"):
            return _error_json(
                status.HTTP_429_TOO_MANY_REQUESTS,
                violation.message,
                code=violation.code,
                retry_after_seconds=violation.retry_after_seconds or 5,
                secrets=app_secrets,
            )
        return _error_json(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            violation.message,
            code=violation.code,
            secrets=app_secrets,
        )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        safe_msg = redact_secrets(str(exc), secrets=app_secrets)
        logger.warning("Unhandled API error (%s): %s", type(exc).__name__, safe_msg)
        return _error_json(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Internal server error",
            code="internal_error",
            secrets=app_secrets,
        )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        """Serve the plain HTML/CSS/JS frontend single-page application."""
        return HTMLResponse(
            content=_load_static_asset("index.html"),
            status_code=status.HTTP_200_OK,
        )

    @app.get("/static/styles.css")
    async def static_styles() -> Response:
        """Serve same-origin stylesheet strictly under CSP style-src 'self'."""
        return Response(
            content=_load_static_asset("styles.css"),
            media_type="text/css; charset=utf-8",
            status_code=status.HTTP_200_OK,
        )

    @app.get("/static/app.js")
    async def static_script() -> Response:
        """Serve same-origin vanilla JavaScript bundle strictly under CSP script-src 'self'."""
        return Response(
            content=_load_static_asset("app.js"),
            media_type="application/javascript; charset=utf-8",
            status_code=status.HTTP_200_OK,
        )

    @app.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        """Return non-secret service health, mode, and concurrency telemetry."""
        return HealthResponse(
            mode=cfg.codescout_mode,
            active_runs=manager.active_run_count,
            max_concurrent_runs=cfg.max_concurrent_runs,
            timestamp=datetime.now(UTC),
        )

    @app.post(
        "/runs",
        response_model=CreateRunResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def create_run_endpoint(
        payload: CreateRunRequest,
        request: Request,
    ) -> Response:
        """Validate run request, enforce hosted quotas, and start an isolated review run."""
        client_ip = _extract_client_ip(
            request,
            trust_proxy_headers=cfg.trust_proxy_headers,
            trusted_proxy_networks=trusted_networks,
        )
        try:
            snapshot = await manager.create_run(payload, client_ip=client_ip)
        except HostedBudgetExceededError:
            raise
        except (GoalIntakeError, InvalidCredentialError, InvalidRunIdError, ValueError) as exc:
            return _error_json(
                status.HTTP_400_BAD_REQUEST,
                str(exc),
                code="invalid_run_request",
                secrets=app_secrets,
            )
        except RuntimeError as exc:
            return _error_json(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                str(exc),
                code="service_unavailable",
                secrets=app_secrets,
            )

        response_model = CreateRunResponse(
            run_id=snapshot.run_id,
            status=snapshot.status,
            events_url=f"/runs/{snapshot.run_id}/events",
            report_url=f"/runs/{snapshot.run_id}/report",
            answer_url=f"/runs/{snapshot.run_id}/answer",
            cancel_url=f"/runs/{snapshot.run_id}/cancel",
        )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=response_model.model_dump(mode="json"),
        )

    @app.get("/runs/{run_id}/events")
    async def stream_events_endpoint(run_id: str, request: Request) -> Response:
        """Stream live and replayed EventBus trace events over Server-Sent Events."""
        try:
            validated_id = validate_run_id(run_id)
            event_bus = manager.get_event_bus(validated_id)
            last_event_id = request.headers.get("last-event-id") or request.query_params.get(
                "last_event_id"
            )
            queue = event_bus.subscribe(
                replay_history=True,
                last_event_id=last_event_id,
                run_id=validated_id,
            )
        except InvalidRunIdError as exc:
            return _error_json(
                status.HTTP_400_BAD_REQUEST,
                str(exc),
                code="invalid_run_id",
                secrets=app_secrets,
            )
        except RunNotFoundError as exc:
            return _error_json(
                status.HTTP_404_NOT_FOUND,
                str(exc),
                code="run_not_found",
                secrets=app_secrets,
            )
        except ReplayCursorError as exc:
            return _error_json(
                status.HTTP_400_BAD_REQUEST,
                str(exc),
                code="invalid_last_event_id",
                secrets=app_secrets,
            )

        async def _sse_generator() -> AsyncIterator[str]:
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    if queue.empty() and (
                        event_bus.closed or manager.is_run_terminal(validated_id)
                    ):
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=keepalive_interval)
                    except TimeoutError:
                        if event_bus.closed or manager.is_run_terminal(validated_id):
                            if queue.empty():
                                break
                            continue
                        yield ": keepalive\n\n"
                        continue

                    if item is None:
                        break
                    if item.run_id != validated_id:
                        continue
                    yield item.to_sse_frame()
            except asyncio.CancelledError:
                raise
            finally:
                event_bus.unsubscribe(queue)

        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/runs/{run_id}/report", response_model=ReportResponse)
    async def get_report_endpoint(run_id: str, download: int = 0) -> Response:
        """Return the validated final ReviewReport and Markdown for a completed run."""
        try:
            validated_id = validate_run_id(run_id)
            report_payload = manager.get_report(validated_id)
        except InvalidRunIdError as exc:
            return _error_json(
                status.HTTP_400_BAD_REQUEST,
                str(exc),
                code="invalid_run_id",
                secrets=app_secrets,
            )
        except RunNotFoundError as exc:
            return _error_json(
                status.HTTP_404_NOT_FOUND,
                str(exc),
                code="run_not_found",
                secrets=app_secrets,
            )
        except ReportNotReadyError as exc:
            return _error_json(
                status.HTTP_409_CONFLICT,
                str(exc),
                code="report_not_ready",
                secrets=app_secrets,
            )
        headers: dict[str, str] = {}
        if download:
            headers["Content-Disposition"] = (
                f'attachment; filename="codescout-report-{validated_id}.json"'
            )
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=report_payload.model_dump(mode="json"),
            headers=headers,
        )

    @app.get("/runs/{run_id}/trace")
    async def download_run_trace_endpoint(run_id: str) -> Response:
        """Return the sanitized JSONL trace archive for a managed run."""
        try:
            validated_id = validate_run_id(run_id)
            trace_text = manager.get_trace_jsonl(validated_id)
        except InvalidRunIdError as exc:
            return _error_json(
                status.HTTP_400_BAD_REQUEST,
                str(exc),
                code="invalid_run_id",
                secrets=app_secrets,
            )
        except RunNotFoundError as exc:
            return _error_json(
                status.HTTP_404_NOT_FOUND,
                str(exc),
                code="run_not_found",
                secrets=app_secrets,
            )
        return Response(
            content=trace_text,
            media_type="application/x-ndjson; charset=utf-8",
            status_code=status.HTTP_200_OK,
            headers={
                "Content-Disposition": (
                    f'attachment; filename="codescout-trace-{validated_id}.jsonl"'
                ),
            },
        )

    @app.get("/recorded", response_model=RecordedRunsListResponse)
    async def list_recorded_runs_endpoint() -> RecordedRunsListResponse:
        """List shipped deterministic recorded demo runs with date and model metadata."""
        return RecordedRunsListResponse(runs=list_recorded_runs())

    @app.get("/recorded/{sample_id}/events")
    async def stream_recorded_events_endpoint(sample_id: str, request: Request) -> Response:
        """Replay a recorded sample run trace as SSE frames with optional Last-Event-ID."""
        try:
            validated_id = validate_run_id(sample_id)
            last_event_id = request.headers.get("last-event-id") or request.query_params.get(
                "last_event_id"
            )
            events = load_recorded_events(validated_id, last_event_id=last_event_id)
        except InvalidRunIdError as exc:
            return _error_json(
                status.HTTP_400_BAD_REQUEST,
                str(exc),
                code="invalid_run_id",
                secrets=app_secrets,
            )
        except RecordedRunNotFoundError as exc:
            return _error_json(
                status.HTTP_404_NOT_FOUND,
                str(exc),
                code="recorded_run_not_found",
                secrets=app_secrets,
            )
        except ReplayCursorError as exc:
            return _error_json(
                status.HTTP_400_BAD_REQUEST,
                str(exc),
                code="invalid_last_event_id",
                secrets=app_secrets,
            )

        async def _recorded_sse() -> AsyncIterator[str]:
            for ev in events:
                if await request.is_disconnected():
                    break
                yield ev.to_sse_frame()

        return StreamingResponse(
            _recorded_sse(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/recorded/{sample_id}/report", response_model=ReportResponse)
    async def get_recorded_report_endpoint(sample_id: str, download: int = 0) -> Response:
        """Return the validated report for a shipped recorded sample run."""
        try:
            validated_id = validate_run_id(sample_id)
            report_payload = load_recorded_report(validated_id)
        except InvalidRunIdError as exc:
            return _error_json(
                status.HTTP_400_BAD_REQUEST,
                str(exc),
                code="invalid_run_id",
                secrets=app_secrets,
            )
        except RecordedRunNotFoundError as exc:
            return _error_json(
                status.HTTP_404_NOT_FOUND,
                str(exc),
                code="recorded_run_not_found",
                secrets=app_secrets,
            )
        headers: dict[str, str] = {}
        if download:
            headers["Content-Disposition"] = (
                f'attachment; filename="codescout-report-{validated_id}.json"'
            )
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=report_payload.model_dump(mode="json"),
            headers=headers,
        )

    @app.get("/recorded/{sample_id}/trace")
    async def download_recorded_trace_endpoint(sample_id: str) -> Response:
        """Download the raw sanitized JSONL trace file for a shipped recorded run."""
        try:
            validated_id = validate_run_id(sample_id)
            trace_text = load_recorded_trace_text(validated_id)
        except InvalidRunIdError as exc:
            return _error_json(
                status.HTTP_400_BAD_REQUEST,
                str(exc),
                code="invalid_run_id",
                secrets=app_secrets,
            )
        except RecordedRunNotFoundError as exc:
            return _error_json(
                status.HTTP_404_NOT_FOUND,
                str(exc),
                code="recorded_run_not_found",
                secrets=app_secrets,
            )
        return Response(
            content=trace_text,
            media_type="application/x-ndjson; charset=utf-8",
            status_code=status.HTTP_200_OK,
            headers={
                "Content-Disposition": (
                    f'attachment; filename="codescout-trace-{validated_id}.jsonl"'
                ),
            },
        )

    @app.post("/runs/{run_id}/answer", response_model=AnswerResponse)
    async def answer_run_endpoint(run_id: str, payload: AnswerRequest) -> Response:
        """Submit clarification input for an awaiting run and resume execution."""
        try:
            validated_id = validate_run_id(run_id)
            answer_res = await manager.submit_answer(
                validated_id,
                payload.answer,
                question_id=payload.question_id,
            )
        except InvalidRunIdError as exc:
            return _error_json(
                status.HTTP_400_BAD_REQUEST,
                str(exc),
                code="invalid_run_id",
                secrets=app_secrets,
            )
        except RunNotFoundError as exc:
            return _error_json(
                status.HTTP_404_NOT_FOUND,
                str(exc),
                code="run_not_found",
                secrets=app_secrets,
            )
        except UserInputQuestionMismatchError as exc:
            return _error_json(
                status.HTTP_409_CONFLICT,
                str(exc),
                code="question_mismatch",
                secrets=app_secrets,
            )
        except InvalidUserInputError as exc:
            return _error_json(
                status.HTTP_400_BAD_REQUEST,
                str(exc),
                code="invalid_user_input",
                secrets=app_secrets,
            )
        except DuplicateUserInputError as exc:
            return _error_json(
                status.HTTP_409_CONFLICT,
                str(exc),
                code="duplicate_user_input",
                secrets=app_secrets,
            )
        except UserInputNotPendingError as exc:
            return _error_json(
                status.HTTP_409_CONFLICT,
                str(exc),
                code="user_input_not_pending",
                secrets=app_secrets,
            )
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=answer_res.model_dump(mode="json"),
        )

    @app.post("/runs/{run_id}/cancel", response_model=CancelResponse)
    async def cancel_run_endpoint(run_id: str) -> Response:
        """Cancel an active or paused run cleanly."""
        try:
            validated_id = validate_run_id(run_id)
            cancel_res = await manager.cancel_run(validated_id)
        except InvalidRunIdError as exc:
            return _error_json(
                status.HTTP_400_BAD_REQUEST,
                str(exc),
                code="invalid_run_id",
                secrets=app_secrets,
            )
        except RunNotFoundError as exc:
            return _error_json(
                status.HTTP_404_NOT_FOUND,
                str(exc),
                code="run_not_found",
                secrets=app_secrets,
            )
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=cancel_res.model_dump(mode="json"),
        )

    return app
