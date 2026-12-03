"""ASGI application entry point for single-worker Uvicorn / Render deployment."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import ValidationError

from codescout.api.app import create_app
from codescout.config import StartupConfigurationError, get_settings, validate_startup_settings


def create_asgi_app() -> FastAPI:
    """Validate settings fail-closed and return the FastAPI ASGI application."""
    try:
        settings = validate_startup_settings(get_settings())
    except ValidationError as exc:
        raise StartupConfigurationError(
            f"Invalid startup configuration ({exc.error_count()} validation error(s))."
        ) from exc
    return create_app(settings=settings)


app: FastAPI = create_asgi_app()
