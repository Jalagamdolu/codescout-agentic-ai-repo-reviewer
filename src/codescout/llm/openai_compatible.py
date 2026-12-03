"""Shared async HTTPX client for OpenAI-compatible Chat Completions APIs."""

from __future__ import annotations

from typing import Any

import httpx

from codescout.llm.types import (
    LLMProviderConfig,
    ProviderError,
    TokenUsage,
    extract_sanitized_provider_error,
    validate_provider_base_url,
)
from codescout.models.enums import ProviderFailureCategory


def _extract_token_usage(raw_usage: Any) -> TokenUsage | None:
    if not isinstance(raw_usage, dict):
        return None
    prompt = raw_usage.get("prompt_tokens")
    completion = raw_usage.get("completion_tokens")
    total = raw_usage.get("total_tokens")
    if not any(isinstance(v, int) for v in (prompt, completion, total)):
        return None
    return TokenUsage(
        prompt_tokens=prompt if isinstance(prompt, int) else None,
        completion_tokens=completion if isinstance(completion, int) else None,
        total_tokens=total if isinstance(total, int) else None,
    )


class OpenAICompatibleClient:
    """Minimal HTTPX client for OpenAI-compatible `/chat/completions` endpoints."""

    def __init__(
        self,
        config: LLMProviderConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self._transport = transport

    def _validate_configured(self) -> str:
        if self._config.api_key is None or not self._config.api_key.get_secret_value().strip():
            raise ProviderError(
                provider=self._config.provider_name,
                model=self._config.model_name,
                category=ProviderFailureCategory.CONFIGURATION,
                message="API key is not configured",
                retryable=False,
                fallback_eligible=False,
            )
        return self._config.api_key.get_secret_value().strip()

    async def chat_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.1,
    ) -> tuple[str, TokenUsage | None]:
        """Send a single chat completion request and return `(text, token_usage)`."""
        api_key = self._validate_configured()
        base_url = validate_provider_base_url(
            self._config.provider_name,
            self._config.base_url,
            model_name=self._config.model_name,
        )
        url = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "CodeScout/0.1.0",
        }
        body: dict[str, Any] = {
            "model": self._config.model_name,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if response_format is not None:
            body["response_format"] = response_format

        timeout = httpx.Timeout(self._config.timeout_seconds, connect=10.0)
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
                transport=self._transport,
            ) as client:
                response = await client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                provider=self._config.provider_name,
                model=self._config.model_name,
                category=ProviderFailureCategory.TIMEOUT,
                message=f"Request timed out after {self._config.timeout_seconds}s",
                retryable=True,
                fallback_eligible=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                provider=self._config.provider_name,
                model=self._config.model_name,
                category=ProviderFailureCategory.NETWORK,
                message=f"Network error calling provider: {type(exc).__name__}",
                retryable=True,
                fallback_eligible=True,
            ) from exc

        status = response.status_code
        if status >= 400:
            detail = extract_sanitized_provider_error(response, secrets=(api_key,))
            suffix = f" — {detail}" if detail else ""
            if status in (401, 403):
                raise ProviderError(
                    provider=self._config.provider_name,
                    model=self._config.model_name,
                    category=ProviderFailureCategory.AUTH,
                    message=f"Authentication failed (HTTP {status}){suffix}",
                    status_code=status,
                    retryable=False,
                    fallback_eligible=False,
                )
            if status == 429:
                raise ProviderError(
                    provider=self._config.provider_name,
                    model=self._config.model_name,
                    category=ProviderFailureCategory.RATE_LIMIT,
                    message=f"Provider rate limit exceeded (HTTP 429){suffix}",
                    status_code=status,
                    retryable=True,
                    fallback_eligible=True,
                )
            if status >= 500:
                raise ProviderError(
                    provider=self._config.provider_name,
                    model=self._config.model_name,
                    category=ProviderFailureCategory.SERVER_ERROR,
                    message=f"Provider server error (HTTP {status}){suffix}",
                    status_code=status,
                    retryable=True,
                    fallback_eligible=True,
                )
            raise ProviderError(
                provider=self._config.provider_name,
                model=self._config.model_name,
                category=ProviderFailureCategory.UNKNOWN,
                message=f"Provider rejected request with HTTP {status}{suffix}",
                status_code=status,
                retryable=False,
                fallback_eligible=True,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError(
                provider=self._config.provider_name,
                model=self._config.model_name,
                category=ProviderFailureCategory.MALFORMED_JSON,
                message="Provider HTTP body was not valid JSON",
                retryable=False,
                fallback_eligible=True,
            ) from exc

        if not isinstance(payload, dict):
            raise ProviderError(
                provider=self._config.provider_name,
                model=self._config.model_name,
                category=ProviderFailureCategory.MALFORMED_JSON,
                message="Provider response JSON root must be an object",
                retryable=False,
                fallback_eligible=True,
            )

        token_usage = _extract_token_usage(payload.get("usage"))
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError(
                provider=self._config.provider_name,
                model=self._config.model_name,
                category=ProviderFailureCategory.EMPTY_RESPONSE,
                message="Provider returned no choices",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )

        first = choices[0]
        if not isinstance(first, dict):
            raise ProviderError(
                provider=self._config.provider_name,
                model=self._config.model_name,
                category=ProviderFailureCategory.EMPTY_RESPONSE,
                message="Malformed choice object in provider response",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )

        finish_reason = str(first.get("finish_reason") or "").lower()
        message = first.get("message")
        if not isinstance(message, dict):
            raise ProviderError(
                provider=self._config.provider_name,
                model=self._config.model_name,
                category=ProviderFailureCategory.EMPTY_RESPONSE,
                message="Choice missing 'message' object",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )

        if message.get("refusal") or finish_reason == "content_filter":
            raise ProviderError(
                provider=self._config.provider_name,
                model=self._config.model_name,
                category=ProviderFailureCategory.REFUSAL,
                message="Model refused the planning request",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )
        if finish_reason == "length":
            raise ProviderError(
                provider=self._config.provider_name,
                model=self._config.model_name,
                category=ProviderFailureCategory.MALFORMED_JSON,
                message="Provider response was truncated (finish_reason=length)",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderError(
                provider=self._config.provider_name,
                model=self._config.model_name,
                category=ProviderFailureCategory.EMPTY_RESPONSE,
                message="Provider returned empty message content",
                retryable=False,
                fallback_eligible=True,
                token_usage=token_usage,
            )

        return content, token_usage
