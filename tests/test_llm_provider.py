import asyncio

import httpx
import pytest

import ai_api.services.llm_provider as provider_module
from ai_api.services.llm_provider import (
    LLMConfigurationError,
    LLMUnavailableError,
    OpenAICompatibleProvider,
)


def make_provider(monkeypatch, handler):
    real_async_client = httpx.AsyncClient

    def mocked_async_client(*args, **kwargs):
        return real_async_client(
            *args,
            transport=httpx.MockTransport(handler),
            **kwargs,
        )

    monkeypatch.setattr(
        provider_module.httpx,
        "AsyncClient",
        mocked_async_client,
    )

    provider = OpenAICompatibleProvider()
    provider.api_key = "test-key"
    provider.max_retries = 0

    return provider


def test_complete_returns_content_and_model(monkeypatch):
    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"

        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Hello from the model"}}],
                "model": "test-model",
            },
        )

    provider = make_provider(monkeypatch, handler)

    result = asyncio.run(provider.complete([{"role": "user", "content": "Hello"}]))

    assert result == ("Hello from the model", "test-model")


def test_complete_requires_api_key():
    provider = OpenAICompatibleProvider()
    provider.api_key = None

    with pytest.raises(LLMConfigurationError):
        asyncio.run(provider.complete([{"role": "user", "content": "Hello"}]))


def test_complete_retries_rate_limit(monkeypatch):
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            return httpx.Response(429, request=request)

        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Recovered"}}],
                "model": "test-model",
            },
        )

    async def no_sleep(_):
        return None

    monkeypatch.setattr(provider_module.asyncio, "sleep", no_sleep)

    provider = make_provider(monkeypatch, handler)
    provider.max_retries = 1

    result = asyncio.run(provider.complete([{"role": "user", "content": "Hello"}]))

    assert result == ("Recovered", "test-model")
    assert attempts == 2


def test_complete_rejects_invalid_provider_response(monkeypatch):
    def handler(request):
        return httpx.Response(
            200,
            json={"choices": []},
        )

    provider = make_provider(monkeypatch, handler)

    with pytest.raises(LLMUnavailableError, match="Invalid response"):
        asyncio.run(provider.complete([{"role": "user", "content": "Hello"}]))


def test_complete_maps_http_error(monkeypatch):
    def handler(request):
        return httpx.Response(401, request=request)

    provider = make_provider(monkeypatch, handler)

    with pytest.raises(LLMUnavailableError, match="HTTP 401"):
        asyncio.run(provider.complete([{"role": "user", "content": "Hello"}]))


def test_stream_parses_sse_tokens(monkeypatch):
    body = (
        'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request):
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(200, text=body)

    provider = make_provider(monkeypatch, handler)

    async def collect():
        return [
            token
            async for token in provider.stream([{"role": "user", "content": "Hello"}])
        ]

    assert asyncio.run(collect()) == ["Hello", " world"]


def test_stream_maps_http_error(monkeypatch):
    def handler(request):
        return httpx.Response(503, request=request)

    provider = make_provider(monkeypatch, handler)

    async def collect():
        return [
            token
            async for token in provider.stream([{"role": "user", "content": "Hello"}])
        ]

    with pytest.raises(LLMUnavailableError, match="HTTP 503"):
        asyncio.run(collect())
