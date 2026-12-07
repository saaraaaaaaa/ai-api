import asyncio

import httpx
import pytest

from ai_api.services.admission import InferenceAdmissionController
from ai_api.services.llm_provider import (
    LLMConfigurationError,
    LLMUnavailableError,
    OpenAICompatibleProvider,
)


def make_provider(handler):
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    )
    provider = OpenAICompatibleProvider(
        client=client,
        admission=InferenceAdmissionController(
            max_concurrent=2,
            max_waiting=2,
            queue_timeout_seconds=1,
        ),
    )
    provider.api_key = "test-key"
    provider.base_url = "https://test-provider.example/v1"
    provider.model = "test-model"
    provider.max_retries = 0
    return provider, client


def run(coroutine):
    return asyncio.run(coroutine)


def test_complete_returns_content_and_model():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "model": "returned-model",
                "choices": [{"message": {"content": "Hello!"}}],
            },
        )

    provider, client = make_provider(handler)

    async def scenario():
        try:
            content, model = await provider.complete(
                [{"role": "user", "content": "Hi"}]
            )
            assert content == "Hello!"
            assert model == "returned-model"
        finally:
            await client.aclose()

    run(scenario())


def test_missing_api_key_raises_configuration_error():
    def handler(request):
        raise AssertionError("HTTP request should not be made")

    provider, client = make_provider(handler)
    provider.api_key = None

    async def scenario():
        try:
            with pytest.raises(LLMConfigurationError):
                await provider.complete([{"role": "user", "content": "Hi"}])
        finally:
            await client.aclose()

    run(scenario())


def test_complete_retries_rate_limit(monkeypatch):
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})

        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "Recovered"}}],
            },
        )

    provider, client = make_provider(handler)
    provider.max_retries = 1

    async def no_sleep(_delay):
        return None

    monkeypatch.setattr(
        "ai_api.services.llm_provider.asyncio.sleep",
        no_sleep,
    )

    async def scenario():
        try:
            content, _ = await provider.complete([{"role": "user", "content": "Hi"}])
            assert content == "Recovered"
            assert attempts == 2
        finally:
            await client.aclose()

    run(scenario())


def test_complete_rejects_malformed_response():
    def handler(request):
        return httpx.Response(200, json={"unexpected": "response"})

    provider, client = make_provider(handler)

    async def scenario():
        try:
            with pytest.raises(LLMUnavailableError):
                await provider.complete([{"role": "user", "content": "Hi"}])
        finally:
            await client.aclose()

    run(scenario())


def test_complete_handles_http_error():
    def handler(request):
        return httpx.Response(401, json={"error": "Unauthorized"})

    provider, client = make_provider(handler)

    async def scenario():
        try:
            with pytest.raises(LLMUnavailableError):
                await provider.complete([{"role": "user", "content": "Hi"}])
        finally:
            await client.aclose()

    run(scenario())


def test_stream_parses_server_sent_events():
    def handler(request):
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=(
                b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    provider, client = make_provider(handler)

    async def scenario():
        try:
            chunks = [
                chunk
                async for chunk in provider.stream([{"role": "user", "content": "Hi"}])
            ]
            assert chunks == ["Hello", " world"]
        finally:
            await client.aclose()

    run(scenario())


def test_stream_handles_http_error():
    def handler(request):
        return httpx.Response(503, text="Service unavailable")

    provider, client = make_provider(handler)

    async def scenario():
        try:
            with pytest.raises(LLMUnavailableError):
                async for _ in provider.stream([{"role": "user", "content": "Hi"}]):
                    pass
        finally:
            await client.aclose()

    run(scenario())
