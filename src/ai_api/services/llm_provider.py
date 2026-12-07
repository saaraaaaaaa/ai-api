import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Protocol

import httpx

from ai_api.config import settings
from ai_api.observability import (
    INFERENCE_DURATION,
    INFERENCE_OUTPUT_CHARACTERS,
    INFERENCE_REQUESTS,
)
from ai_api.services.admission import InferenceAdmissionController


class LLMError(Exception):
    """Base exception for inference failures."""


class LLMConfigurationError(LLMError):
    """Raised when the inference provider is incorrectly configured."""


class LLMUnavailableError(LLMError):
    """Raised when inference cannot be completed."""


class LLMProvider(Protocol):
    async def complete(
        self,
        messages: list[dict[str, str]],
    ) -> tuple[str, str]: ...

    def stream(
        self,
        messages: list[dict[str, str]],
    ) -> AsyncIterator[str]: ...


class OpenAICompatibleProvider:
    def __init__(
        self,
        client: httpx.AsyncClient,
        admission: InferenceAdmissionController,
    ) -> None:
        self.client = client
        self.admission = admission
        self.base_url = settings.llm_base_url.rstrip("/")
        self.api_key = settings.llm_api_key
        self.model = settings.llm_model
        self.max_retries = settings.llm_max_retries

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise LLMConfigurationError("LLM_API_KEY is not configured")

        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _url(self) -> str:
        return f"{self.base_url}/chat/completions"

    async def _retry_delay(
        self,
        response: httpx.Response | None,
        attempt: int,
    ) -> None:
        delay = min(2**attempt, 8)

        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    delay = min(max(float(retry_after), 0), 30)
                except ValueError:
                    pass

        await asyncio.sleep(delay)

    async def _complete_request(
        self,
        messages: list[dict[str, str]],
        headers: dict[str, str],
    ) -> tuple[str, str]:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.7,
        }

        for attempt in range(self.max_retries + 1):
            try:
                response = await self.client.post(
                    self._url(),
                    headers=headers,
                    json=payload,
                )

                if (
                    response.status_code == 429 or response.status_code >= 500
                ) and attempt < self.max_retries:
                    await self._retry_delay(response, attempt)
                    continue

                response.raise_for_status()

                data = response.json()
                content = data["choices"][0]["message"]["content"]
                model = data.get("model", self.model)

                if not isinstance(content, str):
                    raise TypeError("Invalid completion content")

                return content, model

            except httpx.HTTPStatusError as exc:
                raise LLMUnavailableError(
                    f"LLM provider returned HTTP {exc.response.status_code}"
                ) from exc

            except httpx.RequestError as exc:
                if attempt < self.max_retries:
                    await self._retry_delay(None, attempt)
                    continue

                raise LLMUnavailableError(
                    "Could not connect to the LLM provider"
                ) from exc

            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise LLMUnavailableError(
                    "Invalid response from the LLM provider"
                ) from exc

        raise LLMUnavailableError("LLM inference failed")

    async def complete(
        self,
        messages: list[dict[str, str]],
    ) -> tuple[str, str]:
        started = time.perf_counter()
        outcome = "error"

        try:
            headers = self._headers()

            async with self.admission.slot():
                content, model = await self._complete_request(messages, headers)
                INFERENCE_OUTPUT_CHARACTERS.inc(len(content))
                outcome = "success"
                return content, model

        finally:
            INFERENCE_REQUESTS.labels(
                operation="complete",
                outcome=outcome,
            ).inc()
            INFERENCE_DURATION.labels(operation="complete").observe(
                time.perf_counter() - started
            )

    async def stream(
        self,
        messages: list[dict[str, str]],
    ) -> AsyncIterator[str]:
        started = time.perf_counter()
        outcome = "error"
        output_characters = 0

        try:
            headers = self._headers()
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": 0.7,
                "stream": True,
            }

            async with (
                self.admission.slot(),
                self.client.stream(
                    "POST",
                    self._url(),
                    headers=headers,
                    json=payload,
                ) as response,
            ):
                response.raise_for_status()

                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue

                    data = line[5:].strip()

                    if data == "[DONE]":
                        break

                    try:
                        event = json.loads(data)
                        content = event["choices"][0]["delta"].get("content")
                    except (
                        KeyError,
                        IndexError,
                        TypeError,
                        ValueError,
                    ):
                        continue

                    if isinstance(content, str) and content:
                        output_characters += len(content)
                        yield content

            outcome = "success"

        except asyncio.CancelledError:
            outcome = "cancelled"
            raise

        except httpx.HTTPStatusError as exc:
            raise LLMUnavailableError(
                f"LLM provider returned HTTP {exc.response.status_code}"
            ) from exc

        except httpx.RequestError as exc:
            raise LLMUnavailableError("LLM streaming connection failed") from exc

        finally:
            if output_characters:
                INFERENCE_OUTPUT_CHARACTERS.inc(output_characters)

            INFERENCE_REQUESTS.labels(
                operation="stream",
                outcome=outcome,
            ).inc()

            INFERENCE_DURATION.labels(operation="stream").observe(
                time.perf_counter() - started
            )
