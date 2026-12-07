import asyncio
import json
from collections.abc import AsyncIterator

import httpx

from ai_api.config import settings


class LLMError(Exception):
    """Base exception for inference failures."""


class LLMConfigurationError(LLMError):
    """Raised when the LLM provider is incorrectly configured."""


class LLMUnavailableError(LLMError):
    """Raised when the LLM provider cannot complete a request."""


class OpenAICompatibleProvider:
    def __init__(self) -> None:
        self.base_url = settings.llm_base_url.rstrip("/")
        self.api_key = settings.llm_api_key
        self.model = settings.llm_model
        self.timeout = settings.llm_timeout_seconds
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

    async def complete(
        self,
        messages: list[dict[str, str]],
    ) -> tuple[str, str]:
        headers = self._headers()
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.7,
        }

        for attempt in range(self.max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(
                        self._url(),
                        headers=headers,
                        json=payload,
                    )

                if (
                    response.status_code == 429 or response.status_code >= 500
                ) and attempt < self.max_retries:
                    await asyncio.sleep(min(2**attempt, 8))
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
                    await asyncio.sleep(min(2**attempt, 8))
                    continue

                raise LLMUnavailableError(
                    "Could not connect to the LLM provider"
                ) from exc

            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise LLMUnavailableError(
                    "Invalid response from the LLM provider"
                ) from exc

        raise LLMUnavailableError("LLM inference failed")

    async def stream(
        self,
        messages: list[dict[str, str]],
    ) -> AsyncIterator[str]:
        headers = self._headers()
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.7,
            "stream": True,
        }

        try:
            async with (
                httpx.AsyncClient(timeout=self.timeout) as client,
                client.stream(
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
                    except (KeyError, IndexError, TypeError, ValueError):
                        continue

                    if isinstance(content, str) and content:
                        yield content

        except httpx.HTTPStatusError as exc:
            raise LLMUnavailableError(
                f"LLM provider returned HTTP {exc.response.status_code}"
            ) from exc

        except httpx.RequestError as exc:
            raise LLMUnavailableError("LLM streaming connection failed") from exc
