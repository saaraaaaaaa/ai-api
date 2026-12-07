import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from ai_api.observability import (
    ACTIVE_INFERENCES,
    INFERENCE_QUEUE_WAITING,
    INFERENCE_REJECTIONS,
)


class InferenceRejectedError(Exception):
    """Base exception for requests rejected by inference admission control."""


class InferenceOverloadedError(InferenceRejectedError):
    """Raised when the waiting queue is full."""


class InferenceQueueTimeoutError(InferenceRejectedError):
    """Raised when a request waits too long for an inference slot."""


class InferenceAdmissionController:
    def __init__(
        self,
        max_concurrent: int,
        max_waiting: int,
        queue_timeout_seconds: float,
    ) -> None:
        self.max_concurrent = max_concurrent
        self.max_waiting = max_waiting
        self.queue_timeout_seconds = queue_timeout_seconds

        self._active = 0
        self._waiting = 0
        self._condition = asyncio.Condition()

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:

        async with self._condition:
            if self._active >= self.max_concurrent:
                if self._waiting >= self.max_waiting:
                    INFERENCE_REJECTIONS.labels(reason="queue_full").inc()
                    raise InferenceOverloadedError(
                        "Inference capacity is full. Please retry later."
                    )

                self._waiting += 1
                INFERENCE_QUEUE_WAITING.set(self._waiting)

                try:
                    await asyncio.wait_for(
                        self._condition.wait_for(
                            lambda: self._active < self.max_concurrent
                        ),
                        timeout=self.queue_timeout_seconds,
                    )
                except TimeoutError as exc:
                    self._waiting -= 1
                    INFERENCE_QUEUE_WAITING.set(self._waiting)
                    INFERENCE_REJECTIONS.labels(reason="queue_timeout").inc()
                    raise InferenceQueueTimeoutError(
                        "Timed out waiting for inference capacity. Please retry."
                    ) from exc
                except BaseException:
                    self._waiting -= 1
                    INFERENCE_QUEUE_WAITING.set(self._waiting)
                    raise
                else:
                    self._waiting -= 1
                    INFERENCE_QUEUE_WAITING.set(self._waiting)

            self._active += 1
            ACTIVE_INFERENCES.inc()

        try:
            yield
        finally:
            async with self._condition:
                self._active -= 1
                ACTIVE_INFERENCES.dec()
                self._condition.notify_all()
