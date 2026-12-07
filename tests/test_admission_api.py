from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_api import inference_rejected_handler
from ai_api.services.admission import (
    InferenceOverloadedError,
    InferenceQueueTimeoutError,
    InferenceRejectedError,
)


def create_test_app():
    test_app = FastAPI()
    test_app.add_exception_handler(
        InferenceRejectedError,
        inference_rejected_handler,
    )

    @test_app.get("/queue-full")
    async def queue_full():
        raise InferenceOverloadedError(
            "Inference capacity is full. Please retry later."
        )

    @test_app.get("/queue-timeout")
    async def queue_timeout():
        raise InferenceQueueTimeoutError(
            "Timed out waiting for inference capacity. Please retry."
        )

    return test_app


def test_queue_full_returns_503_and_retry_after():
    client = TestClient(create_test_app())

    response = client.get("/queue-full")

    assert response.status_code == 503
    assert response.headers["retry-after"] == "2"
    assert response.json()["error"]["code"] == "inference_capacity_exceeded"
    assert "capacity is full" in response.json()["error"]["message"]


def test_queue_timeout_returns_503_and_retry_after():
    client = TestClient(create_test_app())

    response = client.get("/queue-timeout")

    assert response.status_code == 503
    assert response.headers["retry-after"] == "2"
    assert response.json()["error"]["code"] == "inference_capacity_exceeded"
    assert "Timed out" in response.json()["error"]["message"]
